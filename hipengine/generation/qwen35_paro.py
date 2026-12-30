"""Qwen3.5/PARO text generation bring-up path."""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable, Iterator, Mapping, Sequence
import copy
from dataclasses import dataclass, field, replace
import os
from pathlib import Path
import time
from typing import Any, ClassVar
import uuid

from hipengine.core.device import Device
from hipengine.core.dtype import DType
from hipengine.core.memory import DeviceBuffer, free, malloc
from hipengine.core.tensor import Tensor
from hipengine.speculative.accounting import speculative_output_accounting
from hipengine.speculative.delegation import StagedAdapterDelegation
from hipengine.speculative.prompt_lookup import PromptLookup
from hipengine.dispatch import (
    BatchWidthGroup,
    NativeBatchWidthProfile,
    RequestState,
    SlotMove,
    WorkItem,
    plan_batch_width_partition,
)
from hipengine.generation.batch_scheduler import (
    CompactPromptSlab,
    CompletedRequest,
    GeneratedToken,
    GeneratedTokenEvent,
    PerRowSamplingParams,
    ResidentBatchScheduler,
)
from hipengine.generation.constraints import token_sequence_state_for_tokens
from hipengine.generation.deadline import raise_if_generation_deadline_expired
from hipengine.generation.engine_loop import ExecutionFailure
from hipengine.generation.finish import finish_details_with_sampling_state, stop_reason, visible_tokens
from hipengine.generation.registry import (
    FinishDetails,
    GenerationOutput,
    GenerationRequest,
    GenerationStreamChunk,
    GenerationTelemetry,
    PromptInput,
    TokenLogprob,
    register_text_generator,
)
from hipengine.generation.sampling import (
    RowSamplingState,
    SamplingMode,
    plan_sampler,
    row_sampling_state,
)
from hipengine.generation.speculative_failure import contain_cycle_failure
from hipengine.kernels.backends import backend_package_capability
from hipengine.kvcache import resolve_kv_policy
from hipengine.tokenization.qwen35_paro import normalize_token_ids
from hipengine.loading import WeightIndex
from hipengine.runtime.qwen35_paro_decode_groups import execute_paro_decode_groups
from hipengine.runtime.qwen35_paro_runner import (
    Qwen35ParoAutoregressiveStepResult,
    Qwen35ParoDecodeGraph,
    Qwen35ParoNextTokenRunner,
    Qwen35ParoResidentSession,
    _automatic_full_attention_row_chunk_size,
    _decode_token_cached,
    _select_token,
)
from hipengine.runtime.qwen35_paro_batch_width import (
    DEFAULT_QWEN35_PARO_NATIVE_BATCH_WIDTH_PROFILE,
    QWEN35_PARO_NATIVE_BATCH_WIDTH_PROFILE_ENV,
    load_qwen35_paro_native_batch_width_profile,
    native_batch_width_domain,
)


def _new_timing_batch_id(kind: str) -> str:
    return f"paro-{str(kind)}-{uuid.uuid4().hex}"


def _prompt_ids(model_path: Path, prompt: PromptInput) -> tuple[int, ...]:
    if not isinstance(prompt, str):
        return tuple(int(token) for token in prompt)
    _last_token_id, prompt_ids = _select_token(model_path, prompt, None)
    return tuple(int(token) for token in prompt_ids)


_EXACT_HYBRID_C2_MAX_CONTEXT = 1023


def _exact_hybrid_c2_route_blockers(
    *,
    model_path: Path,
    prompts: tuple[PromptInput, ...],
    max_tokens: int,
    kv_policy: Any,
    target_arch: str | None,
) -> tuple[str, ...]:
    """Return conservative blockers for the correctness-backed c2 hybrid."""

    blockers: list[str] = []
    normalized_arch = "" if target_arch is None else str(target_arch).split(":", 1)[0]
    if normalized_arch != "gfx1151":
        blockers.append("exact PARO c2 hybrid is currently certified only on gfx1151")
    if len(prompts) != 2:
        blockers.append("exact PARO hybrid currently requires exactly two requests")
    storage_dtype = getattr(getattr(kv_policy, "storage_dtype", None), "value", None)
    if storage_dtype != "bf16":
        blockers.append("exact PARO c2 hybrid currently requires BF16 KV")
    if not blockers:
        prompt_lengths = tuple(len(_prompt_ids(model_path, prompt)) for prompt in prompts)
        if any(length <= 0 for length in prompt_lengths):
            blockers.append("exact PARO c2 hybrid requires non-empty prompts")
        max_context = max(prompt_lengths) + max(0, int(max_tokens))
        if max_context > _EXACT_HYBRID_C2_MAX_CONTEXT:
            blockers.append(
                "exact PARO c2 hybrid is certified only below split-K context "
                f"({_EXACT_HYBRID_C2_MAX_CONTEXT} tokens)"
            )
    return tuple(blockers)


@dataclass
class Qwen35ParoOneTokenGenerator:
    """Greedy Qwen3.5/PARO generator backed by resident c=1 execution.

    The implementation is still serial across prompts, but each prompt uses the
    resident single-request native prefill path followed by multi-token
    autoregressive decode using the resident HIP layer chain.
    """

    model_path: str | Path
    weight_index: WeightIndex
    model_plugin: Any
    backend: str = "auto"
    lm_head_chunk: int = 4096
    _runner: Qwen35ParoNextTokenRunner | None = field(default=None, init=False, repr=False)
    _session: Qwen35ParoResidentSession | None = field(default=None, init=False, repr=False)
    _session_capacity: int = field(default=0, init=False, repr=False)
    _session_batch_size: int = field(default=0, init=False, repr=False)
    _session_kv_key: tuple[str, str, str, int] | None = field(default=None, init=False, repr=False)
    _resident_model_runner: "Qwen35ParoResidentModelRunner | None" = field(default=None, init=False, repr=False)
    last_batch_generation: dict[str, Any] | None = field(default=None, init=False, repr=False)
    last_generation_outputs: tuple[GenerationOutput, ...] = field(default=(), init=False, repr=False)
    supports_stream_logprobs: ClassVar[bool] = True
    chat_template_reasoning_effort = True

    def _chat_template(self) -> str:
        from hipengine.tokenization.qwen35_paro import load_tokenizer_chat_template
        return load_tokenizer_chat_template(self.model_path)

    @property
    def chat_reasoning_parser(self):
        # The embedded template opens <think> in the prompt; rendered prompts
        # reach the server as text, so no decoder is needed.
        from hipengine.chat.reasoning import ChatMLThinkReasoningParser

        return ChatMLThinkReasoningParser()

    def reasoning_control_spec(self):
        from hipengine.chat.reasoning import (
            ReasoningControlSpec,
            template_reasoning_spec,
        )
        spec = template_reasoning_spec(self._chat_template())
        return spec or ReasoningControlSpec(
            native_levels=(), supports_off=True, default_enabled=True
        )

    def render_chat_prompt(
        self,
        messages,
        *,
        tools=None,
        enable_thinking=None,
        add_generation_prompt=True,
        reasoning_effort=None,
    ):
        from hipengine.chat.embedded_template import render_embedded_chat_template
        template = self._chat_template()
        if not template:
            raise NotImplementedError(
                "this Qwen3.5/Qwen3.8 checkpoint has no declared chat template"
            )
        return render_embedded_chat_template(
            template,
            messages,
            tools=tools,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            add_generation_prompt=add_generation_prompt,
        )

    def create_resident_model_runner(
        self,
        *,
        capacity: int | None = None,
    ) -> "Qwen35ParoResidentModelRunner":
        """Create one fixed-capacity scheduler-facing PARO model owner."""

        if self._resident_model_runner is not None:
            raise RuntimeError("Qwen3.5/PARO resident model runner already exists")
        owner = Qwen35ParoResidentModelRunner(
            self,
            capacity=(8 if capacity is None else int(capacity)),
        )
        self._resident_model_runner = owner
        return owner

    # Automatic selection prefers two candidates after the paired depth sweep.
    # The implementation still accepts explicit depths through three; this
    # preference does not narrow the declared capability.
    def speculative_candidate_budget_default(self) -> int:
        """Depth this generator's PARO MTP2 path uses when unpinned."""

        from hipengine.generation.qwen35_paro_mtp2 import (
            PARO_MTP2_MAX_CANDIDATE_DEPTH,
        )

        declarations = tuple(
            getattr(self.model_plugin, "speculative_mtp_serving_implementations", ())
            or ()
        )
        backend = str(getattr(self, "backend", "") or "")
        # The backend may still be unresolved when the depth is published, so a
        # placeholder accepts every BF16 declaration this plugin offers. Both
        # PARO declarations carry the same depth, and the result is clamped to
        # the adapter's structural bound either way.
        offered = [
            int(declaration.max_candidate_count)
            for declaration in declarations
            if declaration.kv_storage == "bf16"
            and (
                backend in {"", "auto"}
                or any(pair[0] == backend for pair in declaration.backends)
            )
        ]
        return max(
            1,
            min(
                2,
                PARO_MTP2_MAX_CANDIDATE_DEPTH,
                max(offered, default=PARO_MTP2_MAX_CANDIDATE_DEPTH),
            ),
        )

    def mtp2_candidate_depth(self) -> int:
        """Candidate depth the resident PARO MTP2 adapter may execute.

        The resolved serving budget and the adapter's per-request intent both
        read this number, so the session's verify rows, the planner's desired
        count and the adapter's structural bound cannot disagree.
        """

        from hipengine.generation.qwen35_paro_mtp2 import (
            PARO_MTP2_MAX_CANDIDATE_DEPTH,
        )

        budget = getattr(self, "speculative_candidate_budget", None)
        if budget is None:
            budget = self.speculative_candidate_budget_default()
        return max(1, min(PARO_MTP2_MAX_CANDIDATE_DEPTH, int(budget)))

    def resolve_speculative_mtp_serving_plan(
        self,
        *,
        realized_group_rows: int,
        sampling_mode: str,
        resident_capacity: int | None = None,
        candidate_budget: int | None = None,
        kv_storage: str = "auto",
        memory_fit: bool = True,
        request_mode: str = "automatic",
    ):
        """Resolve one model-plugin PARO serving plan before request mutation."""

        from hipengine.speculative.serving import (
            SpeculativeMTPServingKey,
            resolve_speculative_mtp_serving_plan,
        )

        plugin = self.model_plugin
        requested_kv = str(kv_storage or "auto")
        effective_kv = "bf16" if requested_kv == "auto" else requested_kv
        backend = str(getattr(self, "backend", "") or "auto")
        target_arch = ""
        runner = self._resident_model_runner
        runtime_runner = (
            getattr(runner, "_runner", None) or getattr(self, "_runner", None)
        )
        identity_owner = runtime_runner or getattr(runner, "generator", None)
        if identity_owner is not None:
            resolved_backend = getattr(identity_owner, "backend", None)
            if resolved_backend:
                backend = str(resolved_backend)
            target_arch = str(getattr(identity_owner, "target_arch", "") or "")
        key = SpeculativeMTPServingKey(
            artifact_sha256=None,
            artifact_size_bytes=None,
            content_verified=False,
            backend=backend or "auto",
            target_arch=target_arch or backend or "auto",
            weight_quant=str(getattr(plugin, "default_quant", "w4_paro")),
            kv_storage=effective_kv,
            kv_layout="uniform",
            realized_group_rows=int(realized_group_rows),
            resident_capacity=(
                int(resident_capacity) if resident_capacity is not None
                else int(getattr(runner, "capacity", 1))
            ),
            candidate_budget=(
                int(candidate_budget) if candidate_budget is not None
                else self.mtp2_candidate_depth()
            ),
            sampling_mode=str(sampling_mode),
            memory_fit=bool(memory_fit),
        )
        resolver = getattr(plugin, "resolve_speculative_mtp_serving_plan", None)
        if callable(resolver):
            try:
                return resolver(key=key, request_mode=str(request_mode))
            except TypeError:
                return resolver(key=key)
        return resolve_speculative_mtp_serving_plan((), key=key, request_mode=str(request_mode))

    def generate(self, request: GenerationRequest) -> list[str]:
        outputs = self.generate_detailed(request)
        return [output.text for output in outputs]

    def generate_detailed(self, request: GenerationRequest) -> list[GenerationOutput]:
        if request.max_tokens < 0:
            raise ValueError("max_tokens must be non-negative")
        raise_if_generation_deadline_expired(request)
        native_gpu_available = _native_gpu_sampler_route_available(prompt_count=len(request.prompts))
        plan = plan_sampler(
            request,
            native_gpu_available=native_gpu_available,
            native_gpu_requested=_native_gpu_sampler_requested(),
        )
        if request.max_tokens == 0:
            self.last_batch_generation = None
            self.last_generation_outputs = tuple(
                GenerationOutput(
                    text="",
                    generated_token_ids=(),
                    finish_details=_finish_details_for_tokens(
                        None,
                        (),
                        ignore_eos=request.ignore_eos,
                        eos_token_id=request.eos_token_id,
                        stop_token_ids=request.stop_token_ids,
                        stop_token_sequences=request.stop_token_sequences,
                        max_tokens=request.max_tokens,
                        sampler_mode=plan.mode.value,
                    ),
                )
                for _prompt in request.prompts
            )
            return list(self.last_generation_outputs)
        runner = self._get_runner()
        kv_policy = resolve_kv_policy(
            request.kv_storage,
            scale_dtype=request.kv_scale_dtype,
            scale_granularity=request.kv_scale_granularity,
        )
        if len(request.prompts) == 1:
            self.last_batch_generation = None
            if plan.mode is SamplingMode.GREEDY_FAST:
                output = self._generate_one(
                    runner,
                    request.prompts[0],
                    request.max_tokens,
                    ignore_eos=request.ignore_eos,
                    eos_token_id=request.eos_token_id,
                    kv_policy=kv_policy,
                    sampler_mode=plan.mode.value,
                    deadline_at=request.deadline_at,
                    cancellation_token=request.cancellation_token,
                )
                self.last_generation_outputs = (output,)
                return list(self.last_generation_outputs)
            output = self._generate_one_sampled(
                runner,
                request.prompts[0],
                request.max_tokens,
                request=request,
                row_index=0,
                ignore_eos=request.ignore_eos,
                kv_policy=kv_policy,
                plan=plan,
            )
            self.last_generation_outputs = (output,)
            return [output]
        if plan.mode is not SamplingMode.GREEDY_FAST:
            c1_plan = plan_sampler(
                request,
                native_gpu_available=_native_gpu_sampler_route_available(prompt_count=1),
                native_gpu_requested=_native_gpu_sampler_requested(),
            )
            self.last_generation_outputs = tuple(
                self._generate_batch_sampled_true_c1_fallback(
                    runner,
                    request.prompts,
                    request.max_tokens,
                    request=request,
                    ignore_eos=request.ignore_eos,
                    kv_policy=kv_policy,
                    plan=c1_plan,
                )
            )
            return list(self.last_generation_outputs)
        width_profile = _native_batch_width_profile_for_runner(
            runner,
            kv_policy,
            max_native_width=len(request.prompts),
        )
        if width_profile is None or width_profile.blockers:
            exact_hybrid_blockers = _exact_hybrid_c2_route_blockers(
                model_path=Path(self.model_path),
                prompts=request.prompts,
                max_tokens=request.max_tokens,
                kv_policy=kv_policy,
                target_arch=getattr(runner, "target_arch", None),
            )
            if not exact_hybrid_blockers:
                outputs = self._generate_batch(
                    runner,
                    request.prompts,
                    request.max_tokens,
                    ignore_eos=request.ignore_eos,
                    eos_token_id=request.eos_token_id,
                    kv_policy=kv_policy,
                    sampler_mode=plan.mode.value,
                    deadline_at=request.deadline_at,
                    cancellation_token=request.cancellation_token,
                    exact_hybrid_c2=True,
                )
                self.last_generation_outputs = tuple(outputs)
                return list(self.last_generation_outputs)
            outputs = self._generate_batch_true_c1_fallback(
                runner,
                request.prompts,
                request.max_tokens,
                ignore_eos=request.ignore_eos,
                eos_token_id=request.eos_token_id,
                kv_policy=kv_policy,
                sampler_mode=plan.mode.value,
                deadline_at=request.deadline_at,
                cancellation_token=request.cancellation_token,
                profile=width_profile,
                route_blockers=(
                    ("no native batch width profile",)
                    if width_profile is None
                    else width_profile.blockers
                ),
            )
            self.last_generation_outputs = tuple(outputs)
            return list(self.last_generation_outputs)
        width_plan = plan_batch_width_partition(
            len(request.prompts),
            profile=width_profile,
        )
        direct_native = (
            len(width_plan.groups) == 1
            and width_plan.groups[0].mode == "native"
            and width_plan.groups[0].width == len(request.prompts)
        )
        if not direct_native:
            outputs = self._generate_batch_isolated_width_groups(
                runner,
                request.prompts,
                request.max_tokens,
                ignore_eos=request.ignore_eos,
                eos_token_id=request.eos_token_id,
                kv_policy=kv_policy,
                sampler_mode=plan.mode.value,
                deadline_at=request.deadline_at,
                cancellation_token=request.cancellation_token,
                profile=width_profile,
            )
            self.last_generation_outputs = tuple(outputs)
            return list(self.last_generation_outputs)
        outputs = self._generate_batch(
            runner,
            request.prompts,
            request.max_tokens,
            ignore_eos=request.ignore_eos,
            eos_token_id=request.eos_token_id,
            kv_policy=kv_policy,
            sampler_mode=plan.mode.value,
            deadline_at=request.deadline_at,
            cancellation_token=request.cancellation_token,
        )
        self.last_generation_outputs = tuple(outputs)
        return list(self.last_generation_outputs)

    def _generate_batch_true_c1_fallback(
        self,
        runner: Qwen35ParoNextTokenRunner,
        prompts: tuple[PromptInput, ...],
        max_tokens: int,
        *,
        ignore_eos: bool,
        eos_token_id: int | None = None,
        kv_policy,
        sampler_mode: str,
        deadline_at: float | None,
        cancellation_token: Any | None,
        profile: NativeBatchWidthProfile | None,
        route_blockers: tuple[str, ...],
    ) -> list[GenerationOutput]:
        """Run each request through the current single-request graph contract."""

        parent_path = "scheduler_true_c1_fallback"
        prompt_rows: list[list[int]] = []
        outputs: list[GenerationOutput] = []
        generated_ids: dict[int, list[int]] = {}
        output_parts: dict[int, list[str]] = {}
        groups: list[dict[str, Any]] = []
        started_at = time.perf_counter()
        batch_id = _new_timing_batch_id("true-c1")
        for row_index, prompt in enumerate(prompts):
            prompt_ids = _prompt_ids(Path(self.model_path), prompt)
            prompt_row = [int(token) for token in prompt_ids]
            if not prompt_row:
                raise ValueError("prompt produced no tokens")
            prompt_rows.append(prompt_row)
            group_started_at = time.perf_counter()
            output = self._generate_one(
                runner,
                prompt,
                max_tokens,
                ignore_eos=ignore_eos,
                eos_token_id=eos_token_id,
                kv_policy=kv_policy,
                sampler_mode=sampler_mode,
                deadline_at=deadline_at,
                cancellation_token=cancellation_token,
            )
            group_wall_s = time.perf_counter() - group_started_at
            if output.generated_token_ids is None:
                raise RuntimeError("true c1 fallback did not expose generated token ids")
            token_ids = list(output.generated_token_ids)
            generated_ids[row_index] = token_ids
            tokenizer = self._session.tokenizer if self._session is not None else None
            output_parts[row_index] = [
                _decode_token_cached(tokenizer, token_id)
                for token_id in token_ids
            ]
            relabeled = _relabel_isolated_group_output(
                output,
                row_index=row_index,
                group_index=row_index,
                group_width=1,
                parent_path=parent_path,
                native_compact_prefill=False,
                native_caware_decode=False,
                serial_decode_fallback=True,
            )
            outputs.append(relabeled)
            groups.append(
                {
                    "group_index": row_index,
                    "request_offset": row_index,
                    "planned_mode": "true_c1_graph",
                    "width": 1,
                    "wall_ms": group_wall_s * 1000.0,
                }
            )

        total_wall_s = time.perf_counter() - started_at
        request_ids = tuple(range(len(prompts)))
        prompt_rows_by_request = dict(zip(request_ids, prompt_rows, strict=True))
        self.last_batch_generation = {
            "path": parent_path,
            "batch_id": batch_id,
            "group_rows": len(prompts),
            "timing_owner": True,
            "batch_size": len(prompts),
            "request_ids": list(request_ids),
            "prompt_lengths": [len(row) for row in prompt_rows],
            "group_widths": [1] * len(prompts),
            "group_modes": ["true_c1_graph"] * len(prompts),
            "max_session_width": 1,
            "groups": groups,
            "group_count": len(groups),
            "total_wall_ms": total_wall_s * 1000.0,
            "timing_scope": "batch",
            "batch_timing": {"batch_total_ms": total_wall_s * 1000.0},
            "native_width_profile": None if profile is None else profile.to_json_dict(),
            "route_blockers": list(dict.fromkeys(route_blockers)),
            "serial_decode_fallback": True,
            "native_compact_prefill": False,
            "native_caware_decode": False,
            "throughput_claim_eligible": False,
            "scheduler_token_chunks": _batch_scheduler_token_chunks(
                request_ids,
                prompt_rows_by_request,
                generated_ids,
                output_parts,
                tokenizer=self._session.tokenizer if self._session is not None else None,
                ignore_eos=ignore_eos,
                eos_token_id=eos_token_id,
                stop_token_ids=(),
                stop_token_sequences=(),
                max_tokens=max_tokens,
                sampler_mode=sampler_mode,
                execution_path=parent_path,
                native_compact_prefill=False,
                native_caware_decode=False,
                serial_decode_fallback=True,
            ),
        }
        return outputs

    def _generate_batch_sampled_true_c1_fallback(
        self,
        runner: Qwen35ParoNextTokenRunner,
        prompts: tuple[PromptInput, ...],
        max_tokens: int,
        *,
        request: GenerationRequest,
        ignore_eos: bool,
        kv_policy,
        plan,
    ) -> list[GenerationOutput]:
        """Run sampled rows independently until packed prefill is c1-certified."""

        parent_path = "scheduler_sampled_true_c1_fallback"
        prompt_rows: list[list[int]] = []
        outputs: list[GenerationOutput] = []
        groups: list[dict[str, Any]] = []
        scheduler_chunks: list[dict[str, Any]] = []
        native_sampler_rows = plan.mode is SamplingMode.GPU_SAMPLE
        started_at = time.perf_counter()
        batch_id = _new_timing_batch_id("sampled-true-c1")
        for row_index, prompt in enumerate(prompts):
            prompt_ids = _prompt_ids(Path(self.model_path), prompt)
            prompt_row = [int(token) for token in prompt_ids]
            if not prompt_row:
                raise ValueError("prompt produced no tokens")
            prompt_rows.append(prompt_row)
            group_started_at = time.perf_counter()
            chunks = list(
                self._stream_one_sampled(
                    runner,
                    prompt,
                    max_tokens,
                    request=request,
                    row_index=row_index,
                    ignore_eos=ignore_eos,
                    kv_policy=kv_policy,
                    plan=plan,
                    include_internal_token_logprobs=True,
                )
            )
            group_wall_s = time.perf_counter() - group_started_at
            if not chunks:
                raise RuntimeError("sampled true c1 fallback produced no token chunks")

            output_tokens: list[TokenLogprob] = []
            relabeled_chunks: list[GenerationStreamChunk] = []
            for token_index, chunk in enumerate(chunks):
                if len(chunk.token_logprobs) != 1:
                    raise RuntimeError("sampled true c1 fallback did not retain its token metadata")
                token = chunk.token_logprobs[0]
                output_tokens.append(token)
                telemetry = _relabel_isolated_group_telemetry(
                    chunk.telemetry,
                    row_index=row_index,
                    group_index=row_index,
                    group_width=1,
                    parent_path=parent_path,
                    native_compact_prefill=False,
                    native_caware_decode=False,
                    serial_decode_fallback=True,
                    native_sampler_rows=native_sampler_rows,
                )
                public_token_logprobs = (
                    chunk.token_logprobs
                    if request.logprobs or int(request.top_logprobs) > 0
                    else ()
                )
                relabeled_chunk = replace(
                    chunk,
                    token_logprobs=public_token_logprobs,
                    telemetry=telemetry,
                )
                relabeled_chunks.append(relabeled_chunk)
                scheduler_chunks.append(
                    _scheduler_token_chunk_payload(
                        row_index,
                        token_index,
                        token.token_id,
                        relabeled_chunk,
                    )
                )
            final_chunk = relabeled_chunks[-1]
            if final_chunk.finish_details is None:
                raise RuntimeError("sampled true c1 fallback ended without finish details")
            outputs.append(
                GenerationOutput(
                    text="".join(
                        chunk.text for chunk in visible_tokens(relabeled_chunks, final_chunk.finish_details)),
                    token_logprobs=tuple(visible_tokens(output_tokens, final_chunk.finish_details)),
                    generated_token_ids=tuple(token.token_id for token in output_tokens),
                    finish_details=final_chunk.finish_details,
                    telemetry=final_chunk.telemetry,
                )
            )
            groups.append(
                {
                    "group_index": row_index,
                    "request_offset": row_index,
                    "planned_mode": "sampled_true_c1",
                    "width": 1,
                    "wall_ms": group_wall_s * 1000.0,
                }
            )

        total_wall_s = time.perf_counter() - started_at
        sampler_plan_metadata = [
            {
                "request_id": row_index,
                "mode": plan.mode.value,
                "active_processors": list(plan.active_processors),
                "sampler_fast_path_blockers": list(plan.fast_path_blockers),
                "native_gpu_available": bool(plan.native_gpu_available),
                "uses_host_logits": bool(plan.uses_host_logits),
                **(
                    {"sampler_fallback_reason": plan.fallback_reason}
                    if plan.fallback_reason is not None
                    else {}
                ),
            }
            for row_index in range(len(prompts))
        ]
        self.last_batch_generation = {
            "path": parent_path,
            "batch_id": batch_id,
            "group_rows": len(prompts),
            "timing_owner": True,
            "batch_size": len(prompts),
            "request_ids": list(range(len(prompts))),
            "prompt_lengths": [len(row) for row in prompt_rows],
            "group_widths": [1] * len(prompts),
            "group_modes": ["sampled_true_c1"] * len(prompts),
            "max_session_width": 1,
            "groups": groups,
            "group_count": len(groups),
            "total_wall_ms": total_wall_s * 1000.0,
            "timing_scope": "batch",
            "batch_timing": {"batch_total_ms": total_wall_s * 1000.0},
            "route_blockers": [
                "sampled packed prefill and c>N decode are not certified against true c1"
            ],
            "sampler_plan_metadata": sampler_plan_metadata,
            "serial_decode_fallback": True,
            "native_compact_prefill": False,
            "native_caware_decode": False,
            "native_sampler_rows": native_sampler_rows,
            "throughput_claim_eligible": False,
            "scheduler_token_chunks": scheduler_chunks,
        }
        return outputs

    def _generate_batch_isolated_width_groups(
        self,
        runner: Qwen35ParoNextTokenRunner,
        prompts: tuple[PromptInput, ...],
        max_tokens: int,
        *,
        ignore_eos: bool,
        eos_token_id: int | None = None,
        kv_policy,
        sampler_mode: str,
        deadline_at: float | None,
        cancellation_token: Any | None,
        profile: NativeBatchWidthProfile,
    ) -> list[GenerationOutput]:
        """Complete c>N request groups without creating an over-width session."""

        prompt_rows: list[list[int]] = []
        for prompt in prompts:
            raise_if_generation_deadline_expired(deadline_at, cancellation_token=cancellation_token)
            prompt_ids = _prompt_ids(Path(self.model_path), prompt)
            if not prompt_ids:
                raise ValueError("prompt produced no tokens")
            prompt_rows.append([int(token) for token in prompt_ids])

        if profile.blockers:
            raise RuntimeError("isolated native width execution requires a capability-available profile")
        requested_plan = plan_batch_width_partition(
            len(prompts),
            profile=profile,
            positions=tuple(len(row) for row in prompt_rows),
        )

        execution_groups: list[tuple[str, int]] = []
        for group in requested_plan.groups:
            if group.mode == "native":
                execution_groups.append(("native", int(group.width)))
            else:
                execution_groups.extend(("serial", 1) for _ in range(int(group.width)))
        if sum(width for _mode, width in execution_groups) != len(prompts):
            raise RuntimeError("isolated width plan did not cover every prompt")

        parent_path = "scheduler_isolated_width_groups"
        outputs: list[GenerationOutput] = []
        group_metadata: list[dict[str, Any]] = []
        scheduler_chunks: list[dict[str, Any]] = []
        cursor = 0
        started_at = time.perf_counter()
        batch_id = _new_timing_batch_id("isolated-width-groups")
        for group_index, (planned_mode, width) in enumerate(execution_groups):
            group_prompts = prompts[cursor : cursor + width]
            group_offset = cursor
            cursor += width
            group_started_at = time.perf_counter()
            if planned_mode == "native":
                group_outputs = self._generate_batch(
                    runner,
                    group_prompts,
                    max_tokens,
                    ignore_eos=ignore_eos,
                    eos_token_id=eos_token_id,
                    kv_policy=kv_policy,
                    sampler_mode=sampler_mode,
                    deadline_at=deadline_at,
                    cancellation_token=cancellation_token,
                )
            else:
                group_outputs = self._generate_batch_true_c1_fallback(
                    runner,
                    group_prompts,
                    max_tokens,
                    ignore_eos=ignore_eos,
                    eos_token_id=eos_token_id,
                    kv_policy=kv_policy,
                    sampler_mode=sampler_mode,
                    deadline_at=deadline_at,
                    cancellation_token=cancellation_token,
                    profile=profile,
                    route_blockers=("width partition selected a true-c1 serial remainder",),
                )
            group_wall_s = time.perf_counter() - group_started_at
            subgroup = dict(self.last_batch_generation or {})
            group_timing = (
                dict(group_outputs[0].telemetry.timing or {})
                if group_outputs and group_outputs[0].telemetry is not None
                else {}
            )
            group_metadata.append(
                {
                    "group_index": group_index,
                    "request_offset": group_offset,
                    "planned_mode": planned_mode,
                    "width": width,
                    "wall_ms": group_wall_s * 1000.0,
                    "timing": group_timing,
                    "execution_path": subgroup.get("path"),
                    "decode_partition_histogram": subgroup.get("decode_partition_histogram", {}),
                    "native_caware_decode": bool(subgroup.get("native_caware_decode", False)),
                    "serial_decode_fallback": bool(subgroup.get("serial_decode_fallback", False)),
                }
            )
            for local_index, output in enumerate(group_outputs):
                global_index = group_offset + local_index
                outputs.append(
                    _relabel_isolated_group_output(
                        output,
                        row_index=global_index,
                        group_index=group_index,
                        group_width=width,
                        parent_path=parent_path,
                    )
                )
            scheduler_chunks.extend(
                _relabel_isolated_scheduler_chunks(
                    subgroup.get("scheduler_token_chunks", ()),
                    request_offset=group_offset,
                    parent_path=parent_path,
                )
            )
        if cursor != len(prompts):
            raise RuntimeError("isolated width execution did not consume every prompt")

        total_wall_s = time.perf_counter() - started_at
        total_prefill_ms = sum(
            float(group["timing"].get("batch_prefill_ms", 0.0))
            for group in group_metadata
        )
        total_decode_ms = sum(
            float(group["timing"].get("batch_decode_ms", 0.0))
            for group in group_metadata
        )
        serial_fallback = any(
            group["planned_mode"] == "serial" or group["serial_decode_fallback"]
            for group in group_metadata
        )
        native_complete = bool(group_metadata) and all(
            group["planned_mode"] == "native" and group["native_caware_decode"]
            for group in group_metadata
        )
        self.last_batch_generation = {
            "path": parent_path,
            "batch_id": batch_id,
            "group_rows": len(prompts),
            "timing_owner": True,
            "batch_size": len(prompts),
            "request_ids": list(range(len(prompts))),
            "prompt_lengths": [len(row) for row in prompt_rows],
            "group_widths": [width for _mode, width in execution_groups],
            "group_modes": [mode for mode, _width in execution_groups],
            "max_session_width": max(width for _mode, width in execution_groups),
            "requested_width_plan": requested_plan.to_json_dict(),
            "cost_source": requested_plan.cost_source,
            "cost_notes": list(requested_plan.cost_notes),
            "groups": group_metadata,
            "group_count": len(group_metadata),
            "total_wall_ms": total_wall_s * 1000.0,
            "timing_scope": "batch",
            "batch_timing": {
                "batch_total_ms": total_wall_s * 1000.0,
                "batch_prefill_ms": total_prefill_ms,
                "batch_decode_ms": total_decode_ms,
                "batch_decode_steps": float(max(
                    (
                        int(group["timing"].get("batch_decode_steps", 0.0))
                        for group in group_metadata
                    ),
                    default=0,
                )),
                "batch_group_decode_steps": float(sum(
                    int(group["timing"].get("batch_decode_steps", 0.0))
                    for group in group_metadata
                )),
            },
            "native_width_profile": profile.to_json_dict(),
            "serial_decode_fallback": serial_fallback,
            "native_compact_prefill": all(
                bool(group.get("execution_path", "").startswith("scheduler_native_packed_prefill"))
                for group in group_metadata
            ),
            "native_caware_decode": native_complete,
            "throughput_claim_eligible": False,
            "scheduler_token_chunks": scheduler_chunks,
        }
        return outputs

    def prepare(
        self,
        *,
        max_sequence_length: int | None = None,
        sampling_params: Any | None = None,
    ) -> int:
        params = sampling_params
        resident_owner = self._resident_model_runner
        if resident_owner is not None:
            return resident_owner.prepare(
                max_sequence_length=max_sequence_length,
                sampling_params=params,
            )
        runner = self._get_runner()
        kv_policy = resolve_kv_policy(
            getattr(params, "kv_storage", "auto"),
            scale_dtype=getattr(params, "kv_scale_dtype", "fp16"),
            scale_granularity=getattr(params, "kv_scale_granularity", "per_token_head"),
        )
        auto_context_length = max_sequence_length is None
        if auto_context_length:
            requested_length = int(getattr(runner.config, "max_position_embeddings", 0) or 0)
            if requested_length <= 0:
                requested_length = _session_capacity_for(1)
        else:
            if int(max_sequence_length) <= 0:
                raise ValueError("max_sequence_length must be positive")
            requested_length = int(max_sequence_length)
        session_capacity = _session_capacity_for(requested_length)
        session = self._get_session(
            runner,
            max_sequence_length=session_capacity,
            kv_policy=kv_policy,
            auto_context_length=auto_context_length,
        )
        return int(getattr(session, "max_sequence_length", self._session_capacity))

    def prepare_request_scratch(
        self,
        *,
        max_prompt_tokens: int,
        max_new_tokens: int = 0,
        sampling_params: Any | None = None,
        max_batch_size: int = 1,
        release_after_probe: bool = True,
    ) -> dict[str, Any]:
        params = sampling_params
        resident_owner = self._resident_model_runner
        if resident_owner is not None:
            return resident_owner.prepare_request_scratch(
                max_prompt_tokens=max_prompt_tokens,
                max_new_tokens=max_new_tokens,
                sampling_params=params,
                max_batch_size=max_batch_size,
                release_after_probe=release_after_probe,
            )
        runner = self._get_runner()
        kv_policy = resolve_kv_policy(
            getattr(params, "kv_storage", "auto"),
            scale_dtype=getattr(params, "kv_scale_dtype", "fp16"),
            scale_granularity=getattr(params, "kv_scale_granularity", "per_token_head"),
        )
        required_sequence_length = max(1, int(max_prompt_tokens)) + max(0, int(max_new_tokens)) + 1
        session_capacity = _session_capacity_for(required_sequence_length)
        session = self._get_session(
            runner,
            max_sequence_length=session_capacity,
            kv_policy=kv_policy,
            max_batch_size=max_batch_size,
        )
        return session.prepare_request_scratch(
            max_prompt_tokens=max_prompt_tokens,
            max_new_tokens=max_new_tokens,
            max_batch_size=max_batch_size,
            release_after_probe=release_after_probe,
        )

    def count_tokens(self, text: str) -> int:
        return len(self.tokenize(text))

    def tokenize(self, text: str) -> tuple[int, ...]:
        _last_token_id, prompt_ids = _select_token(Path(self.model_path), str(text), None)
        return tuple(int(token) for token in prompt_ids)

    def stream(self, request: GenerationRequest) -> Iterator[str]:
        for chunk in self.stream_detailed(request):
            yield chunk.text

    def stream_detailed(self, request: GenerationRequest) -> Iterator[GenerationStreamChunk]:
        if len(request.prompts) != 1:
            raise ValueError("streaming currently supports exactly one prompt")
        if request.max_tokens < 0:
            raise ValueError("max_tokens must be non-negative")
        raise_if_generation_deadline_expired(request)
        native_gpu_available = _native_gpu_sampler_route_available(prompt_count=1)
        plan = plan_sampler(
            request,
            native_gpu_available=native_gpu_available,
            native_gpu_requested=_native_gpu_sampler_requested(),
        )
        if request.max_tokens == 0:
            return
        runner = self._get_runner()
        kv_policy = resolve_kv_policy(
            request.kv_storage,
            scale_dtype=request.kv_scale_dtype,
            scale_granularity=request.kv_scale_granularity,
        )
        if plan.mode is SamplingMode.GREEDY_FAST:
            yield from self._stream_one(
                runner,
                request.prompts[0],
                request.max_tokens,
                ignore_eos=request.ignore_eos,
                eos_token_id=request.eos_token_id,
                kv_policy=kv_policy,
                deadline_at=request.deadline_at,
                cancellation_token=request.cancellation_token,
            )
            return
        yield from self._stream_one_sampled(
            runner,
            request.prompts[0],
            request.max_tokens,
            request=request,
            row_index=0,
            ignore_eos=request.ignore_eos,
            kv_policy=kv_policy,
            plan=plan,
        )

    def _generate_one(
        self,
        runner: Qwen35ParoNextTokenRunner,
        prompt: PromptInput,
        max_tokens: int,
        *,
        ignore_eos: bool,
        eos_token_id: int | None = None,
        kv_policy,
        sampler_mode: str,
        deadline_at: float | None,
        cancellation_token: Any | None,
    ) -> GenerationOutput:
        raise_if_generation_deadline_expired(deadline_at, cancellation_token=cancellation_token)
        prompt_ids = _prompt_ids(Path(self.model_path), prompt)
        raise_if_generation_deadline_expired(deadline_at, cancellation_token=cancellation_token)
        if not prompt_ids:
            raise ValueError("prompt produced no tokens")
        required_sequence_length = len(prompt_ids) + max_tokens + 1
        session_capacity = _session_capacity_for(required_sequence_length)
        generated_text: list[str] = []
        generated_token_ids: list[int] = []
        session = self._get_session(
            runner,
            max_sequence_length=session_capacity,
            kv_policy=kv_policy,
        )
        raise_if_generation_deadline_expired(deadline_at, cancellation_token=cancellation_token)
        next_result = _prefill_prompt(session, prompt_ids, sample=True)
        raise_if_generation_deadline_expired(deadline_at, cancellation_token=cancellation_token)
        if next_result is None:
            raise RuntimeError("native prefill did not produce next-token logits")
        generated_text.append(next_result.token_text)
        generated_token_ids.append(int(next_result.token_id))
        if not ignore_eos and _is_eos(session.tokenizer, next_result.token_id, eos_token_id):
            finish_details = _finish_details_for_tokens(
                session.tokenizer,
                generated_token_ids,
                ignore_eos=ignore_eos,
                eos_token_id=eos_token_id,
                stop_token_ids=(),
                stop_token_sequences=(),
                max_tokens=max_tokens,
                sampler_mode=sampler_mode,
            )
            return GenerationOutput(
                text="".join(visible_tokens(generated_text, finish_details)),
                generated_token_ids=generated_token_ids,
                finish_details=finish_details,
                telemetry=_telemetry_for_tokens(
                    prompt_ids,
                    generated_token_ids,
                    row_index=0,
                    sampler_mode=sampler_mode,
                    stop_token_sequences=(),
                    diagnostics={"generated_token_ids": list(generated_token_ids)},
                ),
            )

        remaining = max_tokens - 1
        if remaining:
            raise_if_generation_deadline_expired(deadline_at, cancellation_token=cancellation_token)
            graph_policy = getattr(session, "greedy_decode_graph_eligible", None)
            graph_eligible = True if not callable(graph_policy) else bool(graph_policy())
            if graph_eligible:
                with session.capture_decode_graph(
                    position=len(prompt_ids),
                    steps_per_replay=1,
                    max_replay_steps=remaining,
                    record_steps=remaining,
                ) as graph:
                    raise_if_generation_deadline_expired(deadline_at, cancellation_token=cancellation_token)
                    graph.replay(remaining)
                    raise_if_generation_deadline_expired(deadline_at, cancellation_token=cancellation_token)
                    token_ids = graph.read_generated_token_ids(remaining)
                    raise_if_generation_deadline_expired(deadline_at, cancellation_token=cancellation_token)
                for token_id in token_ids:
                    generated_text.append(_decode_token_cached(session.tokenizer, token_id))
                    generated_token_ids.append(int(token_id))
                    if not ignore_eos and _is_eos(session.tokenizer, token_id, eos_token_id):
                        break
            else:
                current_result = next_result
                for offset in range(remaining):
                    raise_if_generation_deadline_expired(deadline_at, cancellation_token=cancellation_token)
                    current_result = session.step(
                        current_result.token_id,
                        position=len(prompt_ids) + offset,
                        sample=True,
                    )
                    raise_if_generation_deadline_expired(deadline_at, cancellation_token=cancellation_token)
                    if current_result is None:
                        raise RuntimeError("eager decode did not produce next-token logits")
                    generated_text.append(current_result.token_text)
                    generated_token_ids.append(int(current_result.token_id))
                    if not ignore_eos and _is_eos(session.tokenizer, current_result.token_id, eos_token_id):
                        break
        finish_details = _finish_details_for_tokens(
            session.tokenizer,
            generated_token_ids,
            ignore_eos=ignore_eos,
            eos_token_id=eos_token_id,
            stop_token_ids=(),
            stop_token_sequences=(),
            max_tokens=max_tokens,
            sampler_mode=sampler_mode,
        )
        return GenerationOutput(
            text="".join(visible_tokens(generated_text, finish_details)),
            generated_token_ids=generated_token_ids,
            finish_details=finish_details,
            telemetry=_telemetry_for_tokens(
                prompt_ids,
                generated_token_ids,
                row_index=0,
                sampler_mode=sampler_mode,
                stop_token_sequences=(),
                diagnostics={"generated_token_ids": list(generated_token_ids)},
            ),
        )

    def _generate_one_sampled(
        self,
        runner: Qwen35ParoNextTokenRunner,
        prompt: PromptInput,
        max_tokens: int,
        *,
        request: GenerationRequest,
        row_index: int,
        ignore_eos: bool,
        kv_policy,
        plan,
    ) -> GenerationOutput:
        raise_if_generation_deadline_expired(request)
        prompt_ids = _prompt_ids(Path(self.model_path), prompt)
        raise_if_generation_deadline_expired(request)
        if not prompt_ids:
            raise ValueError("prompt produced no tokens")
        required_sequence_length = len(prompt_ids) + max_tokens + 1
        session_capacity = _session_capacity_for(required_sequence_length)
        session = self._get_session(
            runner,
            max_sequence_length=session_capacity,
            kv_policy=kv_policy,
        )
        sampling_request = _request_with_tokenizer_eos(request, session.tokenizer)
        state = row_sampling_state(sampling_request, prompt_ids, row_index=row_index)
        _configure_sampled_session(session, sampling_request, state, plan=plan)
        full_vocab_logits_d2h, logits_d2h_bytes = _sampler_logits_d2h_metadata(
            plan,
            vocab_size=getattr(session, "vocab_size", None),
        )
        generated_text: list[str] = []
        generated_token_ids: list[int] = []
        generated_steps: list[Qwen35ParoAutoregressiveStepResult] = []
        try:
            raise_if_generation_deadline_expired(request)
            next_result = _prefill_prompt(session, prompt_ids, sample=True)
            raise_if_generation_deadline_expired(request)
            if next_result is None:
                raise RuntimeError("native prefill did not produce next-token logits")
            generated_text.append(next_result.token_text)
            generated_token_ids.append(int(next_result.token_id))
            generated_steps.append(next_result)
            _queue_json_object_close_if_needed(
                state,
                session.tokenizer,
                next_result.token_text,
                remaining_tokens=max_tokens - len(generated_token_ids),
            )
            if _is_finished(
                session.tokenizer,
                generated_token_ids,
                ignore_eos=ignore_eos,
                eos_token_id=request.eos_token_id,
                stop_token_ids=request.stop_token_ids,
                stop_token_sequences=request.stop_token_sequences,
            ):
                return _generation_output_from_steps(
                    session.tokenizer,
                    generated_steps,
                    finish_details=_finish_details_for_tokens(
                        session.tokenizer,
                        generated_token_ids,
                        ignore_eos=ignore_eos,
                        eos_token_id=request.eos_token_id,
                        stop_token_ids=request.stop_token_ids,
                        stop_token_sequences=request.stop_token_sequences,
                        max_tokens=max_tokens,
                        sampler_mode=plan.mode.value,
                        sampling_state=state,
                    ),
                    telemetry=_telemetry_for_tokens(
                        prompt_ids,
                        generated_token_ids,
                        row_index=row_index,
                        sampler_mode=plan.mode.value,
                        stop_token_sequences=request.stop_token_sequences,
                        active_processors=plan.active_processors,
                        sampler_fast_path_blockers=plan.fast_path_blockers,
                        sampler_fallback_reason=plan.fallback_reason,
                        sampling_state=state,
                        forced_sample=next_result,
                        full_vocab_logits_d2h=full_vocab_logits_d2h,
                        logits_d2h_bytes=logits_d2h_bytes,
                    ),
                )

            current_token_id = int(next_result.token_id)
            for position in range(len(prompt_ids), len(prompt_ids) + max_tokens - 1):
                raise_if_generation_deadline_expired(request)
                result = session.step(current_token_id, position=position, sample=True)
                raise_if_generation_deadline_expired(request)
                if result is None:
                    raise RuntimeError("decode step did not produce next-token logits")
                generated_text.append(result.token_text)
                generated_token_ids.append(int(result.token_id))
                generated_steps.append(result)
                _queue_json_object_close_if_needed(
                    state,
                    session.tokenizer,
                    result.token_text,
                    remaining_tokens=max_tokens - len(generated_token_ids),
                )
                current_token_id = int(result.token_id)
                if _is_finished(
                    session.tokenizer,
                    generated_token_ids,
                    ignore_eos=ignore_eos,
                    eos_token_id=request.eos_token_id,
                    stop_token_ids=request.stop_token_ids,
                    stop_token_sequences=request.stop_token_sequences,
                ):
                    break
            return _generation_output_from_steps(
                session.tokenizer,
                generated_steps,
                finish_details=_finish_details_for_tokens(
                    session.tokenizer,
                    generated_token_ids,
                    ignore_eos=ignore_eos,
                    eos_token_id=request.eos_token_id,
                    stop_token_ids=request.stop_token_ids,
                    stop_token_sequences=request.stop_token_sequences,
                    max_tokens=max_tokens,
                    sampler_mode=plan.mode.value,
                    sampling_state=state,
                ),
                telemetry=_telemetry_for_tokens(
                    prompt_ids,
                    generated_token_ids,
                    row_index=row_index,
                    sampler_mode=plan.mode.value,
                    stop_token_sequences=request.stop_token_sequences,
                    active_processors=plan.active_processors,
                    sampler_fast_path_blockers=plan.fast_path_blockers,
                    sampler_fallback_reason=plan.fallback_reason,
                    sampling_state=state,
                    forced_sample=generated_steps[-1] if generated_steps else None,
                    full_vocab_logits_d2h=full_vocab_logits_d2h,
                    logits_d2h_bytes=logits_d2h_bytes,
                ),
            )
        finally:
            _configure_sampled_session(session, None, None, plan=plan)

    def _generate_batch(
        self,
        runner: Qwen35ParoNextTokenRunner,
        prompts: tuple[PromptInput, ...],
        max_tokens: int,
        *,
        ignore_eos: bool,
        eos_token_id: int | None = None,
        kv_policy,
        sampler_mode: str,
        deadline_at: float | None,
        cancellation_token: Any | None,
        exact_hybrid_c2: bool = False,
    ) -> list[GenerationOutput]:
        """Generate a prompt list through the scheduler-owned c>N path.

        Native compact prefill runs all admitted rows together when their block
        table shapes permit it. Decode uses capability-matched native widths;
        unsupported live widths are covered by native subgroups plus an exact
        serial remainder. ``last_batch_generation`` records the effective route.
        """

        prompt_rows: list[list[int]] = []
        for prompt in prompts:
            raise_if_generation_deadline_expired(deadline_at, cancellation_token=cancellation_token)
            prompt_ids = _prompt_ids(Path(self.model_path), prompt)
            raise_if_generation_deadline_expired(deadline_at, cancellation_token=cancellation_token)
            if not prompt_ids:
                raise ValueError("prompt produced no tokens")
            prompt_rows.append([int(token) for token in prompt_ids])
        batch_size = len(prompt_rows)
        if exact_hybrid_c2 and batch_size != 2:
            raise ValueError("exact PARO hybrid decode requires batch_size=2")
        required_sequence_length = max(len(row) for row in prompt_rows) + max_tokens + 1
        session_capacity = _session_capacity_for(required_sequence_length)
        session = self._get_session(
            runner,
            max_sequence_length=session_capacity,
            max_batch_size=batch_size,
            kv_policy=kv_policy,
        )
        scheduler = ResidentBatchScheduler(capacity=batch_size)
        request_ids = tuple(
            scheduler.submit(row, max_new_tokens=max(0, max_tokens - 1))
            for row in prompt_rows
        )
        prompt_rows_by_request = dict(zip(request_ids, prompt_rows, strict=True))
        admitted = scheduler.admit_pending()
        if admitted != request_ids:
            raise RuntimeError(f"unexpected admitted request ids {admitted!r}")

        output_parts: dict[int, list[str]] = {request_id: [] for request_id in request_ids}
        generated_ids: dict[int, list[int]] = {request_id: [] for request_id in request_ids}
        next_token_by_request: dict[int, int] = {}
        batch_started_at = time.perf_counter()
        batch_id = _new_timing_batch_id("decode")
        prefill_wall_s = 0.0
        decode_wall_s = 0.0
        packed_slabs = scheduler.next_compact_prefill_slabs(
            chunk_size=max(len(row) for row in prompt_rows),
            block_size=getattr(session, "block_size", 256),
        )
        prefill_slab_shapes: list[dict[str, Any]] = []
        for slab in packed_slabs:
            prefill_slab_shapes.append(
                {
                    "request_ids": list(slab.request_ids),
                    "slot_ids": list(slab.physical_slot_ids),
                    "rows": slab.rows,
                    "request_count": slab.request_count,
                    "block_count": slab.block_count,
                }
            )
            raise_if_generation_deadline_expired(deadline_at, cancellation_token=cancellation_token)
            prefill_started_at = time.perf_counter()
            results = session.prefill_native_packed(slab, sample=True)
            prefill_wall_s += time.perf_counter() - prefill_started_at
            raise_if_generation_deadline_expired(deadline_at, cancellation_token=cancellation_token)
            if len(results) != slab.request_count:
                raise RuntimeError(
                    "packed prefill returned "
                    f"{len(results)} results for {slab.request_count} requests"
                )
            for request_id, result in zip(slab.request_ids, results, strict=True):
                if result is None:
                    raise RuntimeError("packed native prefill did not produce next-token logits")
                output_parts[request_id].append(result.token_text)
                generated_ids[request_id].append(int(result.token_id))
                seed_finished = (
                    not ignore_eos and _is_eos(session.tokenizer, result.token_id, eos_token_id)
                ) or max_tokens <= 1
                if seed_finished:
                    scheduler.record_generated(
                        (GeneratedToken(request_id, result.token_id, finished=True),)
                    )
                else:
                    next_token_by_request[request_id] = int(result.token_id)

        decode_steps = 0
        native_decode_steps = 0
        native_decode_group_calls = 0
        exact_hybrid_decode_steps = 0
        exact_hybrid_decode_group_calls = 0
        serial_decode_row_calls = 0
        partitioned_decode_steps = 0
        decode_partition_histogram: Counter[str] = Counter()
        native_width_profile_payload: dict[str, Any] | None = None
        serial_decode_fallback = False
        while next_token_by_request:
            raise_if_generation_deadline_expired(deadline_at, cancellation_token=cancellation_token)
            work = scheduler.next_decode_work()
            if work is None:
                raise RuntimeError("scheduler did not emit decode work")
            request_ids_for_step = tuple(
                request_id for request_id in work.request_ids if request_id in next_token_by_request
            )
            if not request_ids_for_step:
                raise RuntimeError("scheduler decode work did not include runnable requests")
            token_ids_for_step = [next_token_by_request[request_id] for request_id in request_ids_for_step]
            positions_for_step = [
                scheduler.active_batch.requests[request_id].context_len
                for request_id in request_ids_for_step
            ]
            slots_for_step = [
                scheduler.active_batch.slot_for(request_id)
                for request_id in request_ids_for_step
            ]
            sorted_step_rows = sorted(
                zip(
                    slots_for_step,
                    request_ids_for_step,
                    token_ids_for_step,
                    positions_for_step,
                    strict=True,
                ),
                key=lambda item: item[0],
            )
            profile_provider = getattr(session, "native_batch_width_profile", None)
            profile = profile_provider() if callable(profile_provider) else None
            if profile is not None and not isinstance(profile, NativeBatchWidthProfile):
                raise TypeError("native_batch_width_profile() must return NativeBatchWidthProfile or None")
            if profile is not None:
                native_width_profile_payload = profile.to_json_dict()
            if exact_hybrid_c2 and len(sorted_step_rows) == 2:
                decode_groups = (BatchWidthGroup("native", 2, 1.0),)
            else:
                decode_groups = plan_batch_width_partition(
                    len(sorted_step_rows),
                    profile=profile if hasattr(session, "step_batch_native") else None,
                    positions=tuple(int(item[3]) for item in sorted_step_rows),
                ).groups
            decode_started_at = time.perf_counter()
            decode_execution = execute_paro_decode_groups(
                session,
                [int(item[2]) for item in sorted_step_rows],
                positions=[int(item[3]) for item in sorted_step_rows],
                slots=[int(item[0]) for item in sorted_step_rows],
                groups=tuple((group.mode, group.width) for group in decode_groups),
                native_kwargs={"exact_hybrid": True} if exact_hybrid_c2 else None,
                check_control=lambda: raise_if_generation_deadline_expired(
                    deadline_at, cancellation_token=cancellation_token,
                ),
            )
            effective_groups = [
                ("exact_hybrid" if mode == "native" and exact_hybrid_c2 else mode, width)
                for mode, width in decode_execution.effective_groups
            ]
            step_native_rows = sum(width for mode, width in effective_groups if mode == "native")
            step_exact_hybrid_rows = sum(width for mode, width in effective_groups if mode == "exact_hybrid")
            step_serial_rows = sum(width for mode, width in effective_groups if mode == "serial")
            native_decode_group_calls += sum(mode == "native" for mode, _width in effective_groups)
            exact_hybrid_decode_group_calls += sum(mode == "exact_hybrid" for mode, _width in effective_groups)
            serial_decode_row_calls += step_serial_rows
            serial_decode_fallback = serial_decode_fallback or bool(step_serial_rows)
            result_by_request = dict(zip(
                (int(item[1]) for item in sorted_step_rows), decode_execution.results, strict=True,
            ))
            results = tuple(result_by_request[request_id] for request_id in request_ids_for_step)
            if step_native_rows and step_serial_rows == 0:
                native_decode_steps += 1
            if step_exact_hybrid_rows and step_serial_rows == 0:
                exact_hybrid_decode_steps += 1
            if len(effective_groups) > 1:
                partitioned_decode_steps += 1
            signature = "+".join(f"{mode}:{width}" for mode, width in effective_groups)
            decode_partition_histogram[signature] += 1
            decode_wall_s += time.perf_counter() - decode_started_at
            generated: list[GeneratedToken] = []
            for request_id, result in zip(request_ids_for_step, results, strict=True):
                if result is None:
                    raise RuntimeError("decode step did not produce next-token logits")
                output_parts[request_id].append(result.token_text)
                generated_ids[request_id].append(int(result.token_id))
                next_token_by_request[request_id] = int(result.token_id)
                finished = not ignore_eos and _is_eos(session.tokenizer, result.token_id, eos_token_id)
                generated.append(GeneratedToken(request_id, result.token_id, finished=finished))
            completed = scheduler.record_generated(generated)
            for done in completed:
                next_token_by_request.pop(done.request_id, None)
            decode_steps += 1

        native_decode_complete = decode_steps > 0 and native_decode_steps == decode_steps and not serial_decode_fallback
        exact_hybrid_decode_complete = (
            exact_hybrid_c2
            and decode_steps > 0
            and exact_hybrid_decode_steps == decode_steps
            and not serial_decode_fallback
        )
        batch_execution = session.batch_execution_metadata(
            scheduler_owned=True,
            native_decode=native_decode_complete or exact_hybrid_decode_complete,
        )
        batch_execution_payload = (
            batch_execution.to_json_dict()
            if callable(getattr(batch_execution, "to_json_dict", None))
            else None
        )
        total_wall_s = time.perf_counter() - batch_started_at
        batch_timing = {
            "batch_total_ms": total_wall_s * 1000.0,
            "batch_prefill_ms": prefill_wall_s * 1000.0,
            "batch_decode_ms": decode_wall_s * 1000.0,
            "batch_decode_step_ms_avg": (decode_wall_s * 1000.0 / decode_steps) if decode_steps else 0.0,
            "batch_decode_steps": float(decode_steps),
            "batch_native_decode_steps": float(native_decode_steps),
            "batch_native_decode_group_calls": float(native_decode_group_calls),
            "batch_exact_hybrid_decode_steps": float(exact_hybrid_decode_steps),
            "batch_exact_hybrid_decode_group_calls": float(exact_hybrid_decode_group_calls),
            "batch_serial_decode_rows": float(serial_decode_row_calls),
        }
        if exact_hybrid_c2 and partitioned_decode_steps:
            execution_path = "scheduler_native_packed_prefill_exact_hybrid_partitioned_decode"
        elif exact_hybrid_decode_complete:
            execution_path = "scheduler_native_packed_prefill_exact_hybrid_decode"
        elif partitioned_decode_steps:
            execution_path = "scheduler_native_packed_prefill_partitioned_decode"
        elif native_decode_complete:
            execution_path = "scheduler_native_packed_prefill_native_decode"
        else:
            execution_path = "scheduler_native_packed_prefill_serial_decode"
        self.last_batch_generation = {
            "path": execution_path,
            "batch_id": batch_id,
            "group_rows": batch_size,
            "timing_scope": "batch",
            "timing_owner": True,
            "batch_size": batch_size,
            "request_ids": list(request_ids),
            "prompt_lengths": [len(row) for row in prompt_rows],
            "packed_prefill_slabs": prefill_slab_shapes,
            "decode_steps": decode_steps,
            "native_decode_steps": native_decode_steps,
            "native_decode_group_calls": native_decode_group_calls,
            "serial_decode_row_calls": serial_decode_row_calls,
            "partitioned_decode_steps": partitioned_decode_steps,
            "decode_partition_histogram": dict(sorted(decode_partition_histogram.items())),
            "native_width_profile": native_width_profile_payload,
            "serial_decode_fallback": serial_decode_fallback,
            "native_compact_prefill": bool(
                getattr(batch_execution, "native_compact_prefill", False)
            ),
            "native_caware_decode": bool(getattr(batch_execution, "native_caware_decode", False)),
            "throughput_claim_eligible": bool(
                getattr(batch_execution, "throughput_claim_eligible", False)
            ),
            "batch_execution": batch_execution_payload,
        }
        if exact_hybrid_c2:
            self.last_batch_generation.update(
                {
                    "exact_hybrid_c2": True,
                    "exact_hybrid_decode_steps": exact_hybrid_decode_steps,
                    "exact_hybrid_decode_group_calls": exact_hybrid_decode_group_calls,
                }
            )
        self.last_batch_generation["scheduler_token_chunks"] = _batch_scheduler_token_chunks(
            request_ids,
            prompt_rows_by_request,
            generated_ids,
            output_parts,
            tokenizer=session.tokenizer,
            ignore_eos=ignore_eos,
            eos_token_id=eos_token_id,
            stop_token_ids=(),
            stop_token_sequences=(),
            max_tokens=max_tokens,
            sampler_mode=sampler_mode,
            execution_path=self.last_batch_generation["path"],
            native_compact_prefill=self.last_batch_generation["native_compact_prefill"],
            native_caware_decode=self.last_batch_generation["native_caware_decode"],
            serial_decode_fallback=self.last_batch_generation["serial_decode_fallback"],
        )
        finishes = {
            request_id: _finish_details_for_tokens(
                session.tokenizer,
                generated_ids[request_id],
                ignore_eos=ignore_eos,
                eos_token_id=eos_token_id,
                stop_token_ids=(),
                stop_token_sequences=(),
                max_tokens=max_tokens,
                sampler_mode=sampler_mode,
            )
            for request_id in request_ids
        }
        return [
            GenerationOutput(
                text="".join(visible_tokens(output_parts[request_id], finishes[request_id])),
                generated_token_ids=generated_ids[request_id],
                finish_details=finishes[request_id],
                telemetry=_telemetry_for_tokens(
                    prompt_rows_by_request[request_id],
                    generated_ids[request_id],
                    row_index=request_id,
                    request_id=str(request_id),
                    sampler_mode=sampler_mode,
                    stop_token_sequences=(),
                    execution_path=self.last_batch_generation["path"],
                    native_compact_prefill=self.last_batch_generation["native_compact_prefill"],
                    native_caware_decode=self.last_batch_generation["native_caware_decode"],
                    serial_decode_fallback=self.last_batch_generation["serial_decode_fallback"],
                    timing=batch_timing,
                    timing_scope="batch",
                    batch_id=batch_id,
                    group_rows=batch_size,
                    timing_owner=request_id == request_ids[0],
                    diagnostics={"batch_execution": batch_execution_payload}
                    if batch_execution_payload is not None
                    else None,
                ),
            )
            for request_id in request_ids
        ]

    def _generate_batch_sampled(
        self,
        runner: Qwen35ParoNextTokenRunner,
        prompts: tuple[PromptInput, ...],
        max_tokens: int,
        *,
        request: GenerationRequest,
        ignore_eos: bool,
        kv_policy,
    ) -> list[GenerationOutput]:
        """Generate a sampled prompt list through scheduler-owned c>N state.

        Native packed prefill handles the prompt rows together, while decode uses
        the explicit serial slot bridge with per-slot host sampler state clones.
        The scheduler remains the owner of persistent row history.
        """

        prompt_rows: list[list[int]] = []
        for prompt in prompts:
            raise_if_generation_deadline_expired(request)
            prompt_ids = _prompt_ids(Path(self.model_path), prompt)
            raise_if_generation_deadline_expired(request)
            if not prompt_ids:
                raise ValueError("prompt produced no tokens")
            prompt_rows.append([int(token) for token in prompt_ids])
        batch_size = len(prompt_rows)
        required_sequence_length = max(len(row) for row in prompt_rows) + max_tokens + 1
        session_capacity = _session_capacity_for(required_sequence_length)
        session = self._get_session(
            runner,
            max_sequence_length=session_capacity,
            max_batch_size=batch_size,
            kv_policy=kv_policy,
        )
        sampling_request = _request_with_tokenizer_eos(request, session.tokenizer)
        scheduler = ResidentBatchScheduler(capacity=batch_size)
        sampling = _per_row_sampling_params(sampling_request)
        request_ids = tuple(
            scheduler.submit(
                row,
                max_new_tokens=max(0, max_tokens - 1),
                sampling=sampling,
                sampling_row_index=index,
            )
            for index, row in enumerate(prompt_rows)
        )
        prompt_rows_by_request = dict(zip(request_ids, prompt_rows, strict=True))
        admitted = scheduler.admit_pending()
        if admitted != request_ids:
            raise RuntimeError(f"unexpected admitted request ids {admitted!r}")
        native_sampler_requested = _native_gpu_sampler_requested()
        configure_native_rows = getattr(session, "configure_native_sampler_rows", None)
        native_sampler_rows_available = native_sampler_requested and callable(configure_native_rows)
        sampler_block = scheduler.sampler_params_block(request_ids)
        sampler_plans = dict(
            zip(
                request_ids,
                sampler_block.sampler_plans(
                    native_gpu_available=native_sampler_rows_available,
                    native_gpu_requested=native_sampler_requested,
                ),
                strict=True,
            )
        )
        sampler_plan_metadata = sampler_block.sampler_plan_metadata(
            native_gpu_available=native_sampler_rows_available,
            native_gpu_requested=native_sampler_requested
        )
        use_native_sampler_rows = native_sampler_rows_available and all(
            plan.mode is SamplingMode.GPU_SAMPLE for plan in sampler_plans.values()
        )

        output_steps: dict[int, list[Qwen35ParoAutoregressiveStepResult]] = {request_id: [] for request_id in request_ids}
        generated_ids: dict[int, list[int]] = {request_id: [] for request_id in request_ids}
        sampling_state_snapshots: dict[int, RowSamplingState] = {
            request_id: _clone_row_sampling_state(scheduler.sampler_state(request_id))
            for request_id in request_ids
        }
        sampling_state_step_snapshots: dict[int, list[RowSamplingState]] = {
            request_id: [] for request_id in request_ids
        }
        next_token_by_request: dict[int, int] = {}
        packed_slabs = scheduler.next_compact_prefill_slabs(
            chunk_size=max(len(row) for row in prompt_rows),
            block_size=getattr(session, "block_size", 256),
        )
        prefill_slab_shapes: list[dict[str, Any]] = []
        if use_native_sampler_rows:
            configure_rows = configure_native_rows
            sampled_path = "scheduler_native_packed_prefill_serial_native_sampler_decode"
        else:
            configure_rows = getattr(session, "configure_host_sampler_rows", None)
            sampled_path = "scheduler_native_packed_prefill_serial_host_sampler_decode"
        if not callable(configure_rows):
            raise NotImplementedError("c>N sampled PARO batches require per-slot host sampler state")
        try:
            for slab in packed_slabs:
                prefill_slab_shapes.append(
                    {
                        "request_ids": list(slab.request_ids),
                        "slot_ids": list(slab.physical_slot_ids),
                        "rows": slab.rows,
                        "request_count": slab.request_count,
                        "block_count": slab.block_count,
                    }
                )
                configure_rows(sampling_request, _slot_sampler_state_clones(scheduler, slab.request_ids, slab.physical_slot_ids))
                raise_if_generation_deadline_expired(request)
                results = session.prefill_native_packed(slab, sample=True)
                raise_if_generation_deadline_expired(request)
                if len(results) != slab.request_count:
                    raise RuntimeError(
                        "packed prefill returned "
                        f"{len(results)} results for {slab.request_count} requests"
                    )
                generated: list[GeneratedToken] = []
                for request_id, result in zip(slab.request_ids, results, strict=True):
                    if result is None:
                        raise RuntimeError("packed native prefill did not produce next-token logits")
                    output_steps[request_id].append(result)
                    generated_ids[request_id].append(int(result.token_id))
                    snapshot = _clone_row_sampling_state(scheduler.sampler_state(request_id))
                    snapshot.observe(result.token_id)
                    sampling_state_snapshots[request_id] = snapshot
                    finished = max_tokens <= 1 or _is_finished(
                        session.tokenizer,
                        generated_ids[request_id],
                        ignore_eos=ignore_eos,
                        eos_token_id=request.eos_token_id,
                        stop_token_ids=request.stop_token_ids,
                        stop_token_sequences=request.stop_token_sequences,
                    )
                    if finished:
                        sampling_state_step_snapshots[request_id].append(snapshot)
                        generated.append(GeneratedToken(request_id, result.token_id, finished=True))
                    else:
                        owner_state = scheduler.sampler_state(request_id)
                        owner_state.observe(result.token_id)
                        _queue_json_object_close_if_needed(
                            owner_state,
                            session.tokenizer,
                            result.token_text,
                            remaining_tokens=max_tokens - len(generated_ids[request_id]),
                        )
                        sampling_state_snapshots[request_id] = _clone_row_sampling_state(owner_state)
                        sampling_state_step_snapshots[request_id].append(sampling_state_snapshots[request_id])
                        next_token_by_request[request_id] = int(result.token_id)
                if generated:
                    completed_ids = {done.request_id for done in scheduler.record_generated(generated)}
                    for done in completed_ids:
                        next_token_by_request.pop(done, None)

            decode_steps = 0
            serial_decode_fallback = False
            while next_token_by_request:
                raise_if_generation_deadline_expired(request)
                work = scheduler.next_decode_work()
                if work is None:
                    raise RuntimeError("scheduler did not emit decode work")
                request_ids_for_step = tuple(
                    request_id for request_id in work.request_ids if request_id in next_token_by_request
                )
                if not request_ids_for_step:
                    raise RuntimeError("scheduler decode work did not include runnable requests")
                token_ids_for_step = [next_token_by_request[request_id] for request_id in request_ids_for_step]
                positions_for_step = [
                    scheduler.active_batch.requests[request_id].context_len
                    for request_id in request_ids_for_step
                ]
                slots_for_step = [scheduler.active_batch.slot_for(request_id) for request_id in request_ids_for_step]
                configure_rows(
                    sampling_request,
                    _slot_sampler_state_clones(scheduler, request_ids_for_step, slots_for_step),
                )
                raise_if_generation_deadline_expired(request)
                results = session.step_batch_serial(
                    token_ids_for_step,
                    positions=positions_for_step,
                    slots=slots_for_step,
                    sample=True,
                )
                raise_if_generation_deadline_expired(request)
                serial_decode_fallback = serial_decode_fallback or len(slots_for_step) > 1
                generated = []
                decode_results_by_request: dict[int, Qwen35ParoAutoregressiveStepResult] = {}
                for request_id, result in zip(request_ids_for_step, results, strict=True):
                    if result is None:
                        raise RuntimeError("decode step did not produce next-token logits")
                    output_steps[request_id].append(result)
                    generated_ids[request_id].append(int(result.token_id))
                    snapshot = _clone_row_sampling_state(scheduler.sampler_state(request_id))
                    snapshot.observe(result.token_id)
                    sampling_state_snapshots[request_id] = snapshot
                    finished = _is_finished(
                        session.tokenizer,
                        generated_ids[request_id],
                        ignore_eos=ignore_eos,
                        eos_token_id=request.eos_token_id,
                        stop_token_ids=request.stop_token_ids,
                        stop_token_sequences=request.stop_token_sequences,
                    )
                    generated.append(GeneratedToken(request_id, result.token_id, finished=finished))
                    decode_results_by_request[int(request_id)] = result
                completed = scheduler.record_generated(generated)
                completed_ids = {done.request_id for done in completed}
                for done in completed_ids:
                    next_token_by_request.pop(done, None)
                for request_id, result in decode_results_by_request.items():
                    if request_id in completed_ids:
                        sampling_state_step_snapshots[request_id].append(sampling_state_snapshots[request_id])
                        continue
                    owner_state = scheduler.sampler_state(request_id)
                    _queue_json_object_close_if_needed(
                        owner_state,
                        session.tokenizer,
                        result.token_text,
                        remaining_tokens=max_tokens - len(generated_ids[request_id]),
                    )
                    sampling_state_snapshots[request_id] = _clone_row_sampling_state(owner_state)
                    sampling_state_step_snapshots[request_id].append(sampling_state_snapshots[request_id])
                    next_token_by_request[request_id] = int(result.token_id)
                decode_steps += 1
        finally:
            configure_rows(None, None)

        batch_execution = session.batch_execution_metadata(scheduler_owned=True, native_decode=False)
        batch_execution_payload = (
            batch_execution.to_json_dict()
            if callable(getattr(batch_execution, "to_json_dict", None))
            else None
        )
        self.last_batch_generation = {
            "path": sampled_path,
            "batch_size": batch_size,
            "request_ids": list(request_ids),
            "prompt_lengths": [len(row) for row in prompt_rows],
            "packed_prefill_slabs": prefill_slab_shapes,
            "decode_steps": decode_steps,
            "native_decode_steps": 0,
            "serial_decode_fallback": serial_decode_fallback,
            "native_compact_prefill": bool(getattr(batch_execution, "native_compact_prefill", False)),
            "native_caware_decode": False,
            "native_sampler_rows": use_native_sampler_rows,
            "throughput_claim_eligible": False,
            "batch_execution": batch_execution_payload,
            "sampler_plan_metadata": [dict(row) for row in sampler_plan_metadata],
        }
        self.last_batch_generation["scheduler_token_chunks"] = _sampled_batch_scheduler_token_chunks(
            request_ids,
            prompt_rows_by_request,
            output_steps,
            sampling_state_step_snapshots,
            tokenizer=session.tokenizer,
            vocab_size=getattr(session, "vocab_size", None),
            request=request,
            plans=sampler_plans,
            execution_path=self.last_batch_generation["path"],
            native_compact_prefill=self.last_batch_generation["native_compact_prefill"],
            native_caware_decode=self.last_batch_generation["native_caware_decode"],
            serial_decode_fallback=self.last_batch_generation["serial_decode_fallback"],
            native_sampler_rows=self.last_batch_generation["native_sampler_rows"],
        )
        outputs: list[GenerationOutput] = []
        for request_id in request_ids:
            plan = sampler_plans[request_id]
            sampler_mode = plan.mode.value
            full_vocab_logits_d2h, logits_d2h_bytes = _sampler_logits_d2h_metadata(
                plan,
                vocab_size=getattr(session, "vocab_size", None),
            )
            outputs.append(
                _generation_output_from_steps(
                    session.tokenizer,
                    output_steps[request_id],
                    finish_details=_finish_details_for_tokens(
                        session.tokenizer,
                        generated_ids[request_id],
                        ignore_eos=ignore_eos,
                        eos_token_id=request.eos_token_id,
                        stop_token_ids=request.stop_token_ids,
                        stop_token_sequences=request.stop_token_sequences,
                        max_tokens=request.max_tokens,
                        sampler_mode=sampler_mode,
                        sampling_state=sampling_state_snapshots.get(request_id),
                    ),
                    telemetry=_telemetry_for_tokens(
                        prompt_rows_by_request[request_id],
                        generated_ids[request_id],
                        row_index=request_id,
                        request_id=str(request_id),
                        sampler_mode=sampler_mode,
                        stop_token_sequences=request.stop_token_sequences,
                        active_processors=plan.active_processors,
                        sampler_fast_path_blockers=plan.fast_path_blockers,
                        sampler_fallback_reason=plan.fallback_reason,
                        sampling_state=sampling_state_snapshots.get(request_id),
                        forced_sample=output_steps[request_id][-1] if output_steps[request_id] else None,
                        full_vocab_logits_d2h=full_vocab_logits_d2h,
                        logits_d2h_bytes=logits_d2h_bytes,
                        execution_path=self.last_batch_generation["path"],
                        native_compact_prefill=self.last_batch_generation["native_compact_prefill"],
                        native_caware_decode=self.last_batch_generation["native_caware_decode"],
                        serial_decode_fallback=self.last_batch_generation["serial_decode_fallback"],
                        native_sampler_rows=self.last_batch_generation["native_sampler_rows"],
                        diagnostics={"batch_execution": batch_execution_payload}
                        if batch_execution_payload is not None
                        else None,
                    ),
                )
            )
        return outputs

    def _stream_one(
        self,
        runner: Qwen35ParoNextTokenRunner,
        prompt: PromptInput,
        max_tokens: int,
        *,
        ignore_eos: bool,
        eos_token_id: int | None = None,
        kv_policy,
        deadline_at: float | None,
        cancellation_token: Any | None,
    ) -> Iterator[GenerationStreamChunk]:
        raise_if_generation_deadline_expired(deadline_at, cancellation_token=cancellation_token)
        prompt_ids = _prompt_ids(Path(self.model_path), prompt)
        raise_if_generation_deadline_expired(deadline_at, cancellation_token=cancellation_token)
        if not prompt_ids:
            raise ValueError("prompt produced no tokens")
        required_sequence_length = len(prompt_ids) + max_tokens + 1
        session_capacity = _session_capacity_for(required_sequence_length)
        session = self._get_session(
            runner,
            max_sequence_length=session_capacity,
            kv_policy=kv_policy,
        )
        raise_if_generation_deadline_expired(deadline_at, cancellation_token=cancellation_token)
        next_result = _prefill_prompt(session, prompt_ids, sample=True)
        raise_if_generation_deadline_expired(deadline_at, cancellation_token=cancellation_token)
        if next_result is None:
            raise RuntimeError("native prefill did not produce next-token logits")
        generated_token_ids = [int(next_result.token_id)]
        finished = not ignore_eos and _is_eos(session.tokenizer, next_result.token_id, eos_token_id)
        yield GenerationStreamChunk(
            next_result.token_text,
            finish_details=(
                _finish_details_for_tokens(
                    session.tokenizer,
                    generated_token_ids,
                    ignore_eos=ignore_eos,
                    eos_token_id=eos_token_id,
                    stop_token_ids=(),
                    stop_token_sequences=(),
                    max_tokens=max_tokens,
                    sampler_mode=SamplingMode.GREEDY_FAST.value,
                )
                if finished or len(generated_token_ids) >= max_tokens
                else None
            ),
            telemetry=_telemetry_for_tokens(
                prompt_ids,
                generated_token_ids,
                row_index=0,
                sampler_mode=SamplingMode.GREEDY_FAST.value,
                phase="answer",
                stop_token_sequences=(),
            ),
        )
        if finished:
            return

        current_token_id = next_result.token_id
        for position in range(len(prompt_ids), len(prompt_ids) + max_tokens - 1):
            raise_if_generation_deadline_expired(deadline_at, cancellation_token=cancellation_token)
            result = session.step(current_token_id, position=position, sample=True)
            raise_if_generation_deadline_expired(deadline_at, cancellation_token=cancellation_token)
            if result is None:
                raise RuntimeError("decode step did not produce next-token logits")
            generated_token_ids.append(int(result.token_id))
            finished = not ignore_eos and _is_eos(session.tokenizer, result.token_id, eos_token_id)
            yield GenerationStreamChunk(
                result.token_text,
                finish_details=(
                    _finish_details_for_tokens(
                        session.tokenizer,
                        generated_token_ids,
                        ignore_eos=ignore_eos,
                        eos_token_id=eos_token_id,
                        stop_token_ids=(),
                        stop_token_sequences=(),
                        max_tokens=max_tokens,
                        sampler_mode=SamplingMode.GREEDY_FAST.value,
                    )
                    if finished or len(generated_token_ids) >= max_tokens
                    else None
                ),
                telemetry=_telemetry_for_tokens(
                    prompt_ids,
                    generated_token_ids,
                    row_index=0,
                    sampler_mode=SamplingMode.GREEDY_FAST.value,
                    phase="answer",
                    stop_token_sequences=(),
                ),
            )
            current_token_id = result.token_id
            if finished:
                return

    def _stream_one_sampled(
        self,
        runner: Qwen35ParoNextTokenRunner,
        prompt: PromptInput,
        max_tokens: int,
        *,
        request: GenerationRequest,
        row_index: int,
        ignore_eos: bool,
        kv_policy,
        plan,
        include_internal_token_logprobs: bool = False,
    ) -> Iterator[GenerationStreamChunk]:
        raise_if_generation_deadline_expired(request)
        prompt_ids = _prompt_ids(Path(self.model_path), prompt)
        raise_if_generation_deadline_expired(request)
        if not prompt_ids:
            raise ValueError("prompt produced no tokens")
        required_sequence_length = len(prompt_ids) + max_tokens + 1
        session_capacity = _session_capacity_for(required_sequence_length)
        session = self._get_session(
            runner,
            max_sequence_length=session_capacity,
            kv_policy=kv_policy,
        )
        sampling_request = _request_with_tokenizer_eos(request, session.tokenizer)
        state = row_sampling_state(sampling_request, prompt_ids, row_index=row_index)
        _configure_sampled_session(session, sampling_request, state, plan=plan)
        full_vocab_logits_d2h, logits_d2h_bytes = _sampler_logits_d2h_metadata(
            plan,
            vocab_size=getattr(session, "vocab_size", None),
        )
        generated_token_ids: list[int] = []
        live_phase = None if state.thinking_budget is not None else "answer"
        try:
            raise_if_generation_deadline_expired(request)
            next_result = _prefill_prompt(session, prompt_ids, sample=True)
            raise_if_generation_deadline_expired(request)
            if next_result is None:
                raise RuntimeError("native prefill did not produce next-token logits")
            generated_token_ids.append(int(next_result.token_id))
            _queue_json_object_close_if_needed(
                state,
                session.tokenizer,
                next_result.token_text,
                remaining_tokens=max_tokens - len(generated_token_ids),
            )
            finished = _is_finished(
                session.tokenizer,
                generated_token_ids,
                ignore_eos=ignore_eos,
                eos_token_id=request.eos_token_id,
                stop_token_ids=sampling_request.stop_token_ids,
                stop_token_sequences=sampling_request.stop_token_sequences,
            )
            yield GenerationStreamChunk(
                next_result.token_text,
                token_logprobs=(
                    (_token_logprob_from_step(session.tokenizer, next_result),)
                    if include_internal_token_logprobs
                    else _stream_token_logprobs_from_step(session.tokenizer, next_result, sampling_request)
                ),
                finish_details=(
                    _finish_details_for_tokens(
                        session.tokenizer,
                        generated_token_ids,
                        ignore_eos=ignore_eos,
                        eos_token_id=request.eos_token_id,
                        stop_token_ids=sampling_request.stop_token_ids,
                        stop_token_sequences=sampling_request.stop_token_sequences,
                        max_tokens=max_tokens,
                        sampler_mode=plan.mode.value,
                        sampling_state=state,
                    )
                    if finished or len(generated_token_ids) >= max_tokens
                    else None
                ),
                telemetry=_telemetry_for_tokens(
                    prompt_ids,
                    generated_token_ids,
                    row_index=row_index,
                    sampler_mode=plan.mode.value,
                    stop_token_sequences=sampling_request.stop_token_sequences,
                    phase=live_phase,
                    active_processors=plan.active_processors,
                    sampler_fast_path_blockers=plan.fast_path_blockers,
                    sampler_fallback_reason=plan.fallback_reason,
                    sampling_state=state,
                    forced_sample=next_result,
                    full_vocab_logits_d2h=full_vocab_logits_d2h,
                    logits_d2h_bytes=logits_d2h_bytes,
                ),
            )
            if finished:
                return

            current_token_id = int(next_result.token_id)
            for position in range(len(prompt_ids), len(prompt_ids) + max_tokens - 1):
                raise_if_generation_deadline_expired(request)
                result = session.step(current_token_id, position=position, sample=True)
                raise_if_generation_deadline_expired(request)
                if result is None:
                    raise RuntimeError("decode step did not produce next-token logits")
                generated_token_ids.append(int(result.token_id))
                _queue_json_object_close_if_needed(
                    state,
                    session.tokenizer,
                    result.token_text,
                    remaining_tokens=max_tokens - len(generated_token_ids),
                )
                finished = _is_finished(
                    session.tokenizer,
                    generated_token_ids,
                    ignore_eos=ignore_eos,
                    eos_token_id=request.eos_token_id,
                    stop_token_ids=sampling_request.stop_token_ids,
                    stop_token_sequences=sampling_request.stop_token_sequences,
                )
                yield GenerationStreamChunk(
                    result.token_text,
                    token_logprobs=(
                        (_token_logprob_from_step(session.tokenizer, result),)
                        if include_internal_token_logprobs
                        else _stream_token_logprobs_from_step(session.tokenizer, result, sampling_request)
                    ),
                    finish_details=(
                        _finish_details_for_tokens(
                            session.tokenizer,
                            generated_token_ids,
                            ignore_eos=ignore_eos,
                            eos_token_id=request.eos_token_id,
                            stop_token_ids=sampling_request.stop_token_ids,
                            stop_token_sequences=sampling_request.stop_token_sequences,
                            max_tokens=max_tokens,
                            sampler_mode=plan.mode.value,
                            sampling_state=state,
                        )
                        if finished or len(generated_token_ids) >= max_tokens
                        else None
                    ),
                    telemetry=_telemetry_for_tokens(
                        prompt_ids,
                        generated_token_ids,
                        row_index=row_index,
                        sampler_mode=plan.mode.value,
                        stop_token_sequences=sampling_request.stop_token_sequences,
                        phase=live_phase,
                        active_processors=plan.active_processors,
                        sampler_fast_path_blockers=plan.fast_path_blockers,
                        sampler_fallback_reason=plan.fallback_reason,
                        sampling_state=state,
                        forced_sample=result,
                        full_vocab_logits_d2h=full_vocab_logits_d2h,
                        logits_d2h_bytes=logits_d2h_bytes,
                    ),
                )
                current_token_id = int(result.token_id)
                if finished:
                    return
        finally:
            _configure_sampled_session(session, None, None, plan=plan)

    def _get_runner(self) -> Qwen35ParoNextTokenRunner:
        if self._runner is None:
            self._runner = Qwen35ParoNextTokenRunner(
                self.model_path,
                index=self.weight_index,
                backend=self.backend,
            )
        return self._runner

    def _get_session(
        self,
        runner: Qwen35ParoNextTokenRunner,
        *,
        max_sequence_length: int,
        kv_policy,
        auto_context_length: bool = False,
        max_batch_size: int = 1,
    ) -> Qwen35ParoResidentSession:
        kv_key = (
            kv_policy.storage_dtype.value,
            kv_policy.scale_dtype.value,
            kv_policy.scale_granularity,
            int(kv_policy.block_size),
        )
        batch_size = max(1, int(max_batch_size))
        capacity_ok = self._session_capacity >= max_sequence_length or bool(auto_context_length)
        batch_ok = self._session_batch_size == batch_size
        if (
            self._session is None
            or not capacity_ok
            or not batch_ok
            or self._session_kv_key != kv_key
        ):
            self.close()
            session_kwargs = {
                "max_sequence_length": max_sequence_length,
                "kv_policy": kv_policy.create_policy(),
                "kv_scale_dtype": kv_policy.scale_dtype,
                "kv_scale_granularity": kv_policy.scale_granularity,
            }
            if auto_context_length:
                session_kwargs["auto_context_length"] = True
            if batch_size > 1:
                session_kwargs["max_batch_size"] = batch_size
            self._session = Qwen35ParoResidentSession(runner, **session_kwargs)
            self._session_capacity = int(
                getattr(self._session, "max_sequence_length", max_sequence_length)
            )
            self._session_batch_size = int(getattr(self._session, "max_batch_size", batch_size))
            self._session_kv_key = kv_key
        else:
            self._session.reset()
        return self._session

    def close(self) -> None:
        if self._session is not None:
            self._session.close()
            self._session = None
        self._session_capacity = 0
        self._session_batch_size = 0
        self._session_kv_key = None


@dataclass(slots=True)
class _ParoResidentLoopRow:
    request_id: int
    batch_id: int
    row_index: int
    request: GenerationRequest
    sampling_request: GenerationRequest
    prompt_ids: tuple[int, ...]
    sampler_plan: Any
    native_greedy: bool
    submitted_at: float
    tokenize_ms: float = 0.0
    prompt_encode_ms: float = 0.0
    render_ms: float = 0.0
    admission_prepare_ms: float = 0.0
    sampling_state: RowSamplingState | None = None
    model_slot: int | None = None
    prefill_tokens_seen: int = 0
    generated_steps: list[Qwen35ParoAutoregressiveStepResult] = field(default_factory=list)
    scheduler_chunks: list[dict[str, Any]] = field(default_factory=list)
    first_token_emitted: bool = False
    native_prefill: bool = False
    native_decode_steps: int = 0
    serial_decode_steps: int = 0
    last_execution_path: str = "paro_resident_model_loop"
    decode_graph: Qwen35ParoDecodeGraph | None = None
    mtp2_candidate_budget: int = 0
    prompt_lookup: PromptLookup | None = None
    mtp2_prompt_hidden_buffer: DeviceBuffer | None = None
    mtp2_cycles: int = 0
    mtp2_candidate_counts: list[int] = field(default_factory=list)
    mtp2_accepted_counts: list[int] = field(default_factory=list)
    mtp2_execution_routes: list[str] = field(default_factory=list)
    mtp2_provider_open_ms: float = 0.0
    mtp2_prompt_prime_ms: float = 0.0
    mtp2_bulk_prompt_chunks: int = 0
    mtp2_bulk_prompt_rows: int = 0
    mtp2_candidate_device_handoffs: int = 0
    mtp2_candidate_d2h_after_target: int = 0
    # Public MTP-versus-AR output accounting. These are the fields the shared
    # ``hipengine.speculative.accounting`` helpers read and write; they are
    # declared here because this row is a slots dataclass, so an undeclared
    # attribute raises inside the engine loop instead of reporting a fact.
    mtp2_requested_budget: int = 0
    mtp2_mtp_output_tokens: int = 0
    mtp2_ar_output_tokens: int = 0
    mtp2_ar_step_output_tokens: int = 0
    mtp2_first_fallback_position: int | None = None
    mtp2_ar_step_reasons: dict[str, int] = field(default_factory=dict)
    mtp2_recoverable_failures: int = 0
    mtp2_failure_reasons: list[str] = field(default_factory=list)
    # Committed-cycle phase sums. Only the windows this route actually measures
    # are declared; the shared block reports the unmeasured ones as zero rather
    # than this row inventing them.
    mtp2_proposal_ms: float = 0.0
    mtp2_target_ms: float = 0.0
    mtp2_provider_update_ms: float = 0.0
    # Committed output spans (mode, reason, position, tokens), recorded only
    # while HIPENGINE_MTP2_OUTPUT_SPANS is enabled. Declared for the same reason
    # as the counters above: the shared helper cannot attach it at runtime.
    mtp2_output_spans: list[dict[str, Any]] = field(default_factory=list)


class Qwen35ParoResidentModelRunner(StagedAdapterDelegation):
    """Single fixed-capacity PARO session owned by the shared engine loop.

    Scheduler slots are transient placement metadata. Each admitted request gets
    one stable model slot in this owner's batch-shaped recurrent/KV allocation;
    scheduler compaction therefore never copies or aliases model state. Greedy
    decode uses capability-matched retained widths, while every unsupported
    width or sampler shape stays on the exact resident row-serial path.
    """

    def __init__(
        self,
        generator: Qwen35ParoOneTokenGenerator,
        *,
        capacity: int = 8,
    ) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.generator = generator
        self.capacity = int(capacity)
        self._runner = generator._get_runner()
        self._session: Qwen35ParoResidentSession | None = None
        self._session_kv_policy: Any | None = None
        self._session_kv_key: tuple[str, str, str, int] | None = None
        self._rows: dict[int, _ParoResidentLoopRow] = {}
        self._outputs: dict[int, GenerationOutput] = {}
        self._completed_metadata: dict[int, dict[str, Any]] = {}
        self._available_model_slots: list[int] = list(range(self.capacity))
        self._slot_zero_scrubbed = False
        self._next_batch_id = 0
        self._route_counts: Counter[str] = Counter()
        self._fallback_reasons: Counter[str] = Counter()
        self._last_width_plan: dict[str, Any] = {}
        self._last_execution_manifest: dict[str, Any] = {}
        self._recent_completed_routes: deque[dict[str, Any]] = deque(maxlen=1024)
        self._mtp2_adapter: Any | None = None
        self._mtp2_adapter_resolved = False
        self._execution_speculative_plan: Any | None = None
        self._execution_committed_request_ids: set[int] = set()
        self._closed = False

    @property
    def active_request_ids(self) -> tuple[int, ...]:
        return tuple(self._rows)

    @property
    def available_model_slots(self) -> tuple[int, ...]:
        return tuple(self._available_model_slots)

    def prompt_tokens(self, prompt: PromptInput) -> tuple[int, ...]:
        tokens = _prompt_ids(Path(self.generator.model_path), prompt)
        if not tokens:
            raise ValueError("Qwen3.5/PARO prompt tokenization produced no token IDs")
        return tokens

    def record_prompt_tokenize_ms(
        self,
        request_ids: Sequence[int],
        tokenize_ms: Sequence[float],
    ) -> None:
        ids = tuple(int(request_id) for request_id in request_ids)
        values = tuple(max(0.0, float(value)) for value in tokenize_ms)
        if len(ids) != len(values):
            raise ValueError("request_ids and tokenize_ms must have the same length")
        for request_id, value in zip(ids, values, strict=True):
            row = self._row(request_id)
            row.tokenize_ms = value
            row.prompt_encode_ms = value

    def scheduler_max_new_tokens(self, request: GenerationRequest) -> int:
        return max(1, int(request.max_tokens))

    def prepare(
        self,
        *,
        max_sequence_length: int | None = None,
        sampling_params: Any | None = None,
    ) -> int:
        self._ensure_open()
        if max_sequence_length is not None and int(max_sequence_length) <= 0:
            raise ValueError("max_sequence_length must be positive")
        if sampling_params is None and self._session_kv_policy is not None:
            kv_policy = self._session_kv_policy
        else:
            kv_policy = resolve_kv_policy(
                getattr(sampling_params, "kv_storage", "auto"),
                scale_dtype=getattr(sampling_params, "kv_scale_dtype", "fp16"),
                scale_granularity=getattr(
                    sampling_params,
                    "kv_scale_granularity",
                    "per_token_head",
                ),
            )
        auto_context_length = max_sequence_length is None
        requested = (
            int(getattr(self._runner.config, "max_position_embeddings", 0) or 0)
            if auto_context_length
            else int(max_sequence_length)
        )
        if requested <= 0:
            requested = _session_capacity_for(1)
        self._ensure_session(
            required_sequence_length=requested,
            kv_policy=kv_policy,
            auto_context_length=auto_context_length,
        )
        assert self._session is not None
        return int(self._session.max_sequence_length)

    def prepare_request_scratch(
        self,
        *,
        max_prompt_tokens: int,
        max_new_tokens: int = 0,
        sampling_params: Any | None = None,
        max_batch_size: int = 1,
        release_after_probe: bool = True,
    ) -> dict[str, Any]:
        if int(max_batch_size) > self.capacity:
            raise ValueError("scratch probe max_batch_size exceeds resident owner capacity")
        if self._rows:
            raise RuntimeError("cannot probe PARO request scratch while requests are registered")
        kv_policy = resolve_kv_policy(
            getattr(sampling_params, "kv_storage", "auto"),
            scale_dtype=getattr(sampling_params, "kv_scale_dtype", "fp16"),
            scale_granularity=getattr(
                sampling_params,
                "kv_scale_granularity",
                "per_token_head",
            ),
        )
        required = max(1, int(max_prompt_tokens)) + max(0, int(max_new_tokens)) + 1
        self._ensure_session(required_sequence_length=required, kv_policy=kv_policy)
        assert self._session is not None
        prepare = getattr(self._session, "prepare_request_scratch", None)
        if not callable(prepare):
            return {
                "max_prompt_tokens": int(max_prompt_tokens),
                "max_new_tokens": int(max_new_tokens),
                "max_batch_size": int(max_batch_size),
                "release_after_probe": bool(release_after_probe),
                "skipped": True,
                "reason": "session_hook_unavailable",
            }
        return dict(
            prepare(
                max_prompt_tokens=max_prompt_tokens,
                max_new_tokens=max_new_tokens,
                max_batch_size=max_batch_size,
                release_after_probe=release_after_probe,
            )
        )

    def _resolved_mtp2_adapter(self):
        if self._mtp2_adapter is not None:
            return self._mtp2_adapter
        if self._mtp2_adapter_resolved:
            return None
        self._mtp2_adapter_resolved = True
        enabled = bool(
            backend_package_capability(
                self.generator.backend,
                "PARO_SPECDEC2_MTP2_C1",
                False,
            )
        )
        if not enabled or int(self.capacity) != 1:
            return None
        from hipengine.generation.qwen35_paro_mtp2 import Qwen35ParoMTP2Adapter

        resolve_depth = getattr(self.generator, "mtp2_candidate_depth", None)
        depth = int(resolve_depth()) if callable(resolve_depth) else 1
        self._mtp2_adapter = Qwen35ParoMTP2Adapter(
            self, enabled=True, candidate_budget=depth
        )
        return self._mtp2_adapter

    def register_speculative_request(
        self,
        request_id: int,
        candidate_budget: int,
        *,
        static_eligibility=None,
    ) -> None:
        del static_eligibility
        row = self._row(request_id)
        # Preserve the requested depth even before the first cycle commits.
        row.mtp2_requested_budget = max(
            int(getattr(row, "mtp2_requested_budget", 0) or 0),
            int(candidate_budget),
            1,
        )
        adapter = self._resolved_mtp2_adapter()
        if adapter is None:
            raise NotImplementedError(self._staged_adapter_missing_error())
        adapter.register_request(request_id, candidate_budget)
        row.mtp2_candidate_budget = adapter.request_depth(request_id)

    # StagedAdapterDelegation hooks: this runner resolves the PARO C1 adapter
    # lazily and counts every recovered cycle into its fallback-reason table.
    def _staged_adapter(self):
        return self._resolved_mtp2_adapter()

    def _staged_adapter_missing_error(self) -> str:
        return "PARO MTP2 adapter is unavailable"

    def _on_staged_adapter_cycle_recovered(self, plan, error, recovered: bool) -> None:
        if recovered:
            reason = f"specdec2_mtp2_recovered:{type(error).__name__}:{error}"
            self._fallback_reasons[reason] += len(plan.request_ids)

    def contain_execution_failure(
        self, error: BaseException, *, phase: str, request_ids: Sequence[int], work_kind: str,
    ) -> ExecutionFailure | None:
        """Retire the request a failed drafting cycle lost; other failures stop the service."""

        return contain_cycle_failure(
            self, error, phase=str(phase), request_ids=request_ids, work_kind=work_kind
        )

    def _quiesce_after_execution_failure(self, request_ids: Sequence[int]) -> bool:
        """Whether the device finished everything the failed cycle launched."""

        del request_ids  # one session serves them all
        try:
            self._session.runtime.device_synchronize()
        except Exception:
            return False
        return True

    def speculative_desired_candidate_count(self, request: GenerationRequest) -> int:
        """Return the candidate depth the shared planner should plan for.

        This is the single public lever for the chain depth: the same number
        reaches the planner as its desired count and the adapter as its
        per-request intent, so a deployment that pins one, two or three
        candidates needs no other change. The planner still clamps it against
        the capability, the remaining output budget and the context bound.
        """

        max_tokens = int(request.max_tokens)
        if max_tokens <= 1:
            return 0
        adapter = self._resolved_mtp2_adapter()
        if adapter is None:
            return 1
        return max(1, min(int(adapter.candidate_budget), max_tokens))

    @staticmethod
    def speculative_ignore_eos_supported(request_id: int) -> bool:
        del request_id
        return True  # The output owner applies finish rules after commit.

    def mtp2_verify_row_requirement(self) -> int:
        """Target verify rows this owner must launch, or 0 without the adapter.

        One chained cycle launches ``depth + 1`` rows (the root plus one per
        candidate) and the verifier refuses rows above the session's batch
        capacity, so the session has to be built for the deepest chain this
        owner may plan.
        """

        backend = str(getattr(self._runner, "backend", "") or "")
        if not backend or not backend_package_capability(
            backend,
            "PARO_SPECDEC2_MTP2_C1",
            False,
        ):
            return 0
        resolve_depth = getattr(self.generator, "mtp2_candidate_depth", None)
        depth = int(resolve_depth()) if callable(resolve_depth) else 1
        return max(2, depth + 1)

    def speculative_graph_available(self, work) -> bool:
        del work
        return False

    def speculative_kv_live_spans_owner(self, plan) -> str:
        adapter = self._resolved_mtp2_adapter()
        if adapter is None:
            return f"paro-resident:{id(self)}:{plan.operation_id}"
        return adapter.kv_live_spans_owner(plan)

    def register_batch(
        self,
        request_ids: Sequence[int],
        request: GenerationRequest,
        *,
        prompt_rows: Sequence[Sequence[int]],
    ) -> None:
        self._ensure_open()
        ids = tuple(int(request_id) for request_id in request_ids)
        prompts = tuple(tuple(int(token) for token in row) for row in prompt_rows)
        if len(ids) != len(request.prompts) or len(prompts) != len(ids):
            raise ValueError("request_ids, prompts, and prompt_rows must have the same length")
        if request.row_seeds and len(request.row_seeds) != len(request.prompts):
            raise ValueError("row_seeds must have one entry per prompt")
        if any(not row for row in prompts):
            raise ValueError("Qwen3.5/PARO prompt tokenization produced no token IDs")
        kv_policy = resolve_kv_policy(
            request.kv_storage,
            scale_dtype=request.kv_scale_dtype,
            scale_granularity=request.kv_scale_granularity,
        )
        required = max(len(row) for row in prompts) + max(0, int(request.max_tokens)) + 1
        self._ensure_session(required_sequence_length=required, kv_policy=kv_policy)
        assert self._session is not None
        sampling_request = _request_with_tokenizer_eos(request, self._session.tokenizer)
        sampler_plan = plan_sampler(
            sampling_request,
            native_gpu_available=False,
            native_gpu_requested=False,
        )
        native_greedy = sampler_plan.mode is SamplingMode.GREEDY_FAST and int(request.max_tokens) > 0
        batch_id = self._next_batch_id
        self._next_batch_id += 1
        now = time.perf_counter()
        for row_index, (request_id, prompt_ids) in enumerate(zip(ids, prompts, strict=True)):
            if request_id in self._rows or request_id in self._outputs:
                raise ValueError(f"request_id {request_id} is already registered")
            source_prompt = request.prompts[row_index]
            prompt_encode_ms = max(
                0.0,
                float(getattr(source_prompt, "tokenize_ms", 0.0)),
            )
            self._rows[request_id] = _ParoResidentLoopRow(
                request_id=request_id,
                batch_id=batch_id,
                row_index=row_index,
                request=request,
                sampling_request=sampling_request,
                prompt_ids=prompt_ids,
                sampler_plan=sampler_plan,
                native_greedy=native_greedy,
                submitted_at=now,
                tokenize_ms=prompt_encode_ms,
                prompt_encode_ms=prompt_encode_ms,
                render_ms=max(0.0, float(getattr(source_prompt, "render_ms", 0.0))),
                admission_prepare_ms=max(
                    0.0,
                    float(getattr(source_prompt, "admission_prepare_ms", 0.0)),
                ),
                sampling_state=(
                    None
                    if native_greedy or int(request.max_tokens) <= 0
                    else row_sampling_state(sampling_request, prompt_ids, row_index=row_index)
                ),
            )

    def reserve_admission(self, request: RequestState) -> None:
        row = self._row(request.request_id)
        if row.model_slot is not None:
            raise RuntimeError(f"request_id {row.request_id} already owns model slot {row.model_slot}")
        if not self._available_model_slots:
            raise MemoryError("PARO resident model owner has no free model slots")
        slot = int(self._available_model_slots[0])
        # Only a dedicated owner guarantees no intervening work can touch
        # the released slot's KV, recurrent state or compact metadata.
        if self.capacity != 1 or not self._slot_zero_scrubbed:
            self._reset_session_slots((slot,))
        self._slot_zero_scrubbed = False
        self._available_model_slots.pop(0)
        row.model_slot = slot
        self._route_counts["admissions"] += 1

    def rollback_admission(self, request: RequestState) -> None:
        self._release_model_slot(self._row(request.request_id))

    def prefill_batch(self, work: WorkItem, *, commit: bool) -> None:
        if not commit:
            raise ValueError("PARO resident prefill requires commit=True")
        assert self._session is not None
        for request_id, token_row in zip(work.request_ids, work.token_rows, strict=True):
            row = self._row(request_id)
            if row.model_slot is None:
                raise RuntimeError("PARO prefill row has no admitted model slot")
            start = int(row.prefill_tokens_seen)
            chunk = tuple(int(token) for token in token_row)
            expected = row.prompt_ids[start:start + len(chunk)]
            if not chunk or chunk != expected:
                raise RuntimeError(
                    f"PARO prefill chunk drift for request_id {request_id}: "
                    f"expected {expected!r}, got {chunk!r}"
                )
            row.prefill_tokens_seen += len(chunk)
            final_chunk = row.prefill_tokens_seen == len(row.prompt_ids)
            if row.prefill_tokens_seen > len(row.prompt_ids):
                raise RuntimeError("PARO prefill consumed beyond the registered prompt")
            if int(row.request.max_tokens) <= 0:
                continue
            raise_if_generation_deadline_expired(row.request)
            result = self._prefill_row_chunk(
                row,
                chunk,
                start_position=start,
                final_chunk=final_chunk,
            )
            raise_if_generation_deadline_expired(row.request)
            if final_chunk:
                if result is None:
                    raise RuntimeError("PARO final prefill chunk did not produce a token")
                self._record_step(row, result)
                if row.mtp2_candidate_budget > 0:
                    adapter = self._resolved_mtp2_adapter()
                    if adapter is not None:
                        adapter.observe_prefill_result(row.request_id)

    def decode_batch(self, work: WorkItem, *, commit: bool) -> tuple[GeneratedToken, ...]:
        if not commit:
            raise ValueError("PARO resident decode requires commit=True")
        rows = [self._row(request_id) for request_id in work.request_ids]
        for row in rows:
            raise_if_generation_deadline_expired(row.request)
        greedy_step_rows = [
            row
            for row in rows
            if row.native_greedy and row.first_token_emitted and not self._row_finished(row)
        ]
        if greedy_step_rows:
            self._step_greedy_rows(greedy_step_rows)
        for row in rows:
            if (
                not row.native_greedy
                and row.first_token_emitted
                and int(row.request.max_tokens) > 0
                and not self._row_finished(row)
            ):
                self._step_sampled_row(row)
            raise_if_generation_deadline_expired(row.request)

        generated: list[GeneratedToken] = []
        for row in rows:
            if int(row.request.max_tokens) <= 0:
                generated.append(
                    GeneratedToken(
                        row.request_id,
                        0,
                        finished=True,
                        stream_chunk=GenerationStreamChunk(
                            text="",
                            finish_details=self._row_finish_details(row),
                            telemetry=self._row_telemetry(row),
                        ),
                    )
                )
                continue
            if not row.generated_steps:
                raise RuntimeError("PARO resident decode row has no prefill token")
            if not row.first_token_emitted:
                row.first_token_emitted = True
            result = row.generated_steps[-1]
            finished = self._row_finished(row)
            chunk = self._stream_chunk(row, result, finished=finished)
            row.scheduler_chunks.append(
                _scheduler_token_chunk_payload(
                    row.request_id,
                    len(row.generated_steps) - 1,
                    int(result.token_id),
                    chunk,
                )
            )
            generated.append(
                GeneratedToken(
                    row.request_id,
                    int(result.token_id),
                    finished=finished,
                    stream_chunk=chunk,
                )
            )
        return tuple(generated)

    def compact_batch(self, moves: Sequence[SlotMove]) -> None:
        # Model state is keyed by stable owner slots, so scheduler compaction is
        # deliberately metadata-only at this boundary.
        for move in moves:
            self._row(move.request_id)
        if any(move.old_slot != move.new_slot for move in moves):
            self._route_counts["scheduler_compactions"] += 1

    def reclaim(self, completed: CompletedRequest) -> None:
        request_id = int(completed.request_id)
        row = self._rows.get(request_id)
        if row is None:
            return
        output = self._output_for_row(row, completed)
        self._outputs[request_id] = output
        metadata = self._execution_metadata(row)
        self._completed_metadata[request_id] = metadata
        self._recent_completed_routes.append(
            {"request_id": request_id, **copy.deepcopy(metadata)}
        )
        if self._mtp2_adapter is not None:
            self._mtp2_adapter.close_requests((request_id,))
        self._release_mtp2_prompt_capture(row)
        self._release_model_slot(row)
        self._rows.pop(request_id, None)
        self._route_counts["reclaims"] += 1

    def has_outputs(self, request_ids: Sequence[int]) -> bool:
        return all(int(request_id) in self._outputs for request_id in request_ids)

    def missing_outputs(self, request_ids: Sequence[int]) -> list[int]:
        return [
            int(request_id)
            for request_id in request_ids
            if int(request_id) not in self._outputs
        ]

    def take_outputs(self, request_ids: Sequence[int]) -> list[GenerationOutput]:
        return [self._outputs.pop(int(request_id)) for request_id in request_ids]

    def discard(self, request_ids: Sequence[int]) -> None:
        for request_id in request_ids:
            rid = int(request_id)
            row = self._rows.pop(rid, None)
            if row is not None:
                if self._mtp2_adapter is not None:
                    self._mtp2_adapter.close_requests((rid,))
                self._release_mtp2_prompt_capture(row)
                self._release_model_slot(row)
            self._outputs.pop(rid, None)
            self._completed_metadata.pop(rid, None)

    def finalize_batch(
        self,
        request: GenerationRequest,
        request_ids: Sequence[int],
        outputs: Sequence[GenerationOutput],
    ) -> None:
        ids = tuple(int(request_id) for request_id in request_ids)
        output_tuple = tuple(outputs)
        metadata = [self._completed_metadata.pop(request_id, {}) for request_id in ids]
        native_steps = max((int(item.get("native_decode_steps", 0)) for item in metadata), default=0)
        serial_fallback = any(bool(item.get("serial_decode_fallback", False)) for item in metadata)
        native_prefill = bool(metadata) and all(bool(item.get("native_compact_prefill", False)) for item in metadata)
        scheduler_chunks = [
            copy.deepcopy(chunk)
            for item in metadata
            for chunk in item.get("scheduler_chunks", [])
        ]
        path = (
            "paro_resident_native_width_decode"
            if native_steps > 0 and not serial_fallback
            else "paro_resident_model_loop"
        )
        self.generator.last_generation_outputs = output_tuple
        self.generator.last_batch_generation = {
            "path": path,
            "batch_size": len(ids),
            "request_ids": list(ids),
            "prompt_lengths": [len(self.prompt_tokens(prompt)) for prompt in request.prompts],
            "native_decode_steps": native_steps,
            "serial_decode_fallback": serial_fallback,
            "native_compact_prefill": native_prefill,
            "native_caware_decode": native_steps > 0,
            "throughput_claim_eligible": native_steps > 0 and not serial_fallback,
            "scheduler_token_chunks": scheduler_chunks,
            "resident_model_owner": True,
            "last_width_plan": copy.deepcopy(self._last_width_plan),
        }

    def observability_snapshot(self) -> dict[str, Any]:
        session = self._session
        slot_by_request = {
            str(request_id): row.model_slot
            for request_id, row in self._rows.items()
            if row.model_slot is not None
        }
        owned_summary_provider = getattr(session, "owned_buffer_summary", None)
        owned_summary = (
            owned_summary_provider()
            if callable(owned_summary_provider)
            else {}
        )
        kv_total_bytes = int(owned_summary.get("full_attention_kv_total_bytes", 0))
        return {
            "model_runner": {
                "fixed_session": True,
                "capacity": int(self.capacity),
                "active_request_ids": list(self.active_request_ids),
                "active_requests": len(self._rows),
                "available_model_slots": list(self._available_model_slots),
                "stable_model_slot_by_request": slot_by_request,
                "session_max_sequence_length": (
                    None if session is None else int(session.max_sequence_length)
                ),
                "kv_storage": (
                    None
                    if self._session_kv_policy is None
                    else self._session_kv_policy.storage_dtype.value
                ),
            },
            "kv": {
                "ownership": "fixed_session_model_slots",
                "capacity_slots": int(self.capacity),
                "active_slots": len(slot_by_request),
                "available_slots": len(self._available_model_slots),
                "resident_total_bytes": kv_total_bytes,
                "resident_bytes_per_slot": (
                    kv_total_bytes // self.capacity if kv_total_bytes else 0
                ),
                "storage_dtype": owned_summary.get("kv_storage_dtype"),
                "storage_layout": owned_summary.get("kv_storage_layout"),
                "scale_dtype": owned_summary.get("kv_scale_dtype"),
                "scale_granularity": owned_summary.get("kv_scale_granularity"),
            },
            "specdec2_mtp2": (
                None
                if self._mtp2_adapter is None
                else self._mtp2_adapter.observability_snapshot()
            ),
            "routes": {
                "counts": {
                    "admissions": int(self._route_counts["admissions"]),
                    "prefill_chunks": int(self._route_counts["prefill_chunks"]),
                    "native_group_calls": int(self._route_counts["native_group_calls"]),
                    "native_rows": int(self._route_counts["native_rows"]),
                    "serial_row_calls": int(self._route_counts["serial_row_calls"]),
                    "graph_steps": int(self._route_counts["graph_steps"]),
                    "scheduler_compactions": int(
                        self._route_counts["scheduler_compactions"]
                    ),
                    "slot_resets": int(self._route_counts["slot_resets"]),
                    "reclaims": int(self._route_counts["reclaims"]),
                },
                "fallback_reasons": {
                    str(key): int(value)
                    for key, value in sorted(self._fallback_reasons.items())
                },
                "last_width_plan": copy.deepcopy(self._last_width_plan),
                "last_execution_manifest": copy.deepcopy(
                    self._last_execution_manifest
                ),
                "recent_completed": list(copy.deepcopy(self._recent_completed_routes)),
            },
        }

    def close(self) -> None:
        if self._closed:
            return
        if self._mtp2_adapter is not None:
            self._mtp2_adapter.close()
            self._mtp2_adapter = None
        for row in tuple(self._rows.values()):
            self._release_mtp2_prompt_capture(row)
            self._release_model_slot(row)
        self._rows.clear()
        self._outputs.clear()
        self._completed_metadata.clear()
        if self._session is not None:
            self._clear_session_sampler()
            self._session.close()
            self._session = None
        self._closed = True
        if self.generator._resident_model_runner is self:
            self.generator._resident_model_runner = None

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("PARO resident model owner is closed")

    @staticmethod
    def _kv_key(kv_policy: Any) -> tuple[str, str, str, int]:
        return (
            kv_policy.storage_dtype.value,
            kv_policy.scale_dtype.value,
            kv_policy.scale_granularity,
            int(kv_policy.block_size),
        )

    def _ensure_session(
        self,
        *,
        required_sequence_length: int,
        kv_policy: Any,
        auto_context_length: bool = False,
    ) -> None:
        required = int(required_sequence_length)
        if required <= 0:
            raise ValueError("required_sequence_length must be positive")
        key = self._kv_key(kv_policy)
        session = self._session
        capacity_ok = session is not None and int(session.max_sequence_length) >= required
        key_ok = session is not None and self._session_kv_key == key
        if key_ok and (capacity_ok or auto_context_length):
            # The depth is generator-wide and fixed before the first request, so
            # the required row count is a stable build-time size rather than a
            # rebuild trigger.
            required_rows = self.mtp2_verify_row_requirement()
            if int(getattr(session, "max_batch_size", required_rows)) >= required_rows:
                return
        if self._rows:
            if not key_ok:
                reason = "KV policy"
            elif not capacity_ok and not auto_context_length:
                reason = "sequence capacity"
            else:
                reason = "verifier rows"
            raise ValueError(
                f"PARO resident {reason} cannot change while requests are registered"
            )
        if session is not None:
            session.close()
            self._session = None
        # A direct pre-owner session would duplicate the full resident state and
        # KV allocation. Release it before constructing the fixed-capacity owner.
        if self.generator._session is not None:
            self.generator.close()
        requested_capacity = _session_capacity_for(required)
        kwargs: dict[str, Any] = {
            "max_sequence_length": requested_capacity,
            "max_batch_size": max(
                self.mtp2_verify_row_requirement(), self.capacity
            ),
            "kv_policy": kv_policy.create_policy(),
            "kv_scale_dtype": kv_policy.scale_dtype,
            "kv_scale_granularity": kv_policy.scale_granularity,
        }
        if auto_context_length:
            kwargs["auto_context_length"] = True
        self._session = Qwen35ParoResidentSession(self._runner, **kwargs)
        self._session_kv_policy = kv_policy
        self._session_kv_key = key
        self._available_model_slots = list(range(self.capacity))
        self._slot_zero_scrubbed = False
        self._route_counts["session_builds"] += 1

    def _row(self, request_id: int) -> _ParoResidentLoopRow:
        rid = int(request_id)
        if rid not in self._rows:
            raise KeyError(f"request_id {rid} is not registered with the PARO resident owner")
        return self._rows[rid]

    def _prefill_row_chunk(
        self,
        row: _ParoResidentLoopRow,
        chunk: tuple[int, ...],
        *,
        start_position: int,
        final_chunk: bool,
    ) -> Qwen35ParoAutoregressiveStepResult | None:
        assert self._session is not None and row.model_slot is not None
        end_position = int(start_position) + len(chunk)
        block_count = max(
            1,
            (end_position + int(self._session.block_size) - 1)
            // int(self._session.block_size),
        )
        slab = CompactPromptSlab.from_token_rows(
            request_ids=(row.request_id,),
            token_rows=(chunk,),
            start_positions=(int(start_position),),
            block_count=block_count,
            block_size=int(self._session.block_size),
            slot_ids=(int(row.model_slot),),
        )
        if final_chunk and not row.native_greedy:
            self._configure_sampled_row(row)
        else:
            self._clear_session_sampler()
        try:
            try:
                if row.mtp2_candidate_budget > 0:
                    results = self._prefill_row_packed_with_mtp2_capture(
                        row,
                        slab,
                        sample_final=bool(final_chunk),
                    )
                else:
                    results = self._session.prefill_native_packed(
                        slab,
                        sample=bool(final_chunk),
                    )
                row.native_prefill = True
            except NotImplementedError:
                self._fallback_reasons["packed_prefill_unavailable"] += 1
                if row.mtp2_candidate_budget > 0:
                    results = self._prefill_row_serial_with_mtp2_capture(
                        row,
                        chunk,
                        start_position=int(start_position),
                        sample_final=bool(final_chunk),
                    )
                else:
                    results = self._prefill_row_serial(
                        row,
                        chunk,
                        start_position=int(start_position),
                        sample_final=bool(final_chunk),
                    )
                row.native_prefill = False
            result_tuple = tuple(results)
            if len(result_tuple) != 1:
                raise RuntimeError(
                    f"PARO prefill returned {len(result_tuple)} result(s) for one row"
                )
            self._route_counts["prefill_chunks"] += 1
            return result_tuple[0]
        finally:
            self._clear_session_sampler()

    def _prefill_row_packed_with_mtp2_capture(
        self,
        row: _ParoResidentLoopRow,
        slab: CompactPromptSlab,
        *,
        sample_final: bool,
    ) -> tuple[Qwen35ParoAutoregressiveStepResult | None, ...]:
        assert self._session is not None and row.model_slot == 0
        adapter = self._resolved_mtp2_adapter()
        if adapter is None:
            raise RuntimeError("PARO MTP2 prompt capture has no staged adapter")
        adapter.begin_prompt(row.request_id)
        # The packed path hands the provider one contiguous chunk per request
        # instead of one row at a time, so normalization, the BF16 cast, and the
        # historical K/V append each run over a bounded row block. The sink owns
        # that workspace and is released with the request's prompt capture.
        sink = adapter.prompt_capture_sink(row.request_id)
        results = tuple(
            self._session.prefill_native_packed(
                slab,
                sample=bool(sample_final),
                final_hidden_chunk_sink=sink,
            )
        )
        if len(results) != 1:
            raise RuntimeError(
                f"PARO MTP2 packed prefill returned {len(results)} result(s) for one row"
            )
        adapter.finish_prompt_capture(
            row.request_id,
            seed_token=(None if results[0] is None else int(results[0].token_id)),
        )
        return results

    def _prefill_row_serial_with_mtp2_capture(
        self,
        row: _ParoResidentLoopRow,
        chunk: tuple[int, ...],
        *,
        start_position: int,
        sample_final: bool,
    ) -> tuple[Qwen35ParoAutoregressiveStepResult | None, ...]:
        assert self._session is not None and row.model_slot == 0
        adapter = self._resolved_mtp2_adapter()
        if adapter is None:
            raise RuntimeError("PARO MTP2 prompt capture has no staged adapter")
        adapter.begin_prompt(row.request_id)
        if row.mtp2_prompt_hidden_buffer is None:
            row.mtp2_prompt_hidden_buffer = malloc(
                self._session.hidden_nbytes,
                runtime=self._session.runtime,
            )
        capture = Tensor.from_handle(
            row.mtp2_prompt_hidden_buffer.ptr,
            (1, self._session.config.hidden_size),
            DType.BF16,
            Device("hip", 0),
        )
        empty_capture = Tensor.from_handle(
            0,
            (1, 0),
            DType.BF16,
            Device("hip", 0),
        )
        final_result: Qwen35ParoAutoregressiveStepResult | None = None
        for offset, token_id in enumerate(chunk):
            sample = bool(sample_final and offset == len(chunk) - 1)
            result = self._session.step_with_hidden_taps(
                int(token_id),
                position=int(start_position) + offset,
                capture_layer_ids=(),
                capture_hidden_concat=empty_capture,
                capture_row=0,
                sample=sample,
                capture_final_hidden_bf16=capture,
            )
            adapter.consume_prompt_row(
                row.request_id,
                prompt_index=int(start_position) + offset,
                target_hidden_ptr=int(capture.ptr),
                seed_token=(
                    None if not sample else int(result.token_id) if result is not None else None
                ),
            )
            if sample:
                final_result = result
        return (final_result,)

    def _release_mtp2_prompt_capture(self, row: _ParoResidentLoopRow) -> None:
        buffer = row.mtp2_prompt_hidden_buffer
        if buffer is None:
            return
        assert self._session is not None
        free(buffer, runtime=self._session.runtime)
        row.mtp2_prompt_hidden_buffer = None

    def _prefill_row_serial(
        self,
        row: _ParoResidentLoopRow,
        chunk: tuple[int, ...],
        *,
        start_position: int,
        sample_final: bool,
    ) -> tuple[Qwen35ParoAutoregressiveStepResult | None, ...]:
        assert self._session is not None and row.model_slot is not None
        final_result: Qwen35ParoAutoregressiveStepResult | None = None
        for offset, token_id in enumerate(chunk):
            sample = bool(sample_final and offset == len(chunk) - 1)
            result = self._session.step_batch_serial(
                (int(token_id),),
                positions=(int(start_position) + offset,),
                slots=(int(row.model_slot),),
                sample=sample,
            )[0]
            if sample:
                final_result = result
        return (final_result,)

    def _try_greedy_graph(self, row: _ParoResidentLoopRow, position: int) -> bool:
        # Only a dedicated slot can retain the device argmax between ticks.
        # A verifier or another request can overwrite it and the captured scratch.
        session = self._session
        assert session is not None
        if row.decode_graph is None:
            if (
                self.capacity != 1 or row.model_slot != 0 or not row.native_prefill
                or row.mtp2_requested_budget or row.mtp2_candidate_budget
            ):
                return False
            request = row.sampling_request
            can_stop = not request.ignore_eos or request.stop_token_ids or request.stop_token_sequences
            # Avoid paying capture costs for answers that finish in a few tokens.
            if len(row.generated_steps) != (33 if can_stop else 1):
                return False
            backend = getattr(session, "backend", None)
            floor = backend and backend_package_capability(backend, "PARO_GREEDY_GRAPH_MIN_STEPS")
            remaining = int(row.request.max_tokens) - len(row.generated_steps)
            if (
                not floor or remaining < floor or session.kv_storage_dtype != DType.BF16
                or session.kv_storage_layout != "uniform"
            ):
                return False
            from hipengine.core.pm4 import Pm4InspectionError, select_submission_transport

            transport = select_submission_transport(default_transport="pm4")
            try:
                row.decode_graph = session.capture_decode_graph(
                    position=position, max_replay_steps=remaining, submission_transport=transport
                )
            except Pm4InspectionError:
                if "HIPENGINE_SUBMISSION_TRANSPORT" in os.environ:
                    raise
                self._fallback_reasons["paro_graph_inspection"] += 1
                return False
        # Return control to the scheduler for stop checks and cancellation.
        row.decode_graph.replay(1)
        self._record_step(row, row.decode_graph.read_sample())
        row.last_execution_path = "paro_resident_greedy_graph"
        self._route_counts["graph_steps"] += 1
        return True

    def _step_greedy_rows(self, rows: Sequence[_ParoResidentLoopRow]) -> None:
        assert self._session is not None
        ordered = sorted(rows, key=lambda row: int(row.model_slot))
        positions = tuple(len(row.prompt_ids) + len(row.generated_steps) - 1 for row in ordered)
        profile_provider = getattr(self._session, "native_batch_width_profile", None)
        profile = profile_provider() if callable(profile_provider) else None
        if profile is not None and not isinstance(profile, NativeBatchWidthProfile):
            raise TypeError("native_batch_width_profile() must return NativeBatchWidthProfile or None")
        width_plan = plan_batch_width_partition(
            len(ordered),
            profile=profile,
            positions=positions,
        )
        self._last_width_plan = width_plan.to_json_dict()
        if width_plan.blockers:
            for blocker in width_plan.blockers:
                self._fallback_reasons[str(blocker)] += len(ordered)
        self._clear_session_sampler()
        if len(ordered) == 1 and self._try_greedy_graph(ordered[0], positions[0]):
            return
        execution = execute_paro_decode_groups(
            self._session,
            [int(row.generated_steps[-1].token_id) for row in ordered],
            positions=positions,
            slots=[int(row.model_slot) for row in ordered],
            groups=tuple((group.mode, group.width) for group in width_plan.groups),
        )
        if execution.native_fallback_rows:
            self._fallback_reasons["native_width_runtime_unavailable"] += execution.native_fallback_rows
        cursor = 0
        for mode, width in execution.effective_groups:
            group_rows = ordered[cursor:cursor + width]
            cursor += width
            if mode == "native":
                self._route_counts["native_group_calls"] += 1
                self._route_counts["native_rows"] += width
                for row in group_rows:
                    row.native_decode_steps += 1
                    row.last_execution_path = "paro_resident_native_width_decode"
            else:
                self._route_counts["serial_row_calls"] += width
                for row in group_rows:
                    row.serial_decode_steps += 1
                    row.last_execution_path = "paro_resident_serial_decode"
        result_by_request: dict[int, Qwen35ParoAutoregressiveStepResult] = {}
        for row, result in zip(ordered, execution.results, strict=True):
            if result is None:
                raise RuntimeError("PARO decode group did not sample a token")
            result_by_request[row.request_id] = result
        manifest = getattr(self._session, "last_batch_decode_execution", None)
        if isinstance(manifest, Mapping):
            self._last_execution_manifest = copy.deepcopy(dict(manifest))
        for row in rows:
            self._record_step(row, result_by_request[row.request_id])

    def _step_sampled_row(self, row: _ParoResidentLoopRow) -> None:
        assert self._session is not None and row.model_slot is not None
        self._configure_sampled_row(row)
        try:
            previous = int(row.generated_steps[-1].token_id)
            position = len(row.prompt_ids) + len(row.generated_steps) - 1
            result = self._session.step_batch_serial(
                (previous,),
                positions=(position,),
                slots=(int(row.model_slot),),
                sample=True,
            )[0]
        finally:
            self._clear_session_sampler()
        if result is None:
            raise RuntimeError("PARO sampled serial row did not produce a token")
        self._route_counts["serial_row_calls"] += 1
        self._fallback_reasons["sampled_request"] += 1
        row.serial_decode_steps += 1
        row.last_execution_path = "paro_resident_sampled_serial_decode"
        self._record_step(row, result)

    def _configure_sampled_row(self, row: _ParoResidentLoopRow) -> None:
        assert self._session is not None and row.model_slot is not None
        if row.sampling_state is None:
            raise RuntimeError("sampled PARO row has no sampling state")
        configure = getattr(self._session, "configure_host_sampler_rows", None)
        if not callable(configure):
            raise NotImplementedError(
                "PARO resident sampled fallback requires per-slot host sampler state"
            )
        configure(
            row.sampling_request,
            {int(row.model_slot): row.sampling_state},
        )

    def _clear_session_sampler(self) -> None:
        session = self._session
        if session is None:
            return
        configure = getattr(session, "configure_host_sampler_rows", None)
        if callable(configure):
            configure(None, None)

    def _record_step(
        self,
        row: _ParoResidentLoopRow,
        result: Qwen35ParoAutoregressiveStepResult,
    ) -> None:
        row.generated_steps.append(result)
        if row.sampling_state is not None:
            _queue_json_object_close_if_needed(
                row.sampling_state,
                self._session.tokenizer if self._session is not None else None,
                result.token_text,
                remaining_tokens=max(
                    0,
                    int(row.request.max_tokens) - len(row.generated_steps),
                ),
            )

    def _row_finished(self, row: _ParoResidentLoopRow) -> bool:
        if len(row.generated_steps) >= max(0, int(row.request.max_tokens)):
            return True
        return _is_finished(
            self._session.tokenizer if self._session is not None else None,
            tuple(step.token_id for step in row.generated_steps),
            ignore_eos=row.sampling_request.ignore_eos,
            eos_token_id=row.request.eos_token_id,
            stop_token_ids=row.sampling_request.stop_token_ids,
            stop_token_sequences=row.sampling_request.stop_token_sequences,
        )

    def _row_finish_details(self, row: _ParoResidentLoopRow) -> FinishDetails:
        return _finish_details_for_tokens(
            self._session.tokenizer if self._session is not None else None,
            tuple(step.token_id for step in row.generated_steps),
            ignore_eos=row.sampling_request.ignore_eos,
            eos_token_id=row.request.eos_token_id,
            stop_token_ids=row.sampling_request.stop_token_ids,
            stop_token_sequences=row.sampling_request.stop_token_sequences,
            max_tokens=row.request.max_tokens,
            sampler_mode=row.sampler_plan.mode.value,
            sampling_state=row.sampling_state,
        )

    def _stream_chunk(
        self,
        row: _ParoResidentLoopRow,
        result: Qwen35ParoAutoregressiveStepResult,
        *,
        finished: bool,
    ) -> GenerationStreamChunk:
        assert self._session is not None
        return GenerationStreamChunk(
            text=result.token_text,
            token_logprobs=_stream_token_logprobs_from_step(
                self._session.tokenizer,
                result,
                row.sampling_request,
            ),
            finish_details=self._row_finish_details(row) if finished else None,
            telemetry=self._row_telemetry(row, forced_sample=result),
        )

    def _row_telemetry(
        self,
        row: _ParoResidentLoopRow,
        *,
        forced_sample: Qwen35ParoAutoregressiveStepResult | None = None,
        generated_steps: Sequence[Qwen35ParoAutoregressiveStepResult] | None = None,
    ) -> GenerationTelemetry:
        visible_steps = row.generated_steps if generated_steps is None else generated_steps
        full_vocab_logits_d2h, logits_d2h_bytes = _sampler_logits_d2h_metadata(
            row.sampler_plan,
            vocab_size=getattr(self._session, "vocab_size", None),
        )
        timing = {
            "tokenize_ms": float(row.tokenize_ms),
            "prompt_encode_ms": float(row.prompt_encode_ms),
            "render_ms": float(row.render_ms),
            "admission_prepare_ms": float(row.admission_prepare_ms),
            "request_total_ms": (time.perf_counter() - row.submitted_at) * 1000.0,
        }
        if row.mtp2_candidate_budget > 0:
            timing["specdec2_mtp2_provider_open_ms"] = float(
                row.mtp2_provider_open_ms
            )
            timing["specdec2_mtp2_prompt_prime_ms"] = float(
                row.mtp2_prompt_prime_ms
            )
            timing["specdec2_mtp2_bulk_prompt_chunks"] = int(
                row.mtp2_bulk_prompt_chunks
            )
            timing["specdec2_mtp2_bulk_prompt_rows"] = int(
                row.mtp2_bulk_prompt_rows
            )
        diagnostics: dict[str, Any] = {
            "stable_model_slot": row.model_slot,
            "last_width_plan": copy.deepcopy(self._last_width_plan),
        }
        # The same public MTP-versus-AR block the GGUF routes publish. The
        # helper returns ``None`` for a row without speculative intent, which is
        # what keeps a plain autoregressive PARO response unchanged.
        accounting = speculative_output_accounting(row)
        if accounting is not None:
            diagnostics["specdec2_mtp2"] = accounting
        return _telemetry_for_tokens(
            row.prompt_ids,
            tuple(step.token_id for step in visible_steps),
            row_index=row.row_index,
            request_id=str(row.request_id),
            sampler_mode=row.sampler_plan.mode.value,
            stop_token_sequences=row.sampling_request.stop_token_sequences,
            active_processors=row.sampler_plan.active_processors,
            sampler_fast_path_blockers=row.sampler_plan.fast_path_blockers,
            sampler_fallback_reason=row.sampler_plan.fallback_reason,
            sampling_state=row.sampling_state,
            forced_sample=forced_sample,
            full_vocab_logits_d2h=full_vocab_logits_d2h,
            logits_d2h_bytes=logits_d2h_bytes,
            execution_path=row.last_execution_path,
            native_compact_prefill=row.native_prefill,
            native_caware_decode=row.native_decode_steps > 0,
            serial_decode_fallback=(
                not row.native_greedy or row.serial_decode_steps > 0
            ),
            native_sampler_rows=False,
            timing=timing,
            diagnostics=diagnostics,
        )

    def _speculative_accounting_payload(
        self,
        row: _ParoResidentLoopRow,
    ) -> tuple[dict[str, Any], dict[str, float]]:
        """Return authoritative diagnostics without legacy timing mirrors."""

        accounting = speculative_output_accounting(row)
        if accounting is None:
            return {}, {}
        return {"specdec2_mtp2": accounting}, {}

    def _row_if_present(self, request_id: int) -> _ParoResidentLoopRow | None:
        rows = getattr(self, "_rows", None)
        if not isinstance(rows, Mapping):
            return None
        return rows.get(int(request_id))

    def decorate_autoregressive_tokens(
        self,
        generated: Sequence[Any],
    ) -> tuple[Any, ...]:
        """Refresh accounting on autoregressive chunks the loop already built.

        The engine loop attributes an autoregressive token to the decode that
        emitted it *after* that decode returned, and ``decode_batch`` snapshots
        the row's accounting while it builds the chunk. The published chunk
        would therefore report the request's state from before its own token,
        which for the first step after a committed cycle means no fallback
        position, no AR step reason, and a stale AR output count.

        The chunk is refreshed rather than rebuilt: the request ownership, the
        token id, the finish flag, the published text, the logprobs, and the
        cumulative generated ids are the decode's record of what it produced
        and stay exactly as the scheduler will publish them. Only the
        accounting block and its timing mirrors are rewritten, and a token with
        nothing new to say is returned untouched.
        """

        decorated: list[Any] = []
        for item in generated:
            request_id = getattr(item, "request_id", None)
            chunk = getattr(item, "stream_chunk", None)
            if request_id is None or chunk is None:
                # A bare ``(request_id, token_id)`` decode result, or a runner
                # chunk this route did not build: nothing to refresh.
                decorated.append(item)
                continue
            row = self._row_if_present(int(request_id))
            if row is None:
                decorated.append(item)
                continue
            diagnostics, timing = self._speculative_accounting_payload(row)
            telemetry = _telemetry_with_accounting(chunk.telemetry, diagnostics, timing)
            if telemetry is chunk.telemetry:
                decorated.append(item)
                continue
            decorated.append(replace(item, stream_chunk=replace(chunk, telemetry=telemetry)))
        return tuple(decorated)

    def prepare_speculative_stream_events(
        self,
        request_ids: Sequence[int],
    ) -> Callable[[Sequence[GeneratedTokenEvent]], tuple[GeneratedTokenEvent, ...]]:
        """Capture a committed cycle's accounting before rows can be reclaimed.

        ``record_speculative_cycle_result`` publishes a committed cycle through
        its own token chunks and may finish and reclaim a request while it does
        so; reclaim is what builds that request's response telemetry. The
        committed counters live on the row, so they are captured here, before
        publication, and merged into the scheduler's chunks afterwards. The
        scheduler keeps ownership of the per-token decode counts and the finish
        metadata, and this route only adds the accounting facts it owns.
        """

        captured: dict[int, tuple[dict[str, Any], dict[str, float]]] = {}
        for request_id in request_ids:
            row = self._row_if_present(int(request_id))
            if row is None:
                continue
            captured[int(request_id)] = self._speculative_accounting_payload(row)
        tokenizer = getattr(self._session, "tokenizer", None)
        return lambda events: self._decorate_speculative_stream_events(
            events,
            captured,
            tokenizer,
        )

    def _decorate_speculative_stream_events(
        self,
        events: Sequence[GeneratedTokenEvent],
        captured: Mapping[int, tuple[dict[str, Any], dict[str, float]]],
        tokenizer: Any,
    ) -> tuple[GeneratedTokenEvent, ...]:
        decorated: list[GeneratedTokenEvent] = []
        for event in events:
            payload = captured.get(int(event.request_id))
            chunk = event.stream_chunk
            if payload is None:
                decorated.append(event)
                continue
            diagnostics, timing = payload
            telemetry = _telemetry_with_accounting(chunk.telemetry, diagnostics, timing)
            # Canonical speculative events carry IDs but no rendered text.
            # Keep the tokenizer captured before terminal reclaim, just as we
            # keep the row's accounting snapshot.
            text = chunk.text or _decode_token_cached(tokenizer, event.token_id)
            if telemetry is chunk.telemetry and text == chunk.text:
                decorated.append(event)
                continue
            decorated.append(
                replace(event, stream_chunk=replace(chunk, text=text, telemetry=telemetry))
            )
        return tuple(decorated)

    def _output_for_row(
        self,
        row: _ParoResidentLoopRow,
        completed: CompletedRequest,
    ) -> GenerationOutput:
        assert self._session is not None
        cancelled = completed.finish_reason in {"cancel", "disconnect", "timeout"}
        visible_steps = (
            row.generated_steps[:len(completed.generated_tokens)]
            if cancelled
            else row.generated_steps
        )
        ids = tuple(int(step.token_id) for step in visible_steps)
        finish_details = completed.finish_details if cancelled else self._row_finish_details(row)
        token_logprobs = (
            tuple(_token_logprob_from_step(self._session.tokenizer, step) for step in visible_steps)
            if row.sampling_request.logprobs or int(row.sampling_request.top_logprobs) > 0
            else ()
        )
        return GenerationOutput(
            text="".join(step.token_text for step in visible_tokens(visible_steps, finish_details)),
            generated_token_ids=ids,
            token_logprobs=visible_tokens(token_logprobs, finish_details),
            finish_details=finish_details,
            telemetry=self._row_telemetry(
                row,
                forced_sample=visible_steps[-1] if visible_steps else None,
                generated_steps=visible_steps,
            ),
        )

    @staticmethod
    def _execution_metadata(row: _ParoResidentLoopRow) -> dict[str, Any]:
        return {
            "native_greedy": bool(row.native_greedy),
            "native_compact_prefill": bool(row.native_prefill),
            "native_decode_steps": int(row.native_decode_steps),
            "serial_decode_steps": int(row.serial_decode_steps),
            "serial_decode_fallback": (
                not row.native_greedy or row.serial_decode_steps > 0
            ),
            "stable_model_slot": row.model_slot,
            "specdec2_mtp2_used": bool(row.mtp2_cycles),
            "specdec2_mtp2_cycles": int(row.mtp2_cycles),
            "specdec2_mtp2_candidate_counts": list(row.mtp2_candidate_counts),
            "specdec2_mtp2_accepted_counts": list(row.mtp2_accepted_counts),
            "specdec2_mtp2_execution_routes": list(row.mtp2_execution_routes),
            "specdec2_mtp2_provider_open_ms": float(row.mtp2_provider_open_ms),
            "specdec2_mtp2_prompt_prime_ms": float(row.mtp2_prompt_prime_ms),
            "specdec2_mtp2_bulk_prompt_chunks": int(row.mtp2_bulk_prompt_chunks),
            "specdec2_mtp2_bulk_prompt_rows": int(row.mtp2_bulk_prompt_rows),
            **({"prompt_lookup": row.prompt_lookup.diagnostics()} if row.prompt_lookup is not None else {}),
            "specdec2_mtp2_candidate_device_handoffs": int(
                row.mtp2_candidate_device_handoffs
            ),
            "specdec2_mtp2_candidate_d2h_after_target": int(
                row.mtp2_candidate_d2h_after_target
            ),
            "scheduler_chunks": copy.deepcopy(row.scheduler_chunks),
        }

    def _release_model_slot(self, row: _ParoResidentLoopRow) -> None:
        slot = row.model_slot
        if slot is None:
            return
        if row.decode_graph is not None:
            row.decode_graph.close()
            row.decode_graph = None
        self._reset_session_slots((int(slot),))
        if int(slot) in self._available_model_slots:
            raise RuntimeError(f"PARO model slot {slot} was released twice")
        self._slot_zero_scrubbed = slot == 0
        self._available_model_slots.append(int(slot))
        self._available_model_slots.sort()
        row.model_slot = None

    def _reset_session_slots(self, slots: Sequence[int]) -> None:
        if self._session is None:
            return
        reset = getattr(self._session, "reset_slots", None)
        if not callable(reset):
            raise NotImplementedError(
                "PARO fixed-capacity model owner requires slot-local reset support"
            )
        slot_tuple = tuple(int(slot) for slot in slots)
        reset(slot_tuple)
        self._route_counts["slot_resets"] += len(slot_tuple)


def _per_row_sampling_params(request: GenerationRequest) -> PerRowSamplingParams:
    return PerRowSamplingParams(
        temperature=request.temperature,
        top_k=request.top_k,
        top_p=request.top_p,
        min_p=request.min_p,
        repetition_penalty=request.repetition_penalty,
        presence_penalty=request.presence_penalty,
        frequency_penalty=request.frequency_penalty,
        logit_bias=request.logit_bias,
        suppress_tokens=request.suppress_token_ids,
        min_tokens=request.min_tokens,
        eos_token_id=request.eos_token_id,
        ignore_eos=request.ignore_eos,
        seed=request.seed,
        stop_tokens=request.stop_token_ids,
        stop_token_sequences=request.stop_token_sequences,
        forced_tokens_pending=request.forced_tokens_pending,
        forced_token_reason=request.forced_token_reason,
        post_thinking_forced_tokens_pending=request.post_thinking_forced_tokens_pending,
        post_thinking_forced_token_reason=request.post_thinking_forced_token_reason,
        force_sequence_completion_token_sequences=request.force_sequence_completion_token_sequences,
        force_sequence_completion_reason=request.force_sequence_completion_reason,
        json_object_close_forcing=request.json_object_close_forcing,
        tool_call_constraint=request.tool_call_constraint,
        thinking_close_token_ids=request.thinking_close_token_ids,
        thinking_hard_token_cap=request.thinking_hard_token_cap,
        thinking_soft_close_window=request.thinking_soft_close_window,
        logprobs=request.logprobs,
        top_logprobs=request.top_logprobs,
    )


def _slot_sampler_state_clones(
    scheduler: ResidentBatchScheduler,
    request_ids: tuple[int, ...] | list[int],
    slots: tuple[int, ...] | list[int],
) -> dict[int, RowSamplingState]:
    return {
        int(slot): _clone_row_sampling_state(scheduler.sampler_state(int(request_id)))
        for request_id, slot in zip(request_ids, slots, strict=True)
    }


def _clone_row_sampling_state(state: RowSamplingState) -> RowSamplingState:
    return state.clone()


def _generation_output_from_steps(
    tokenizer: Any,
    steps: list[Qwen35ParoAutoregressiveStepResult] | tuple[Qwen35ParoAutoregressiveStepResult, ...],
    *,
    finish_details: FinishDetails,
    telemetry: GenerationTelemetry | None = None,
) -> GenerationOutput:
    tokens = tuple(_token_logprob_from_step(tokenizer, step) for step in steps)
    return GenerationOutput(
        text="".join(step.token_text for step in visible_tokens(steps, finish_details)),
        token_logprobs=visible_tokens(tokens, finish_details),
        generated_token_ids=tuple(token.token_id for token in tokens),
        finish_details=finish_details,
        telemetry=telemetry,
    )


def _batch_scheduler_token_chunks(
    request_ids: tuple[int, ...],
    prompt_rows_by_request: dict[int, list[int]],
    generated_ids: dict[int, list[int]],
    generated_texts: dict[int, list[str]],
    *,
    tokenizer: Any,
    ignore_eos: bool,
    eos_token_id: int | None = None,
    stop_token_ids: tuple[int, ...],
    stop_token_sequences: tuple[tuple[int, ...], ...],
    max_tokens: int,
    sampler_mode: str,
    execution_path: str | None,
    native_compact_prefill: bool | None,
    native_caware_decode: bool | None,
    serial_decode_fallback: bool | None,
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for request_id in request_ids:
        ids = generated_ids[request_id]
        texts = generated_texts[request_id]
        prefix: list[int] = []
        for token_index, (token_id, token_text) in enumerate(zip(ids, texts, strict=True)):
            prefix.append(int(token_id))
            final = token_index == len(ids) - 1
            chunk = GenerationStreamChunk(
                text=token_text,
                finish_details=(
                    _finish_details_for_tokens(
                        tokenizer,
                        prefix,
                        ignore_eos=ignore_eos,
                        eos_token_id=eos_token_id,
                        stop_token_ids=stop_token_ids,
                        stop_token_sequences=stop_token_sequences,
                        max_tokens=max_tokens,
                        sampler_mode=sampler_mode,
                    )
                    if final
                    else None
                ),
                telemetry=_telemetry_for_tokens(
                    prompt_rows_by_request[request_id],
                    prefix,
                    row_index=request_id,
                    request_id=str(request_id),
                    sampler_mode=sampler_mode,
                    stop_token_sequences=stop_token_sequences,
                    phase="answer",
                    execution_path=execution_path,
                    native_compact_prefill=native_compact_prefill,
                    native_caware_decode=native_caware_decode,
                    serial_decode_fallback=serial_decode_fallback,
                ),
            )
            chunks.append(_scheduler_token_chunk_payload(request_id, token_index, int(token_id), chunk))
    return chunks


def _sampled_batch_scheduler_token_chunks(
    request_ids: tuple[int, ...],
    prompt_rows_by_request: dict[int, list[int]],
    output_steps: dict[int, list[Qwen35ParoAutoregressiveStepResult]],
    sampling_state_step_snapshots: dict[int, list[RowSamplingState]],
    *,
    tokenizer: Any,
    vocab_size: Any | None,
    request: GenerationRequest,
    plans: dict[int, Any],
    execution_path: str | None,
    native_compact_prefill: bool | None,
    native_caware_decode: bool | None,
    serial_decode_fallback: bool | None,
    native_sampler_rows: bool | None,
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for request_id in request_ids:
        steps = output_steps[request_id]
        snapshots = sampling_state_step_snapshots[request_id]
        if len(snapshots) != len(steps):
            raise RuntimeError("sampled scheduler token snapshot count does not match generated steps")
        plan = plans[request_id]
        full_vocab_logits_d2h, logits_d2h_bytes = _sampler_logits_d2h_metadata(
            plan,
            vocab_size=vocab_size,
        )
        prefix: list[int] = []
        for token_index, (step, state) in enumerate(zip(steps, snapshots, strict=True)):
            prefix.append(int(step.token_id))
            final = token_index == len(steps) - 1
            phase = None if state.thinking_budget is not None else "answer"
            chunk = GenerationStreamChunk(
                text=step.token_text,
                token_logprobs=_stream_token_logprobs_from_step(tokenizer, step, request),
                finish_details=(
                    _finish_details_for_tokens(
                        tokenizer,
                        prefix,
                        ignore_eos=request.ignore_eos,
                        eos_token_id=request.eos_token_id,
                        stop_token_ids=request.stop_token_ids,
                        stop_token_sequences=request.stop_token_sequences,
                        max_tokens=request.max_tokens,
                        sampler_mode=plan.mode.value,
                        sampling_state=state,
                    )
                    if final
                    else None
                ),
                telemetry=_telemetry_for_tokens(
                    prompt_rows_by_request[request_id],
                    prefix,
                    row_index=request_id,
                    request_id=str(request_id),
                    sampler_mode=plan.mode.value,
                    stop_token_sequences=request.stop_token_sequences,
                    phase=phase,
                    active_processors=plan.active_processors,
                    sampler_fast_path_blockers=plan.fast_path_blockers,
                    sampler_fallback_reason=plan.fallback_reason,
                    sampling_state=state,
                    forced_sample=step,
                    full_vocab_logits_d2h=full_vocab_logits_d2h,
                    logits_d2h_bytes=logits_d2h_bytes,
                    execution_path=execution_path,
                    native_compact_prefill=native_compact_prefill,
                    native_caware_decode=native_caware_decode,
                    serial_decode_fallback=serial_decode_fallback,
                    native_sampler_rows=native_sampler_rows,
                ),
            )
            chunks.append(_scheduler_token_chunk_payload(request_id, token_index, int(step.token_id), chunk))
    return chunks


def _scheduler_token_chunk_payload(
    request_id: int,
    token_index: int,
    token_id: int,
    chunk: GenerationStreamChunk,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "request_id": int(request_id),
        "token_index": int(token_index),
        "token_id": int(token_id),
        "finished": chunk.finish_details is not None,
        "chunk": {
            "text": chunk.text,
        },
    }
    if chunk.token_logprobs:
        payload["chunk"]["token_logprobs"] = [
            {
                "token_id": token.token_id,
                "token_text": token.token_text,
                "logprob": token.logprob,
                "top_logprobs": [
                    {"token_id": top_id, "token_text": top_text, "logprob": top_logprob}
                    for top_id, top_text, top_logprob in token.top_logprobs
                ],
            }
            for token in chunk.token_logprobs
        ]
    if chunk.finish_details is not None:
        payload["chunk"]["finish_details"] = chunk.finish_details.to_json_dict()
    if chunk.telemetry is not None:
        payload["chunk"]["telemetry"] = chunk.telemetry.to_json_dict()
    return payload


def _stream_token_logprobs_from_step(
    tokenizer: Any,
    step: Qwen35ParoAutoregressiveStepResult,
    request: GenerationRequest,
) -> tuple[TokenLogprob, ...]:
    if not request.logprobs and int(request.top_logprobs) <= 0:
        return ()
    return (_token_logprob_from_step(tokenizer, step),)


def _token_logprob_from_step(tokenizer: Any, step: Qwen35ParoAutoregressiveStepResult) -> TokenLogprob:
    return TokenLogprob(
        token_id=step.token_id,
        token_text=step.token_text,
        logprob=step.logprob,
        top_logprobs=tuple(
            (token_id, _decode_token_cached(tokenizer, token_id), logprob)
            for token_id, logprob in step.top_logprobs
        ),
    )


def _telemetry_with_accounting(
    telemetry: GenerationTelemetry | None,
    diagnostics_extra: Mapping[str, Any],
    timing_extra: Mapping[str, float],
) -> GenerationTelemetry | None:
    """Merge accounting facts into an already-published telemetry snapshot.

    Only ``diagnostics`` and ``timing`` are rewritten. The decode state the
    scheduler counted, the finish metadata, and the usage block are the
    scheduler's record of what it published and stay exactly as they were. The
    timing scope, group width, and timing ownership the snapshot already
    carries are preserved; a snapshot that carried no timing at all takes this
    route's own convention, the one ``_telemetry_for_tokens`` applies.

    Returning the input snapshot unchanged is the signal that there was nothing
    to add, which is what keeps a plain autoregressive chunk identical.
    """

    if telemetry is None:
        return None
    diagnostics = dict(telemetry.diagnostics or {})
    timing = dict(telemetry.timing or {})
    changed = False
    for key, value in diagnostics_extra.items():
        if diagnostics.get(key) != value:
            diagnostics[key] = value
            changed = True
    for key, value in timing_extra.items():
        if timing.get(key) != value:
            timing[key] = value
            changed = True
    if not changed:
        return telemetry
    has_timing = bool(timing)
    return replace(
        telemetry,
        timing=timing if has_timing else None,
        timing_scope=telemetry.timing_scope if has_timing else None,
        group_rows=telemetry.group_rows if has_timing else None,
        timing_owner=telemetry.timing_owner if has_timing else None,
        diagnostics=diagnostics,
    )


def _telemetry_for_tokens(
    prompt_ids: list[int] | tuple[int, ...],
    generated_token_ids: list[int] | tuple[int, ...],
    *,
    row_index: int,
    sampler_mode: str,
    stop_token_sequences: tuple[tuple[int, ...], ...],
    request_id: str | None = None,
    phase: str | None = None,
    active_processors: tuple[str, ...] = (),
    sampler_fast_path_blockers: tuple[str, ...] = (),
    sampler_fallback_reason: str | None = None,
    sampling_state: RowSamplingState | None = None,
    forced_sample: Qwen35ParoAutoregressiveStepResult | None = None,
    full_vocab_logits_d2h: bool | None = None,
    logits_d2h_bytes: int | None = None,
    execution_path: str | None = None,
    native_compact_prefill: bool | None = None,
    native_caware_decode: bool | None = None,
    serial_decode_fallback: bool | None = None,
    native_sampler_rows: bool | None = None,
    timing: dict[str, float] | None = None,
    timing_scope: str | None = None,
    batch_id: str | None = None,
    group_rows: int | None = None,
    timing_owner: bool | None = None,
    diagnostics: dict[str, Any] | None = None,
) -> GenerationTelemetry:
    state_payload = _decode_state_from_sampling_state(sampling_state)
    forced_token_id, forced_token_reason, forced_tokens_remaining = _forced_token_metadata(forced_sample)
    if timing is not None and timing_scope is None:
        timing_scope = "choice"
        group_rows = 1 if group_rows is None else int(group_rows)
        timing_owner = True if timing_owner is None else bool(timing_owner)
    return GenerationTelemetry.from_decode_counts(
        request_id=request_id,
        row_index=row_index,
        prompt_tokens=len(prompt_ids),
        generated_tokens=len(generated_token_ids),
        phase=phase or state_payload.get("phase", "done"),
        reasoning_tokens=int(state_payload.get("reasoning_tokens", 0)),
        answer_tokens=int(state_payload.get("answer_tokens", 0)),
        forced_tokens_pending=tuple(state_payload.get("forced_tokens_pending", ())),
        forced_token_id=forced_token_id,
        forced_token_reason=forced_token_reason,
        forced_tokens_remaining=forced_tokens_remaining,
        post_thinking_forced_tokens_pending=tuple(state_payload.get("post_thinking_forced_tokens_pending", ())),
        post_thinking_forced_token_reason=state_payload.get("post_thinking_forced_token_reason"),
        force_sequence_completion_token_sequences=tuple(
            tuple(sequence) for sequence in state_payload.get("force_sequence_completion_token_sequences", ())
        ),
        force_sequence_completion_reason=state_payload.get("force_sequence_completion_reason"),
        budget_pressure=state_payload.get("budget_pressure"),
        sampler_mode=sampler_mode,
        stop_suffix_state=_stop_suffix_state(generated_token_ids, stop_token_sequences),
        active_processors=active_processors,
        sampler_fast_path_blockers=sampler_fast_path_blockers,
        sampler_fallback_reason=sampler_fallback_reason,
        full_vocab_logits_d2h=full_vocab_logits_d2h,
        logits_d2h_bytes=logits_d2h_bytes,
        execution_path=execution_path,
        native_compact_prefill=native_compact_prefill,
        native_caware_decode=native_caware_decode,
        serial_decode_fallback=serial_decode_fallback,
        native_sampler_rows=native_sampler_rows,
        timing=timing,
        timing_scope=timing_scope,
        batch_id=batch_id,
        group_rows=group_rows,
        timing_owner=timing_owner,
        diagnostics=diagnostics,
    )


def _forced_token_metadata(
    sample: Qwen35ParoAutoregressiveStepResult | None,
) -> tuple[int | None, str | None, int | None]:
    if sample is None or not bool(getattr(sample, "forced", False)):
        return None, None, None
    return (
        int(sample.token_id),
        None if sample.forced_reason is None else str(sample.forced_reason),
        max(0, int(sample.forced_tokens_remaining)),
    )


def _sampler_logits_d2h_metadata(
    plan: Any,
    *,
    vocab_size: Any | None = None,
) -> tuple[bool | None, int | None]:
    mode = getattr(plan, "mode", None)
    if mode is SamplingMode.GPU_SAMPLE:
        return False, 0
    if mode in (SamplingMode.HOST_LOGITS_SAMPLE, SamplingMode.PROCESSED_ARGMAX):
        try:
            size = int(vocab_size)
        except (TypeError, ValueError):
            return None, None
        if size > 0:
            return True, size * 4
    return None, None


def _decode_state_from_sampling_state(state: RowSamplingState | None) -> dict[str, Any]:
    if state is None:
        return {}
    payload: dict[str, Any] = {}
    if state.forced_tokens:
        payload["forced_tokens_pending"] = state.forced_tokens
    if state.post_thinking_forced_tokens_pending.pending_tokens:
        payload["post_thinking_forced_tokens_pending"] = state.post_thinking_forced_tokens_pending.pending_tokens
    if state.post_thinking_forced_token_reason is not None:
        payload["post_thinking_forced_token_reason"] = state.post_thinking_forced_token_reason
    if state.force_sequence_completion_token_sequences:
        payload["force_sequence_completion_token_sequences"] = state.force_sequence_completion_token_sequences
    if state.force_sequence_completion_reason is not None:
        payload["force_sequence_completion_reason"] = state.force_sequence_completion_reason
    budget = state.thinking_budget
    if budget is None:
        return payload
    payload["phase"] = str(budget.phase)
    payload["reasoning_tokens"] = int(budget.reasoning_tokens)
    payload["answer_tokens"] = int(budget.answer_tokens)
    forced_reason = getattr(budget.forced_tokens, "reason", None)
    pressure = "hard_close" if forced_reason == "thinking_hard_close" else budget.budget_pressure
    if pressure is not None:
        payload["budget_pressure"] = str(pressure)
    return payload


def _stop_suffix_state(
    generated_token_ids: list[int] | tuple[int, ...],
    stop_token_sequences: tuple[tuple[int, ...], ...],
) -> dict[str, Any] | None:
    payload = token_sequence_state_for_tokens(generated_token_ids, stop_token_sequences).to_json_dict()
    return payload or None


def _configure_sampled_session(
    session: Any,
    request: GenerationRequest | None,
    state: RowSamplingState | None,
    *,
    plan,
) -> None:
    if plan.mode is SamplingMode.GPU_SAMPLE:
        _configure_native_sampler(session, request, state)
    else:
        _configure_host_sampler(session, request, state)


def _configure_native_sampler(
    session: Any,
    request: GenerationRequest | None,
    state: RowSamplingState | None,
) -> None:
    configure = getattr(session, "configure_native_sampler", None)
    if not callable(configure):
        if request is None and state is None:
            return
        raise NotImplementedError(
            "Qwen3.5/PARO native GPU sampling requires resident sampler support"
        )
    configure(request, state)


def _configure_host_sampler(
    session: Any,
    request: GenerationRequest | None,
    state: RowSamplingState | None,
) -> None:
    configure = getattr(session, "configure_host_sampler", None)
    if not callable(configure):
        if request is None and state is None:
            return
        raise NotImplementedError(
            "Qwen3.5/PARO host-logits sampling requires resident sampler support"
        )
    configure(request, state)


def _native_gpu_sampler_route_available(*, prompt_count: int) -> bool:
    return int(prompt_count) == 1 and _native_gpu_sampler_requested()


def _native_gpu_sampler_requested() -> bool:
    return _env_flag("HIPENGINE_QWEN35_NATIVE_SAMPLER", default=True)


def _prefill_prompt(session: Any, token_ids: tuple[int, ...] | list[int], *, sample: bool) -> Any:
    """Prefill a prompt, using exact c1 steps below the native conv width."""

    tokens = tuple(int(token_id) for token_id in token_ids)
    if not tokens:
        raise ValueError("prompt produced no tokens")
    min_native_tokens = max(
        1,
        int(getattr(getattr(session, "config", None), "linear_conv_kernel_dim", 1) or 1),
    )
    if len(tokens) >= min_native_tokens:
        return session.prefill_native(tokens, sample=sample)

    result = None
    final_position = len(tokens) - 1
    for position, token_id in enumerate(tokens):
        result = session.step(
            token_id,
            position=position,
            sample=bool(sample and position == final_position),
        )
    if hasattr(session, "last_prefill_execution"):
        session.last_prefill_execution = {
            "path": "short_prompt_serial_c1",
            "tokens": len(tokens),
            "full_native": False,
            "native_min_tokens": min_native_tokens,
        }
    return result


def _session_capacity_for(required_sequence_length: int) -> int:
    """Return a reusable session capacity for a request.

    Chat prompts grow after every turn, so allocating exactly the current
    prompt+decode length forces resident weights/KV buffers to be torn down and
    rebuilt on each request.  Keep a modest floor and bucket growth to preserve
    the resident session across normal local chat turns while still allowing
    larger explicit contexts to expand on demand.
    """

    required = int(required_sequence_length)
    if required <= 0:
        raise ValueError("required_sequence_length must be positive")
    floor = max(1, _env_int("HIPENGINE_SESSION_MIN_TOKENS", 4096))
    bucket = max(1, _env_int("HIPENGINE_SESSION_BUCKET_TOKENS", 1024))
    capacity = max(required, floor)
    return ((capacity + bucket - 1) // bucket) * bucket


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return bool(default)
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _native_batch_width_profile_for_runner(
    runner: Qwen35ParoNextTokenRunner,
    kv_policy: Any,
    *,
    max_native_width: int | None = None,
) -> NativeBatchWidthProfile | None:
    retained_defaults = bool(
        backend_package_capability(
            runner.backend,
            "PARO_RETAINED_BATCH_DEFAULTS",
            False,
        )
    )
    native_decode_default = bool(
        backend_package_capability(
            runner.backend,
            "PARO_NATIVE_BATCH_DECODE_DEFAULT",
            False,
        )
    )
    if not _env_flag(
        "HIPENGINE_QWEN35_RETAINED_BATCH_DEFAULTS",
        default=retained_defaults,
    ) or not _env_flag(
        "HIPENGINE_QWEN35_EXPERIMENTAL_NATIVE_BATCH_DECODE",
        default=native_decode_default,
    ):
        return None
    artifact = os.environ.get(QWEN35_PARO_NATIVE_BATCH_WIDTH_PROFILE_ENV)
    artifact_is_explicit = bool(artifact and artifact.strip())
    if not artifact_is_explicit:
        artifact = DEFAULT_QWEN35_PARO_NATIVE_BATCH_WIDTH_PROFILE
    loader_kwargs: dict[str, Any] = {
        "backend": runner.backend,
        "target_arch": runner.target_arch,
        "model_path": runner.model,
        "kv_dtype": kv_policy.storage_dtype.value,
        "artifact_is_explicit": artifact_is_explicit,
    }
    config = getattr(runner, "config", None)
    if config is not None:
        loader_kwargs["config_signature"] = {
            "backend": runner.backend,
            "target_arch": runner.target_arch,
            "quant": "w4_paro",
            "kv_storage": kv_policy.storage_dtype.value,
            "hidden_size": int(config.hidden_size),
            "num_hidden_layers": int(config.num_hidden_layers),
            "num_key_value_heads": int(config.num_key_value_heads),
            "head_dim": int(config.head_dim),
            "max_position_embeddings": int(
                getattr(config, "max_position_embeddings", 0) or 0
            ),
            "layer_types": tuple(
                str(value) for value in getattr(config, "layer_types", ())
            ),
        }
    if max_native_width is not None:
        max_width = int(max_native_width)
        row_chunk_widths = tuple(
            width
            for width in range(2, max_width + 1)
            if _automatic_full_attention_row_chunk_size(width, backend=runner.backend) > 0
        )
        native_widths, exact_widths = native_batch_width_domain(
            max_width,
            row_chunk_widths=row_chunk_widths,
        )
        loader_kwargs.update(
            {
                "native_widths": native_widths,
                "exact_widths": exact_widths,
                "max_native_width": max_width,
            }
        )
    return load_qwen35_paro_native_batch_width_profile(
        artifact.strip(),
        **loader_kwargs,
    )


def _relabel_isolated_group_output(
    output: GenerationOutput,
    *,
    row_index: int,
    group_index: int,
    group_width: int,
    parent_path: str,
    native_compact_prefill: bool | None = None,
    native_caware_decode: bool | None = None,
    serial_decode_fallback: bool | None = None,
    native_sampler_rows: bool | None = None,
) -> GenerationOutput:
    telemetry = _relabel_isolated_group_telemetry(
        output.telemetry,
        row_index=row_index,
        group_index=group_index,
        group_width=group_width,
        parent_path=parent_path,
        native_compact_prefill=native_compact_prefill,
        native_caware_decode=native_caware_decode,
        serial_decode_fallback=serial_decode_fallback,
        native_sampler_rows=native_sampler_rows,
    )
    if telemetry is None:
        return output
    return replace(output, telemetry=telemetry)


def _relabel_isolated_group_telemetry(
    telemetry: GenerationTelemetry | None,
    *,
    row_index: int,
    group_index: int,
    group_width: int,
    parent_path: str,
    native_compact_prefill: bool | None = None,
    native_caware_decode: bool | None = None,
    serial_decode_fallback: bool | None = None,
    native_sampler_rows: bool | None = None,
) -> GenerationTelemetry | None:
    if telemetry is None:
        return None
    decode_updates: dict[str, Any] = {
        "request_id": str(row_index),
        "row_index": row_index,
        "execution_path": parent_path,
    }
    for name, value in (
        ("native_compact_prefill", native_compact_prefill),
        ("native_caware_decode", native_caware_decode),
        ("serial_decode_fallback", serial_decode_fallback),
        ("native_sampler_rows", native_sampler_rows),
    ):
        if value is not None:
            decode_updates[name] = value
    decode_state = replace(telemetry.decode_state, **decode_updates)
    diagnostics = dict(telemetry.diagnostics or {})
    diagnostics["isolated_width_group"] = {
        "group_index": int(group_index),
        "group_width": int(group_width),
        "timing_scope": "group",
    }
    return replace(
        telemetry,
        decode_state=decode_state,
        diagnostics=diagnostics,
    )


def _relabel_isolated_scheduler_chunks(
    chunks: Any,
    *,
    request_offset: int,
    parent_path: str,
) -> list[dict[str, Any]]:
    relabeled: list[dict[str, Any]] = []
    for source in chunks:
        chunk = copy.deepcopy(source)
        local_request_id = int(chunk["request_id"])
        request_id = int(request_offset) + local_request_id
        chunk["request_id"] = request_id
        chunk_payload = chunk.get("chunk")
        if isinstance(chunk_payload, dict):
            telemetry = chunk_payload.get("telemetry")
            if isinstance(telemetry, dict):
                decode_state = telemetry.get("decode_state")
                if isinstance(decode_state, dict):
                    decode_state["request_id"] = str(request_id)
                    decode_state["row_index"] = request_id
                    decode_state["execution_path"] = parent_path
        relabeled.append(chunk)
    return relabeled


def _is_eos(tokenizer: Any | None, token_id: int, eos_token_id: int | None = None) -> bool:
    ids = (int(eos_token_id),) if eos_token_id is not None else _tokenizer_eos_ids(tokenizer)
    return int(token_id) in ids


def _tokenizer_eos_id(tokenizer: Any | None) -> int | None:
    """Primary EOS token id; first element of :func:`_tokenizer_eos_ids`."""
    ids = _tokenizer_eos_ids(tokenizer)
    return ids[0] if ids else None


def _tokenizer_eos_ids(tokenizer: Any | None) -> tuple[int, ...]:
    """Return the model/tokenizer boundary's normalized EOS metadata."""
    return normalize_token_ids(getattr(tokenizer, "eos_token_id", None))


def _request_with_tokenizer_eos(
    request: GenerationRequest,
    tokenizer: Any | None,
) -> GenerationRequest:
    if request.eos_token_id is not None:
        return request
    eos_token_id = _tokenizer_eos_id(tokenizer)
    if eos_token_id is None:
        return request
    return replace(request, eos_token_id=eos_token_id)


def _queue_json_object_close_if_needed(
    state: RowSamplingState,
    tokenizer: Any | None,
    token_text: str,
    *,
    remaining_tokens: int,
) -> None:
    state.observe_text_for_json_object_close(
        token_text,
        remaining_tokens=remaining_tokens,
        encode_text=lambda text: _tokenize_constraint_text(tokenizer, text),
    )


def _tokenize_constraint_text(tokenizer: Any | None, text: str) -> tuple[int, ...]:
    if tokenizer is None:
        return ()
    encode = getattr(tokenizer, "encode", None)
    if callable(encode):
        try:
            token_ids = tuple(int(token) for token in encode(str(text)))
        except Exception:
            token_ids = ()
        if token_ids:
            return token_ids
    token_to_id = getattr(tokenizer, "token_to_id", None)
    whole = _lookup_token_id(token_to_id, str(text))
    if whole is not None:
        return (whole,)
    pieces: list[int] = []
    for char in str(text):
        token_id = _lookup_token_id(token_to_id, char)
        if token_id is None:
            return ()
        pieces.append(token_id)
    return tuple(pieces)


def _lookup_token_id(token_to_id: Any, token: str) -> int | None:
    try:
        value = token_to_id(token) if callable(token_to_id) else token_to_id.get(token)
    except Exception:
        return None
    return None if value is None else int(value)


def _is_finished(
    tokenizer: Any | None,
    generated_token_ids: list[int] | tuple[int, ...],
    *,
    ignore_eos: bool,
    eos_token_id: int | None = None,
    stop_token_ids: tuple[int, ...],
    stop_token_sequences: tuple[tuple[int, ...], ...],
) -> bool:
    return _stop_reason(tokenizer, generated_token_ids, ignore_eos, eos_token_id, stop_token_ids, stop_token_sequences) is not None


def _stop_reason(tokenizer, tokens, ignore_eos, eos_token_id, stop_token_ids, stop_token_sequences):
    last = int(tokens[-1]) if tokens else -1
    return stop_reason(tokens, end_ids=(last,) if _is_eos(tokenizer, last, eos_token_id) else (),
                       stop_token_ids=stop_token_ids, stop_token_sequences=stop_token_sequences, ignore_eos=ignore_eos)


def _finish_details_for_tokens(
    tokenizer: Any | None,
    generated_token_ids: list[int] | tuple[int, ...],
    *,
    ignore_eos: bool,
    eos_token_id: int | None = None,
    stop_token_ids: tuple[int, ...],
    stop_token_sequences: tuple[tuple[int, ...], ...],
    max_tokens: int,
    sampler_mode: str,
    sampling_state: RowSamplingState | None = None,
) -> FinishDetails:
    reason, hidden = _stop_reason(
        tokenizer, generated_token_ids, ignore_eos, eos_token_id, stop_token_ids, stop_token_sequences) or ("", ())
    if reason:
        details = FinishDetails(reason=reason, eos_token_id=hidden[0] if reason == "eos" else None,
                                stop_sequence=hidden if reason == "stop" else (), sampler_mode=sampler_mode)
    elif len(generated_token_ids) >= max(0, int(max_tokens)):
        details = FinishDetails(reason="length", length_limit=max_tokens, sampler_mode=sampler_mode)
    else:
        details = FinishDetails(reason="stop", sampler_mode=sampler_mode)
    return finish_details_with_sampling_state(details, sampling_state)


def _matched_stop_sequence(
    generated_token_ids: list[int] | tuple[int, ...],
    stop_token_sequences: tuple[tuple[int, ...], ...],
) -> tuple[int, ...]:
    return token_sequence_state_for_tokens(generated_token_ids, stop_token_sequences).matched_sequence


def make_qwen35_paro_one_token_generator(
    *,
    model_path: str | Path,
    weight_index: WeightIndex,
    model_plugin: Any,
) -> Qwen35ParoOneTokenGenerator:
    return Qwen35ParoOneTokenGenerator(
        model_path=model_path,
        weight_index=weight_index,
        model_plugin=model_plugin,
        backend="hip_gfx1100",
    )


def make_qwen35_paro_one_token_generator_gfx1151(
    *,
    model_path: str | Path,
    weight_index: WeightIndex,
    model_plugin: Any,
) -> Qwen35ParoOneTokenGenerator:
    return Qwen35ParoOneTokenGenerator(
        model_path=model_path,
        weight_index=weight_index,
        model_plugin=model_plugin,
        backend="hip_gfx1151",
    )


register_text_generator(
    model="qwen3_5_moe_paro",
    backend="hip_gfx1100",
    quant="w4_paro",
    factory=make_qwen35_paro_one_token_generator,
)
register_text_generator(
    model="qwen3_5_moe_paro",
    backend="hip_gfx1151",
    quant="w4_paro",
    factory=make_qwen35_paro_one_token_generator_gfx1151,
)
