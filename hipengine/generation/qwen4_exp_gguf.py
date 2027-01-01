"""Strict Qwen3.8-Flash-Next qwen4exp GGUF text-generation plugin."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field, replace
from functools import cached_property, partial
from pathlib import Path
import threading
import time
from typing import Any, Sequence

import numpy as np

from hipengine.chat.qwen4_exp import GeneratedTextStream, decode_generated_text
from hipengine.dispatch import RequestState, SlotMove, WorkItem
from hipengine.generation.batch_scheduler import CompletedRequest, GeneratedToken
from hipengine.generation.deadline import raise_if_generation_deadline_expired
from hipengine.generation.finish import answer_end, finish_details_with_sampling_state, visible_tokens
from hipengine.generation.sampling import (
    RowSamplingState, SamplingMode, plan_sampler, row_sampling_state,
    select_listed_token, select_token, supports_native_gpu_sampling,
)
from hipengine.generation.qwen4_exp_serving_mixed import Qwen4ExpServingMixed
from hipengine.generation.qwen4_exp_serving_mtp import Qwen4ExpServingMTP, _RequestRetired
from hipengine.generation.prefix_cohort import (
    MIN_COHORT_PREFIX_TOKENS,
    cohort_prefix_target,
    longest_common_prefix,
)
from hipengine.generation.qwen4_exp_serving_prefix import Qwen4ExpServingPrefix
from hipengine.generation.qwen4_exp_ar_batch import (
    CHECK_ROWS,
    QWEN4_EXP_DEFAULT_REQUEST_CAPACITY,
    QWEN4_EXP_MAX_BATCH_ROWS,
    QWEN4_EXP_STAGING_RUNNERS,
    Qwen4ExpARBatchOwner,
    batch_slot_positions,
    make_qwen4_exp_ar_batch_runner,
)
from hipengine.generation.qwen4_exp_request_drafts import RequestDrafts
from hipengine.generation.prompt_images import (
    ImageRows, PromptImage, PromptImages, PromptVideo, RecentImages, prompt_images,
)
from hipengine.generation.logprobs import token_bytes_for_id
from hipengine.generation.row_scores import RowScores, draw_temperatures
from hipengine.generation.registry import (
    DecodeState,
    FinishDetails,
    GenerationOutput,
    GenerationRequest,
    GenerationStreamChunk,
    GenerationTelemetry,
    PreparedPromptInput,
    TokenLogprob,
    register_text_generator,
)
from hipengine.kernels.backends import backend_package_capability
from hipengine.loading.gguf import GGUFReader, discover_gguf_files
from hipengine.loading.qwen4_exp_gguf import build_qwen4_exp_gguf_tensor_map
from hipengine.loading.qwen4_exp_materialize import (
    materialize_qwen4_exp_weights,
    plan_qwen4_exp_residency,
)
from hipengine.models.qwen4_exp import QWEN4_35B_A3B_UD_Q4_K_XL
from hipengine.runtime.qwen4_exp_batch_check import check_kernels
from hipengine.runtime.qwen4_exp_runner import Qwen4ExpGGUFResidentModelRunner
from hipengine.speculative.draft_policy import DraftPace
from hipengine.tokenization.gguf import Qwen4ExpGGUFTokenizer


def _qwen4_exp_compact_prefill_kwargs() -> dict[str, bool]:
    return {"capture_logits": False, "capture_target_hidden": False}


def _qwen4_exp_compact_step_kwargs() -> dict[str, bool]:
    return {
        "capture_logits": False,
        "capture_target_hidden": False,
        "token_id_resident": True,
    }


def _sampling_state(request, prompt_ids, row_index=0):
    if not plan_sampler(request).uses_host_logits and request.grammar is None:
        return None
    return row_sampling_state(request, prompt_ids, row_index=row_index)


def _native_sampler_eligible(request, grammar, sampling_state, *, resolved_plain=False) -> bool:
    """Whether an ordinary stochastic row can select on the native GPU sampler."""
    if grammar is not None or sampling_state is None:
        return False
    if not resolved_plain and (
        bool(getattr(request, "speculative_mtp", False))
        or bool(getattr(request, "speculative_mtp_automatic", False))
    ):
        return False
    if float(getattr(request, "temperature", 0.0)) <= 0.0:
        return False
    if getattr(sampling_state, "has_token_text_constraint", False):
        return False
    if getattr(sampling_state, "has_forced_tokens", False):
        return False
    if bool(getattr(request, "forced_tokens_pending", ())):
        return False
    if bool(getattr(request, "post_thinking_forced_tokens_pending", ())):
        return False
    if tuple(getattr(request, "force_sequence_completion_token_sequences", ()) or ()):
        return False
    return bool(supports_native_gpu_sampling(request))


def _native_sampler_params(request, tokenizer):
    if getattr(request, "eos_token_id", None) is not None:
        return request
    eos = getattr(tokenizer, "eos_token_id", None)
    if eos is None:
        return request
    return replace(request, eos_token_id=int(eos))


def _native_grammar_eligible(request, grammar, sampling_state, *, resolved_plain=False) -> bool:
    """Whether a grammar row can select on GPU without full-logits readback."""
    if grammar is None or sampling_state is None:
        return False
    if not resolved_plain and (
        bool(getattr(request, "speculative_mtp", False))
        or bool(getattr(request, "speculative_mtp_automatic", False))
    ):
        return False
    if getattr(sampling_state, "has_token_text_constraint", False):
        return False
    if getattr(sampling_state, "has_forced_tokens", False):
        return False
    if bool(getattr(request, "forced_tokens_pending", ())):
        return False
    if bool(getattr(request, "post_thinking_forced_tokens_pending", ())):
        return False
    if tuple(getattr(request, "force_sequence_completion_token_sequences", ()) or ()):
        return False
    from hipengine.generation.sampling import (
        normalize_logit_bias_pairs,
        supports_native_gpu_sampling,
        thinking_budget_active,
    )
    if thinking_budget_active(request):
        return False
    if float(getattr(request, "temperature", 0.0)) > 0.0:
        return bool(supports_native_gpu_sampling(request))
    # Greedy native grammar selection applies only the grammar mask + argmax.
    if bool(getattr(request, "logprobs", False)) or int(
        getattr(request, "top_logprobs", 0) or 0
    ) > 0:
        return False
    if normalize_logit_bias_pairs(getattr(request, "logit_bias", None)):
        return False
    if tuple(int(token) for token in (getattr(request, "suppress_token_ids", ()) or ())):
        return False
    if int(getattr(request, "min_tokens", 0) or 0) > 0:
        return False
    if float(getattr(request, "repetition_penalty", 1.0)) != 1.0:
        return False
    if float(getattr(request, "presence_penalty", 0.0)) != 0.0:
        return False
    if float(getattr(request, "frequency_penalty", 0.0)) != 0.0:
        return False
    return True


def _sampling_mode(request, grammar=None, native_grammar=False, native_sampler=False):
    if grammar is not None:
        if request.temperature == 0:
            return "grammar_gpu_greedy" if native_grammar else "grammar_greedy"
        return "grammar_gpu_sample" if native_grammar else "grammar_host_logits_sample"
    if native_sampler:
        return plan_sampler(request, native_gpu_available=True).mode.value
    mode = plan_sampler(request).mode
    return "greedy" if mode is SamplingMode.GREEDY_FAST else mode.value


def _validate_row_seeds(request):
    if request.row_seeds and len(request.row_seeds) != len(request.prompts):
        raise ValueError("row_seeds must have one entry per prompt")


def _token_finish(request, ids, grammar, default_eos):
    ids = tuple(ids)
    eos = default_eos if request.eos_token_id is None else request.eos_token_id
    if grammar is not None and grammar.done:
        is_eos = bool(ids and ids[-1] == eos)
        return FinishDetails(reason="eos" if is_eos else "stop",
                             eos_token_id=eos if is_eos else None,
                             sampler_mode="grammar_greedy")
    return answer_end(request, ids, eos, sampler_mode="greedy")


class Qwen4ExpGGUFTextGenerator:
    """Flash-Next text generation with request-owned host sampling controls."""

    def __init__(
        self,
        *,
        model_path: str | Path,
        weight_index: object,
        model_plugin: object,
        backend: str = "hip_gfx1151",
        tokenizer: Any | None = None,
        runner: Any | None = None,
        max_sequence_length: int | None = None,
        resident_capacity: int | None = None,
        prefill_chunk_size: int | None = 512,
        vision_model_path: str | Path | None = None,
        moe_graph_enabled: bool | None = None,
        kv_storage: str | None = None,
        draft_model: str | Path | None = None,
        draft_required: bool = False,
    ) -> None:
        self.model_path = Path(model_path)
        self.weight_index = weight_index
        self.model_plugin = model_plugin
        self.backend = str(backend)
        # Explicit control for harnesses that must pin the captured or eager c1
        # MoE profile; ``None`` leaves the backend package's capability to
        # decide. Every resident runner this generator constructs (its own and
        # each c2 pool row) inherits it.
        self.moe_graph_enabled = moe_graph_enabled
        self._configured_resident_capacity = (
            QWEN4_EXP_DEFAULT_REQUEST_CAPACITY
            if resident_capacity is None else int(resident_capacity)
        )
        maximum = QWEN4_EXP_MAX_BATCH_ROWS
        if not 1 <= self._configured_resident_capacity <= maximum:
            raise ValueError(
                "Qwen4Exp active request count must be within "
                f"1..{maximum} (the indexed batch decode kernels take at most "
                f"{maximum} rows)"
            )
        self._set_resident_capacity(self._configured_resident_capacity)
        self.context_admission = None
        self.kv_storage = "bf16" if kv_storage in (None, "auto") else str(kv_storage)
        # Why this load has no room for a drafter that nobody asked for.
        self._draft_decline_reason = None
        # The chunk the admission was actually computed for. `None` means the
        # caller supplied a resident runner, so no admission ran and the binder
        # keeps its own default.
        self.admitted_prefill_chunk_size = None
        self._resident = None
        self._vision_resident = None
        self._vision_runner = None
        self._vision_readers = ()
        self._vision_plan = None
        self._recent_images = RecentImages()
        self._speculative_provider = None
        self._resident_model_runner = None
        # The execution-profile binder republishes these after construction; an
        # unbound generator keeps the parent route, and every c1 runner cloned
        # from it inherits the published decisions.
        self.dense_f16_pair_enabled = False
        self.dense_f16_gemm_variants = ()
        self.dense_small_n_enabled = None
        self.dense_unpack_enabled = False
        self.dense_wide_tail_variant = None
        self.dense_mmq_token64_enabled = False
        self.dense_mmq_raw_vector_enabled = False
        self.dense_mmq_vec4_enabled = False
        # The Q4 DP4A decode pair is owner state, not a process switch. ``None``
        # is the unbound/direct state, where the historical env pair remains
        # the fallback; the binder publishes the final pair here and on the
        # runner it finds.
        self.q4_dp4a_decode_enabled = None
        self.q4_dp4a_decode_layers = None
        # The production grouped-MoE prefill gate is owner state too. ``None``
        # is the direct/unbound state, where the historical process key remains
        # the fallback; the binder publishes the final decision here and on the
        # runner it finds.
        self.production_moe_prefill_enabled = None
        # The Q8 MMQ prefill workspace gate is owner state too. ``None`` is the
        # direct/unbound state, where the historical process key remains the
        # fallback; the binder publishes the final decision here and on the
        # runner it finds. Resource preparation stays explicit.
        self.q8_mmq_prefill_enabled = None
        self.q8_mmq_prepack_enabled = None
        self.q8_mmq_f32_planes = None
        # The f16 WMMA dense-Q8 layer scope is owner state too. ``None`` is the
        # direct/unbound state, where the historical process key remains the
        # fallback; an empty scope object means every layer.
        self.q8_wmma_layer_scope = None
        self.gguf_wmma_prefill_enabled = None
        self.qsa_flash_prefill_policy = None
        self.q8_dense_wide_policy = None
        self.raw_prefill_policy = None
        self.q8_dpp_reduction_enabled = None
        self.expert_grid_policy = None
        # QSA ordered sparse decode is request-local too; the binder
        # republishes it with the rest. The ordered-v2 leaf rides it and is
        # published independently.
        self.qsa_ordered_decode = False
        self.qsa_ordered_decode_v2 = False
        # The exact grouped Q5_1 down chain's own gate is published by every
        # plan, so an unbound generator keeps it on: a batch owner built before
        # the bind still runs the production chain.
        self.q51_exact_grouped_down = True
        # The GDN peer prefill owner's layer scope is published by the binder too
        # (request-local, not a process switch); an unbound generator carries no
        # scope, so every clone it builds keeps the serial sigmoid owners.
        self.gdn_peer_prefill_layers = None
        # The GDN columnwarp enablement gate is the plan's decision, published by
        # the binder; an unbound generator and every clone built before a bind
        # keep the serial strict owners.
        self.gdn_colwarps_prefill = False
        self.gdn_colwarps_layers = None
        # The chain's non-expertgrid fallback rung is published on too, so an
        # unbound generator keeps the out8 owner rather than the output1 base.
        self.q51_out8 = True
        self.q4_exact_grouped_gate = True
        self.q4_exact_grouped_all = True
        self.q4_out4 = True
        self.q4_bundle_prefill = False
        self.iq_grouped_prefill_enabled = False
        self.q4_pair_prefill = False
        self.q8_wave_scale_prefill = False
        self.gr_wave_scale = False
        # GR-up DPP reduction, published by the profile binder from the plan's
        # own rows>256 GR row; an unbound generator keeps the wave-scale owner
        # and its fused exact parent below it.
        self.gr_dpp_reduction = False
        self.gr_iu8_policy = None
        # The GR-up wide tile is the plan's decision, published by the binder;
        # an unbound generator keeps the fused exact parent.
        self.gr_wide = False
        self.q51_down_m1 = False
        self.q51_pair_prefill = False
        self.q51_fold128_prefill = False
        self.q51_fold_pair_prefill = False
        self.q51_register_cache = False
        self.q51_row_publish = False
        self.forkb_grouped_down = False
        self.qsa_h256_prefill_mode = "parent"
        self.q5k_row4_prefill = False
        self.selected_down_decode_pack8: frozenset[str] = frozenset()
        self.q8_down_row4_prefill = False
        self.q8_down_bundle_prefill = False
        self.q8_down_register = False
        self.q8_mapped_down = False
        # The grouped Q8_0 expert-down owner is the plan's decision, published
        # by the binder; an unbound generator keeps the unguarded WMMA parent.
        self.q8_down_variant = None
        self.q8_selected_down_enabled = None
        self.q4_iu8_prefill_enabled = None
        self.q4_iu8_layers = None
        self.q4_iu8_exact_enabled = None
        self.q51_iu8_exact_enabled = None
        self.q5k_iu8_risk_mult = None
        self.q51_iu8_risk_mult = None
        self.q5k_iu8_exact_enabled = None
        self._lock = threading.RLock()
        self._closed = False
        if tokenizer is None:
            metadata_info = getattr(weight_index, "metadata", None)
            if metadata_info is None:
                metadata_info = GGUFReader(discover_gguf_files(self.model_path)[0]).info
            else:
                metadata_info = weight_index
            tokenizer = Qwen4ExpGGUFTokenizer.from_gguf_info(metadata_info)
        self.tokenizer = tokenizer
        from hipengine.chat.qwen4_exp import Qwen4ExpToolParser,Qwen4ExpReasoningParser
        self.chat_tool_parser = Qwen4ExpToolParser()
        self.chat_reasoning_parser = Qwen4ExpReasoningParser(tokenizer)
        self._grammar_tokenizer = None
        vision_readers: tuple[GGUFReader, ...] = ()
        vision_plan = None
        if vision_model_path is not None:
            from hipengine.loading.qwen4_exp_vision_gguf import build_qwen4_exp_vision_gguf_map
            from hipengine.loading.qwen4_exp_vision_materialize import (
                QWEN4_EXP_VISION_MAX_PATCH_TOKENS,
                plan_qwen4_exp_vision_residency,
                qwen4_exp_vision_streaming_device_bytes,
            )
            vision_readers = tuple(
                GGUFReader(path) for path in discover_gguf_files(Path(vision_model_path)))
            vision_plan = plan_qwen4_exp_vision_residency(
                build_qwen4_exp_vision_gguf_map(tuple(reader.info for reader in vision_readers)))
            self._vision_readers = vision_readers
            self._vision_plan = vision_plan
        if runner is None:
            paths = discover_gguf_files(self.model_path)
            readers = tuple(GGUFReader(path) for path in paths)
            model_map = build_qwen4_exp_gguf_tensor_map(
                tuple(reader.info for reader in readers)
            )
            if vision_plan is not None and vision_plan.config.output_size != model_map.config.hidden_size:
                raise ValueError(
                    f"the vision model writes rows of {vision_plan.config.output_size} values and this text model reads "
                    f"rows of {model_map.config.hidden_size}: {vision_model_path} belongs to another model")
            # A `None` chunk means the capacity guard below chooses it, so the
            # plan is built there for the rung that wins.
            plan = (
                None if prefill_chunk_size is None
                else plan_qwen4_exp_residency(
                    model_map, staging_token_capacity=prefill_chunk_size)
            )
            from hipengine.core.hip import get_hip_runtime
            from hipengine.loading.qwen4_exp_context import resolve_qwen4_exp_context
            runtime = get_hip_runtime()
            free_bytes,total_bytes = runtime.mem_get_info()
            # Vision weights are lazy: text-only sessions materialize none of
            # them. Reserve only the smaller streaming footprint (two layer
            # slots + resident non-layer weights + encode scratch), so a
            # low-VRAM card can still admit text and later stream an image. On
            # ample-memory devices the first image selects the resident path.
            vision_reserve = (
                0 if vision_plan is None
                else min(
                    int(vision_plan.device_weight_bytes),
                    qwen4_exp_vision_streaming_device_bytes(
                        vision_plan,
                        max_patch_tokens=QWEN4_EXP_VISION_MAX_PATCH_TOKENS,
                    ),
                )
            )
            if free_bytes < vision_reserve:
                raise MemoryError("Qwen4Exp vision weights exceed available device memory")
            # The artifact's header decides its native context; a plugin may
            # only bound it.
            native_context = min(
                model_map.config.context_length,
                int(getattr(
                    model_plugin, "native_context_length", model_map.config.context_length
                )),
            )
            if prefill_chunk_size is None:
                # Capacity guard (ledger RT-1/RT-3): take the largest chunk whose
                # admission still yields the requested context, and fall back a
                # step at a time when it does not. The guard exists because the
                # workspace is CONTEXT-aware, not prompt-aware - rows are
                # min(chunk, native_context), so in a serving session the larger
                # chunk is paid at construction for every session regardless of
                # traffic, and a blanket flip is the wrong form.
                #
                # The admission below is pure arithmetic on the residency plan,
                # so the whole ladder is evaluated before any weight is
                # materialized and the fallback costs no device memory or time.
                ladder, plan_fn = _AUTO_PREFILL_CHUNK_LADDER, plan_qwen4_exp_residency
            else:
                ladder, plan_fn = (prefill_chunk_size,), lambda *_args, **_kwargs: plan
            slots = (self._configured_resident_capacity,)
            if resident_capacity is None and max_sequence_length is not None:
                # The caller named the context and not the slots, so the slots give way.
                slots += (1,)
            fits, (prefill_chunk_size, plan, admission) = _select_fit(
                _fit_candidates(kv_storage, draft_model, draft_required, slots=slots,
                                backend=self.backend),
                lambda fit: _select_prefill_chunk(
                    model_map,
                    ladder=ladder,
                    available_device_bytes=free_bytes-vision_reserve,
                    requested_context=max_sequence_length,
                    native_context_length=native_context,
                    resident_capacity=min(fit.slots, QWEN4_EXP_STAGING_RUNNERS),
                    plan_fn=plan_fn,
                    admit_fn=partial(
                        resolve_qwen4_exp_context, kv_storage=fit.kv_storage,
                        extra_device_bytes=_serving_extra_bytes(
                            model_map.config, slots=fit.slots,
                            owners=min(fit.slots, QWEN4_EXP_STAGING_RUNNERS),
                            draft_model=fit.draft_model))),
                wanted=(min(native_context, OPEN_CONTEXT_TOKENS) if max_sequence_length is None
                        else int(max_sequence_length)),
            )
            self.kv_storage = fits.kv_storage
            self._set_resident_capacity(fits.slots)
            if draft_model is not None and fits.draft_model is None:
                self._draft_decline_reason = (
                    "the drafter does not fit beside the model at "
                    f"{admission.context_tokens} tokens of context")
            self.admitted_prefill_chunk_size = int(prefill_chunk_size)
            self.context_admission = {
                "mode": "auto" if max_sequence_length is None else "explicit",
                "device_free_bytes": free_bytes,"device_total_bytes": total_bytes,
                "vision_weight_reserve_bytes": vision_reserve,
                "plan": asdict(admission),
                "kv_storage": self.kv_storage,
                "request_slots": fits.slots,
                "draft_admitted": fits.draft_model is not None,
                "scratch_policy": "runner scratch, repair queues and lazy prefill scratch per runner",
            }
            self._resident = materialize_qwen4_exp_weights(
                readers,
                plan=plan,
                backend=self.backend,
                runtime=runtime,
            )
            try:
                runner = self._new_resident_runner(
                    self._resident,
                    max_sequence_length=admission.context_tokens,
                    prefill_chunk_size=prefill_chunk_size,
                    runtime=runtime,
                )
            except Exception:
                self._resident.close()
                self._resident = None
                raise
        self.runner = runner

    def _set_resident_capacity(self, slots: int) -> None:
        """Publish the request slots on this instance only."""

        self._configured_resident_capacity = slots
        self._staging_capacity = min(slots, QWEN4_EXP_STAGING_RUNNERS)
        self.server_plain_ar_max_active_requests = slots
        self.server_plain_ar_max_active_requests_by_max_sequence_length = {1024: slots}

    def _new_resident_runner(
        self,
        resident,
        *,
        max_sequence_length: int,
        prefill_chunk_size: int,
        runtime=None,
    ):
        """Build one resident runner under this generator's explicit controls."""

        return Qwen4ExpGGUFResidentModelRunner(
            resident,
            max_sequence_length=max_sequence_length,
            prefill_chunk_size=prefill_chunk_size,
            backend=self.backend,
            runtime=runtime,
            moe_graph_enabled=self.moe_graph_enabled,
            q4_dp4a_decode_enabled=self.q4_dp4a_decode_enabled,
            q4_dp4a_decode_layers=self.q4_dp4a_decode_layers,
            production_moe_prefill_enabled=self.production_moe_prefill_enabled,
            q8_mmq_prefill_enabled=self.q8_mmq_prefill_enabled,
            q8_selected_down_enabled=self.q8_selected_down_enabled,
            q4_iu8_prefill_enabled=self.q4_iu8_prefill_enabled,
            q4_iu8_layers=self.q4_iu8_layers,
            q4_iu8_exact_enabled=self.q4_iu8_exact_enabled,
            q51_iu8_exact_enabled=self.q51_iu8_exact_enabled,
            q5k_iu8_risk_mult=self.q5k_iu8_risk_mult,
            q51_iu8_risk_mult=self.q51_iu8_risk_mult,
            q5k_iu8_exact_enabled=self.q5k_iu8_exact_enabled,
            gr_iu8_policy=self.gr_iu8_policy,
            q8_mmq_prepack_enabled=self.q8_mmq_prepack_enabled,
            q8_mmq_f32_planes=self.q8_mmq_f32_planes,
            q8_wmma_layer_scope=self.q8_wmma_layer_scope,
            gguf_wmma_prefill_enabled=self.gguf_wmma_prefill_enabled,
            qsa_flash_prefill_policy=self.qsa_flash_prefill_policy,
            q8_dense_wide_policy=self.q8_dense_wide_policy,
            raw_prefill_policy=self.raw_prefill_policy,
            q8_dpp_reduction_enabled=self.q8_dpp_reduction_enabled,
            expert_grid_policy=self.expert_grid_policy,
            kv_storage=self.kv_storage,
        )

    reads_video_frames = True
    drafts_image_prompts = True  # Checks read a request's places from its runner or its slot, as its steps do.
    server_plain_ar_max_active_requests = QWEN4_EXP_DEFAULT_REQUEST_CAPACITY
    server_plain_ar_max_active_requests_by_max_sequence_length = {
        1024: QWEN4_EXP_DEFAULT_REQUEST_CAPACITY
    }
    supports_stream_many = True
    supports_controlled_streaming = True
    chat_template_family = "qwen4exp_embedded"
    supports_grammar = True
    model_owned_tool_grammar = True
    chat_template_reasoning_effort = True

    def resolve_speculative_mtp_serving_plan(
        self,
        *,
        realized_group_rows: int,
        resident_capacity: int,
        candidate_budget: int,
        sampling_mode: str,
        kv_storage: str,
        memory_fit: bool,
        request_mode: str = "automatic",
    ):
        """Resolve the MTP serving scope from the model plugin's declarations.

        The key is mechanical request and runtime identity only. The declared
        BF16 storage is that of the drafter's own cache. The target's cache may
        hold either storage, so the one this model was loaded with resolves to
        that contract; any other keeps its value and is refused by name.
        """

        from hipengine.kernels.backends import hip_target_arch_for_backend
        from hipengine.speculative.serving import (
            SpeculativeMTPServingKey,
            resolve_speculative_mtp_serving_plan,
        )

        if self._speculative_provider is None:
            return None
        requested_kv = str(kv_storage or "auto")
        key = SpeculativeMTPServingKey(
            artifact_sha256=None,
            artifact_size_bytes=None,
            content_verified=False,
            backend=self.backend,
            target_arch=hip_target_arch_for_backend(self.backend),
            weight_quant=str(getattr(self.model_plugin, "default_quant", "") or "gguf"),
            kv_storage="bf16" if requested_kv in ("auto", self.kv_storage) else requested_kv,
            kv_layout="uniform",
            realized_group_rows=int(realized_group_rows),
            resident_capacity=int(resident_capacity),
            candidate_budget=int(candidate_budget),
            sampling_mode=str(sampling_mode),
            memory_fit=bool(memory_fit),
        )
        resolver = getattr(self.model_plugin, "resolve_speculative_mtp_serving_plan", None)
        if callable(resolver):
            return resolver(key=key, request_mode=str(request_mode))
        return resolve_speculative_mtp_serving_plan(
            (), key=key, request_mode=str(request_mode)
        )

    @property
    def engine_loop_config_defaults(self):
        # Protect-decode drains an active request before prefilling arrivals,
        # so independent HTTP requests ran back to back and never shared a
        # decode tick or the AR batch step. Fair alternation still prefilled
        # one request to completion before the next, so a short request that
        # arrived behind a long prompt waited for its whole prefill. The
        # token-budget round reads a chunk of the shortest prompt and steps
        # every decoding row in the same round; its prefill budget is this
        # runner's admitted chunk, including the per-slice limit. Also beside
        # decoding rows, as a chunk gives way between its layers.
        return {
            "prefill_decode_policy": "token_budget",
            "max_prefill_chunk_tokens": int(self.runner.prefill_chunk_size),
            "round_prefill_token_budget": int(self.runner.prefill_chunk_size),
            "round_decode_row_budget": max(32, int(self._configured_resident_capacity)),
        }

    def _grammar_session(self, request):
        if request.grammar is None:
            return None
        from hipengine.generation.grammar import GrammarSession
        return GrammarSession(self.grammar_tokenizer,request.grammar)

    @property
    def grammar_tokenizer(self):
        from hipengine.generation.grammar import make_tokenizer
        with self._lock:
            if self._grammar_tokenizer is None:
                self._grammar_tokenizer = make_tokenizer(self.tokenizer)
            return self._grammar_tokenizer

    def _controlled_token(self, result, request, grammar, sampling_state=None, token_logprobs=None):
        if sampling_state is not None:
            native_sample = getattr(result, "native_sample", None)
            if native_sample is not None:
                token_id = int(native_sample.token_id)
                if grammar is not None:
                    if not np.isfinite(native_sample.logit):
                        raise ValueError("thinking close token violates output grammar")
                    grammar.accept_token(token_id)
                if sampling_state.has_token_text_constraint:
                    raise RuntimeError("native grammar sample cannot satisfy text-keyed constraints")
                if token_logprobs is not None and (request.logprobs or request.top_logprobs):
                    if native_sample.logprob is None:
                        raise RuntimeError("native grammar sample omitted requested logprobs")
                    token_text = lambda token: self.tokenizer.decode((int(token),), skip_special=False)
                    token_logprobs.append(TokenLogprob(
                        token_id=token_id,
                        token_text=token_text(token_id),
                        logprob=float(native_sample.logprob),
                        top_logprobs=tuple(
                            (int(token), token_text(int(token)), float(logprob))
                            for token, logprob in native_sample.top_logprobs
                        ),
                        token_bytes=token_bytes_for_id(self.tokenizer, token_id),
                        top_token_bytes=tuple(
                            token_bytes_for_id(self.tokenizer, int(token))
                            for token, _logprob in native_sample.top_logprobs
                        ),
                    ))
                return token_id
            params = request if request.eos_token_id is not None else replace(
                request, eos_token_id=self.tokenizer.eos_token_id,
            )
            scores, sampled = result.logits, None
            token_text = lambda token: self.tokenizer.decode((int(token),), skip_special=False)
            if grammar is not None:
                if isinstance(scores, RowScores):
                    sampled = select_listed_token(scores.shortlist, params, sampling_state,
                                                  token_text_for_id=token_text, allows=grammar.allowed_tokens().__getitem__)
                if sampled is None:
                    scores = grammar.mask_logits(np.asarray(scores))
            if sampled is None:
                sampled = select_token(scores, params, sampling_state, token_text_for_id=token_text)
            if isinstance(result.logits, RowScores):
                result.logits.settled = True
            if grammar is not None:
                if scores is not result.logits and not np.isfinite(scores[sampled.token_id]):
                    raise ValueError("thinking close token violates output grammar")
                grammar.accept_token(sampled.token_id)
            if sampling_state.has_token_text_constraint:
                sampling_state.observe_selected_token_text(
                    token_text(sampled.token_id),
                    remaining_tokens=request.max_tokens - sampling_state.step_index,
                    encode_text=self.tokenizer.encode,
                )
            if token_logprobs is not None and (request.logprobs or request.top_logprobs):
                token_logprobs.append(TokenLogprob(
                    token_id=sampled.token_id, token_text=token_text(sampled.token_id),
                    logprob=sampled.logprob,
                    top_logprobs=tuple((token, token_text(token), lp) for token, lp in sampled.top_logprobs),
                    token_bytes=token_bytes_for_id(self.tokenizer, sampled.token_id),
                    top_token_bytes=tuple(token_bytes_for_id(self.tokenizer, token) for token, _ in sampled.top_logprobs),
                ))
            return sampled.token_id
        return int(result.token_id)

    def reasoning_control_spec(self):
        from hipengine.chat.reasoning import (
            ReasoningControlSpec,
            template_reasoning_spec,
        )
        template = getattr(self.tokenizer, "chat_template", "") or ""
        spec = template_reasoning_spec(template)
        if spec is None:
            return ReasoningControlSpec(
                native_levels=(), supports_off=True, default_enabled=True
            )
        return spec

    def render_chat_prompt(self, messages, *, tools=None, enable_thinking=None,
                           add_generation_prompt=True, reasoning_effort=None):
        from hipengine.chat.qwen4_exp import render_qwen4_exp_chat
        return render_qwen4_exp_chat(
            self.tokenizer.chat_template,messages,tools=tools,
            enable_thinking=enable_thinking,add_generation_prompt=add_generation_prompt,
            reasoning_effort=reasoning_effort)

    def _ensure_vision_runner(self):
        """Materialize the attached vision tower on the first multimodal call.

        Text-only generation never enters this path. Resident weights are kept
        when free device memory still holds at least four times the tower peak
        after loading it; otherwise the tower streams one layer at a time
        through two reusable device slots from pinned host layer buffers.
        """

        with self._lock:
            self._require_open()
            if self._vision_runner is not None:
                return self._vision_runner
            if self._vision_plan is None:
                raise NotImplementedError("Qwen4Exp vision model is not attached")
            from hipengine.loading.qwen4_exp_vision_materialize import (
                QWEN4_EXP_VISION_MAX_PATCH_TOKENS,
                materialize_qwen4_exp_vision_streaming_weights,
                materialize_qwen4_exp_vision_weights,
                qwen4_exp_vision_resident_device_bytes,
                qwen4_exp_vision_streaming_device_bytes,
            )
            from hipengine.runtime.qwen4_exp_vision import Qwen4ExpVisionRunner

            runtime = getattr(self.runner, "runtime", None)
            if runtime is None:
                from hipengine.core.hip import get_hip_runtime
                runtime = get_hip_runtime()
            resident_bytes = qwen4_exp_vision_resident_device_bytes(
                self._vision_plan,
                max_patch_tokens=QWEN4_EXP_VISION_MAX_PATCH_TOKENS,
            )
            streaming_bytes = qwen4_exp_vision_streaming_device_bytes(
                self._vision_plan,
                max_patch_tokens=QWEN4_EXP_VISION_MAX_PATCH_TOKENS,
            )
            free_bytes, _ = runtime.mem_get_info()
            # Keep the resident tower only when the device is not tight: after
            # paying for the tower and scratch, at least three more tower
            # footprints of free memory should remain for KV/experts/workspace.
            resident_margin = max(64 * 1024 * 1024, 3 * resident_bytes)
            if free_bytes >= resident_bytes + resident_margin:
                materialize = materialize_qwen4_exp_vision_weights
            else:
                if free_bytes < streaming_bytes:
                    raise MemoryError(
                        "Qwen4Exp vision needs "
                        f"{streaming_bytes / (1024 ** 2):.1f} MiB free device memory "
                        f"for host streaming ({resident_bytes / (1024 ** 2):.1f} MiB "
                        f"resident), but only {free_bytes / (1024 ** 2):.1f} MiB "
                        "is free; close other GPU sessions or use a larger device"
                    )
                materialize = materialize_qwen4_exp_vision_streaming_weights
            weights = materialize(
                self._vision_readers,
                plan=self._vision_plan,
                backend=self.backend,
                runtime=runtime,
            )
            try:
                source = self._vision_readers[0]
                runner = Qwen4ExpVisionRunner(
                    weights,
                    patch_weight0=source.tensor_data("v.patch_embd.weight"),
                    patch_weight1=source.tensor_data("v.patch_embd.weight.1"),
                    patch_bias=source.tensor_data("v.patch_embd.bias"),
                    position_embedding=source.tensor_data("v.position_embd.weight"),
                )
            except Exception:
                weights.close()
                raise
            self._vision_resident = weights
            self._vision_runner = runner
            return runner

    @property
    def supports_vision(self) -> bool:
        return self._vision_plan is not None or self._vision_runner is not None

    def expand_prompt_images(
        self, ids: Sequence[int], images: Sequence[PromptImage],
    ) -> tuple[tuple[int, ...], PromptImages]:
        """The IDs with the pad of each image or video repeated for all its tokens, and where they sit."""

        from hipengine.generation.qwen4_exp_multimodal import IMAGE_PAD, VIDEO_PAD, expand_qwen4_exp_images

        if not self.supports_vision:
            raise NotImplementedError("Qwen4Exp vision model is not attached")
        vocab = self.tokenizer.token_to_id
        return expand_qwen4_exp_images(ids, images, image_token=vocab[IMAGE_PAD], video_token=vocab[VIDEO_PAD])

    def image_prompt(self, prompt: Any, media: Any) -> PreparedPromptInput:
        """A prompt and its images. Text that is not a rendered chat becomes one user turn."""

        from hipengine.generation.qwen4_exp_multimodal import qwen4_exp_media, qwen4_exp_user_turn

        images = qwen4_exp_media(media)
        ids = getattr(prompt, "token_ids", None)
        if ids is None:
            if "<|im_start|>" not in str(prompt):
                prompt = self.render_chat_prompt(qwen4_exp_user_turn(str(prompt), images))
            ids = self.tokenize(prompt)
        ids, placed = self.expand_prompt_images(ids, images)
        return PreparedPromptInput(str(prompt), ids, media=placed)

    def count_multimodal_tokens(self, prompt: Any, image: Any) -> int:
        """Tokens of a prompt with its images and videos, from their sizes alone."""

        self._require_open()
        return len(self.image_prompt(prompt, image).token_ids)

    def _prompt_images(self, prompt: Any) -> tuple[ImageRows, np.ndarray] | tuple[None, None]:
        """What the runner's ``read_images`` takes: the prompt's image rows, and the places of its tokens."""

        placed = prompt_images(prompt)
        if placed is None:
            return None, None
        from hipengine.generation.qwen4_exp_multimodal import qwen4_exp_image_places

        def encode(image: PromptImage):
            encoding = self._ensure_vision_runner().begin(
                image.pixels, video=isinstance(image, PromptVideo), key=(image.tag, image.size))
            while left := encoding.step():
                yield left
            return encoding.features.embeddings

        rows = ImageRows(placed, encode, self.runner.config.hidden_size, self._recent_images)
        return rows, qwen4_exp_image_places(placed)

    def create_resident_model_runner(
        self, *, capacity: int | None, config: Any | None = None
    ) -> "Qwen4ExpResidentServingRunner":
        del config
        resolved = (
            self._configured_resident_capacity
            if capacity is None
            else int(capacity)
        )
        if resolved <= 0 or resolved > self._configured_resident_capacity:
            raise ValueError(
                f"Qwen4Exp resident serving capacity must be within 1..{self._configured_resident_capacity}"
            )
        with self._lock:
            current = self._resident_model_runner
            if current is not None:
                if current.capacity != resolved:
                    raise RuntimeError(
                        "Qwen4Exp resident runner capacity cannot change while live"
                    )
                return current
            current = Qwen4ExpResidentServingRunner(self, capacity=resolved)
            self._resident_model_runner = current
            return current

    def prepare(
        self, *, max_sequence_length: int | None = None,
        sampling_params: Any | None = None,
    ) -> int:
        """Report the admitted context; never change the model's QSA budget."""
        with self._lock:
            self._require_open()
            wanted = getattr(sampling_params, "kv_storage", None)
            if wanted not in (None, "auto", self.kv_storage):
                raise NotImplementedError(
                    f"this model was loaded with {self.kv_storage} K/V storage; load it with "
                    f"kv_storage={wanted!r} to use that")
            requested = self.runner.max_sequence_length if max_sequence_length is None else int(max_sequence_length)
            if not 0 < requested <= self.runner.max_sequence_length:
                raise ValueError("Qwen4Exp prepare exceeds admitted sequence capacity")
            return requested

    def prepared_context(
        self, *, max_sequence_length: int | None = None, sampling_params: Any | None = None,
    ) -> int | None:
        """What ``prepare`` answers if everything is there already, else None. For any thread."""
        resident = self._resident_model_runner
        if resident is None or not resident.prepared:
            return None
        return self.prepare(max_sequence_length=max_sequence_length, sampling_params=sampling_params)

    def prepare_request_scratch(
        self,
        *,
        max_prompt_tokens: int,
        max_new_tokens: int = 0,
        sampling_params: Any | None = None,
        max_batch_size: int = 1,
        release_after_probe: bool = True,
    ) -> dict[str, Any]:
        del sampling_params, release_after_probe
        batch = int(max_batch_size)
        required = int(max_prompt_tokens) + max(0, int(max_new_tokens) - 1)
        if batch <= 0 or batch > self.server_plain_ar_max_active_requests:
            raise NotImplementedError("Qwen4Exp serving supports at most c2")
        if required <= 0 or required > self.runner.max_sequence_length:
            raise ValueError("Qwen4Exp serving scratch exceeds sequence capacity")
        # A probe narrower than the live runner is covered by it: prepare()
        # allocates every slot at full context, so the wider pool proves the
        # narrower width too. Only a missing runner is created at probe width.
        with self._lock:
            live = self._resident_model_runner
        if live is not None and live.capacity >= batch:
            resident = live
        else:
            resident = self.create_resident_model_runner(capacity=batch)
        resident.prepare(max_sequence_length=required)
        return {
            "schema": 1,
            "backend": self.backend,
            "execution_path": "qwen4exp_request_owned_runner_pool",
            "max_batch_size": batch,
            "max_sequence_length": required,
            "released_after_probe": False,
            "decode": resident.decode_telemetry(),
        }

    def decode_telemetry(self) -> dict[str, Any]:
        """Report the resident serving decode path and its physical batch state.

        Read-only and safe to call while requests are in flight: the resident
        runner snapshots its counters under its own lock. Returns
        ``decode_path = uninitialized`` before the engine loop builds the
        resident runner, and ``unknown`` for a resident runner that does not
        report decode telemetry.
        """

        with self._lock:
            resident = self._resident_model_runner
        if resident is None:
            return {"decode_path": "uninitialized", "ar_batch": None}
        probe = getattr(resident, "decode_telemetry", None)
        if not callable(probe):
            return {"decode_path": "unknown", "ar_batch": None}
        payload = probe()
        if not isinstance(payload, dict):
            return {"decode_path": "unknown", "ar_batch": None}
        return dict(payload)

    def count_tokens(self, text: str) -> int:
        self._require_open()
        return len(self.tokenizer.encode(str(text)))

    def tokenize(self, text: str) -> tuple[int, ...]:
        self._require_open()
        return tuple(int(token) for token in self.tokenizer.encode(str(text)))

    def detokenize(
        self, token_ids: Any, *, skip_special: bool = False
    ) -> str:
        self._require_open()
        return str(
            self.tokenizer.decode(
                tuple(int(token) for token in token_ids),
                skip_special=bool(skip_special),
            )
        )

    def generate(self, request: GenerationRequest) -> list[str]:
        return [output.text for output in self.generate_detailed(request)]

    def generate_detailed(self, request: GenerationRequest) -> list[GenerationOutput]:
        self._require_open()
        _validate_row_seeds(request)
        outputs: list[GenerationOutput] = []
        for row_index, prompt in enumerate(request.prompts):
            raise_if_generation_deadline_expired(request)
            token_ids = (
                [int(token) for token in prompt]
                if not isinstance(prompt, str)
                else [int(token) for token in self.tokenizer.encode(prompt)]
            )
            if len(token_ids) + request.max_tokens > self.runner.max_sequence_length:
                raise ValueError("Qwen4Exp request exceeds admitted sequence capacity")
            grammar = self._grammar_session(request)
            sampling_state = _sampling_state(request, token_ids, row_index)
            token_logprobs: list[TokenLogprob] = []
            controlled = sampling_state is not None or grammar is not None or bool(request.suppress_token_ids or request.logit_bias)
            native_grammar = (
                _native_grammar_eligible(request, grammar, sampling_state)
                and callable(getattr(self.runner, "sample_native_with_grammar", None))
            )
            native_sampler = (
                not native_grammar
                and _native_sampler_eligible(request, grammar, sampling_state)
                and callable(getattr(self.runner, "sample_native", None))
            )
            native_params = (
                _native_sampler_params(request, self.tokenizer)
                if native_sampler else request
            )
            prefill_kwargs = _qwen4_exp_compact_prefill_kwargs()
            step_kwargs = _qwen4_exp_compact_step_kwargs()
            if controlled and not native_grammar and not native_sampler:
                prefill_kwargs["capture_logits"] = True
                step_kwargs.update(capture_logits=True,token_id_resident=False)
            elif native_grammar or native_sampler:
                prefill_kwargs["capture_logits"] = False
                step_kwargs.update(capture_logits=False, token_id_resident=False)
            images, places = self._prompt_images(prompt)
            if images is not None:
                prefill_kwargs.update(images=images, rope=places)
            result = None if request.max_tokens == 0 else self.runner.prefill(
                token_ids,
                **prefill_kwargs,
            )
            if native_grammar and result is not None:
                result = self.runner.sample_native_with_grammar(
                    request, sampling_state, grammar.compute_mask_words()
                )
            elif native_sampler and result is not None:
                result = self.runner.sample_native(native_params, sampling_state)
            raise_if_generation_deadline_expired(request)
            generated: list[int] = []
            finish = FinishDetails(reason="length", length_limit=request.max_tokens)
            for index in range(request.max_tokens):
                raise_if_generation_deadline_expired(request)
                token = self._controlled_token(result, request, grammar, sampling_state, token_logprobs)
                generated.append(token)
                finish = _token_finish(request, generated, grammar, self.tokenizer.eos_token_id)
                if finish is not None:
                    break
                if index + 1 < request.max_tokens:
                    result = self.runner.step(
                        token,
                        **step_kwargs,
                    )
                    if native_grammar:
                        result = self.runner.sample_native_with_grammar(
                            request, sampling_state, grammar.compute_mask_words()
                        )
                    elif native_sampler:
                        result = self.runner.sample_native(native_params, sampling_state)
            outputs.append(
                GenerationOutput(
                    text=decode_generated_text(self.tokenizer, visible_tokens(generated, finish)),
                    generated_token_ids=tuple(generated),
                    token_logprobs=tuple(visible_tokens(token_logprobs, finish)),
                    finish_details=finish_details_with_sampling_state(
                        replace(
                            finish,
                            sampler_mode=_sampling_mode(
                                request, grammar, native_grammar, native_sampler
                            ),
                        ),
                        sampling_state,
                    ),
                )
            )
        return outputs

    @property
    def supports_speculative(self) -> bool:
        return self._speculative_provider is not None

    @property
    def supports_speculative_mtp(self) -> bool:
        return self.supports_speculative

    @property
    def supports_speculative_grammar(self) -> bool:
        return bool(getattr(self._speculative_provider, "supports_grammar", False))

    @property
    def speculative_decline_reason(self) -> str | None:
        """Why this load or its execution profile cannot draft, or None."""
        from hipengine.runtime.qwen4_exp_runner import keeps_gdn_row_states

        if getattr(self, "_draft_decline_reason", None) is not None:
            return self._draft_decline_reason

        if keeps_gdn_row_states(self, self.backend):
            return None
        return ("the recurrent kernel of this execution profile does not keep the state after each row, "
                "so a rejected draft token cannot be taken back")

    def attach_speculative_provider(self, provider: Any) -> None:
        self._require_open()
        if self._speculative_provider is not None:
            raise RuntimeError("Qwen4Exp generator already has a speculative provider")
        self._speculative_provider = provider

    def generate_speculative_detailed(
        self, request: GenerationRequest
    ) -> list[GenerationOutput]:
        self._require_open()
        if request.grammar is not None and not self.supports_speculative_grammar:
            raise NotImplementedError("grammar-constrained speculative decoding is not supported")
        if self._speculative_provider is None:
            raise NotImplementedError("Qwen4Exp speculative provider is not attached")
        return list(self._speculative_provider.generate_detailed(request))

    def generate_speculative_mtp_detailed(
        self, request: GenerationRequest
    ) -> list[GenerationOutput]:
        return self.generate_speculative_detailed(request)

    def stream_speculative_detailed(self, request: GenerationRequest):
        self._require_open()
        if request.grammar is not None and not self.supports_speculative_grammar:
            raise NotImplementedError("grammar-constrained speculative decoding is not supported")
        if self._speculative_provider is None:
            raise NotImplementedError("Qwen4Exp speculative provider is not attached")
        yield from self._speculative_provider.stream_detailed(request)

    def stream_speculative_mtp_detailed(self, request: GenerationRequest):
        yield from self.stream_speculative_detailed(request)

    def speculative_capabilities(self) -> dict[str, Any]:
        if self._speculative_provider is None:
            return {}
        return dict(self._speculative_provider.capabilities())

    def close(self) -> None:
        if self._closed:
            return
        resident_runner = self._resident_model_runner
        if resident_runner is not None:
            self._resident_model_runner = None
            resident_runner.close()
            return
        if self._speculative_provider is not None:
            self._speculative_provider.close()
            self._speculative_provider = None
        if self._vision_runner is not None:
            self._vision_runner.close()
            self._vision_runner = None
        if self._vision_resident is not None:
            self._vision_resident.close()
            self._vision_resident = None
        self._vision_readers = ()
        self.runner.close()
        if self._resident is not None:
            self._resident.close()
            self._resident = None
        self._closed = True

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("Qwen4Exp generator is closed")


@dataclass
class _Qwen4ExpServingRow:
    request_id: int
    row_index: int
    request: GenerationRequest
    prompt_ids: tuple[int, ...]
    submitted_at: float
    prefill_started_at: float | None = None
    prefill_completed_at: float | None = None
    phase_completed_at: float | None = None
    runner: Qwen4ExpGGUFResidentModelRunner | None = None
    # The prefill runner whose cache this row's batch slot uses.
    cache_owner: Qwen4ExpGGUFResidentModelRunner | None = None
    prefill_tokens_seen: int = 0
    next_result: Any | None = None
    # Sampled when the prompt ended, with what was announced of it. The first round takes both.
    first_token: int | None = None
    announced: GeneratedToken | None = None
    generated_ids: list[int] = field(default_factory=list)
    emitted_text: str = ""
    text_stream: GeneratedTextStream | None = None
    streamed_ids: int = 0
    grammar: Any | None = None
    lifetime_request: GenerationRequest | None = None
    mtp_budget: int = 0
    # Registered budget kept for accounting after an automatic row switches to
    # plain AR; mtp_budget itself becomes 0 on the resolved execution path.
    mtp_accounting_budget: int = 0
    mtp_next_depth: int | None = None
    draft: Any | None = None
    mtp_steps: Any | None = None
    mtp_output: GenerationOutput | None = None
    previous_hidden: Any | None = None
    mtp_prefill_device_rows: int = 0
    mtp_prefill_cache_tiles: int = 0
    sampling_state: RowSamplingState | None = None
    native_sampling: bool = False
    token_logprobs: list[TokenLogprob] = field(default_factory=list)
    mixed_mtp: bool = False
    drafts: RequestDrafts | None = None  # What it drafts in shared cycles.
    drafter: str = "qwen4_exp_mtp"
    mixed_proposed: int = 0
    mixed_accepted: int = 0
    mixed_cycles: int = 0
    mixed_widths: dict[int, int] = field(default_factory=dict)
    mixed_target_rows: int = 0
    prompt_run: Any | None = None
    prefix_reused_tokens: int = 0
    prefix_restore_ms: float = 0.0
    cohort_prefix_target: int = 0
    images: ImageRows | None = None
    places: np.ndarray | None = None  # Of the prompt's tokens for the rotation, if it has images.

    @property
    def tags(self):
        """Names the images that the prompt's tokens belong to, 0 for text. None for a prompt without any."""

        return None if self.images is None else self.images.tags

    @cached_property
    def content(self) -> tuple[int, ...]:
        """The prompt's tokens as two prompts are compared: those of different images differ."""

        if self.images is None:
            return self.prompt_ids
        return tuple(token + (int(tag) << 32) for token, tag in zip(self.prompt_ids, self.tags, strict=True))

    def begin(self) -> None:
        """Clear the runner for this prompt, and say what the prompt has besides text."""

        self.runner.reset()
        if self.images is not None:
            self.runner.read_images(self.images, self.places)

    @property
    def controlled(self):
        return self.sampling_state is not None or self.grammar is not None or bool(self.request.suppress_token_ids or self.request.logit_bias)


def _inherit_lane_decisions(generator: Any, runner: Any) -> Any:
    """Give a c1 runner built after the profile bind the generator's decisions.

    The binder publishes to the generator and to the runner it already finds
    there; the serving pool clones further c1 staging runners on demand, and
    those would otherwise keep the parent route while the same lanes serve the
    request.
    """

    runner._profile_ignored_overrides = dict(
        getattr(generator, '_profile_ignored_overrides', {}))
    runner.dense_f16_gemm_variants = getattr(generator, "dense_f16_gemm_variants", ())
    runner.dense_small_n_enabled = getattr(generator, "dense_small_n_enabled", None)
    runner.dense_unpack_enabled = getattr(generator, "dense_unpack_enabled", False)
    runner.dense_wide_tail_variant = getattr(generator, "dense_wide_tail_variant", None)
    runner.dense_f16_pair_enabled = bool(
        getattr(generator, "dense_f16_pair_enabled", False))
    runner.dense_mmq_token64_enabled = bool(
        getattr(generator, "dense_mmq_token64_enabled", False))
    runner.dense_mmq_raw_vector_enabled = bool(
        getattr(generator, "dense_mmq_raw_vector_enabled", False))
    runner.dense_mmq_vec4_enabled = bool(
        getattr(generator, "dense_mmq_vec4_enabled", False))
    runner.qsa_wmma_enabled = bool(getattr(generator, "qsa_wmma_enabled", False))
    runner.qsa_prefill_head_mode = str(
        getattr(generator, "qsa_prefill_head_mode", "parent"))
    runner.qsa_h256_prefill_mode = str(
        getattr(generator, "qsa_h256_prefill_mode", "parent"))
    runner.qsa_ordered_decode = bool(
        getattr(generator, "qsa_ordered_decode", False))
    runner.qsa_ordered_decode_v2 = bool(
        getattr(generator, "qsa_ordered_decode_v2", False))
    runner.moe_decode_warp = getattr(generator, "moe_decode_warp", frozenset())
    runner.gdn_decode_rowsplit = getattr(generator, "gdn_decode_rowsplit", False)
    runner.gdn_prefill_variant = getattr(generator, "gdn_prefill_variant", None)
    runner.gdn_tile16_variant = getattr(generator, "gdn_tile16_variant", None)
    runner.router_producer_variant = getattr(
        generator, "router_producer_variant", None)
    runner.gdn_register_prefill = getattr(generator, "gdn_register_prefill", False)
    runner.gdn_peer_prefill_layers = getattr(
        generator, "gdn_peer_prefill_layers", None)
    runner.gdn_colwarps_prefill = bool(
        getattr(generator, "gdn_colwarps_prefill", False))
    runner.gdn_colwarps_layers = getattr(generator, 'gdn_colwarps_layers', None)
    runner.q51_down_m1 = bool(getattr(generator, "q51_down_m1", False))
    runner.q51_pair_prefill = bool(getattr(generator, "q51_pair_prefill", False))
    runner.q51_fold128_prefill = bool(
        getattr(generator, "q51_fold128_prefill", False))
    runner.q51_fold_pair_prefill = bool(
        getattr(generator, "q51_fold_pair_prefill", False))
    runner.q51_register_cache = bool(
        getattr(generator, "q51_register_cache", False))
    runner.q51_row_publish = bool(getattr(generator, "q51_row_publish", False))
    runner.q51_exact_grouped_down = bool(
        getattr(generator, "q51_exact_grouped_down", True))
    runner.loom_q8_enabled = getattr(generator, 'loom_q8_enabled', False)
    runner.loom_gdn_enabled = getattr(generator, 'loom_gdn_enabled', False)
    runner.routed_f16_enabled = bool(
        getattr(generator, "routed_f16_enabled", False))
    runner.routed_f16_work_queue = bool(
        getattr(generator, "routed_f16_work_queue", False))
    runner.q51_wmma_down = bool(
        getattr(generator, "q51_wmma_down", False))
    runner.q51_out8 = bool(getattr(generator, "q51_out8", True))
    runner.q4_exact_grouped_gate = bool(
        getattr(generator, "q4_exact_grouped_gate", True))
    runner.q4_exact_grouped_all = bool(
        getattr(generator, "q4_exact_grouped_all", True))
    runner.q4_out4 = bool(getattr(generator, "q4_out4", True))
    runner.q4_dp4a_decode_enabled = getattr(
        generator, "q4_dp4a_decode_enabled", None)
    runner.q4_dp4a_decode_layers = getattr(
        generator, "q4_dp4a_decode_layers", None)
    runner.production_moe_prefill_enabled = getattr(
        generator, "production_moe_prefill_enabled", None)
    runner.q8_mmq_prepack_enabled = getattr(generator, 'q8_mmq_prepack_enabled', None)
    runner.q8_mmq_f32_planes = getattr(generator, 'q8_mmq_f32_planes', None)
    runner.q8_mmq_prefill_enabled = getattr(
        generator, "q8_mmq_prefill_enabled", None)
    runner.gguf_wmma_prefill_enabled = getattr(generator, 'gguf_wmma_prefill_enabled', None)
    runner.qsa_flash_prefill_policy = getattr(generator, 'qsa_flash_prefill_policy', None)
    runner.q8_wmma_layer_scope = getattr(
        generator, "q8_wmma_layer_scope", None)
    runner.raw_prefill_policy = getattr(generator, 'raw_prefill_policy', None)
    runner.q8_dpp_reduction_enabled = getattr(generator, 'q8_dpp_reduction_enabled', None)
    runner.expert_grid_policy = getattr(generator, 'expert_grid_policy', None)
    runner.q8_dense_wide_policy = getattr(
        generator, "q8_dense_wide_policy", None)
    runner.q4_bundle_prefill = bool(getattr(generator, "q4_bundle_prefill", False))
    runner.iq_grouped_prefill_enabled = bool(getattr(generator, "iq_grouped_prefill_enabled", False))
    runner.q4_pair_prefill = bool(getattr(generator, "q4_pair_prefill", False))
    runner.q8_wave_scale_prefill = bool(getattr(generator, "q8_wave_scale_prefill", False))
    runner.verify_gr_decode_rows = bool(getattr(generator, "verify_gr_decode_rows", False))
    runner.verify_q5k_gate = bool(getattr(generator, "verify_q5k_gate", False))
    runner.gr_wave_scale = bool(getattr(generator, "gr_wave_scale", False))
    runner.gr_wide = bool(getattr(generator, "gr_wide", False))
    runner.gr_iu8_policy = getattr(generator, 'gr_iu8_policy', None)
    runner.gr_dpp_reduction = bool(
        getattr(generator, "gr_dpp_reduction", False))
    runner.q4_tile_m = getattr(generator, "q4_tile_m", None)
    runner.q4_tile_n = getattr(generator, "q4_tile_n", None)
    runner.q8_wmma_tiles = getattr(generator, "q8_wmma_tiles", None)
    runner.forkb_grouped_down = bool(
        getattr(generator, "forkb_grouped_down", False))
    runner.q5k_row4_prefill = bool(getattr(generator, "q5k_row4_prefill", False))
    runner.selected_down_decode_pack8 = getattr(generator, "selected_down_decode_pack8", frozenset())
    runner.q8_down_row4_prefill = bool(
        getattr(generator, "q8_down_row4_prefill", False))
    runner.q8_down_bundle_prefill = bool(
        getattr(generator, "q8_down_bundle_prefill", False))
    runner.q8_down_register = bool(getattr(generator, "q8_down_register", False))
    runner.q8_mapped_down = bool(getattr(generator, "q8_mapped_down", False))
    runner.q8_down_variant = getattr(generator, "q8_down_variant", None)
    runner.q8_selected_down_enabled = getattr(generator, 'q8_selected_down_enabled', None)
    runner.q4_iu8_prefill_enabled = getattr(generator, 'q4_iu8_prefill_enabled', None)
    runner.q4_iu8_layers = getattr(generator, 'q4_iu8_layers', None)
    runner.q4_iu8_planes = getattr(generator, 'q4_iu8_planes', None)
    runner.q4_iu8_risk_mult = getattr(generator, 'q4_iu8_risk_mult', None)
    runner.q5k_iu8_risk_mult = getattr(generator, 'q5k_iu8_risk_mult', None)
    runner.q51_iu8_risk_mult = getattr(generator, 'q51_iu8_risk_mult', None)
    runner.q4_iu8_exact_enabled = getattr(generator, 'q4_iu8_exact_enabled', None)
    runner.q51_iu8_exact_enabled = getattr(generator, 'q51_iu8_exact_enabled', None)
    runner.q5k_iu8_exact_enabled = getattr(generator, 'q5k_iu8_exact_enabled', None)
    return runner


class Qwen4ExpResidentServingRunner(
    Qwen4ExpServingMixed, Qwen4ExpServingMTP, Qwen4ExpServingPrefix
):
    """Request-owned c2 runner pool over one shared Qwen4Exp weight layout."""

    supports_stream_token_logprobs = True
    # A prefill chunk and the batch decode step use different owners (a
    # staging runner, the batch slots), so one token-budget round runs both.
    supports_prefill_decode_same_round = True
    supports_multiple_prefill_quanta_per_round = False

    @property
    def server_mtp_batch_max_active_requests(self) -> int | None:
        """As many requests may draft at once as there are slots, where they share their passes."""

        owner = self._ar_batch
        return self.capacity if owner is not None and owner.checks_drafts else None

    def __init__(self, generator: Qwen4ExpGGUFTextGenerator, *, capacity: int) -> None:
        self.generator = generator
        self.capacity = int(capacity)
        # c1 runners that prefill every request and keep the rows the batch
        # cannot hold (MTP rows, requests longer than a batch slot).
        self.staging_capacity = min(
            self.capacity, int(getattr(generator, "_staging_capacity", self.capacity))
        )
        self._rows: dict[int, _Qwen4ExpServingRow] = {}
        self._outputs: dict[int, GenerationOutput] = {}
        self._all_runners = [generator.runner]
        self._draft_pace = DraftPace()  # What the drafts of the last requests yielded, for new ones to start with.
        self._available = [generator.runner]
        # Full-model AR decode batch. ``_ar_batch_mode`` is pinned at the first
        # prepare() so one serving runner never mixes the c1 step path and the
        # shared N-row step path for plain AR requests.
        self._ar_batch: Qwen4ExpARBatchOwner | None = None
        self._shares_cache = False
        self._ar_batch_mode: str | None = None
        self._prefill_slices = deque(maxlen=64)
        self._mixed_pass_samples = deque(maxlen=64)
        self._closed = self._prepared = False
        self._init_mtp()
        self._init_prefix()

    @property
    def active_request_ids(self) -> tuple[int, ...]:
        return tuple(self._rows)

    def prepare(self, *, max_sequence_length: int | None = None) -> int:
        if self._closed:
            raise RuntimeError("Qwen4Exp serving runner is closed")
        required = (
            self.generator.runner.max_sequence_length
            if max_sequence_length is None
            else int(max_sequence_length)
        )
        if required <= 0 or required > self.generator.runner.max_sequence_length:
            raise ValueError("Qwen4Exp serving prepare exceeds sequence capacity")
        if self.generator._resident is None and self.staging_capacity > 1:
            raise RuntimeError("Qwen4Exp c2 requires model-owned resident weights")
        while len(self._all_runners) < self.staging_capacity:
            runner = self.generator._new_resident_runner(
                self.generator._resident,
                max_sequence_length=self.generator.runner.max_sequence_length,
                prefill_chunk_size=self.generator.runner.prefill_chunk_size,
                runtime=self.generator.runner.runtime,
            )
            _inherit_lane_decisions(self.generator, runner)
            self._all_runners.append(runner)
            self._available.append(runner)
        # MTP owners first: the batch pool is sized from what they leave.
        self._prepare_mtp()
        self._prepare_ar_batch()
        if not self._prepared:
            self._record_passes()
        self._prepared = True
        return required

    @property
    def prepared(self) -> bool:
        """Whether ``prepare`` has run. An admission runs it again, and with it whatever failed for lack of memory."""

        return self._prepared and not self._closed

    def _prepare_ar_batch(self) -> None:
        """Select and build the AR decode path exactly once.

        A build failure is not cached: the next prepare() retries and raises
        again, so a caller that ignored the first error cannot fall through to
        the c1 path with the batch still selected.
        """

        if self._ar_batch is not None or self._ar_batch_mode is not None:
            return
        if self.generator._resident is None:
            # External runners do not own the resident batch allocations.
            self._ar_batch_mode = "qwen4exp_c1_request_owned_step"
            return
        slots = self.capacity
        # A second full cache would double the largest allocation after the
        # weights, so a lone slot decodes in the cache its prompt was read into.
        storage = self._all_runners[0] if slots == 1 and len(self._all_runners) == 1 else None
        self._shares_cache = storage is not None
        positions = (
            batch_slot_positions(self.generator.runner.max_sequence_length)
            if storage is None else int(storage.max_sequence_length)
        )
        owner = Qwen4ExpARBatchOwner(
            batch_factory=lambda: make_qwen4_exp_ar_batch_runner(
                self.generator, state_slots=slots, max_positions=positions, storage=storage,
                check_rows=self._check_rows(slots),
            ),
            state_slots=slots,
            max_positions=positions,
        )
        owner.ensure()
        self._ar_batch = owner
        self._ar_batch_mode = owner.label

    def _check_rows(self, slots: int) -> int:
        """Rows of a shared check of drafts, 0 if there will be none.

        A lone slot uses them too where the backend says so. Elsewhere it drafts on the runner that read its prompt.
        """

        generator = self.generator
        if generator._speculative_provider is None or (slots == 1 and not backend_package_capability(
                generator.backend, "QWEN4_LONE_SLOT_SHARES_CHECKS", False)):
            return 0
        if check_kernels(generator.backend, generator.runner.config) is None:
            return 0
        return max(slots, min(CHECK_ROWS, int(generator.runner.prefill_chunk_size)))

    def prepare_request_scratch(
        self,
        *,
        max_prompt_tokens: int,
        max_new_tokens: int = 0,
        sampling_params: Any | None = None,
        max_batch_size: int = 1,
        release_after_probe: bool = True,
    ) -> dict[str, Any]:
        del sampling_params, release_after_probe
        batch = int(max_batch_size)
        if batch <= 0 or batch > self.capacity:
            raise NotImplementedError(
                f"Qwen4Exp resident runner owns at most {self.capacity} rows"
            )
        required = int(max_prompt_tokens) + max(0, int(max_new_tokens) - 1)
        self.prepare(max_sequence_length=required)
        return {
            "schema": 1,
            "backend": self.generator.backend,
            "execution_path": "qwen4exp_request_owned_runner_pool",
            "max_batch_size": batch,
            "max_sequence_length": required,
            "resident_runners": self.staging_capacity,
            "released_after_probe": False,
            "decode": self.decode_telemetry(),
        }

    def prompt_tokens(self, prompt: Any) -> tuple[int, ...]:
        if isinstance(prompt, str):
            values = tuple(int(token) for token in self.generator.tokenizer.encode(prompt))
        else:
            values = tuple(int(token) for token in prompt)
        if not values:
            raise ValueError("Qwen4Exp prompt tokenization produced no IDs")
        return values

    def scheduler_max_new_tokens(self, request: GenerationRequest) -> int:
        return max(1, int(request.max_tokens))

    def register_batch(
        self,
        request_ids: Sequence[int],
        request: GenerationRequest,
        *,
        prompt_rows: Sequence[Sequence[int]],
    ) -> None:
        _validate_row_seeds(request)
        ids = tuple(int(value) for value in request_ids)
        prompts = tuple(tuple(int(token) for token in row) for row in prompt_rows)
        if len(ids) != len(request.prompts) or len(prompts) != len(ids):
            raise ValueError("Qwen4Exp request IDs/prompts must align")
        now = time.perf_counter()
        for row_index, (request_id, prompt_ids) in enumerate(
            zip(ids, prompts, strict=True)
        ):
            if request_id in self._rows or request_id in self._outputs:
                raise ValueError(f"request_id {request_id} is already registered")
            required = len(prompt_ids) + max(0, int(request.max_tokens) - 1)
            if required > self.generator.runner.max_sequence_length:
                raise ValueError("Qwen4Exp native request exceeds sequence capacity")
            images, places = self.generator._prompt_images(request.prompts[row_index])
            self._rows[request_id] = _Qwen4ExpServingRow(
                request_id, row_index, request, prompt_ids, now, images=images, places=places,
                grammar=self.generator._grammar_session(request),
                sampling_state=_sampling_state(request, prompt_ids, row_index),
            )

    def reserve_admission(self, request: RequestState) -> None:
        self.prepare()
        row = self._row(request.request_id)
        if int(row.request.max_tokens) == 0:
            return
        if not self._available:
            raise RuntimeError("Qwen4Exp scheduler has no free request runner")
        row.runner = self._available.pop()
        try:
            row.begin()
            self._reserve_mtp(row)
            self._reserve_ar_batch(row)
            return self._restore_prefix(row, request)
        except BaseException:
            self._release_runner(row)
            raise

    def _row_extent(self, row) -> int:
        return len(row.prompt_ids) + max(0, int(row.request.max_tokens) - 1)

    def _batch_row(self, row) -> bool:
        """Whether ``row`` decodes in the shared batch once it is prefilled."""

        owner = self._ar_batch
        if owner is None or (row.mtp_budget and not owner.checks_drafts):
            return False
        return bool(owner.fits(self._row_extent(row)))

    def _native_sampling_available(self, row) -> bool:
        """Whether this row can select on the native GPU sampler without host logits."""

        if row.mtp_budget or row.mixed_mtp:
            return False
        if not _native_sampler_eligible(
            row.request, row.grammar, row.sampling_state, resolved_plain=True):
            return False
        if not callable(getattr(row.runner, "sample_native", None)):
            return False
        if self._batch_row(row):
            owner = self._ar_batch
            return (
                owner is not None
                and callable(getattr(owner.runner, "sample_native_row", None))
            )
        return True

    def _cohort_eligible_row(self, row) -> bool:
        return bool(
            self._prompts.mode != "off"
            and row is not None
            and int(row.request.max_tokens) > 0
            and not row.mtp_budget
            and row.draft is None
            and len(row.prompt_ids) > MIN_COHORT_PREFIX_TOKENS
        )

    def _cohort_source_pending_for(self, row) -> bool:
        prompt = row.content
        for source in tuple(self._rows.values()):
            if source.request_id == row.request_id:
                continue
            target = int(getattr(source, "cohort_prefix_target", 0))
            if target < MIN_COHORT_PREFIX_TOKENS or target >= len(prompt):
                continue
            if len(source.content) <= target:
                continue
            if prompt[:target] != source.content[:target]:
                continue
            if self._holds_prefix(row, target):
                continue
            if source.runner is not None and int(source.prefill_tokens_seen) < target:
                return True
        return False

    def _cohort_peer_targets(self, row, pending, held: set[int]):
        prompt = row.content
        if len(prompt) <= MIN_COHORT_PREFIX_TOKENS:
            return None
        best_target = 0
        candidates = []
        for request in pending:
            oid = int(request.request_id)
            if oid == int(row.request_id) or oid in held:
                continue
            other = self._rows.get(oid)
            if not self._cohort_eligible_row(other):
                continue
            candidates.append(other)
            shared = longest_common_prefix(prompt, other.content)
            target = cohort_prefix_target(
                shared,
                min_prompt_length=min(len(prompt), len(other.prompt_ids)),
            )
            # Flash-Next's wide QSA prefill route tiles at 512 rows. A
            # 256-token boundary between 256 and 511 would split a wide prompt
            # into a 256-row prefix plus a slow short tail; align page-sized
            # cohort checkpoints to the 512-row tile instead.
            if target >= 256:
                target = (target // 512) * 512
            if target > best_target:
                best_target = target
        if best_target <= 0:
            return None
        peers = {
            int(other.request_id)
            for other in candidates
            if len(other.content) > best_target
            and other.content[:best_target] == prompt[:best_target]
        }
        if not peers:
            return None
        return int(best_target), peers

    def plan_admission(self, pending, *, max_items: int):
        """Admit, in arrival order, the rows the free owners can hold now.

        Every row needs a staging runner to prefill. A batch row also needs a
        batch slot and the pool blocks its extent holds; it gives the staging
        runner back after its import. Admission stops at the first row that
        does not fit, so a large request is not starved by smaller arrivals.
        A simultaneous shared-prefix cohort admits one representative first;
        its peers stay pending until the representative checkpoints the shared
        boundary, then restore from that snapshot.
        """

        owner = self._ar_batch
        runners = len(self._available)
        drafts = len(self._available_drafts)
        slots = 0 if owner is None else owner.free_slot_count
        blocks = 0 if owner is None else owner.free_block_count
        pending_rows = tuple(pending)
        selected: list[int] = []
        held: set[int] = set()
        for request in pending_rows:
            if len(selected) >= int(max_items):
                break
            request_id = int(request.request_id)
            if request_id in held:
                continue
            row = self._rows.get(request_id)
            if row is None or int(row.request.max_tokens) == 0:
                selected.append(request_id)
                continue
            if self._cohort_eligible_row(row):
                target = int(getattr(row, "cohort_prefix_target", 0))
                if target > 0 and self._holds_prefix(row, target):
                    pass
                elif self._cohort_source_pending_for(row):
                    held.add(request_id)
                    continue
                else:
                    peer_plan = self._cohort_peer_targets(row, pending_rows, held)
                    if peer_plan is not None:
                        new_target, peer_ids = peer_plan
                        row.cohort_prefix_target = int(new_target)
                        for peer_id in peer_ids:
                            peer = self._rows.get(peer_id)
                            if peer is not None:
                                peer.cohort_prefix_target = int(new_target)
                        held.update(peer_ids)
                    elif target > 0:
                        row.cohort_prefix_target = 0
            elif int(getattr(row, "cohort_prefix_target", 0)) > 0:
                row.cohort_prefix_target = 0
            if runners <= 0:
                break
            if row.mtp_budget:
                if drafts <= 0 and not getattr(row.request, "speculative_mtp_automatic", False):
                    break
                drafts -= 1
            if self._batch_row(row) and owner.failure is None:
                # A failed owner admits the row so its reservation refuses it
                # by name.
                need = owner.blocks_for_positions(self._row_extent(row))
                if slots <= 0 or blocks < need:
                    break
                slots -= 1
                blocks -= need
            runners -= 1
            selected.append(request_id)
        return tuple(selected)

    def _reserve_ar_batch(self, row) -> None:
        if not self._batch_row(row):
            # MTP rows and requests the batch cannot hold keep their c1 runner.
            return
        self._ar_batch.reserve(row.request_id, positions=self._row_extent(row))
        row.mixed_mtp = bool(row.mtp_budget)

    def rollback_admission(self, request: RequestState) -> None:
        self._release_runner(self._row(request.request_id))

    def prefill_quantum(self, request: RequestState, cap: int) -> int:
        """Keep a resumed staging chunk intact even when the round budget changes."""
        row = self._row(request.request_id)
        limit = getattr(row.runner, "prefill_chunk_limit", None)
        planned = limit(request.remaining_prefill, cap) if callable(limit) else cap
        # A wider round can finish the suspended append and use the rest of
        # its planned slice, but must not cut through an in-flight append.
        pending = getattr(row.runner, "_pending_prefill_append", None)
        if pending is not None:
            return min(cap, max(planned, len(pending[2])))
        # What follows a boundary of the stored prompts is another piece, with a turn of its own.
        run = row.prompt_run
        return planned if run is None else max(1, run.take(row.prefill_tokens_seen, planned))

    def prefill_batch(self, work: WorkItem, *, commit: bool) -> None:
        if not commit:
            raise ValueError("Qwen4Exp native prefill requires commit=True")
        for request_id, token_row in zip(
            work.request_ids, work.token_rows, strict=True
        ):
            row = self._row(request_id)
            try:
                self._prefill_row(row, token_row)
            except _RequestRetired:
                # The engine probes request_cancel_reason and reclaims this row
                # after the bounded work item; a peer remains runnable.
                continue

    def prefill_batch_resumable(self, work, *, commit):
        """Return unfinished request ids after bounded layer work, before decode."""
        if not commit:
            raise ValueError("Qwen4Exp native prefill requires commit=True")
        incomplete = []
        for request_id, token_row in zip(work.request_ids, work.token_rows, strict=True):
            row = self._row(request_id)
            try:
                if not self._prefill_row(row, token_row, resumable=True):
                    incomplete.append(request_id)
            except _RequestRetired:
                continue
        return tuple(incomplete)

    def _prefill_row(self, row, token_row, *, resumable=False):
        self._check_request_live(row)
        chunk = tuple(int(token) for token in token_row)
        start = row.prefill_tokens_seen
        if chunk != row.prompt_ids[start : start + len(chunk)]:
            raise RuntimeError("Qwen4Exp native prefill chunk drift")
        if int(row.request.max_tokens) == 0:
            row.prefill_tokens_seen += len(chunk)
            return True
        if row.runner is None:
            raise RuntimeError("Qwen4Exp admitted row has no runner")
        if row.prefill_started_at is None:
            row.prefill_started_at = time.perf_counter()
        native_grammar = (
            not row.mtp_budget
            and _native_grammar_eligible(
                row.request, row.grammar, row.sampling_state, resolved_plain=True)
            and callable(getattr(row.runner, "sample_native_with_grammar", None))
        )
        native_sampling = (
            not native_grammar
            and self._native_sampling_available(row)
        )
        row.native_sampling = bool(native_sampling)
        prefill_kwargs = _qwen4_exp_compact_prefill_kwargs()
        if row.controlled and not native_grammar and not native_sampling:
            prefill_kwargs["capture_logits"] = True
        elif native_grammar or native_sampling:
            prefill_kwargs["capture_logits"] = False
        reads_hidden = row.draft is not None and getattr(row.draft, "reads_hidden", True)
        if row.mtp_budget:
            prefill_kwargs["capture_hidden_seeds"] = reads_hidden
            if callable(getattr(row.draft, "prime_prompt_device_chunk", None)):
                prefill_kwargs["hidden_seed_consumer"] = lambda tokens, buffer: self._consume_mtp_hidden(
                    row, tokens, buffer, stands_at=stands_at)
        pending = getattr(row.runner, "_pending_prefill_append", None)
        resume = getattr(row.runner, "prefill_append_resumable", None)
        # A suspended append owns its exact token tuple. Otherwise checkpoint
        # the shared prefix before consuming the rest of this scheduler slice.
        if pending is not None:
            pending_tokens = pending[2]
        elif row.prompt_run is None:
            pending_tokens = chunk
        else:
            pending_tokens = chunk[:row.prompt_run.take(start, len(chunk))]
        # A drafter with a window reads what it needs there: where this call ends if that state may be stored.
        stands_at = (start + len(pending_tokens) if row.prompt_run is not None and row.prompt_run.stores
                     else len(row.prompt_ids))
        rest = chunk[len(pending_tokens):]
        final_chunk = (
            not rest
            and row.prefill_tokens_seen + len(pending_tokens) == len(row.prompt_ids)
        )
        if not final_chunk and (row.controlled or reads_hidden):
            final_chunk = True
        prefill_kwargs["final_chunk"] = bool(final_chunk)
        if callable(resume) and (resumable or pending is not None):
            if chunk[:len(pending_tokens)] != pending_tokens:
                raise RuntimeError("Qwen4Exp resumed prefill chunk drift")
            result = resume(pending_tokens, **prefill_kwargs)
            while result is None and not resumable:
                result = resume(pending_tokens, **prefill_kwargs)
            if result is None:
                return False
        else:
            result = row.runner.prefill_append(pending_tokens, **prefill_kwargs)
        chunk = pending_tokens
        self._check_request_live(row)
        if row.mtp_budget:
            self._prefill_mtp(row, chunk, result)
        row.prefill_tokens_seen += len(chunk)
        # Before the AR batch import returns the staging runner to the pool.
        self._capture_prefix(row, result)
        if rest:
            return self._prefill_row(row, rest)
        if row.prefill_tokens_seen == len(row.prompt_ids):
            if row.images is not None:
                row.images.release()
            if native_grammar and row.runner is not None:
                result = row.runner.sample_native_with_grammar(
                    row.request, row.sampling_state, row.grammar.compute_mask_words()
                )
            elif native_sampling and row.runner is not None:
                result = row.runner.sample_native(
                    _native_sampler_params(row.request, self.generator.tokenizer),
                    row.sampling_state,
                )
            row.next_result = result
            self._import_ar_batch(row)
            row.prefill_completed_at = time.perf_counter()
        return True

    def _import_ar_batch(self, row) -> None:
        """Move a completed c1 prefill into the row's batch slot, once.

        The staging runner returns to the pool as soon as the copy is made, so
        it can prefill the next arrival while this row decodes in the batch.
        With a shared cache there is no copy, and the row keeps the runner.
        """

        owner = self._ar_batch
        if owner is None or not owner.owns(row.request_id):
            return
        owner.import_prefilled(row.request_id, row.runner)
        self._return_staging_runner(row)

    def _return_staging_runner(self, row) -> None:
        runner, row.runner = row.runner, None
        if getattr(runner, 'mixed_taps', None):
            runner.mixed_taps = None
        if self._shares_cache:
            row.cache_owner = runner
            return
        if runner is not None and runner in self._all_runners and runner not in self._available:
            self._available.append(runner)

    def decode_batch(
        self, work: WorkItem, *, commit: bool
    ) -> tuple[GeneratedToken, ...]:
        if not commit:
            raise ValueError("Qwen4Exp native decode requires commit=True")
        mixed = self._mixed_k0_decode(work)
        if mixed is not None:
            return mixed
        generated: list[GeneratedToken | None] = []
        # Rows whose state lives in the shared AR batch. Their next token is
        # sampled first and then stepped once for the whole row set, so
        # publication waits until that single call returns.
        batched: list[tuple[int, _Qwen4ExpServingRow, int]] = []
        pending_native_grammar: list[_Qwen4ExpServingRow] = []
        for request_id in work.request_ids:
            row = self._row(request_id)
            if self.request_cancel_reason(request_id) is not None:
                continue
            if self._ar_batch is not None and self._ar_batch.failed(request_id):
                raise RuntimeError(
                    f"Qwen4Exp request {request_id} lost its AR batch slot to a "
                    "failed step; it cannot continue on the c1 path"
                )
            if int(row.request.max_tokens) == 0:
                finish = FinishDetails(
                    reason="length", length_limit=0, sampler_mode="greedy"
                )
                generated.append(
                    GeneratedToken(
                        int(request_id), 0, finished=True,
                        stream_chunk=GenerationStreamChunk(
                            text="", finish_details=finish,
                            generated_token_ids=(),
                        ),
                    )
                )
                continue
            if row.next_result is None or (
                row.runner is None and not self._ar_batch_owns(row)
            ):
                raise RuntimeError("Qwen4Exp native row is not prefilled")
            if row.mixed_mtp:
                token = self._next_token(row)
                row.generated_ids.append(token)
                generated.append(self._published_token(row, token, self._finish(row)))
                continue
            if row.mtp_budget:
                progress, _ = self._advance_mtp(row, 0)
                if progress is None:
                    continue
                if len(progress.token_ids) != 1:
                    raise RuntimeError("Flash-Next root/K0 must emit one token")
                generated.append(
                    self._published_token(row, progress.token_ids[0], self._finish(row))
                )
                continue
            token = self._next_token(row)
            row.generated_ids.append(token)
            finish = self._finish(row)
            if finish is None and self._ar_batch_owns(row):
                # A placeholder keeps the published order equal to the work
                # item's request order; it is filled or dropped below.
                generated.append(None)
                batched.append((len(generated) - 1, row, token))
                continue
            if finish is None:
                native_grammar = (
                    not row.mtp_budget
                    and _native_grammar_eligible(
                        row.request, row.grammar, row.sampling_state, resolved_plain=True)
                    and callable(getattr(row.runner, "sample_native_with_grammar", None))
                )
                step_kwargs = _qwen4_exp_compact_step_kwargs()
                if getattr(row.next_result, "stored", False):
                    step_kwargs["token_id_resident"] = False
                native_sampling = bool(getattr(row, "native_sampling", False))
                if row.controlled:
                    if native_grammar or native_sampling:
                        step_kwargs.update(capture_logits=False, token_id_resident=False)
                    else:
                        step_kwargs.update(capture_logits=True, token_id_resident=False)
                row.next_result = row.runner.step(token, **step_kwargs)
                if self.request_cancel_reason(request_id) is not None:
                    row.generated_ids.pop()
                    continue
                if native_grammar:
                    pending_native_grammar.append(row)
                elif native_sampling:
                    row.next_result = row.runner.sample_native(
                        _native_sampler_params(row.request, self.generator.tokenizer),
                        row.sampling_state,
                    )
            generated.append(self._published_token(row, token, finish))
        if pending_native_grammar:
            from hipengine.generation.grammar import compute_grammar_mask_words

            masks = compute_grammar_mask_words(
                row.grammar for row in pending_native_grammar
            )
            for row, mask in zip(pending_native_grammar, masks, strict=True):
                if self.request_cancel_reason(row.request_id) is not None:
                    continue
                row.next_result = row.runner.sample_native_with_grammar(
                    row.request, row.sampling_state, mask
                )
        if batched:
            self._step_ar_batch([(row, token) for _, row, token in batched])
            for index, row, token in batched:
                if self.request_cancel_reason(row.request_id) is not None:
                    # The shared step advanced this slot, but the row cancelled
                    # while it ran. Publish nothing; reclaim releases the slot.
                    row.generated_ids.pop()
                    continue
                generated[index] = self._published_token(row, token, None)
        return tuple(item for item in generated if item is not None)

    def _next_token(self, row) -> int:
        token, row.first_token = row.first_token, None
        return token if token is not None else self.generator._controlled_token(
            row.next_result, row.request, row.grammar, row.sampling_state, row.token_logprobs,
        )

    def announce_first_tokens(self, request_ids) -> tuple[GeneratedToken, ...]:
        """Sample the first token of plain requests whose prompt just ended, and return those that end nothing.

        A plain round samples, steps and then publishes, so without this a first token waits for a step that it does not
        need. A drafted request publishes its first token alone in any case, and a finishing one needs no step.
        """

        announced = []
        for request_id in request_ids:
            row = self._rows.get(int(request_id))
            if (row is None or row.next_result is None or row.generated_ids or row.first_token is not None
                    or row.mtp_budget or row.mixed_mtp or int(row.request.max_tokens) <= 0
                    or not (row.runner is not None or self._ar_batch_owns(row))
                    or self.request_cancel_reason(request_id) is not None):
                continue
            token = row.first_token = self._next_token(row)
            row.generated_ids.append(token)
            if self._finish(row) is None:
                row.announced = self._published_token(row, token, None)
                announced.append(row.announced)
            row.generated_ids.pop()
        return tuple(announced)

    def _published_token(self, row, token, finish):
        announced, row.announced = row.announced, None
        if announced is not None:
            return announced  # Its text has left the row's stream.
        visible = self._visible_ids(row, finish)
        delta = self._stream_text_delta(row, visible, final=finish is not None)
        return GeneratedToken(
            int(row.request_id), token, finished=finish is not None,
            stream_chunk=GenerationStreamChunk(
                text=delta,
                token_logprobs=tuple(row.token_logprobs[-1:]) if len(visible) == len(row.generated_ids) else (),
                finish_details=finish,
                generated_token_ids=(
                    tuple(row.generated_ids) if finish is not None else None
                ),
                # A stream that already published text never receives the
                # reclaimed output, so the terminal chunk carries the telemetry.
                telemetry=(
                    self._with_prefix_telemetry(
                        row,
                        self._mixed_telemetry(row)
                        if row.mixed_mtp or row.mixed_widths
                        else self._ar_batch_telemetry(row),
                    )
                    if finish is not None else None
                ),
            ),
        )

    def _ar_batch_owns(self, row) -> bool:
        owner = self._ar_batch
        return owner is not None and owner.owns(row.request_id)

    def _step_ar_batch(self, rows) -> None:
        """Advance every batched row with exactly one N-row batch call."""

        owner = self._ar_batch
        if owner is None:
            raise RuntimeError("Qwen4Exp AR batch step without a batch owner")
        sampling = []
        any_native_sampling = False
        for row, _ in rows:
            if getattr(row, "native_sampling", False):
                sampling.append((
                    _native_sampler_params(row.request, self.generator.tokenizer),
                    row.sampling_state,
                ))
                any_native_sampling = True
            else:
                sampling.append(None)
        if any_native_sampling:
            non_native = [row for row, _ in rows if not getattr(row, "native_sampling", False)]
            capture_logits = draw_temperatures(non_native) if non_native else False
            if isinstance(capture_logits, list):
                # Keep one temperature per batch row; native-sampled rows are
                # marked settled by the owner and are never read back to host.
                capture_logits = draw_temperatures([row for row, _ in rows])
        else:
            capture_logits = draw_temperatures([row for row, _ in rows])
        step_kwargs = {"capture_logits": capture_logits}
        if any_native_sampling:
            step_kwargs["native_sampling"] = sampling
        results = owner.step(
            [(row.request_id, token) for row, token in rows],
            **step_kwargs,
        )
        for row, _ in rows:
            row.next_result = results[row.request_id]

    def _stream_text_delta(self, row, visible, *, final):
        if not final:
            # Decode only the new tokens; the stream holds back a codepoint
            # that the next token will complete.
            if row.text_stream is None:
                row.text_stream = GeneratedTextStream(self.generator.tokenizer)
            delta = row.text_stream.feed(visible[row.streamed_ids:])
            row.streamed_ids = len(visible)
            row.emitted_text += delta
            return delta
        text = decode_generated_text(self.generator.tokenizer, visible)
        if text.startswith(row.emitted_text):
            delta = text[len(row.emitted_text):]
        elif row.emitted_text.startswith(text):
            # A terminal stop suffix is held by the service's token filter.
            delta = ""
        else:
            raise RuntimeError("Flash-Next tokenizer rewrote published text")
        row.emitted_text = text
        return delta

    def prepare_speculative_stream_events(self, request_ids):
        rows = {rid: self._row(rid) for rid in request_ids}
        return lambda events: self._decorate_speculative_stream_events(events, rows)

    def _decorate_speculative_stream_events(self, events, rows):
        """Decode only scheduler-committed IDs, never provisional candidates."""
        remaining = {}
        for event in events:
            remaining[event.request_id] = remaining.get(event.request_id, 0) + 1
        decorated = []
        for event in events:
            row = rows[event.request_id]
            index = len(row.generated_ids) - remaining[event.request_id]
            remaining[event.request_id] -= 1
            finish = self._finish(row) if event.finished else None
            visible = self._visible_ids(row, finish) if event.finished else tuple(row.generated_ids[:index + 1])
            delta = self._stream_text_delta(row, visible, final=event.finished)
            chunk = replace(
                event.stream_chunk,
                text=delta,
                token_logprobs=tuple(row.token_logprobs[index:index + 1]) if index < len(visible) else (),
                finish_details=finish,
            )
            if event.finished:
                chunk = replace(chunk, telemetry=self._with_prefix_telemetry(row, chunk.telemetry))
            decorated.append(replace(event, stream_chunk=chunk))
        return tuple(decorated)

    def compact_batch(self, moves: Sequence[SlotMove]) -> None:
        # Physical batch slots are pinned per request at admission and never
        # follow the scheduler's slot indices, so compaction moves no state.
        for move in moves:
            row = self._row(move.request_id)
            if (row.mtp_budget and not row.mixed_mtp
                    and self._ar_batch is not None and self._ar_batch.owns(move.request_id)):
                raise RuntimeError(
                    "a Flash-Next MTP row must not hold an AR batch slot"
                )

    def reclaim(self, completed: CompletedRequest) -> None:
        row = self._rows.pop(int(completed.request_id), None)
        if row is None:
            return
        finish = completed.finish_details
        if completed.finish_reason in {"cancel", "disconnect", "timeout"}:
            # A cancellation can arrive between native work and the engine's
            # publication check. Only scheduler-committed IDs are observable.
            row.generated_ids[:] = completed.generated_tokens
            row.mtp_output = None
        else:
            finish = self._finish(row) or completed.finish_details
        visible = self._visible_ids(row, finish)
        telemetry = None if row.mtp_output is None else row.mtp_output.telemetry
        if row.mixed_mtp or row.mixed_widths:
            telemetry = self._mixed_telemetry(row)
        if telemetry is None:
            telemetry = self._ar_batch_telemetry(row)
        telemetry = self._with_prefix_telemetry(row, telemetry)
        self._outputs[row.request_id] = GenerationOutput(
            text=decode_generated_text(self.generator.tokenizer, visible),
            generated_token_ids=tuple(row.generated_ids),
            token_logprobs=tuple(row.token_logprobs[:len(visible)]),
            finish_details=finish,
            telemetry=telemetry,
        )
        self._release_runner(row)

    def has_outputs(self, request_ids: Sequence[int]) -> bool:
        return all(int(value) in self._outputs for value in request_ids)

    def missing_outputs(self, request_ids: Sequence[int]) -> list[int]:
        return [int(value) for value in request_ids if int(value) not in self._outputs]

    def take_outputs(self, request_ids: Sequence[int]) -> list[GenerationOutput]:
        return [self._outputs.pop(int(value)) for value in request_ids]

    def discard(self, request_ids: Sequence[int]) -> None:
        for request_id in request_ids:
            rid = int(request_id)
            row = self._rows.pop(rid, None)
            if row is not None:
                self._release_runner(row)
            self._outputs.pop(rid, None)

    def finalize_batch(
        self,
        request: GenerationRequest,
        request_ids: Sequence[int],
        outputs: Sequence[GenerationOutput],
    ) -> None:
        del request, request_ids, outputs

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for row in tuple(self._rows.values()):
            self._release_runner(row)
        self._rows.clear()
        self._outputs.clear()
        self._close_prefix()
        if self._ar_batch is not None:
            self._ar_batch.close()
            self._ar_batch = None
        self._close_mtp()
        primary = self.generator.runner
        for runner in reversed(self._all_runners):
            if runner is not primary:
                runner.close()
        self._all_runners.clear()
        self._available.clear()
        self.generator._resident_model_runner = None
        self.generator.close()

    def _row(self, request_id: int) -> _Qwen4ExpServingRow:
        try:
            return self._rows[int(request_id)]
        except KeyError as exc:
            raise KeyError(f"unknown Qwen4Exp request_id {request_id}") from exc

    def _ar_batch_telemetry(self, row: _Qwen4ExpServingRow) -> GenerationTelemetry | None:
        """Report the physical widths this row's own decode steps ran at.

        Read before ``_release_runner`` discards the lease. A row that never
        held a batch slot reports nothing here rather than a fabricated width,
        and an MTP row keeps its own provider telemetry.
        """

        owner = self._ar_batch
        if owner is None:
            return None
        batch = owner.request_telemetry(row.request_id)
        if batch is None:
            return None
        return GenerationTelemetry(
            decode_state=DecodeState(
                request_id=str(row.request_id),
                prompt_tokens=len(row.prompt_ids),
                generated_tokens=len(row.generated_ids),
                step_index=len(row.generated_ids),
                execution_path=str(batch["execution_path"]),
            ),
            event="generation_complete",
            diagnostics={"decode_batch": batch},
        )

    def _request_phase_telemetry(self, row):
        """Backend wall intervals, including scheduler waits, not GPU cost.

        Prefill spans the first suffix work through target/draft catch-up and
        batch import. Restore happens before that interval. Decode starts when
        the prompt's first output is ready and ends at terminal publication.
        Freeze the endpoint so later reclamation cannot extend the measurement.
        """
        if row.phase_completed_at is None:
            row.phase_completed_at = time.perf_counter()
        start, prefilled, end = row.prefill_started_at, row.prefill_completed_at, row.phase_completed_at
        generated = len(row.generated_ids)
        return {
            "schema": 1,
            "scope": "backend wall including scheduler waits; excludes tokenization and HTTP delivery",
            "complete": start is not None and prefilled is not None and generated > 0,
            "registered_to_prefill_ms": None if start is None else (start - row.submitted_at) * 1000,
            "prefill_wall_ms": None if start is None or prefilled is None else (prefilled - start) * 1000,
            "decode_wall_ms": None if prefilled is None else (end - prefilled) * 1000,
            "request_wall_ms": (end - row.submitted_at) * 1000,
            "cache_restore_ms": float(row.prefix_restore_ms),
            "prompt_tokens": len(row.prompt_ids),
            "cached_prompt_tokens": int(row.prefix_reused_tokens),
            "new_prompt_tokens": len(row.prompt_ids) - int(row.prefix_reused_tokens),
            "generated_tokens": generated,
            "decode_transitions": max(0, generated - 1),
        }

    def _with_prefix_telemetry(self, row, telemetry):
        diagnostics = {
            "prefix_cache": self._prefix_request_telemetry(row),
            "request_phases": self._request_phase_telemetry(row),
            "mtp_prefill": {
                "device_hidden_rows": getattr(row, "mtp_prefill_device_rows", 0),
                "cache_tiles": getattr(row, "mtp_prefill_cache_tiles", 0),
            },
        }
        if telemetry is None:
            return GenerationTelemetry(
                decode_state=DecodeState(
                    request_id=str(row.request_id),
                    prompt_tokens=len(row.prompt_ids),
                    generated_tokens=len(row.generated_ids),
                    step_index=len(row.generated_ids),
                    execution_path="qwen4exp_request_owned_runner_pool",
                ),
                event="generation_complete",
                diagnostics=diagnostics,
            )
        return replace(
            telemetry,
            diagnostics={**dict(telemetry.diagnostics or {}), **diagnostics},
        )

    def _release_runner(self, row: _Qwen4ExpServingRow) -> None:
        self._release_prefix(row)
        self._release_mtp(row)
        owner = self._ar_batch
        if owner is not None:
            owner.release(row.request_id)
        runner, row.runner, row.cache_owner = row.runner or row.cache_owner, None, None
        if runner is not None and runner in self._all_runners and runner not in self._available:
            if getattr(runner, "_pending_prefill_append", None) is not None:
                runner.reset()
            self._available.append(runner)

    def record_prefill_slice(self, sample: dict[str, Any]) -> None:
        """Publish completed scheduler work without retaining request state."""
        with self.generator._lock:
            self._prefill_slices.append(dict(sample))

    def decode_telemetry(self) -> dict[str, Any]:
        """Report which decode path this runner selected, and its width."""

        owner = self._ar_batch
        with self.generator._lock:
            prefill_slices = list(self._prefill_slices)
        return {
            "decode_path": self._ar_batch_mode or "qwen4exp_c1_request_owned_step",
            "ar_batch": None if owner is None else owner.telemetry(),
            "request_capacity": self.capacity,
            "staging_runners": self.staging_capacity,
            "free_staging_runners": len(self._available),
            "mixed_target_passes": getattr(self, '_mixed_passes', 0),
            "last_mixed_target_pass": getattr(self, '_last_mixed_pass', None),
            "recent_mixed_target_passes": list(self._mixed_pass_samples),
            "recent_prefill_slices": prefill_slices,
            "prefix_cache": self.prefix_cache_observability(),
        }

    def _finish(self, row: _Qwen4ExpServingRow) -> FinishDetails | None:
        if row.mtp_output is not None:
            return row.mtp_output.finish_details
        details = self._raw_finish(row)
        if details is None:
            return None
        native_sample = (
            getattr(getattr(row, "next_result", None), "native_sample", None) is not None
        )
        native_grammar = native_sample and row.grammar is not None
        native_sampler = (
            native_sample
            and row.grammar is None
            and bool(getattr(row, "native_sampling", False))
        )
        details = replace(
            details,
            sampler_mode=_sampling_mode(
                row.request, row.grammar, native_grammar, native_sampler
            ),
        )
        return finish_details_with_sampling_state(details, row.sampling_state)

    def _raw_finish(self, row: _Qwen4ExpServingRow) -> FinishDetails | None:
        return _token_finish(row.request, row.generated_ids, row.grammar, self.generator.tokenizer.eos_token_id)

    def _visible_ids(
        self, row: _Qwen4ExpServingRow, finish: FinishDetails | None
    ) -> tuple[int, ...]:
        return visible_tokens(tuple(row.generated_ids), finish)


_AUTO_PREFILL_CHUNK_LADDER = (4096, 2048, 1024, 512)
#: A load with an open context gives up BF16 K/V or a discovered drafter only
#: while its context is shorter than this. Any other room still becomes context.
OPEN_CONTEXT_TOKENS = 131072
#: This chunk exists to make a load fit. Prefill is slower with it, so an open
#: context does not use it only to grow.
LAST_RESORT_CHUNK = 512


@dataclass(frozen=True)
class _Fit:
    """One way to load the model."""

    kv_storage: str
    draft_model: str | Path | None
    slots: int


def _fit_candidates(kv_storage, draft_model, draft_required, *, slots, backend) -> tuple[_Fit, ...]:
    """The loads to try, best first. What the caller asked for never changes.

    An open choice gives up a drafter that was only discovered before it gives
    up BF16 K/V, and BF16 K/V before request slots.
    """

    from hipengine.kernels.backends import load_backend_kernel_package
    from hipengine.runtime.qwen4_exp_kv import require_kv_storage

    load_backend_kernel_package(backend)
    if kv_storage not in (None, "auto"):
        require_kv_storage(backend, str(kv_storage))
        storages = (str(kv_storage),)
    else:
        storages = ("bf16",)
        try:
            require_kv_storage(backend, "int8_per_token_head")
            storages += ("int8_per_token_head",)
        except NotImplementedError:
            pass
    drafts = (draft_model,) if draft_model is None or draft_required else (draft_model, None)
    return tuple(_Fit(storage, draft, count)
                 for count in slots for storage in storages for draft in drafts)


def _select_fit(candidates, admit, *, wanted: int):
    """The first candidate that admits ``wanted`` tokens, else the longest context."""

    best = failure = None
    for fit in candidates:
        try:
            admitted = admit(fit)
        except MemoryError as error:
            failure = error  # That of the leanest load, which comes last.
            continue
        context = int(admitted[2].context_tokens)
        if context >= wanted:
            return fit, admitted
        if best is None or context > int(best[1][2].context_tokens):
            best = fit, admitted
    if best is None:
        raise failure
    return best


def _serving_extra_bytes(config, *, slots: int, owners: int, draft_model):
    """Device bytes beside the target runners, as a function of the context."""

    from hipengine.loading.qwen4_exp_context import (
        DRIVER_BYTES, POOL_RESERVE_BYTES, RUNTIME_RESERVE_BYTES, SHARED_POOL_BYTES)
    from hipengine.loading.qwen4_exp_materialize import qwen4_exp_runtime_state_bytes
    from hipengine.runtime.qwen4_exp_batch_runner import Qwen4ExpGGUFBatchRunner

    fixed, per_token = 0, 0
    if draft_model is not None:
        info = GGUFReader(Path(draft_model)).info
        fixed = sum(int(tensor.nbytes) for tensor in info.tensors) + owners * 64 * 1024**2
        if "dflash" in str(info.architecture):
            # A DFlash2 drafter keeps a window of K/V, and rotary tables for
            # every position. Each owner uploads its own weights.
            fixed *= owners
            per_token = owners * 1024
        else:
            # An MTP head is one attention layer with its own K/V and index.
            per_token = owners * 2 * (
                config.kv_bytes_per_token() + config.fp32_raw_index_bytes_per_token
            ) // config.qsa_layer_count

    def extra(context: int) -> int:
        shared = 0
        if slots > 1:
            # The runtime reserve alone covers the driver, but not also what the
            # pool leaves free.
            shared = (
                SHARED_POOL_BYTES + DRIVER_BYTES + POOL_RESERVE_BYTES - RUNTIME_RESERVE_BYTES
                + slots * qwen4_exp_runtime_state_bytes(config)
                + Qwen4ExpGGUFBatchRunner.index_fixed_bytes(
                    config, slots=slots, positions=batch_slot_positions(context)))
        return fixed + per_token * context + shared

    return extra


def _select_prefill_chunk(
    model_map: object,
    *,
    ladder: tuple[int, ...],
    available_device_bytes: int,
    requested_context: int | None,
    native_context_length: int,
    resident_capacity: int,
    plan_fn: object,
    admit_fn: object,
) -> tuple[int, object, object]:
    """Capacity guard for the prefill chunk (ledger `RT-1` / `RT-3`).

    Take the largest chunk in ``ladder`` whose admission still yields the
    requested context, falling back one step at a time when it does not.

    The workspace is context-aware rather than prompt-aware: ``allocate_inputs``
    sizes rows as ``min(prefill_chunk_size, max_sequence_length)`` and the
    runner's ``max_sequence_length`` comes from the model's native context, so
    in a serving session the larger chunk is paid at construction for every
    session regardless of traffic. A blanket default flip therefore spends
    device memory on requests that never use it; this picks the largest chunk
    the device can actually afford at the context being served.

    Both callbacks are pure arithmetic on the residency plan, so the whole
    ladder is evaluated before any weight is materialized.

    The requested context is what the caller asked for, or the native context
    when the caller left it open, so a fallback is only taken when the larger
    chunk would genuinely cost context rather than merely cost headroom.
    """
    wanted = int(native_context_length if requested_context is None else requested_context)
    failure: Exception | None = None
    previous = None
    for chunk in ladder:
        if (chunk == LAST_RESORT_CHUNK and requested_context is None and previous is not None
                and int(previous[2].context_tokens) >= min(wanted, OPEN_CONTEXT_TOKENS)):
            return previous
        try:
            plan = plan_fn(model_map, staging_token_capacity=chunk)
            admission = admit_fn(
                plan, available_device_bytes=available_device_bytes,
                requested_context=requested_context,
                native_context_length=native_context_length,
                resident_capacity=resident_capacity,
                prefill_chunk_size=chunk)
        except MemoryError as error:  # chunk too large for this device
            failure = error
            continue
        if int(admission.context_tokens) >= wanted:
            return int(chunk), plan, admission
        failure = None
        previous = int(chunk), plan, admission
    if failure is not None:
        raise failure
    # No rung preserved the requested context; take the smallest and let the
    # admission report whatever context it can actually serve.
    chunk = int(ladder[-1])
    plan = plan_fn(model_map, staging_token_capacity=chunk)
    admission = admit_fn(
        plan, available_device_bytes=available_device_bytes,
        requested_context=requested_context,
        native_context_length=native_context_length,
        resident_capacity=resident_capacity,
        prefill_chunk_size=chunk)
    return chunk, plan, admission


def make_qwen4_exp_gguf_generator_gfx1151(
    *,
    model_path: str | Path,
    weight_index: object,
    model_plugin: object,
    vision_model_path: str | Path | None = None,
    max_sequence_length: int | None = None,
    resident_capacity: int | None = None,
    prefill_chunk_size: int | None = 512,
    backend: str = "hip_gfx1151",
    kv_storage: str | None = None,
    draft_model: str | Path | None = None,
    draft_required: bool = False,
) -> Qwen4ExpGGUFTextGenerator:
    return Qwen4ExpGGUFTextGenerator(
        model_path=model_path,
        weight_index=weight_index,
        model_plugin=model_plugin,
        backend=backend,
        vision_model_path=vision_model_path,
        max_sequence_length=max_sequence_length,
        resident_capacity=resident_capacity,
        prefill_chunk_size=prefill_chunk_size,
        kv_storage=kv_storage,
        draft_model=draft_model,
        draft_required=draft_required,
    )


def make_qwen4_exp_ud_q4_k_xl_generator_gfx1151(
    *,
    model_path: str | Path,
    weight_index: object,
    model_plugin: object,
    vision_model_path: str | Path | None = None,
    max_sequence_length: int | None = None,
    resident_capacity: int | None = None,
    prefill_chunk_size: int | None = None,
    backend: str = "hip_gfx1151",
    kv_storage: str | None = None,
    draft_model: str | Path | None = None,
    draft_required: bool = False,
) -> Qwen4ExpGGUFTextGenerator:
    return make_qwen4_exp_gguf_generator_gfx1151(
        backend=backend,
        model_path=model_path,weight_index=weight_index,model_plugin=model_plugin,
        vision_model_path=vision_model_path,max_sequence_length=max_sequence_length,
        resident_capacity=resident_capacity,
        # `None` asks the generator's capacity guard to take the largest chunk
        # whose admission still yields the requested context (ledger RT-1/RT-3),
        # falling back 4096 -> 2048 -> 1024 -> 512 when the device cannot afford it.
        # The guard evaluates the residency plan before any weight is
        # materialized, so a fallback costs no device allocation; it is host
        # arithmetic, not a free operation. The constructor sizes the PLE
        # staging ring, the plan and the resident session from this one value
        # and passes it to the runner, so no later step restates or narrows it.
        prefill_chunk_size=prefill_chunk_size,
        kv_storage=kv_storage,
        draft_model=draft_model,
        draft_required=draft_required,
    )


register_text_generator(
    model="qwen4_exp_gguf",backend="hip_gfx1151",quant="gguf_q4_k_m",
    factory=make_qwen4_exp_gguf_generator_gfx1151,
)
register_text_generator(
    model="qwen4_exp_gguf",backend="hip_gfx1151",quant="gguf_ud_q4_k_xl",
    factory=make_qwen4_exp_ud_q4_k_xl_generator_gfx1151,
)
# Qwen4-35B-A3B's UD-Q4_K_XL is a second storage layout of the same architecture
# (Q6_K / Q5_K down experts, IQ4_NL embeddings, merged tensors). It constructs
# through the same generator; its execution-profile plans are registered apart.
register_text_generator(
    model="qwen4_exp_gguf", backend="hip_gfx1100", quant=QWEN4_35B_A3B_UD_Q4_K_XL,
    factory=partial(make_qwen4_exp_ud_q4_k_xl_generator_gfx1151, backend="hip_gfx1100"),
)
register_text_generator(
    model="qwen4_exp_gguf",backend="hip_gfx1151",quant=QWEN4_35B_A3B_UD_Q4_K_XL,
    factory=make_qwen4_exp_ud_q4_k_xl_generator_gfx1151,
)


__all__ = [
    "Qwen4ExpGGUFTextGenerator",
    "make_qwen4_exp_gguf_generator_gfx1151",
    "make_qwen4_exp_ud_q4_k_xl_generator_gfx1151",
]
