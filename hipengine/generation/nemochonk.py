"""Public generation for NemoChonk / Mistral Large 5 checkpoints."""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from hipengine.generation.deadline import raise_if_generation_deadline_expired
from hipengine.generation.registry import (
    DecodeState,
    FinishDetails,
    GenerationOutput,
    GenerationRequest,
    GenerationStreamChunk,
    GenerationTelemetry,
    register_text_generator,
)
from hipengine.generation.sampling import (
    RowSamplingState,
    row_seed_for_index,
    sampler_fast_path_blockers,
    select_token,
)
from hipengine.kernels.backends import hip_target_arch_for_backend, resolve_backend
from hipengine.loading.nemochonk import load_nemochonk_spec
from hipengine.kvcache.radix import resolve_prefix_cache_mode
from hipengine.loading.safetensors import WeightIndex
from hipengine.models.nemochonk import (
    NEMOCHONK,
    NEMOCHONK_DEFAULT_QUANT,
    NemochonkCapabilityMiss,
    NemochonkSpec,
)
from hipengine.runtime.nemochonk_device import (
    NemochonkDeviceRunner,
    NemochonkDeviceWeights,
    NemochonkMTPDeviceRunner,
)
from hipengine.tokenization.nemochonk import TekkenTokenizer

_NEMOCHONK_RESIDENT_PATH = "nemochonk_device_prefill_then_decode"
_NEMOCHONK_PREFIX_CHECKPOINT_TTL_SECONDS = 600.0
_SAFE_RESIDENT_CACHE_ACTIONS = frozenset(("append_visible_only", "append_all"))


class _AdaptiveMTPDepth:
    """Choose between checkpoint depth and depth 1 from recent acceptance."""

    def __init__(self, max_depth: int, *, adaptive: bool) -> None:
        self.max_depth = max(1, int(max_depth))
        self.adaptive = bool(adaptive) and self.max_depth > 1
        self.depth = self.max_depth
        self._recent: list[tuple[int, int]] = []
        self._low_streak = 0
        self._high_streak = 0

    def update(self, accepted: int, budget: int) -> None:
        if not self.adaptive or budget != self.depth:
            return
        self._recent.append((int(accepted), int(budget)))
        window = 4 if self.depth > 1 else 6
        if len(self._recent) > window:
            self._recent.pop(0)
        if len(self._recent) < window:
            return
        rate = sum(a for a, _ in self._recent) / max(1, sum(b for _, b in self._recent))
        if self.depth > 1:
            self._low_streak = self._low_streak + 1 if rate < 0.35 else 0
            if self._low_streak >= 2:
                self.depth = 1
                self._recent.clear()
                self._low_streak = self._high_streak = 0
        else:
            self._high_streak = self._high_streak + 1 if rate > 0.55 else 0
            if self._high_streak >= 2:
                self.depth = self.max_depth
                self._recent.clear()
                self._low_streak = self._high_streak = 0


def _mtp_depth_controller(generator: Any, mtp: Any) -> _AdaptiveMTPDepth:
    explicit = getattr(generator, "speculative_candidate_budget", None)
    if explicit is None:
        return _AdaptiveMTPDepth(int(mtp.depth), adaptive=True)
    return _AdaptiveMTPDepth(
        max(1, min(int(mtp.depth), int(explicit))), adaptive=False
    )


def _greedy_device_path_allowed(request: GenerationRequest) -> bool:
    """Greedy GPU argmax is exact for every blocker except non-greedy ones.

    ``stop_token_ids`` only controls when decoding stops; the next-token
    selection is still a pure argmax, so the device path handles it.
    """

    blockers = set(sampler_fast_path_blockers(request))
    return not (blockers - {"stop_token_ids"})


class _RenderedChatPrompt(str):
    """Rendered chat text carrying its authoritative structured token ids."""

    token_ids: tuple[int, ...]

    def __new__(cls, text: str, token_ids: Sequence[int]) -> "_RenderedChatPrompt":
        obj = super().__new__(cls, text)
        obj.token_ids = tuple(int(token) for token in token_ids)
        return obj


def render_nemochonk_chat_prompt(
    messages: Sequence[Any],
    tokenizer: TekkenTokenizer,
    *,
    tools: Sequence[Any] | None = None,
    enable_thinking: bool = True,
    add_generation_prompt: bool = True,
    reasoning_effort: str | None = None,
) -> str:
    """Render a Mistral v15 chat transcript to prompt text plus exact ids.

    The returned string is a ``str`` subclass carrying ``token_ids``.  Chat
    callers must use those structured ids rather than re-tokenizing the text
    with special-token splitting, which would treat literal control-token
    text inside message content as structural delimiters.
    """

    if tools:
        raise NotImplementedError("NemoChonk server tool-call rendering is not implemented")
    normalized = [
        message.model_dump() if hasattr(message, "model_dump") else dict(message)
        for message in messages
    ]
    if not normalized:
        normalized = [{"role": "user", "content": ""}]
    token_ids = tokenizer.encode_messages(
        normalized,
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
        add_generation_prompt=add_generation_prompt,
    )
    rendered = tokenizer.decode(token_ids, skip_special=False)
    return _RenderedChatPrompt(rendered, token_ids)


@dataclass
class NemochonkGenerator:
    """NemoChonk text generator on resident BF16 trunk + MXFP4 expert weights."""

    model_path: str | Path
    weight_index: WeightIndex
    model_plugin: Any
    backend: str = "hip_gfx1151"
    context_length: int | None = None
    execution_profile: str | None = None
    spec: NemochonkSpec = field(init=False)
    tokenizer: TekkenTokenizer = field(init=False)
    max_prompt_tokens: int = field(init=False)
    _weights: NemochonkDeviceWeights | None = field(default=None, init=False, repr=False)
    _runner: NemochonkDeviceRunner | None = field(default=None, init=False, repr=False)
    _mtp_runner: NemochonkMTPDeviceRunner | None = field(default=None, init=False, repr=False)
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)
    _closed: bool = field(default=False, init=False, repr=False)
    _load_seconds: float | None = field(default=None, init=False, repr=False)
    last_generation_seconds: float | None = field(default=None, init=False, repr=False)
    last_mtp_stats: dict[str, Any] | None = field(default=None, init=False, repr=False)
    _prefix_cache_mode: str = field(
        default_factory=lambda: resolve_prefix_cache_mode(None),
        init=False,
        repr=False,
    )
    _prefix_checkpoint_tokens: tuple[int, ...] = field(
        default_factory=tuple, init=False, repr=False
    )
    _prefix_checkpoint_key: str | None = field(default=None, init=False, repr=False)
    _prefix_checkpoint_at: float | None = field(default=None, init=False, repr=False)

    supports_speculative_mtp = False
    supports_stream_many = False
    supports_resident_session_kv = True
    supports_stream_logprobs = False
    resident_capacity = 1
    server_plain_ar_max_active_requests = 1
    chat_template_family = "mistral_v15"
    execution_path = _NEMOCHONK_RESIDENT_PATH

    def __post_init__(self) -> None:
        self.model_path = Path(self.weight_index.model_path).expanduser().resolve()
        self.backend = resolve_backend(self.backend)
        if not self.backend.startswith("hip_"):
            raise NemochonkCapabilityMiss(
                f"NemoChonk device runtime requires a HIP backend, got {self.backend!r}"
            )
        self.spec = load_nemochonk_spec(self.weight_index)
        if self.execution_profile not in (None, "strict", "default"):
            raise ValueError(
                f"unsupported NemoChonk execution profile {self.execution_profile!r}"
            )
        self.context_length = (
            min(self.spec.max_position_embeddings, 8192)
            if self.context_length is None
            else self._validate_context(self.context_length)
        )
        self.tokenizer = TekkenTokenizer.from_model_path(self.model_path)
        self.max_prompt_tokens = self.context_length
        self.supports_speculative_mtp = self.spec.mtp is not None

    # -- construction ------------------------------------------------------
    def _validate_context(self, tokens: int) -> int:
        context = int(tokens)
        if context <= 0:
            raise ValueError("context_length must be positive")
        if context > self.spec.max_position_embeddings:
            raise ValueError(
                f"context_length {context} exceeds the checkpoint's "
                f"{self.spec.max_position_embeddings} positions"
            )
        return context

    def declare_max_sequence_length(self, tokens: int) -> None:
        requested = self._validate_context(tokens)
        if self._runner is not None:
            if requested != self.context_length:
                raise RuntimeError(
                    "the NemoChonk context cannot change after the resident cache exists"
                )
            return
        self.context_length = requested
        self.max_prompt_tokens = requested

    def declare_serving_capacity(self, capacity: int | None) -> None:
        if capacity is not None and int(capacity) > 1:
            raise NotImplementedError(
                f"the NemoChonk path serves 1 resident request, not {int(capacity)}; "
                "batched decode needs paged attention"
            )

    @property
    def prefix_cache_mode(self) -> str:
        return self._prefix_cache_mode

    def configure_engine_loop(self, config: Any) -> None:
        """Bind the serving prefix-cache mode (``--prefix-cache``)."""

        self._prefix_cache_mode = resolve_prefix_cache_mode(
            getattr(config, "prefix_cache", None)
        )
        if self._prefix_cache_mode == "off":
            self._prefix_checkpoint_tokens = ()
            self._prefix_checkpoint_key = None
            self._prefix_checkpoint_at = None
            if self._runner is not None:
                self._runner.clear_prefix_checkpoint()

    # -- text --------------------------------------------------------------
    def tokenize(self, text: str) -> tuple[int, ...]:
        precomputed = getattr(text, "token_ids", None)
        if precomputed is not None:
            return tuple(int(token) for token in precomputed)
        return self.tokenizer.encode_special(str(text))

    def tokenize_chat(
        self,
        user: str,
        *,
        system: str | None = None,
        enable_thinking: bool = True,
    ) -> tuple[int, ...]:
        return self.tokenizer.encode_chat(
            str(user), system=system, enable_thinking=enable_thinking
        )

    def count_tokens(self, text: str) -> int:
        precomputed = getattr(text, "token_ids", None)
        if precomputed is not None:
            return len(precomputed)
        return len(self.tokenize(text))

    def decode(self, token_ids: Sequence[int], *, skip_special: bool = False) -> str:
        return self.tokenizer.decode(token_ids, skip_special=skip_special)

    detokenize = decode

    def render_chat_prompt(
        self,
        messages: Sequence[Any],
        *,
        tools: Sequence[Any] | None = None,
        enable_thinking: bool = True,
        add_generation_prompt: bool = True,
        reasoning_effort: str | None = None,
    ) -> str:
        return render_nemochonk_chat_prompt(
            messages,
            self.tokenizer,
            tools=tools,
            enable_thinking=enable_thinking,
            add_generation_prompt=add_generation_prompt,
            reasoning_effort=reasoning_effort,
        )

    def speculative_candidate_budget_default(self) -> int:
        """Default candidate depth for the checkpoint's sequential MTP head."""

        if self.spec.mtp is None:
            return 1
        return max(1, int(self.spec.mtp.depth))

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
        """Resolve the model-plugin MTP capability declaration for this cell."""

        from hipengine.speculative.serving import (
            SpeculativeMTPServingKey,
            resolve_speculative_mtp_serving_plan,
        )

        requested_kv = str(kv_storage or "auto")
        effective_kv = "bf16" if requested_kv == "auto" else requested_kv
        key = SpeculativeMTPServingKey(
            artifact_sha256=None,
            artifact_size_bytes=None,
            content_verified=False,
            backend=str(self.backend),
            target_arch=str(hip_target_arch_for_backend(self.backend)),
            weight_quant=str(
                getattr(self.model_plugin, "default_quant", NEMOCHONK_DEFAULT_QUANT)
                or NEMOCHONK_DEFAULT_QUANT
            ),
            kv_storage=effective_kv,
            kv_layout="uniform",
            realized_group_rows=int(realized_group_rows),
            resident_capacity=int(
                resident_capacity
                if resident_capacity is not None
                else getattr(self, "resident_capacity", 1)
            ),
            candidate_budget=int(
                candidate_budget
                if candidate_budget is not None
                else self.speculative_candidate_budget_default()
            ),
            sampling_mode=str(sampling_mode),
            memory_fit=bool(memory_fit),
        )
        resolver = getattr(
            self.model_plugin, "resolve_speculative_mtp_serving_plan", None
        )
        if callable(resolver):
            return resolver(key=key, request_mode=str(request_mode))
        return resolve_speculative_mtp_serving_plan(
            (), key=key, request_mode=str(request_mode)
        )

    # -- lifecycle ---------------------------------------------------------
    def _ensure_runner(self) -> NemochonkDeviceRunner:
        if self._runner is not None:
            return self._runner
        started = time.perf_counter()
        target_arch = hip_target_arch_for_backend(self.backend)
        weights = NemochonkDeviceWeights(
            self.spec,
            self.weight_index,
            target_arch=target_arch,
            use_w8_trunk=self.execution_profile != "strict",
        )
        try:
            runner = NemochonkDeviceRunner(
                self.spec, weights, context_length=self.context_length
            )
        except Exception:
            weights.free()
            raise
        self._weights = weights
        self._runner = runner
        self._load_seconds = time.perf_counter() - started
        return runner

    def _ensure_mtp_runner(self) -> NemochonkMTPDeviceRunner:
        if self.spec.mtp is None:
            raise NemochonkCapabilityMiss(
                "checkpoint declares no MTP head; speculative MTP is unavailable"
            )
        if self.spec.mtp.n_layers != 1:
            raise NemochonkCapabilityMiss(
                f"MTP n_layers={self.spec.mtp.n_layers} is not implemented "
                "(only a single shared layer)"
            )
        if self._mtp_runner is not None:
            return self._mtp_runner
        self._ensure_runner()
        assert self._weights is not None
        mtp_runner = NemochonkMTPDeviceRunner(
            self.spec, self._weights, context_length=self.context_length
        )
        try:
            w8_weight, w8_scale = self._weights.ensure_w8_lm_head()
            mtp_runner.enable_w8_lm_head(w8_weight, w8_scale)
        except Exception:
            mtp_runner.close()
            raise
        self._mtp_runner = mtp_runner
        return mtp_runner

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._mtp_runner is not None:
                self._mtp_runner.close()
                self._mtp_runner = None
            if self._runner is not None:
                self._runner.close()
                self._runner = None
            if self._weights is not None:
                self._weights.free()
                self._weights = None

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("NemoChonk generator is closed")

    # -- generation --------------------------------------------------------
    def generate(self, request: GenerationRequest) -> list[str]:
        return [output.text for output in self.generate_detailed(request)]

    def generate_detailed(self, request: GenerationRequest) -> tuple[GenerationOutput, ...]:
        self._validate_request(request)
        with self._lock:
            self._require_open()
            prompt_ids = tuple(
                self._prompt_ids(request, row_index)
                for row_index in range(len(request.prompts))
            )
            for ids in prompt_ids:
                self._validate_prompt_length(len(ids), request.max_tokens)
            runner = self._ensure_runner()
            outputs: list[GenerationOutput] = []
            for row_index in range(len(request.prompts)):
                raise_if_generation_deadline_expired(request)
                reuse_tokens = self._prefix_reuse_tokens(
                    runner, request, prompt_ids[row_index]
                )
                outputs.append(
                    self._generate_row(
                        runner,
                        request,
                        row_index,
                        prompt_ids[row_index],
                        reuse_tokens=reuse_tokens,
                    )
                )
            return tuple(outputs)

    def _prompt_ids(self, request: GenerationRequest, row_index: int) -> Sequence[int]:
        prompt_ids = request.prompt_token_ids(row_index, self.tokenize)
        if not prompt_ids:
            raise ValueError("the prompt produced no token ids")
        return prompt_ids

    def _validate_prompt_length(self, prompt_tokens: int, max_tokens: int) -> None:
        if prompt_tokens > self.max_prompt_tokens:
            raise ValueError(
                f"prompt of {prompt_tokens} tokens exceeds the "
                f"{self.max_prompt_tokens}-token context"
            )
        if prompt_tokens + max_tokens > self.context_length:
            raise ValueError(
                f"prompt of {prompt_tokens} tokens plus {max_tokens} generated "
                f"tokens exceeds the {self.context_length}-token context"
            )

    def _prefix_cache_telemetry(
        self,
        *,
        prompt_tokens: int,
        generated_tokens: int,
        reused_tokens: int,
    ) -> GenerationTelemetry:
        return GenerationTelemetry(
            decode_state=DecodeState(
                prompt_tokens=int(prompt_tokens),
                generated_tokens=int(generated_tokens),
                step_index=int(generated_tokens),
                execution_path=self.execution_path,
            ),
            event="generation_complete",
            diagnostics={
                "prefix_cache": {
                    "mode": self._prefix_cache_mode,
                    "lookup": self._prefix_cache_mode != "off",
                    "matched_tokens": int(reused_tokens),
                    "reused_tokens": int(reused_tokens),
                    "prefilled_tokens": int(prompt_tokens) - int(reused_tokens),
                    "source_kind": "resident_session",
                }
            },
        )

    def _prefix_reuse_tokens(
        self,
        runner: NemochonkDeviceRunner,
        request: GenerationRequest,
        prompt_ids: Sequence[int],
    ) -> int:
        if self._prefix_cache_mode == "off":
            return 0
        key = request.resident_session_key
        tokens = self._prefix_checkpoint_tokens
        if (
            key is None
            or self._prefix_checkpoint_key != str(key)
            or not tokens
            or self._prefix_checkpoint_at is None
            or time.monotonic() - self._prefix_checkpoint_at
            > _NEMOCHONK_PREFIX_CHECKPOINT_TTL_SECONDS
        ):
            return 0
        if len(prompt_ids) <= len(tokens):
            return 0
        if tuple(int(token) for token in prompt_ids[: len(tokens)]) != tokens:
            return 0
        if not runner.restore_prefix_checkpoint(len(tokens)):
            return 0
        return len(tokens)

    def _maybe_save_prefix_checkpoint(
        self,
        runner: NemochonkDeviceRunner,
        request: GenerationRequest,
        prompt_ids: Sequence[int],
    ) -> None:
        key = request.resident_session_key
        if (
            self._prefix_cache_mode == "off"
            or key is None
            or request.resident_session_cache_action
            not in _SAFE_RESIDENT_CACHE_ACTIONS
        ):
            return
        position = int(runner.position)
        if position <= 0 or position % runner.max_tokens != 0:
            return
        prompt_tuple = tuple(int(token) for token in prompt_ids)
        if position > len(prompt_tuple):
            return
        tokens = prompt_tuple[:position]
        runner.save_prefix_checkpoint(position)
        self._prefix_checkpoint_tokens = tokens
        self._prefix_checkpoint_key = str(key)
        self._prefix_checkpoint_at = time.monotonic()

    def _prefill(
        self,
        runner: NemochonkDeviceRunner,
        prompt_ids: Sequence[int],
        *,
        reuse_tokens: int = 0,
        request: GenerationRequest | None = None,
    ) -> np.ndarray:
        start = int(reuse_tokens)
        if start:
            if start >= len(prompt_ids) or runner.position != start:
                raise ValueError("prefix reuse start does not match the restored position")
        else:
            runner.reset()
        chunk = runner.max_tokens
        logits: np.ndarray | None = None
        for offset in range(start, len(prompt_ids), chunk):
            part = prompt_ids[offset : offset + chunk]
            last = offset + len(part) >= len(prompt_ids)
            result = runner.forward(
                part,
                compute_logits=last,
            )
            if request is not None:
                self._maybe_save_prefix_checkpoint(runner, request, prompt_ids)
            if last:
                logits = result
        if logits is None:
            raise RuntimeError("the NemoChonk prompt pass returned no logits")
        return np.asarray(logits[0], dtype=np.float32)

    def _prefill_with_hidden(
        self, runner: NemochonkDeviceRunner, prompt_ids: Sequence[int]
    ) -> tuple[np.ndarray, np.ndarray]:
        runner.reset()
        chunk = runner.max_tokens
        logits: np.ndarray | None = None
        hidden_chunks: list[np.ndarray] = []
        for offset in range(0, len(prompt_ids), chunk):
            part = prompt_ids[offset : offset + chunk]
            last = offset + len(part) >= len(prompt_ids)
            result = runner.forward(
                part,
                compute_logits=last,
                return_hidden=True,
            )
            if last:
                logits, hidden_part = result
            else:
                hidden_part = result
            hidden_chunks.append(np.asarray(hidden_part, dtype=np.float32))
        if logits is None:
            raise RuntimeError("the NemoChonk prompt pass returned no logits")
        hidden = (
            hidden_chunks[0]
            if len(hidden_chunks) == 1
            else np.concatenate(hidden_chunks, axis=0)
        )
        return np.asarray(logits[0], dtype=np.float32), hidden

    def _generate_row_mtp_gpu(
        self,
        runner: NemochonkDeviceRunner,
        mtp_runner: NemochonkMTPDeviceRunner,
        request: GenerationRequest,
        row_index: int,
        prompt_ids: Sequence[int],
    ) -> GenerationOutput:
        """Greedy MTP path keeping hidden rows and logits on the device."""

        spec = self.spec
        mtp = spec.mtp
        assert mtp is not None
        started = time.perf_counter()
        stats: dict[str, Any] = {
            "iterations": 0,
            "drafts_drafted": 0,
            "drafts_accepted": 0,
            "corrections": 0,
            "correction_positions": [],
            "bonus_tokens": 0,
            "target_forwards": 0,
            "verification_rows": 0,
            "mtp_forwards": 0,
            "emitted_tokens": 0,
            "depth_histogram": {},
        }
        self.last_mtp_stats = None
        hidden = spec.hidden_size
        state = RowSamplingState(
            prompt_tokens=prompt_ids,
            seed=row_seed_for_index(request, row_index),
            row_index=row_index,
        )
        generated: list[int] = []
        finish_reason = "length"
        eos_token_id: int | None = None
        stop_ids = set(request.stop_token_ids)
        configured_eos = (
            self.tokenizer.eos_id
            if request.eos_token_id is None
            else int(request.eos_token_id)
        )
        sampler_mode = "greedy"

        def emit(token_id: int) -> bool:
            nonlocal finish_reason, eos_token_id
            generated.append(token_id)
            if token_id in stop_ids:
                finish_reason = "stop"
                eos_token_id = token_id
                return True
            if not request.ignore_eos and token_id == configured_eos:
                finish_reason = "stop"
                eos_token_id = token_id
                return True
            if len(generated) >= request.max_tokens:
                finish_reason = "length"
                return True
            return False

        prefill_hidden = runner.runtime.malloc(len(prompt_ids) * hidden * 2)
        try:
            runner.reset()
            chunk = runner.max_tokens
            logits_ptr = 0
            for offset in range(0, len(prompt_ids), chunk):
                part = prompt_ids[offset : offset + chunk]
                last = offset + len(part) >= len(prompt_ids)
                logits_ptr, _ = runner.forward_device(
                    part,
                    compute_logits=last,
                    hidden_dst=prefill_hidden + offset * hidden * 2,
                )
            root_token = runner.argmax_logits(logits_ptr, 1)[0]
            state.observe(root_token)
            done = emit(root_token)
            if not done:
                mtp_tokens = list(prompt_ids[1:]) + [root_token]
                mtp_runner.reset()
                draft_logits_ptr = 0
                draft_hidden_ptr = 0
                mtp_chunk = mtp_runner.max_tokens
                for offset in range(0, len(mtp_tokens), mtp_chunk):
                    part_tokens = mtp_tokens[offset : offset + mtp_chunk]
                    last = offset + len(part_tokens) >= len(mtp_tokens)
                    stats["mtp_forwards"] += 1
                    logits_ptr, hidden_ptr = mtp_runner.forward_device(
                        part_tokens,
                        target_hidden_ptr=prefill_hidden + offset * hidden * 2,
                        start_pos=offset,
                        compute_logits=last,
                        return_hidden=last,
                    )
                    if last:
                        draft_logits_ptr = logits_ptr
                        draft_hidden_ptr = (
                            hidden_ptr + (len(part_tokens) - 1) * hidden * 2
                        )
                runner.runtime.free(prefill_hidden)
                prefill_hidden = 0
                if draft_logits_ptr == 0:
                    raise RuntimeError("MTP prefill returned no draft logits")
                depth_controller = _mtp_depth_controller(self, mtp)
                stats["requested_budget"] = depth_controller.max_depth
                stats["candidate_budget"] = depth_controller.max_depth
                while True:
                    raise_if_generation_deadline_expired(request)
                    stats["iterations"] += 1
                    n = runner.position
                    remaining = request.max_tokens - len(generated)
                    budget = max(1, min(depth_controller.depth, remaining))
                    stats["drafts_drafted"] += budget
                    depths = stats["depth_histogram"]
                    depths[str(budget)] = depths.get(str(budget), 0) + 1
                    candidates: list[int] = []
                    cur_logits_ptr = draft_logits_ptr
                    cur_hidden_ptr = draft_hidden_ptr
                    cur_pos = mtp_runner.position
                    for j in range(budget):
                        candidate = mtp_runner.argmax_logits(cur_logits_ptr, 1)[0]
                        candidates.append(candidate)
                        if j + 1 < budget:
                            stats["mtp_forwards"] += 1
                            logits_ptr, hidden_ptr = mtp_runner.forward_device(
                                [candidate],
                                target_hidden_ptr=cur_hidden_ptr,
                                start_pos=cur_pos,
                                compute_logits=True,
                                return_hidden=True,
                            )
                            cur_logits_ptr = logits_ptr
                            cur_hidden_ptr = hidden_ptr
                            cur_pos += 1
                    batch_tokens = [root_token] + candidates
                    batch_rows = len(batch_tokens)
                    stats["target_forwards"] += 1
                    stats["verification_rows"] += batch_rows
                    logits_ptr, hidden_ptr = runner.forward_device(
                        batch_tokens,
                        start_pos=n,
                        update_position=False,
                        all_logits=True,
                        return_hidden=True,
                        save_snapshots=True,
                        exact_arithmetic=True,
                    )
                    target_ids = runner.argmax_logits(logits_ptr, batch_rows)
                    accepted_drafts = 0
                    stopped = False
                    correction: int | None = None
                    for j in range(budget):
                        target_token = target_ids[j]
                        state.observe(target_token)
                        stopped = emit(target_token)
                        if target_token == candidates[j]:
                            accepted_drafts += 1
                            if stopped:
                                break
                            continue
                        correction = target_token
                        break
                    stats["drafts_accepted"] += accepted_drafts
                    if stopped:
                        break
                    depth_controller.update(accepted_drafts, budget)
                    if correction is not None:
                        stats["corrections"] += 1
                        stats["correction_positions"].append(accepted_drafts)
                        accepted = 1 + accepted_drafts
                        runner.restore_gdp_snapshot(accepted)
                        runner.position = n + accepted
                        trim_pos = n + accepted - 1
                        mtp_runner.trim(trim_pos)
                        stats["mtp_forwards"] += 1
                        logits_ptr, hidden_base = mtp_runner.forward_device(
                            [correction],
                            target_hidden_ptr=hidden_ptr
                            + (accepted - 1) * hidden * 2,
                            start_pos=trim_pos,
                            compute_logits=True,
                            return_hidden=True,
                        )
                        draft_logits_ptr = logits_ptr
                        draft_hidden_ptr = hidden_base
                        root_token = correction
                        continue
                    bonus = target_ids[batch_rows - 1]
                    stats["bonus_tokens"] += 1
                    state.observe(bonus)
                    stopped = emit(bonus)
                    if stopped:
                        break
                    runner.position = n + batch_rows
                    trim_pos = mtp_runner.position
                    mtp_runner.trim(trim_pos)
                    last_draft = candidates[-1]
                    stats["mtp_forwards"] += 1
                    logits_ptr, hidden_base = mtp_runner.forward_device(
                        [last_draft, bonus],
                        target_hidden_ptr=hidden_ptr
                        + (batch_rows - 2) * hidden * 2,
                        start_pos=trim_pos,
                        compute_logits=True,
                        return_hidden=True,
                    )
                    draft_logits_ptr = logits_ptr
                    draft_hidden_ptr = hidden_base + hidden * 2
                    root_token = bonus
        finally:
            if prefill_hidden:
                runner.runtime.free(prefill_hidden)
        text = self.tokenizer.decode(generated, skip_special=False)
        stats["emitted_tokens"] = len(generated)
        self.last_mtp_stats = stats
        self.last_generation_seconds = time.perf_counter() - started
        return GenerationOutput(
            text=text,
            generated_token_ids=tuple(generated),
            prompt_tokens=len(prompt_ids),
            telemetry=self._mtp_telemetry(
                stats,
                prompt_tokens=len(prompt_ids),
                generated_tokens=len(generated),
                sampler_mode=sampler_mode,
                execution_path="nemochonk_mtp_device_resident",
            ),
            finish_details=FinishDetails(
                reason=finish_reason,
                eos_token_id=eos_token_id,
                length_limit=request.max_tokens if finish_reason == "length" else None,
                sampler_mode=sampler_mode,
                phase="decode",
            ),
        )

    def _generate_row_mtp(
        self,
        runner: NemochonkDeviceRunner,
        mtp_runner: NemochonkMTPDeviceRunner,
        request: GenerationRequest,
        row_index: int,
        prompt_ids: Sequence[int],
    ) -> GenerationOutput:
        if _greedy_device_path_allowed(request):
            return self._generate_row_mtp_gpu(
                runner, mtp_runner, request, row_index, prompt_ids
            )
        spec = self.spec
        mtp = spec.mtp
        assert mtp is not None
        started = time.perf_counter()
        stats: dict[str, Any] = {
            "iterations": 0,
            "drafts_drafted": 0,
            "drafts_accepted": 0,
            "corrections": 0,
            "correction_positions": [],
            "bonus_tokens": 0,
            "target_forwards": 0,
            "verification_rows": 0,
            "mtp_forwards": 0,
            "emitted_tokens": 0,
            "depth_histogram": {},
        }
        self.last_mtp_stats = None
        row_logits, target_hidden = self._prefill_with_hidden(runner, prompt_ids)
        state = RowSamplingState(
            prompt_tokens=prompt_ids,
            seed=row_seed_for_index(request, row_index),
            row_index=row_index,
        )
        generated: list[int] = []
        finish_reason = "length"
        eos_token_id: int | None = None
        stop_ids = set(request.stop_token_ids)
        configured_eos = (
            self.tokenizer.eos_id
            if request.eos_token_id is None
            else int(request.eos_token_id)
        )
        sampler_mode = "greedy"

        def select(logits_row: np.ndarray) -> int:
            nonlocal sampler_mode
            selection = select_token(
                logits_row,
                request,
                state,
                token_text_for_id=self.tokenizer.decode_token,
            )
            sampler_mode = (
                "greedy" if request.temperature <= 0.0 else str(selection.mode.value)
            )
            return int(selection.token_id)

        def emit(token_id: int) -> bool:
            nonlocal finish_reason, eos_token_id
            generated.append(token_id)
            if token_id in stop_ids:
                finish_reason = "stop"
                eos_token_id = token_id
                return True
            if not request.ignore_eos and token_id == configured_eos:
                finish_reason = "stop"
                eos_token_id = token_id
                return True
            if len(generated) >= request.max_tokens:
                finish_reason = "length"
                return True
            return False

        root_token = select(row_logits)
        done = emit(root_token)
        if not done:
            # MTP prefill pairs token x_{t+1} with target hidden h_t at
            # position t, predicting x_{t+2}. Its last position pairs root
            # token x_n with h_{n-1} and predicts x_{n+1}.
            mtp_tokens = list(prompt_ids[1:]) + [root_token]
            mtp_hidden = target_hidden
            mtp_runner.reset()
            draft_logits = None
            draft_hidden = None
            mtp_chunk = mtp_runner.max_tokens
            for offset in range(0, len(mtp_tokens), mtp_chunk):
                part_tokens = mtp_tokens[offset : offset + mtp_chunk]
                part_hidden = mtp_hidden[offset : offset + len(part_tokens)]
                last = offset + len(part_tokens) >= len(mtp_tokens)
                stats["mtp_forwards"] += 1
                result = mtp_runner.forward(
                    part_tokens,
                    part_hidden,
                    start_pos=offset,
                    compute_logits=last,
                    return_hidden=last,
                )
                if last:
                    logits_part, hidden_part = result
                    draft_logits = np.asarray(logits_part[-1], dtype=np.float32)
                    draft_hidden = np.asarray(hidden_part[-1], dtype=np.float32)
            if draft_logits is None or draft_hidden is None:
                raise RuntimeError("MTP prefill returned no draft logits")
            depth_controller = _mtp_depth_controller(self, mtp)
            stats["requested_budget"] = depth_controller.max_depth
            stats["candidate_budget"] = depth_controller.max_depth
            while True:
                raise_if_generation_deadline_expired(request)
                stats["iterations"] += 1
                n = runner.position
                remaining = request.max_tokens - len(generated)
                budget = max(1, min(depth_controller.depth, remaining))
                stats["drafts_drafted"] += budget
                depths = stats["depth_histogram"]
                depths[str(budget)] = depths.get(str(budget), 0) + 1
                candidates: list[int] = []
                cur_logits = draft_logits
                cur_hidden = draft_hidden
                cur_pos = mtp_runner.position
                for j in range(budget):
                    candidate = int(np.argmax(cur_logits))
                    candidates.append(candidate)
                    if j + 1 < budget:
                        stats["mtp_forwards"] += 1
                        step_logits, step_hidden = mtp_runner.forward(
                            [candidate],
                            cur_hidden[None, :],
                            start_pos=cur_pos,
                            compute_logits=True,
                            return_hidden=True,
                        )
                        cur_logits = np.asarray(step_logits[-1], dtype=np.float32)
                        cur_hidden = np.asarray(step_hidden[-1], dtype=np.float32)
                        cur_pos += 1
                # Verify root + drafts in one target forward. GDP snapshots
                # let a rejected suffix roll back without replaying tokens.
                batch_tokens = [root_token] + candidates
                batch_rows = len(batch_tokens)
                stats["target_forwards"] += 1
                stats["verification_rows"] += batch_rows
                batch_logits, batch_hidden = runner.forward(
                    batch_tokens,
                    start_pos=n,
                    update_position=False,
                    all_logits=True,
                    return_hidden=True,
                    save_snapshots=True,
                    exact_arithmetic=True,
                )
                batch_logits = np.asarray(batch_logits, dtype=np.float32)
                batch_hidden = np.asarray(batch_hidden, dtype=np.float32)
                accepted_drafts = 0
                stopped = False
                correction: int | None = None
                for j in range(budget):
                    target_token = select(batch_logits[j])
                    stopped = emit(target_token)
                    if target_token == candidates[j]:
                        accepted_drafts += 1
                        if stopped:
                            break
                        continue
                    correction = target_token
                    break
                stats["drafts_accepted"] += accepted_drafts
                if stopped:
                    break
                depth_controller.update(accepted_drafts, budget)
                if correction is not None:
                    # Accepted prefix is root + accepted_drafts drafts.
                    stats["corrections"] += 1
                    stats["correction_positions"].append(accepted_drafts)
                    accepted = 1 + accepted_drafts
                    runner.restore_gdp_snapshot(accepted)
                    runner.position = n + accepted
                    trim_pos = n + accepted - 1
                    mtp_runner.trim(trim_pos)
                    stats["mtp_forwards"] += 1
                    step_logits, step_hidden = mtp_runner.forward(
                        [correction],
                        batch_hidden[accepted - 1][None, :],
                        start_pos=trim_pos,
                        compute_logits=True,
                        return_hidden=True,
                    )
                    draft_logits = np.asarray(step_logits[-1], dtype=np.float32)
                    draft_hidden = np.asarray(step_hidden[-1], dtype=np.float32)
                    root_token = correction
                    continue
                # All drafts accepted: batch_logits[-1] predicts the bonus.
                bonus = select(batch_logits[batch_rows - 1])
                stats["bonus_tokens"] += 1
                stopped = emit(bonus)
                if stopped:
                    break
                runner.position = n + batch_rows
                trim_pos = mtp_runner.position
                mtp_runner.trim(trim_pos)
                last_draft = candidates[-1]
                stats["mtp_forwards"] += 1
                mtp_runner.forward(
                    [last_draft],
                    batch_hidden[batch_rows - 2][None, :],
                    start_pos=trim_pos,
                    compute_logits=False,
                    return_hidden=False,
                )
                stats["mtp_forwards"] += 1
                step_logits, step_hidden = mtp_runner.forward(
                    [bonus],
                    batch_hidden[batch_rows - 1][None, :],
                    start_pos=trim_pos + 1,
                    compute_logits=True,
                    return_hidden=True,
                )
                draft_logits = np.asarray(step_logits[-1], dtype=np.float32)
                draft_hidden = np.asarray(step_hidden[-1], dtype=np.float32)
                root_token = bonus
        text = self.tokenizer.decode(generated, skip_special=False)
        stats["emitted_tokens"] = len(generated)
        self.last_mtp_stats = stats
        self.last_generation_seconds = time.perf_counter() - started
        return GenerationOutput(
            text=text,
            generated_token_ids=tuple(generated),
            prompt_tokens=len(prompt_ids),
            telemetry=self._mtp_telemetry(
                stats,
                prompt_tokens=len(prompt_ids),
                generated_tokens=len(generated),
                sampler_mode=sampler_mode,
                execution_path="nemochonk_mtp_host_sampled",
            ),
            finish_details=FinishDetails(
                reason=finish_reason,
                eos_token_id=eos_token_id,
                length_limit=request.max_tokens if finish_reason == "length" else None,
                sampler_mode=sampler_mode,
                phase="decode",
            ),
        )

    def generate_speculative_mtp_detailed(
        self, request: GenerationRequest
    ) -> tuple[GenerationOutput, ...]:
        self._validate_request(request, speculative=True)
        if self.spec.mtp is None:
            raise NemochonkCapabilityMiss(
                "checkpoint declares no MTP head; speculative MTP is unavailable"
            )
        with self._lock:
            self._require_open()
            prompt_ids = tuple(
                self._prompt_ids(request, row_index)
                for row_index in range(len(request.prompts))
            )
            for ids in prompt_ids:
                self._validate_prompt_length(len(ids), request.max_tokens)
            runner = self._ensure_runner()
            mtp_runner = self._ensure_mtp_runner()
            outputs: list[GenerationOutput] = []
            for row_index in range(len(request.prompts)):
                raise_if_generation_deadline_expired(request)
                outputs.append(
                    self._generate_row_mtp(
                        runner,
                        mtp_runner,
                        request,
                        row_index,
                        prompt_ids[row_index],
                    )
                )
            return tuple(outputs)

    def _generate_row_greedy_gpu(
        self,
        runner: NemochonkDeviceRunner,
        request: GenerationRequest,
        row_index: int,
        prompt_ids: Sequence[int],
        *,
        reuse_tokens: int = 0,
    ) -> GenerationOutput:
        """Pure greedy AR path keeping logits on device for GPU argmax."""

        started = time.perf_counter()
        start = int(reuse_tokens)
        if start:
            if start >= len(prompt_ids) or runner.position != start:
                raise ValueError("prefix reuse start does not match the restored position")
        else:
            runner.reset()
        chunk = runner.max_tokens
        logits_ptr = 0
        for offset in range(start, len(prompt_ids), chunk):
            part = prompt_ids[offset : offset + chunk]
            last = offset + len(part) >= len(prompt_ids)
            logits_ptr, _ = runner.forward_device(part, compute_logits=last)
            self._maybe_save_prefix_checkpoint(runner, request, prompt_ids)
        if logits_ptr == 0:
            raise RuntimeError("the NemoChonk prompt pass returned no logits")
        state = RowSamplingState(
            prompt_tokens=prompt_ids,
            seed=row_seed_for_index(request, row_index),
            row_index=row_index,
        )
        generated: list[int] = []
        finish_reason = "length"
        eos_token_id: int | None = None
        stop_ids = set(request.stop_token_ids)
        configured_eos = (
            self.tokenizer.eos_id
            if request.eos_token_id is None
            else int(request.eos_token_id)
        )
        token_id = int(runner.argmax_logits(logits_ptr, 1)[0])
        state.observe(token_id)
        for step in range(request.max_tokens):
            raise_if_generation_deadline_expired(request)
            generated.append(token_id)
            if token_id in stop_ids:
                finish_reason = "stop"
                eos_token_id = token_id
                break
            if not request.ignore_eos and token_id == configured_eos:
                finish_reason = "stop"
                eos_token_id = token_id
                break
            if step + 1 >= request.max_tokens:
                break
            logits_ptr, _ = runner.forward_device([token_id], compute_logits=True)
            token_id = int(runner.argmax_logits(logits_ptr, 1)[0])
            state.observe(token_id)
        text = self.tokenizer.decode(generated, skip_special=False)
        self.last_generation_seconds = time.perf_counter() - started
        return GenerationOutput(
            text=text,
            generated_token_ids=tuple(generated),
            prompt_tokens=len(prompt_ids),
            telemetry=self._prefix_cache_telemetry(
                prompt_tokens=len(prompt_ids),
                generated_tokens=len(generated),
                reused_tokens=reuse_tokens,
            ),
            finish_details=FinishDetails(
                reason=finish_reason,
                eos_token_id=eos_token_id,
                length_limit=request.max_tokens if finish_reason == "length" else None,
                sampler_mode="greedy",
                phase="decode",
            ),
        )

    def _generate_row(
        self,
        runner: NemochonkDeviceRunner,
        request: GenerationRequest,
        row_index: int,
        prompt_ids: Sequence[int],
        *,
        reuse_tokens: int = 0,
    ) -> GenerationOutput:
        if _greedy_device_path_allowed(request):
            return self._generate_row_greedy_gpu(
                runner,
                request,
                row_index,
                prompt_ids,
                reuse_tokens=reuse_tokens,
            )
        started = time.perf_counter()
        row_logits = self._prefill(
            runner,
            prompt_ids,
            reuse_tokens=reuse_tokens,
            request=request,
        )
        state = RowSamplingState(
            prompt_tokens=prompt_ids,
            seed=row_seed_for_index(request, row_index),
            row_index=row_index,
        )
        generated: list[int] = []
        finish_reason = "length"
        eos_token_id: int | None = None
        stop_ids = set(request.stop_token_ids)
        configured_eos = (
            self.tokenizer.eos_id
            if request.eos_token_id is None
            else int(request.eos_token_id)
        )
        sampler_mode = "greedy"
        for step in range(request.max_tokens):
            raise_if_generation_deadline_expired(request)
            selection = select_token(
                row_logits,
                request,
                state,
                token_text_for_id=self.tokenizer.decode_token,
            )
            sampler_mode = "greedy" if request.temperature <= 0.0 else str(selection.mode.value)
            token_id = int(selection.token_id)
            generated.append(token_id)
            if token_id in stop_ids:
                finish_reason = "stop"
                eos_token_id = token_id
                break
            if not request.ignore_eos and token_id == configured_eos:
                finish_reason = "stop"
                eos_token_id = token_id
                break
            if step + 1 >= request.max_tokens:
                break
            next_logits = runner.forward([token_id])
            row_logits = np.asarray(next_logits[0], dtype=np.float32)
        text = self.tokenizer.decode(generated, skip_special=False)
        self.last_generation_seconds = time.perf_counter() - started
        return GenerationOutput(
            text=text,
            generated_token_ids=tuple(generated),
            prompt_tokens=len(prompt_ids),
            telemetry=self._prefix_cache_telemetry(
                prompt_tokens=len(prompt_ids),
                generated_tokens=len(generated),
                reused_tokens=reuse_tokens,
            ),
            finish_details=FinishDetails(
                reason=finish_reason,
                eos_token_id=eos_token_id,
                length_limit=request.max_tokens if finish_reason == "length" else None,
                sampler_mode=sampler_mode,
                phase="decode",
            ),
        )

    @staticmethod
    def _mtp_telemetry(
        stats: dict[str, Any],
        *,
        prompt_tokens: int,
        generated_tokens: int,
        sampler_mode: str,
        execution_path: str,
    ) -> GenerationTelemetry:
        cycles = max(0, int(stats.get("iterations", 0)))
        accepted = max(0, int(stats.get("drafts_accepted", 0)))
        drafted = max(0, int(stats.get("drafts_drafted", 0)))
        # The prompt-root token is emitted before the first speculative cycle;
        # every later token comes from a committed verify cycle.
        mtp_output_tokens = max(0, int(generated_tokens) - 1) if cycles > 0 else 0
        histogram = {
            str(int(depth)): int(count)
            for depth, count in (stats.get("depth_histogram") or {}).items()
            if int(count) > 0
        }
        accounting = {
            "requested_budget": max(1, int(stats.get("requested_budget", 1))),
            "candidate_budget": max(1, int(stats.get("candidate_budget", 1))),
            "prompt_streaming": False,
            "prompt_fallback_reason": None,
            "activation_reason": None,
            "provider_readiness": "ready",
            "provider_decline_reason": None,
            "provider_state_present": True,
            "plan_group_rows": 1,
            "plan_ar_only": False,
            "plan_reason": "implemented_nemochonk_mtp_bf16_c1_chain",
            "cycles": cycles,
            "generated_draft_tokens": drafted,
            "accepted_draft_tokens": accepted,
            "selected_depth_histogram": histogram,
            "mtp_output_tokens": mtp_output_tokens,
            "ar_output_tokens_in_cycles": 0,
            "first_fallback_position": None,
            "ar_step_reason_counts": {},
            "recoverable_failures": 0,
            "failure_reason_counts": {},
            "failure_reasons": [],
        }
        return GenerationTelemetry(
            decode_state=DecodeState(
                prompt_tokens=prompt_tokens,
                generated_tokens=generated_tokens,
                step_index=cycles,
                sampler_mode=sampler_mode,
                execution_path=execution_path,
            ),
            event="generation_complete",
            diagnostics={"specdec2_mtp2": accounting},
        )

    def stream_speculative_mtp_detailed(
        self, request: GenerationRequest
    ) -> Sequence[GenerationStreamChunk]:
        """Buffer one MTP request into a streaming chunk.

        The sequential MTP loop commits a verify cycle at a time; exposing the
        blocking result as one stream chunk lets the HTTP MTP route work
        instead of refusing for a missing streaming hook.
        """

        chunks: list[GenerationStreamChunk] = []
        for output in self.generate_speculative_mtp_detailed(request):
            chunks.append(
                GenerationStreamChunk(
                    text=output.text,
                    finish_details=output.finish_details,
                    telemetry=output.telemetry,
                    generated_token_ids=output.generated_token_ids,
                )
            )
        return chunks

    # -- refusals ----------------------------------------------------------
    def _validate_request(self, request: GenerationRequest, *, speculative: bool = False) -> None:
        blockers: list[str] = []
        if request.grammar is not None:
            blockers.append("grammar-constrained decoding")
        if request.tool_call_constraint is not None:
            blockers.append("tool-call constraints")
        if request.json_object_close_forcing:
            blockers.append("json_object close forcing")
        if request.thinking_hard_token_cap is not None or request.thinking_close_token_ids:
            blockers.append("thinking budgets")
        if request.forced_tokens_pending or request.post_thinking_forced_tokens_pending:
            blockers.append("forced-token queues")
        if request.stop_token_sequences:
            blockers.append("multi-token stop sequences")
        if request.force_sequence_completion_token_sequences:
            blockers.append("forced sequence completion")
        if request.logprobs or request.top_logprobs:
            blockers.append("logprobs")
        if request.resident_session_key is not None and len(request.prompts) > 1:
            blockers.append("resident session with multiple prompts")
        if (
            not speculative
            and (
                request.speculative_mtp_static_eligibility is not None
                or request.speculative_mtp_automatic
            )
        ):
            blockers.append("speculative MTP")
        if request.kv_storage not in {"auto", "bf16"}:
            blockers.append(f"kv_storage={request.kv_storage!r} (this path stores BF16)")
        if blockers:
            raise NotImplementedError(
                "the NemoChonk path does not implement: " + ", ".join(blockers)
            )


def _make_generator(
    *,
    model_path: str | Path,
    weight_index: WeightIndex,
    model_plugin: Any,
    backend: str,
    max_sequence_length: int | None = None,
    execution_profile: str | None = None,
) -> NemochonkGenerator:
    generator = NemochonkGenerator(
        model_path=model_path,
        weight_index=weight_index,
        model_plugin=model_plugin,
        backend=backend,
        execution_profile=execution_profile,
    )
    if max_sequence_length is not None:
        generator.declare_max_sequence_length(int(max_sequence_length))
    return generator


def make_nemochonk_generator_gfx1100(**kwargs: Any) -> NemochonkGenerator:
    return _make_generator(backend="hip_gfx1100", **kwargs)


def make_nemochonk_generator_gfx1151(**kwargs: Any) -> NemochonkGenerator:
    return _make_generator(backend="hip_gfx1151", **kwargs)


register_text_generator(
    model=NEMOCHONK.name,
    backend="hip_gfx1100",
    quant=NEMOCHONK_DEFAULT_QUANT,
    factory=make_nemochonk_generator_gfx1100,
)
register_text_generator(
    model=NEMOCHONK.name,
    backend="hip_gfx1151",
    quant=NEMOCHONK_DEFAULT_QUANT,
    factory=make_nemochonk_generator_gfx1151,
)

__all__ = [
    "NemochonkGenerator",
    "make_nemochonk_generator_gfx1100",
    "make_nemochonk_generator_gfx1151",
    "render_nemochonk_chat_prompt",
]
