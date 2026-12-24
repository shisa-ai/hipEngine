"""Public generation for NemoChonk / Mistral Large 5 checkpoints."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from hipengine.chat.nemochonk import MistralV15ToolParser
from hipengine.dispatch import RequestState, SlotMove, WorkItem
from hipengine.generation.batch_scheduler import CompletedRequest, GeneratedToken
from hipengine.generation.deadline import (
    generation_deadline_expired,
    raise_if_generation_deadline_expired,
)
from hipengine.generation.registry import (
    DecodeState,
    FinishDetails,
    GenerationOutput,
    GenerationRequest,
    GenerationStreamChunk,
    GenerationTelemetry,
    TokenLogprob,
    register_text_generator,
)
from hipengine.generation.nemochonk_suffix import SuffixDrafter
from hipengine.generation.sampling import (
    RowSamplingState,
    row_seed_for_index,
    sampler_fast_path_blockers,
    select_token,
)
from hipengine.kernels.backends import hip_target_arch_for_backend, resolve_backend
from hipengine.loading.nemochonk import load_nemochonk_spec
from hipengine.loading.nemochonk_gguf import NemochonkGGUFWeights
from hipengine.kvcache.radix import resolve_prefix_cache_mode
from hipengine.loading.safetensors import WeightIndex
from hipengine.models.nemochonk import (
    NEMOCHONK,
    NEMOCHONK_DEFAULT_QUANT,
    NEMOCHONK_TERNARY_QUANT,
    NemochonkCapabilityMiss,
    NemochonkSpec,
)
from hipengine.runtime.nemochonk_device import (
    NemochonkBatchSegment,
    NemochonkDeviceRunner,
    NemochonkDeviceWeights,
    NemochonkMTPBatchSegment,
    NemochonkMTPDeviceRunner,
    resolve_lowp_draft_head_bits,
    resolve_lowp_trunk_enabled,
)
from hipengine.runtime.nemochonk_ternary import NemochonkTernaryDeviceWeights
from hipengine.tokenization.nemochonk import TekkenTokenizer

_NEMOCHONK_RESIDENT_PATH = "nemochonk_device_prefill_then_decode"
_NEMOCHONK_PREFIX_CHECKPOINT_TTL_SECONDS = 600.0
_SAFE_RESIDENT_CACHE_ACTIONS = frozenset(("append_visible_only", "append_all"))
_SUFFIX_EXTEND_MIN_MATCH = 8
_MAX_SUFFIX_VERIFY_ROWS = 7


# KV storage is allocated up front: about 8 KiB per token and slot for the 422B model. It costs no speed.
DEFAULT_CONTEXT_LENGTH = 32768
# Requests share a KV pool of this size, or of one full context if that is larger. Each reserves room for its
# prompt and output limit, and waits in the queue until that is free.
_KV_POOL_BYTES = 4 << 30
# Rejected drafts are written past the last token of a request.
_KV_DRAFT_TOKENS = 16
# Prompt tokens per device call while other requests generate, and the spacing of prefix checkpoints.
_PREFILL_STEP = 512
# The same while none does. The 422B model gains nothing from larger calls, and only between calls can a request
# be cancelled.
_WIDE_PREFILL_TOKENS = 4096


class _AdaptiveMTPDepth:
    """Choose between checkpoint depth and depth 1 from recent draft acceptance.

    A short cycle window smooths noise (three cycles at widths 1-2, one cycle
    at width 3+); the decision threshold rises with the active resident row
    width because batched verification costs grow with width while depth 3
    adds more verification and draft rows.
    """

    def __init__(self, max_depth: int, *, adaptive: bool) -> None:
        self.max_depth = max(1, int(max_depth))
        self.adaptive = bool(adaptive) and self.max_depth > 1
        self.depth = self.max_depth
        self._recent: list[tuple[int, int]] = []
        self._locked_depth_one = False
        self._depth_one_recent: list[tuple[int, int]] = []
        self.ar_fallback = False

    def _threshold(self, width: int) -> float:
        base = 0.68 if self.max_depth >= 3 else 0.60
        width = max(1, int(width))
        if width == 1:
            return base
        if width == 2:
            return min(1.0, base + 0.02)
        if width == 3:
            return min(1.0, base + 0.22)
        return 1.0

    def _observe_depth_one(
        self, accepted: int, budget: int, width: int
    ) -> None:
        # A resident batch can fall back to a target-only AR cycle when depth 1
        # still rejects enough drafts that verification is pure overhead.  The
        # fallback is sticky for the row so MTP state never has to be replayed
        # after a gap; widths 1-2 already beat AR and width 8 is close to AR.
        if not (4 <= int(width) <= 7) or int(budget) != 1:
            return
        self._depth_one_recent.append((int(accepted), int(budget)))
        window = 2
        if len(self._depth_one_recent) > window:
            self._depth_one_recent.pop(0)
        if len(self._depth_one_recent) < window:
            return
        rate = sum(a for a, _ in self._depth_one_recent) / max(
            1, sum(b for _, b in self._depth_one_recent)
        )
        if rate < 0.90:
            self.ar_fallback = True

    def update(self, accepted: int, budget: int, *, width: int = 1) -> None:
        if not self.adaptive or self.ar_fallback or int(budget) <= 0:
            return
        width = max(1, int(width))
        if self._locked_depth_one:
            self._observe_depth_one(accepted, budget, width)
            return
        if int(budget) < self.depth:
            if self.depth > 1:
                self._observe_depth_one(accepted, budget, width)
            return
        self._recent.append((int(accepted), int(budget)))
        # Wider resident batches observe more drafts per cycle, so they can
        # decide in one cycle while narrow batches keep a three-cycle window.
        window = 3 if width <= 2 else 1
        if len(self._recent) > window:
            self._recent.pop(0)
        if len(self._recent) < window:
            return
        rate = sum(a for a, _ in self._recent) / max(
            1, sum(b for _, b in self._recent)
        )
        new_depth = self.max_depth if rate >= self._threshold(width) else 1
        if new_depth != self.depth:
            self.depth = new_depth
            if new_depth == 1 and width >= 3:
                self._locked_depth_one = True
            self._recent.clear()


def _mtp_depth_controller(generator: Any, mtp: Any) -> _AdaptiveMTPDepth:
    explicit = getattr(generator, "speculative_candidate_budget", None)
    if explicit is None:
        return _AdaptiveMTPDepth(int(mtp.depth), adaptive=True)
    return _AdaptiveMTPDepth(
        max(1, min(int(mtp.depth), int(explicit))), adaptive=False
    )


def _greedy_device_path_allowed(request: GenerationRequest) -> bool:
    """Greedy GPU argmax is exact for every blocker except non-greedy ones.

    Stop token ids and multi-token stop sequences only control when decoding
    stops; next-token selection is still a pure argmax, so the device path
    handles them. Grammar masks and tokenizer-aware output constraints change
    the support and require the host selection path.
    """

    if getattr(request, "grammar", None) is not None:
        return False
    blockers = set(sampler_fast_path_blockers(request))
    return not (blockers - {"stop_token_ids", "stop_token_sequences"})


def _matched_stop_sequence(
    generated_ids: Sequence[int],
    stop_sequences: Sequence[Sequence[int]],
) -> tuple[int, ...]:
    for sequence in stop_sequences:
        width = len(sequence)
        if width and len(generated_ids) >= width and tuple(
            int(token) for token in generated_ids[-width:]
        ) == tuple(int(token) for token in sequence):
            return tuple(int(token) for token in sequence)
    return ()


def _token_logprob(
    tokenizer: Any,
    token_id: int,
    logprob: float | None,
    top_logprobs: Sequence[tuple[int, float]],
) -> TokenLogprob:
    return TokenLogprob(
        token_id=int(token_id),
        token_text=tokenizer.decode_token(int(token_id)),
        logprob=None if logprob is None else float(logprob),
        top_logprobs=tuple(
            (
                int(top_id),
                tokenizer.decode_token(int(top_id)),
                float(top_logprob),
            )
            for top_id, top_logprob in top_logprobs
        ),
    )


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
    enable_thinking: bool | None = None,
    add_generation_prompt: bool = True,
    reasoning_effort: str | None = None,
    special_markers: Mapping[str, int] | None = None,
) -> str:
    """Render a Mistral v15 chat transcript to prompt text plus exact ids.

    The returned string is a ``str`` subclass carrying ``token_ids``.  Chat
    callers must use those structured ids rather than re-tokenizing the text
    with special-token splitting, which would treat literal control-token
    text inside message content as structural delimiters.
    """

    normalized = [
        message.model_dump() if hasattr(message, "model_dump") else dict(message)
        for message in messages
    ]
    if not normalized:
        normalized = [{"role": "user", "content": ""}]
    token_ids = tokenizer.encode_messages(
        normalized,
        tools=tools,
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
        add_generation_prompt=add_generation_prompt,
        special_markers=special_markers,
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
    _resident_model_runner: Any | None = field(default=None, init=False, repr=False)
    _vision_runner: Any | None = field(default=None, init=False, repr=False)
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
    _prefix_checkpoint_visual_tags: tuple[int, ...] = field(
        default_factory=tuple, init=False, repr=False
    )
    _grammar_tokenizer: Any | None = field(default=None, init=False, repr=False)

    chat_tool_parser: MistralV15ToolParser = field(
        default_factory=MistralV15ToolParser, init=False, repr=False
    )
    supports_speculative_mtp = False
    supports_grammar = True
    model_owned_tool_grammar = True
    model_owned_tool_grammar_format = "mistral_v15_tools"
    grammar_thinking_markers = ("[THINK]", "[/THINK]")
    supports_stream_many = False
    supports_resident_session_kv = True
    supports_stream_logprobs = True
    supports_thinking_budget = False
    chat_template_reasoning_effort = True
    resident_capacity = 8
    server_plain_ar_max_active_requests = 8
    # The scheduler hands out 512-token slices. The resident runner collects
    # them into wide calls, which amortize weight reads, and runs them as they
    # come while other requests generate. LLM applies the single-request
    # override only when resident capacity is one. ``fair`` alternates a slice
    # with a decode step, so a new request joins the ones already generating.
    engine_loop_config_defaults = {
        "max_prefill_chunk_tokens": _PREFILL_STEP,
        "prefill_decode_policy": "fair",
    }
    single_request_max_prefill_chunk_tokens = 16384
    chat_template_family = "mistral_v15"
    execution_path = _NEMOCHONK_RESIDENT_PATH
    vision_media_input = "items"
    vision_uses_chat_template = True

    @property
    def supports_vision(self) -> bool:
        return self.spec.vision is not None

    @property
    def vision_prompt_marker(self) -> str:
        from hipengine.generation.nemochonk_multimodal import NEMOCHONK_IMAGE_MARKER

        return NEMOCHONK_IMAGE_MARKER

    @property
    def vision_max_pixels(self) -> int:
        vision = self.spec.vision
        return 0 if vision is None else int(vision.max_image_size) ** 2

    @property
    def grammar_special_token_ids(self) -> dict[str, int]:
        ids = self.tokenizer.special_token_ids
        names = {
            "tool_calls": "[TOOL_CALLS]",
            "args": "[ARGS]",
            "think_open": "[THINK]",
            "think_close": "[/THINK]",
        }
        missing = [name for name in names.values() if name not in ids]
        if missing:
            raise ValueError(
                "NemoChonk tokenizer is missing grammar control tokens: "
                + ", ".join(missing)
            )
        return {role: int(ids[name]) for role, name in names.items()}

    @property
    def grammar_tokenizer(self):
        from hipengine.generation.grammar import make_tokenizer

        with self._lock:
            if self._grammar_tokenizer is None:
                self._grammar_tokenizer = make_tokenizer(self.tokenizer)
            return self._grammar_tokenizer

    def _grammar_session(self, request: GenerationRequest):
        if request.grammar is None:
            return None
        from hipengine.generation.grammar import GrammarSession

        return GrammarSession(self.grammar_tokenizer, request.grammar)

    def _row_sampling_state(
        self,
        request: GenerationRequest,
        prompt_ids: Sequence[int],
        row_index: int,
    ) -> RowSamplingState:
        return RowSamplingState(
            prompt_tokens=prompt_ids,
            seed=row_seed_for_index(request, row_index),
            row_index=row_index,
            json_object_close_forcing=bool(request.json_object_close_forcing),
        )

    def _select_token_for_row(
        self,
        logits: np.ndarray,
        request: GenerationRequest,
        state: RowSamplingState,
        grammar: Any | None,
    ):
        scores = logits if grammar is None else grammar.mask_logits(logits)
        params = (
            request
            if request.eos_token_id is not None
            else replace(request, eos_token_id=self.tokenizer.eos_id)
        )
        selection = select_token(
            scores,
            params,
            state,
            token_text_for_id=self.tokenizer.decode_token,
        )
        if grammar is not None:
            if not np.isfinite(scores[int(selection.token_id)]):
                raise ValueError("grammar selected a disallowed token")
            grammar.accept_token(int(selection.token_id))
        if state.has_token_text_constraint:
            state.observe_selected_token_text(
                self.tokenizer.decode_token(int(selection.token_id)),
                remaining_tokens=int(request.max_tokens) - int(state.step_index),
                encode_text=self.tokenizer.encode,
            )
        return selection

    def __post_init__(self) -> None:
        self.backend = resolve_backend(self.backend)
        if not self.backend.startswith("hip_"):
            raise NemochonkCapabilityMiss(
                f"NemoChonk device runtime requires a HIP backend, got {self.backend!r}"
            )
        if self.backend != "hip_gfx1151":
            raise NemochonkCapabilityMiss(
                "NemoChonk device runtime supports hip_gfx1151 only, "
                f"got {self.backend!r}"
            )
        self._open_checkpoint()
        if self.execution_profile not in (None, "strict", "default"):
            raise ValueError(
                f"unsupported NemoChonk execution profile {self.execution_profile!r}"
            )
        self.context_length = (
            min(self.spec.max_position_embeddings, DEFAULT_CONTEXT_LENGTH)
            if self.context_length is None
            else self._validate_context(self.context_length)
        )
        self.max_prompt_tokens = self.context_length
        self.supports_speculative_mtp = self.spec.mtp is not None

    # -- construction ------------------------------------------------------
    def _open_checkpoint(self) -> None:
        """Set ``model_path``, ``spec`` and ``tokenizer``."""
        self.model_path = Path(self.weight_index.model_path).expanduser().resolve()
        self.spec = load_nemochonk_spec(self.weight_index)
        self.tokenizer = TekkenTokenizer.from_model_path(self.model_path)

    def _load_weights(self, target_arch: str) -> NemochonkDeviceWeights:
        use_w8_trunk = self.execution_profile != "strict"
        return NemochonkDeviceWeights(
            self.spec,
            self.weight_index,
            target_arch=target_arch,
            use_w8_trunk=use_w8_trunk,
            use_lowp_trunk=use_w8_trunk and resolve_lowp_trunk_enabled(),
        )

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
        if capacity is None:
            resolved = int(self.resident_capacity)
        else:
            resolved = int(capacity)
        if resolved <= 0:
            raise ValueError("NemoChonk serving capacity must be positive")
        if resolved > NemochonkResidentModelRunner.MAX_CAPACITY:
            raise NotImplementedError(
                f"the NemoChonk path serves at most "
                f"{NemochonkResidentModelRunner.MAX_CAPACITY} resident requests, "
                f"not {resolved}"
            )
        self.resident_capacity = resolved
        self.server_plain_ar_max_active_requests = resolved

    def prepare_request_scratch(
        self,
        *,
        max_prompt_tokens: int,
        max_new_tokens: int = 0,
        sampling_params: Any | None = None,
        max_batch_size: int = 1,
        release_after_probe: bool = True,
    ) -> dict[str, Any]:
        """Validate a server startup probe against the fixed resident slots."""

        del sampling_params, release_after_probe
        batch = int(max_batch_size)
        if batch <= 0:
            raise ValueError("max_batch_size must be positive")
        if batch > int(self.resident_capacity):
            raise NotImplementedError(
                f"the NemoChonk path serves at most {self.resident_capacity} "
                f"resident requests, not {batch}"
            )
        required = int(max_prompt_tokens) + max(0, int(max_new_tokens) - 1)
        if required <= 0 or required > self.context_length:
            raise ValueError(
                f"scratch probe length {required} exceeds context {self.context_length}"
            )
        return {
            "mode": "resident_fixed_slots",
            "batch_size": batch,
            "max_prompt_tokens": int(max_prompt_tokens),
            "context_length": int(self.context_length),
        }

    def create_resident_model_runner(self, *, capacity: int | None = None):
        """Create the per-slot scheduler-owned batched AR resident runner."""

        existing = getattr(self, "_resident_model_runner", None)
        if existing is not None:
            raise RuntimeError("NemoChonk resident model runner already exists")
        resolved = (
            int(self.resident_capacity) if capacity is None else int(capacity)
        )
        runner = NemochonkResidentModelRunner(self, capacity=resolved)
        self._resident_model_runner = runner
        return runner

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
            self._prefix_checkpoint_visual_tags = ()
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
        enable_thinking: bool | None = None,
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

    def reasoning_control_spec(self):
        from hipengine.chat.reasoning import ReasoningControlSpec
        return ReasoningControlSpec(
            native_levels=("low", "high", "max"),
            supports_off=False,
            default_level="high",
        )

    def render_chat_prompt(
        self,
        messages: Sequence[Any],
        *,
        tools: Sequence[Any] | None = None,
        enable_thinking: bool | None = None,
        add_generation_prompt: bool = True,
        reasoning_effort: str | None = None,
    ) -> str:
        special_markers = None
        if self.spec.vision is not None:
            from hipengine.generation.nemochonk_multimodal import NEMOCHONK_IMAGE_MARKER

            special_markers = {
                NEMOCHONK_IMAGE_MARKER: int(self.tokenizer.special_token_ids["[IMG]"])
            }
        return render_nemochonk_chat_prompt(
            messages,
            self.tokenizer,
            tools=tools,
            enable_thinking=enable_thinking,
            add_generation_prompt=add_generation_prompt,
            reasoning_effort=reasoning_effort,
            special_markers=special_markers,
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
    def _ensure_weights(self) -> NemochonkDeviceWeights:
        if self._weights is None:
            started = time.perf_counter()
            self._weights = self._load_weights(hip_target_arch_for_backend(self.backend))
            self._load_seconds = time.perf_counter() - started
        return self._weights

    def _ensure_runner(self) -> NemochonkDeviceRunner:
        """The one-request runner of the direct paths; serving has its own and never needs this one."""
        if self._runner is None:
            self._runner = NemochonkDeviceRunner(
                self.spec, self._ensure_weights(), context_length=self.context_length
            )
        return self._runner

    def _ensure_mtp_runner(
        self,
        *,
        state_slots: int = 1,
        kv_pool_pages: int | None = None,
    ) -> NemochonkMTPDeviceRunner:
        if self.spec.mtp is None:
            raise NemochonkCapabilityMiss(
                "checkpoint declares no MTP head; speculative MTP is unavailable"
            )
        if self.spec.mtp.n_layers != 1:
            raise NemochonkCapabilityMiss(
                f"MTP n_layers={self.spec.mtp.n_layers} is not implemented "
                "(only a single shared layer)"
            )
        requested_slots = int(state_slots)
        if self._mtp_runner is not None:
            if self._mtp_runner.state_slots >= requested_slots:
                return self._mtp_runner
            resident = self._resident_model_runner
            if resident is not None and resident._device_runner is not None:
                resident._device_runner.clear_prefix_checkpoint()
            self._mtp_runner.close()
            self._mtp_runner = None
        mtp_runner = NemochonkMTPDeviceRunner(
            self.spec,
            self._ensure_weights(),
            context_length=self.context_length,
            state_slots=requested_slots,
            kv_pool_pages=kv_pool_pages,
        )
        try:
            draft_bits = resolve_lowp_draft_head_bits()
            lowp_draft_supported = (
                self.spec.vocab_size % 32 == 0
                and self.spec.hidden_size % 128 == 0
            )
            if draft_bits is not None and lowp_draft_supported:
                bits, codes, scales = self._weights.ensure_lowp_lm_head(draft_bits)
                mtp_runner.enable_lowp_lm_head(bits, codes, scales)
            else:
                w8_weight, w8_scale = self._weights.ensure_w8_lm_head()
                mtp_runner.enable_w8_lm_head(w8_weight, w8_scale)
        except Exception:
            mtp_runner.close()
            raise
        self._mtp_runner = mtp_runner
        return mtp_runner

    def _ensure_vision_runner(self):
        if self._vision_runner is not None:
            return self._vision_runner
        vision = self.spec.vision
        if vision is None:
            raise NemochonkCapabilityMiss(
                "checkpoint declares no vision_encoder; image input is unavailable"
            )
        from hipengine.runtime.nemochonk_vision import NemochonkVisionRunner

        runner = NemochonkVisionRunner(
            self.weight_index,
            self.spec,
            backend=self.backend,
        )
        self._vision_runner = runner
        return runner

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._vision_runner is not None:
                self._vision_runner.close()
                self._vision_runner = None
            if self._resident_model_runner is not None:
                runner = self._resident_model_runner
                self._resident_model_runner = None
                try:
                    runner.close()
                except Exception:
                    pass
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

    def _multimodal_prompt_ids(
        self,
        prompt: Any,
        grids: Sequence[tuple[int, int]],
    ) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]:
        from hipengine.generation.nemochonk_multimodal import (
            NEMOCHONK_IMAGE_MARKER,
            expand_nemochonk_image_tokens,
        )

        vision = self.spec.vision
        if vision is None:
            raise NotImplementedError("checkpoint declares no vision_encoder")
        image_token = int(self.tokenizer.special_token_ids["[IMG]"])
        token_ids = getattr(prompt, "token_ids", None)
        if token_ids is not None:
            base = tuple(int(token) for token in token_ids)
        else:
            text = str(prompt)
            marker = NEMOCHONK_IMAGE_MARKER
            if marker not in text:
                if len(grids) and text.count("[IMG]") == len(grids):
                    text = text.replace("[IMG]", marker)
                elif grids:
                    text = "".join(marker for _ in grids) + text
            rendered = render_nemochonk_chat_prompt(
                [{"role": "user", "content": text}],
                self.tokenizer,
                enable_thinking=True,
                add_generation_prompt=True,
                special_markers={marker: image_token},
            )
            base = tuple(int(token) for token in rendered.token_ids)
        return expand_nemochonk_image_tokens(base, grids, vision)

    def count_multimodal_tokens(self, prompt: Any, image: Any) -> int:
        """Count expanded image-prompt tokens without loading the vision tower."""

        from hipengine.generation.nemochonk_multimodal import (
            nemochonk_image_grid,
            nemochonk_image_rgb,
            nemochonk_media_images,
        )

        with self._lock:
            self._require_open()
            vision = self.spec.vision
            if vision is None:
                raise NotImplementedError("checkpoint declares no vision_encoder")
            grids = []
            for value in nemochonk_media_images(image):
                rgb = nemochonk_image_rgb(value)
                grids.append(nemochonk_image_grid(rgb.shape[0], rgb.shape[1], vision))
            ids, _spans = self._multimodal_prompt_ids(prompt, grids)
            return len(ids)

    def generate_multimodal_detailed(
        self,
        prompt: Any,
        image: Any,
        request: GenerationRequest,
    ) -> GenerationOutput:
        """Encode ordered images and generate from the image-aware prompt."""

        from dataclasses import replace

        from hipengine.generation.nemochonk_multimodal import (
            nemochonk_embedding_overrides,
            nemochonk_media_images,
            preprocess_nemochonk_image,
        )

        self._validate_request(request)
        if len(request.prompts) != 1:
            raise ValueError("NemoChonk image generation requires one prompt per request")
        with self._lock:
            self._require_open()
            vision_config = self.spec.vision
            if vision_config is None:
                raise NotImplementedError("checkpoint declares no vision_encoder")
            raise_if_generation_deadline_expired(request)
            images = tuple(
                preprocess_nemochonk_image(value, vision_config)
                for value in nemochonk_media_images(image)
            )
            if not images:
                raise ValueError("NemoChonk image input requires at least one image")
            ids, spans = self._multimodal_prompt_ids(prompt, [item.grid for item in images])
            self._validate_prompt_length(len(ids), request.max_tokens)
            if request.max_tokens == 0:
                return GenerationOutput(
                    text="",
                    generated_token_ids=(),
                    prompt_tokens=len(ids),
                    finish_details=FinishDetails(
                        reason="length", length_limit=0, sampler_mode="greedy", phase="decode"
                    ),
                )
            vision = self._ensure_vision_runner()
            features = [vision.encode(item, request=request) for item in images]
            overrides = nemochonk_embedding_overrides(features, spans)
            from hipengine.generation.multimodal_prefix import (
                visual_content_tags,
                visual_tags_from_positions,
            )

            visual_tags = visual_tags_from_positions(
                len(ids),
                spans,
                visual_content_tags(features, namespace="nemochonk-v1"),
            )
            runner = self._ensure_runner()
            reuse_tokens = self._prefix_reuse_tokens(
                runner, request, ids, prompt_visual_tags=visual_tags
            )
            prepared = replace(request, prompts=(ids,))
            result = self._generate_row(
                runner,
                prepared,
                0,
                ids,
                reuse_tokens=reuse_tokens,
                embedding_overrides=overrides,
                visual_tags=visual_tags,
            )
            return replace(result, prompt_tokens=len(ids))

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

    def _decode_generated(
        self,
        generated: Sequence[int],
        *,
        finish_reason: str | None = None,
    ) -> str:
        """Decode output while omitting the terminal default EOS marker.

        NemoChonk keeps special tokens in decoded text so ``[THINK]`` and
        ``[TOOL_CALLS]`` survive for the chat parser. The default ``</s>`` EOS
        marker is still a stop marker rather than visible completion text.
        """

        tokens = list(int(token) for token in generated)
        if (
            tokens
            and finish_reason == "stop"
            and tokens[-1] == int(self.tokenizer.eos_id)
        ):
            tokens = tokens[:-1]
        return self.tokenizer.decode(tokens, skip_special=False)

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
        *,
        prompt_visual_tags: Sequence[int] | None = None,
    ) -> int:
        from hipengine.generation.multimodal_prefix import visual_prefix_tags_match

        if self._prefix_cache_mode == "off":
            return 0
        key = request.resident_session_key
        if key is None:
            if prompt_visual_tags is None:
                return 0
            entry = runner.match_prefix_entry(
                prompt_ids,
                prompt_visual_tags=prompt_visual_tags,
                ttl_seconds=_NEMOCHONK_PREFIX_CHECKPOINT_TTL_SECONDS,
            )
            if entry is None or not runner.restore_prefix_entry(entry):
                return 0
            self._prefix_checkpoint_tokens = entry.tokens
            self._prefix_checkpoint_key = None
            self._prefix_checkpoint_visual_tags = entry.visual_tags
            self._prefix_checkpoint_at = time.monotonic()
            return len(entry.tokens)
        tokens = self._prefix_checkpoint_tokens
        if (
            self._prefix_checkpoint_key != str(key)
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
        if not visual_prefix_tags_match(
            self._prefix_checkpoint_visual_tags, prompt_visual_tags, len(tokens)
        ):
            return 0
        if not runner.restore_prefix_checkpoint(
            len(tokens), visual_tags=prompt_visual_tags
        ):
            return 0
        return len(tokens)

    def _maybe_save_prefix_checkpoint(
        self,
        runner: NemochonkDeviceRunner,
        request: GenerationRequest,
        prompt_ids: Sequence[int],
        *,
        visual_tags: Sequence[int] | None = None,
    ) -> None:
        key = request.resident_session_key
        if self._prefix_cache_mode == "off":
            return
        if key is None and visual_tags is None:
            return
        if (
            key is not None
            and request.resident_session_cache_action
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
        prompt_tags = None
        if visual_tags is not None:
            tag_array = np.asarray(visual_tags, dtype=np.uint64).reshape(-1)
            if tag_array.size < position:
                raise ValueError("visual tags do not cover the prefix checkpoint position")
            prompt_tags = tuple(int(tag) for tag in tag_array[:position])
        runner.save_prefix_tokens(
            tokens,
            position,
            key=None if key is None else str(key),
            visual_tags=prompt_tags,
        )
        self._prefix_checkpoint_tokens = tokens
        self._prefix_checkpoint_key = None if key is None else str(key)
        self._prefix_checkpoint_at = time.monotonic()
        self._prefix_checkpoint_visual_tags = () if prompt_tags is None else prompt_tags

    def _prefill(
        self,
        runner: NemochonkDeviceRunner,
        prompt_ids: Sequence[int],
        *,
        reuse_tokens: int = 0,
        request: GenerationRequest | None = None,
        embedding_overrides: Mapping[int, np.ndarray] | None = None,
        visual_tags: Sequence[int] | None = None,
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
                embedding_overrides=embedding_overrides,
            )
            if request is not None and (
                embedding_overrides is None or visual_tags is not None
            ):
                self._maybe_save_prefix_checkpoint(
                    runner, request, prompt_ids, visual_tags=visual_tags
                )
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
            "suffix_lookup_hits": 0,
            "suffix_lookup_tokens": 0,
            "suffix_lookup_accepted": 0,
        }
        self.last_mtp_stats = None
        hidden = spec.hidden_size
        state = RowSamplingState(
            prompt_tokens=prompt_ids,
            seed=row_seed_for_index(request, row_index),
            row_index=row_index,
        )
        generated: list[int] = []
        suffix_drafter: SuffixDrafter | None = None
        finish_reason = "length"
        eos_token_id: int | None = None
        stop_sequence: tuple[int, ...] = ()
        stop_ids = set(request.stop_token_ids)
        configured_eos = (
            self.tokenizer.eos_id
            if request.eos_token_id is None
            else int(request.eos_token_id)
        )
        sampler_mode = "greedy"

        def emit(token_id: int) -> bool:
            nonlocal finish_reason, eos_token_id, stop_sequence
            generated.append(token_id)
            if suffix_drafter is not None:
                suffix_drafter.append(token_id)
            if token_id in stop_ids:
                finish_reason = "stop"
                eos_token_id = token_id
                return True
            if not request.ignore_eos and token_id == configured_eos:
                finish_reason = "stop"
                eos_token_id = token_id
                return True
            matched = _matched_stop_sequence(generated, request.stop_token_sequences)
            if matched:
                finish_reason = "stop"
                stop_sequence = matched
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
            suffix_drafter = SuffixDrafter(prompt_ids, tokenizer=self.tokenizer)
            root_token = runner.argmax_logits(logits_ptr, 1)[0]
            state.observe(root_token)
            done = emit(root_token)
            if not done:
                mtp_tokens = list(prompt_ids[1:]) + [root_token]
                mtp_runner.reset()
                mtp_runner.draft_prior_ptr = int(logits_ptr) if logits_ptr else 0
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
                    base_budget = max(1, min(depth_controller.depth, remaining))
                    cur_logits_ptr = draft_logits_ptr
                    cur_hidden_ptr = draft_hidden_ptr
                    cur_pos = mtp_runner.position
                    lookup_match = (
                        suffix_drafter.propose()
                        if suffix_drafter is not None
                        else None
                    )
                    lookup_tokens = (
                        lookup_match.tokens if lookup_match is not None else ()
                    )
                    if lookup_match is not None:
                        stats["suffix_lookup_hits"] += 1
                    first_candidate = mtp_runner.argmax_logits(cur_logits_ptr, 1)[0]
                    lookup_active = bool(
                        lookup_tokens and lookup_tokens[0] == first_candidate
                    )
                    budget = base_budget
                    if (
                        lookup_active
                        and lookup_match is not None
                        and lookup_match.match_length >= _SUFFIX_EXTEND_MIN_MATCH
                        and suffix_drafter is not None
                    ):
                        budget = max(
                            budget,
                            suffix_drafter.choose_draft_length(
                                len(lookup_tokens),
                                base_budget,
                                max_rows=min(_MAX_SUFFIX_VERIFY_ROWS, remaining),
                            ),
                        )
                    stats["drafts_drafted"] += budget
                    depths = stats["depth_histogram"]
                    depths[str(budget)] = depths.get(str(budget), 0) + 1
                    candidates: list[int] = [first_candidate]
                    lookup_positions: set[int] = set()
                    if budget > 1:
                        stats["mtp_forwards"] += 1
                        logits_ptr, hidden_ptr = mtp_runner.forward_device(
                            [first_candidate],
                            target_hidden_ptr=cur_hidden_ptr,
                            start_pos=cur_pos,
                            compute_logits=True,
                            return_hidden=True,
                        )
                        cur_logits_ptr = logits_ptr
                        cur_hidden_ptr = hidden_ptr
                        cur_pos += 1
                    for j in range(1, budget):
                        if lookup_active and j < len(lookup_tokens):
                            candidate = lookup_tokens[j]
                            lookup_positions.add(j)
                        else:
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
                        argmax_only=True,
                    )
                    target_ids = runner.argmax_logits(logits_ptr, batch_rows)
                    accepted_drafts = 0
                    stopped = False
                    correction: int | None = None
                    lookup_accepted = 0
                    lookup_outcomes: list[tuple[int, bool]] = []
                    for j in range(budget):
                        target_token = target_ids[j]
                        state.observe(target_token)
                        stopped = emit(target_token)
                        if target_token == candidates[j]:
                            accepted_drafts += 1
                            if j in lookup_positions:
                                lookup_accepted += 1
                                lookup_outcomes.append((j, True))
                            if stopped:
                                break
                            continue
                        if j in lookup_positions:
                            lookup_outcomes.append((j, False))
                        correction = target_token
                        break
                    stats["drafts_accepted"] += accepted_drafts
                    stats["suffix_lookup_tokens"] += len(lookup_positions)
                    stats["suffix_lookup_accepted"] += lookup_accepted
                    if lookup_outcomes and suffix_drafter is not None:
                        suffix_drafter.observe_lookup(lookup_outcomes)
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
                        if runner._lm_head_screen_enabled:
                            mtp_runner.draft_prior_ptr = int(
                                runner.ws["screen_coarse"]
                            ) + (accepted - 1) * spec.vocab_size * 4
                        else:
                            mtp_runner.draft_prior_ptr = 0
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
                    if runner._lm_head_screen_enabled:
                        mtp_runner.draft_prior_ptr = int(
                            runner.ws["screen_coarse"]
                        ) + (batch_rows - 1) * spec.vocab_size * 4
                    else:
                        mtp_runner.draft_prior_ptr = 0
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
        text = self._decode_generated(generated, finish_reason=finish_reason)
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
                prefix_cache_mode=self._prefix_cache_mode,
            ),
            finish_details=FinishDetails(
                reason=finish_reason,
                eos_token_id=eos_token_id,
                stop_sequence=stop_sequence,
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
            "suffix_lookup_hits": 0,
            "suffix_lookup_tokens": 0,
            "suffix_lookup_accepted": 0,
        }
        self.last_mtp_stats = None
        row_logits, target_hidden = self._prefill_with_hidden(runner, prompt_ids)
        state = RowSamplingState(
            prompt_tokens=prompt_ids,
            seed=row_seed_for_index(request, row_index),
            row_index=row_index,
        )
        generated: list[int] = []
        suffix_drafter: SuffixDrafter | None = None
        finish_reason = "length"
        eos_token_id: int | None = None
        stop_sequence: tuple[int, ...] = ()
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
            nonlocal finish_reason, eos_token_id, stop_sequence
            generated.append(token_id)
            if suffix_drafter is not None:
                suffix_drafter.append(token_id)
            if token_id in stop_ids:
                finish_reason = "stop"
                eos_token_id = token_id
                return True
            if not request.ignore_eos and token_id == configured_eos:
                finish_reason = "stop"
                eos_token_id = token_id
                return True
            matched = _matched_stop_sequence(generated, request.stop_token_sequences)
            if matched:
                finish_reason = "stop"
                stop_sequence = matched
                return True
            if len(generated) >= request.max_tokens:
                finish_reason = "length"
                return True
            return False

        suffix_drafter = SuffixDrafter(prompt_ids, tokenizer=self.tokenizer)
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
                base_budget = max(1, min(depth_controller.depth, remaining))
                cur_logits = draft_logits
                cur_hidden = draft_hidden
                cur_pos = mtp_runner.position
                lookup_match = (
                    suffix_drafter.propose() if suffix_drafter is not None else None
                )
                lookup_tokens = (
                    lookup_match.tokens if lookup_match is not None else ()
                )
                if lookup_match is not None:
                    stats["suffix_lookup_hits"] += 1
                first_candidate = int(np.argmax(cur_logits))
                lookup_active = bool(
                    lookup_tokens and lookup_tokens[0] == first_candidate
                )
                budget = base_budget
                if (
                    lookup_active
                    and lookup_match is not None
                    and lookup_match.match_length >= _SUFFIX_EXTEND_MIN_MATCH
                    and suffix_drafter is not None
                ):
                    budget = max(
                        budget,
                        suffix_drafter.choose_draft_length(
                            len(lookup_tokens),
                            base_budget,
                            max_rows=min(_MAX_SUFFIX_VERIFY_ROWS, remaining),
                        ),
                    )
                stats["drafts_drafted"] += budget
                depths = stats["depth_histogram"]
                depths[str(budget)] = depths.get(str(budget), 0) + 1
                candidates: list[int] = [first_candidate]
                lookup_positions: set[int] = set()
                if budget > 1:
                    stats["mtp_forwards"] += 1
                    step_logits, step_hidden = mtp_runner.forward(
                        [first_candidate],
                        cur_hidden[None, :],
                        start_pos=cur_pos,
                        compute_logits=True,
                        return_hidden=True,
                    )
                    cur_logits = np.asarray(step_logits[-1], dtype=np.float32)
                    cur_hidden = np.asarray(step_hidden[-1], dtype=np.float32)
                    cur_pos += 1
                for j in range(1, budget):
                    if lookup_active and j < len(lookup_tokens):
                        candidate = lookup_tokens[j]
                        lookup_positions.add(j)
                    else:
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
                lookup_accepted = 0
                lookup_outcomes: list[tuple[int, bool]] = []
                for j in range(budget):
                    target_token = select(batch_logits[j])
                    stopped = emit(target_token)
                    if target_token == candidates[j]:
                        accepted_drafts += 1
                        if j in lookup_positions:
                            lookup_accepted += 1
                            lookup_outcomes.append((j, True))
                        if stopped:
                            break
                        continue
                    if j in lookup_positions:
                        lookup_outcomes.append((j, False))
                    correction = target_token
                    break
                stats["drafts_accepted"] += accepted_drafts
                stats["suffix_lookup_tokens"] += len(lookup_positions)
                stats["suffix_lookup_accepted"] += lookup_accepted
                if lookup_outcomes and suffix_drafter is not None:
                    suffix_drafter.observe_lookup(lookup_outcomes)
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
        text = self._decode_generated(generated, finish_reason=finish_reason)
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
                prefix_cache_mode=self._prefix_cache_mode,
            ),
            finish_details=FinishDetails(
                reason=finish_reason,
                eos_token_id=eos_token_id,
                stop_sequence=stop_sequence,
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
        embedding_overrides: Mapping[int, np.ndarray] | None = None,
        visual_tags: Sequence[int] | None = None,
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
            logits_ptr, _ = runner.forward_device(
                part,
                compute_logits=last,
                embedding_overrides=embedding_overrides,
                argmax_only=last,
            )
            if embedding_overrides is None or visual_tags is not None:
                self._maybe_save_prefix_checkpoint(
                    runner, request, prompt_ids, visual_tags=visual_tags
                )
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
        stop_sequence: tuple[int, ...] = ()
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
            matched = _matched_stop_sequence(generated, request.stop_token_sequences)
            if matched:
                finish_reason = "stop"
                stop_sequence = matched
                break
            if step + 1 >= request.max_tokens:
                break
            logits_ptr, _ = runner.forward_device(
                [token_id], compute_logits=True, argmax_only=True
            )
            token_id = int(runner.argmax_logits(logits_ptr, 1)[0])
            state.observe(token_id)
        text = self._decode_generated(generated, finish_reason=finish_reason)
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
                stop_sequence=stop_sequence,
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
        embedding_overrides: Mapping[int, np.ndarray] | None = None,
        visual_tags: Sequence[int] | None = None,
    ) -> GenerationOutput:
        if _greedy_device_path_allowed(request):
            return self._generate_row_greedy_gpu(
                runner,
                request,
                row_index,
                prompt_ids,
                reuse_tokens=reuse_tokens,
                embedding_overrides=embedding_overrides,
                visual_tags=visual_tags,
            )
        started = time.perf_counter()
        row_logits = self._prefill(
            runner,
            prompt_ids,
            reuse_tokens=reuse_tokens,
            request=request,
            embedding_overrides=embedding_overrides,
            visual_tags=visual_tags,
        )
        state = self._row_sampling_state(request, prompt_ids, row_index)
        grammar = self._grammar_session(request)
        generated: list[int] = []
        finish_reason = "length"
        eos_token_id: int | None = None
        stop_sequence: tuple[int, ...] = ()
        stop_ids = set(request.stop_token_ids)
        configured_eos = (
            self.tokenizer.eos_id
            if request.eos_token_id is None
            else int(request.eos_token_id)
        )
        sampler_mode = "greedy"
        wants_logprobs = bool(request.logprobs or int(request.top_logprobs) > 0)
        token_logprobs: list[TokenLogprob] = []
        for step in range(request.max_tokens):
            raise_if_generation_deadline_expired(request)
            selection = self._select_token_for_row(
                row_logits,
                request,
                state,
                grammar,
            )
            sampler_mode = "greedy" if request.temperature <= 0.0 else str(selection.mode.value)
            token_id = int(selection.token_id)
            if wants_logprobs:
                token_logprobs.append(
                    _token_logprob(
                        self.tokenizer,
                        token_id,
                        selection.logprob,
                        selection.top_logprobs,
                    )
                )
            generated.append(token_id)
            if token_id in stop_ids:
                finish_reason = "stop"
                eos_token_id = token_id
                break
            if not request.ignore_eos and token_id == configured_eos:
                finish_reason = "stop"
                eos_token_id = token_id
                break
            matched = _matched_stop_sequence(generated, request.stop_token_sequences)
            if matched:
                finish_reason = "stop"
                stop_sequence = matched
                break
            if step + 1 >= request.max_tokens:
                break
            next_logits = runner.forward([token_id])
            row_logits = np.asarray(next_logits[0], dtype=np.float32)
        text = self._decode_generated(generated, finish_reason=finish_reason)
        self.last_generation_seconds = time.perf_counter() - started
        return GenerationOutput(
            text=text,
            token_logprobs=tuple(token_logprobs) if wants_logprobs else (),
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
                stop_sequence=stop_sequence,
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
        reused_tokens: int = 0,
        prefix_cache_mode: str = "off",
    ) -> GenerationTelemetry:
        cycles = max(0, int(stats.get("iterations", 0)))
        accepted = max(0, int(stats.get("drafts_accepted", 0)))
        drafted = max(0, int(stats.get("drafts_drafted", 0)))
        # The prompt-root token is emitted before the first speculative cycle;
        # every later token comes from a committed verify cycle, except tokens
        # produced by a sticky target-only AR fallback cycle.
        fallback_tokens = max(0, int(stats.get("ar_fallback_tokens", 0)))
        first_fallback_position = stats.get("first_fallback_position")
        if cycles <= 0:
            mtp_output_tokens = 0
        elif fallback_tokens and first_fallback_position is not None:
            mtp_output_tokens = max(0, int(first_fallback_position) - 1)
        else:
            mtp_output_tokens = max(0, int(generated_tokens) - 1)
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
            "plan_reason": "implemented_nemochonk_mtp_bf16_batched_chain",
            "cycles": cycles,
            "generated_draft_tokens": drafted,
            "accepted_draft_tokens": accepted,
            "selected_depth_histogram": histogram,
            "mtp_output_tokens": mtp_output_tokens,
            "ar_output_tokens_in_cycles": fallback_tokens,
            "first_fallback_position": first_fallback_position,
            "ar_step_reason_counts": (
                {"adaptive_mtp_ar_fallback": fallback_tokens}
                if fallback_tokens
                else {}
            ),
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
            diagnostics={
                "specdec2_mtp2": accounting,
                "prefix_cache": {
                    "mode": prefix_cache_mode,
                    "lookup": prefix_cache_mode != "off",
                    "matched_tokens": int(reused_tokens),
                    "reused_tokens": int(reused_tokens),
                    "prefilled_tokens": int(prompt_tokens) - int(reused_tokens),
                    "source_kind": "resident_session",
                },
            },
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
        if request.grammar is not None and speculative:
            blockers.append("grammar-constrained speculative decoding")
        if request.tool_call_constraint is not None:
            blockers.append("tool-call constraints")
        if request.json_object_close_forcing and speculative:
            blockers.append("json_object close forcing with speculative MTP")
        if (
            request.thinking_hard_token_cap is not None
            or request.thinking_close_token_ids
            or int(request.thinking_soft_close_window) > 0
        ):
            blockers.append("thinking budgets")
        if request.forced_tokens_pending or request.post_thinking_forced_tokens_pending:
            blockers.append("forced-token queues")
        if request.force_sequence_completion_token_sequences:
            blockers.append("forced sequence completion")
        if speculative and (request.logprobs or request.top_logprobs):
            blockers.append("logprobs with speculative MTP")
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


@dataclass(slots=True)
class _NemochonkResidentRow:
    request_id: int
    request: GenerationRequest
    prompt_ids: tuple[int, ...]
    row_index: int
    sampling: RowSamplingState
    grammar: Any | None = None
    slot: int | None = None
    prefill_tokens_seen: int = 0
    position: int = 0
    next_token: int | None = None
    generated_ids: list[int] = field(default_factory=list)
    generated_logprobs: list[TokenLogprob] = field(default_factory=list)
    next_token_logprob: TokenLogprob | None = None
    decoded_text: str = ""
    finish_details: FinishDetails | None = None
    sampler_mode: str = "greedy"
    lifetime: GenerationRequest | None = None
    reused_tokens: int = 0
    speculative: bool = False
    candidate_budget: int = 0
    depth_controller: _AdaptiveMTPDepth | None = None
    pending: deque[int] = field(default_factory=deque)
    verify_root: int | None = None
    mtp_ready: bool = False
    draft_next_token: int | None = None
    draft_hidden_buf: int = 0
    prompt_hidden_ptr: int = 0
    mtp_prefill_count: int = 0
    mtp_prefill_initialized: bool = False
    mtp_fallback_transitioned: bool = False
    mtp_stats: dict[str, Any] = field(default_factory=dict)


class NemochonkResidentModelRunner:
    """Scheduler-owned per-slot batched AR runner for NemoChonk.

    Each resident request owns a contiguous GDP/MQA state slot and an explicit
    token position. Decode forwards batch independent rows through one weight
    pass while attention and GDP recurrence stay per slot.
    """

    MAX_CAPACITY = 8
    EXECUTION_PATH = "nemochonk_resident_batch"
    supports_buffered_speculative_decode = True

    def __init__(self, generator: NemochonkGenerator, *, capacity: int) -> None:
        self.generator = generator
        self.capacity = int(capacity)
        if self.capacity <= 0 or self.capacity > self.MAX_CAPACITY:
            raise ValueError(
                f"NemoChonk resident capacity must be within [1, {self.MAX_CAPACITY}]"
            )
        self._prefill_chunk_size = 512
        self._packed_prefill_override: int | None = None
        self._device_runner: NemochonkDeviceRunner | None = None
        self._mtp_runner: NemochonkMTPDeviceRunner | None = None
        self._rows: dict[int, _NemochonkResidentRow] = {}
        self._outputs: dict[int, GenerationOutput] = {}
        self._free_slots: list[int] = list(range(self.capacity))
        self._prepared = False
        self._closed = False
        self._prefix_checkpoint_key: str | None = None
        self._prefix_checkpoint_tokens: tuple[int, ...] = ()
        self._prefix_checkpoint_at: float | None = None

    @property
    def active_request_ids(self) -> tuple[int, ...]:
        return tuple(self._rows)

    def prepare(self, *, max_sequence_length: int | None = None) -> None:
        if max_sequence_length is not None:
            required = int(max_sequence_length)
            if required <= 0 or required > self.generator.context_length:
                raise ValueError(
                    "NemoChonk resident max_sequence_length exceeds public context"
                )
        if self._prepared:
            return
        with self.generator._lock:
            if self._closed or self.generator._closed:
                raise RuntimeError("NemoChonk resident runner is closed")
            weights = self.generator._ensure_weights()
            self._device_runner = NemochonkDeviceRunner(
                self.generator.spec,
                weights,
                context_length=self.generator.context_length,
                state_slots=self.capacity,
                kv_pool_bytes=_KV_POOL_BYTES,
            )
            self._prepared = True

    def configure_engine_loop(self, config: Any) -> None:
        configure = getattr(self.generator, "configure_engine_loop", None)
        if callable(configure):
            configure(config)
        self._prefill_chunk_size = max(
            1, int(getattr(config, "max_prefill_chunk_tokens", 512))
        )
        if getattr(self.generator, "_prefix_cache_mode", "off") == "off":
            self._prefix_checkpoint_key = None
            self._prefix_checkpoint_tokens = ()
            self._prefix_checkpoint_at = None
            if self._device_runner is not None:
                self._device_runner.clear_prefix_checkpoint()

    def _device_prefill_budget(self, device: NemochonkDeviceRunner) -> int:
        """Prompt tokens to collect before a device call.

        Calls are wide until a request generates. From then on they stay at
        512 tokens, or at an explicit larger chunk, so that its output does not
        stop for seconds. Waiting requests gain nothing from short calls:
        prompts are read in order of arrival.
        """

        if self._prefill_chunk_size <= _PREFILL_STEP and not any(
            row.slot is not None and row.position >= len(row.prompt_ids) for row in self._rows.values()
        ):
            return max(1, min(int(device.max_tokens), _WIDE_PREFILL_TOKENS))
        return self._shared_prefill_budget(device)

    def _shared_prefill_budget(self, device: NemochonkDeviceRunner) -> int:
        return max(1, min(int(device.max_tokens), max(_PREFILL_STEP, int(self._prefill_chunk_size))))

    @staticmethod
    def _checkpoint_step(device: NemochonkDeviceRunner) -> int:
        return max(1, min(_PREFILL_STEP, int(device.max_tokens)))

    def _prefill_take(self, row: _NemochonkResidentRow, device: NemochonkDeviceRunner) -> int:
        """Tokens of the slices collected for ``row`` to run in one device call; 0 to wait for more."""

        collected = row.prefill_tokens_seen - row.position
        complete = row.prefill_tokens_seen == len(row.prompt_ids)
        if collected <= 0 or (not complete and collected < self._device_prefill_budget(device)):
            return 0
        take = min(collected, int(device.max_tokens))
        step = self._checkpoint_step(device)
        aligned = (row.position + take) // step * step - row.position
        if not complete:
            return aligned if aligned > 0 else take
        if aligned <= 0 or not self._prefix_checkpoints_wanted(row):
            return take
        # Stop at the last two checkpoint positions: the next prompt often differs shortly before the end.
        return aligned - step if aligned > step else aligned

    def _prefix_checkpoints_wanted(self, row: _NemochonkResidentRow) -> bool:
        action = row.request.resident_session_cache_action
        return getattr(self.generator, "_prefix_cache_mode", "off") != "off" and (
            action is None or action in _SAFE_RESIDENT_CACHE_ACTIONS
        )

    def _kv_pages_needed(self, row: _NemochonkResidentRow, device: NemochonkDeviceRunner) -> int:
        tokens = len(row.prompt_ids) + int(row.request.max_tokens) + _KV_DRAFT_TOKENS
        store = device.kv_store
        return min(store.max_pages_per_slot, store.prefix_pages_for_position(tokens))

    def plan_admission(self, pending: Sequence[RequestState], *, max_items: int) -> tuple[int, ...]:
        """The next requests, in order, whose prompt and output limit fit the free part of the KV pool.

        Stops at the first that does not fit, so that small requests cannot starve a large one. Pages held only
        by prefix checkpoints count as free: writing evicts those.
        """

        device = self._require_device_runner()
        free = device.kv_store.pool_pages - sum(
            self._kv_pages_needed(row, device) for row in self._rows.values() if row.slot is not None
        )
        selected: list[int] = []
        for request in tuple(pending)[: max(0, int(max_items))]:
            row = self._rows.get(int(request.request_id))
            if row is not None and int(row.request.max_tokens) > 0:
                free -= self._kv_pages_needed(row, device)
                if free < 0:
                    break
            selected.append(int(request.request_id))
        return tuple(selected)

    @property
    def packed_prefill_max_rows(self) -> int:
        """Pack only rows whose next chunks fit one device prefill call.

        Longer prompts keep one row per work item so ``protect_ttft`` does not
        hold an early completed row behind a multi-row long-prompt work item.
        """

        if self._packed_prefill_override is not None:
            return max(1, min(int(self._packed_prefill_override), self.capacity))
        if self._device_runner is None:
            return 1
        budget = self._shared_prefill_budget(self._device_runner)
        chunk_size = max(1, int(self._prefill_chunk_size))
        rows = [
            row
            for row in self._rows.values()
            if row.prefill_tokens_seen < len(row.prompt_ids)
        ]
        if len(rows) <= 1:
            return 1
        total = 0
        selected = 0
        for row in rows:
            remaining = len(row.prompt_ids) - int(row.prefill_tokens_seen)
            if remaining <= 0:
                continue
            next_chunk = min(remaining, chunk_size, budget)
            if total + next_chunk > budget:
                break
            total += next_chunk
            selected += 1
            if selected >= self.capacity:
                break
        return max(1, selected)

    @packed_prefill_max_rows.setter
    def packed_prefill_max_rows(self, value: int | None) -> None:
        if value is None:
            self._packed_prefill_override = None
            return
        resolved = int(value)
        if resolved <= 0:
            raise ValueError("packed_prefill_max_rows override must be positive")
        self._packed_prefill_override = resolved

    def prompt_tokens(self, prompt: Any) -> tuple[int, ...]:
        if isinstance(prompt, str):
            tokens = self.generator.tokenize(prompt)
        else:
            tokens = tuple(int(token) for token in prompt)
        if not tokens:
            raise ValueError("NemoChonk prompt produced no token IDs")
        return tokens

    def scheduler_max_new_tokens(self, request: GenerationRequest) -> int:
        return max(1, int(request.max_tokens))

    def register_batch(
        self,
        request_ids: Sequence[int],
        request: GenerationRequest,
        *,
        prompt_rows: Sequence[Sequence[int]],
    ) -> None:
        self.prepare()
        speculative_request = (
            request.speculative_mtp_static_eligibility is not None
            or request.speculative_mtp_automatic
        )
        self.generator._validate_request(request, speculative=speculative_request)
        ids = tuple(int(request_id) for request_id in request_ids)
        prompts = tuple(tuple(int(token) for token in row) for row in prompt_rows)
        if len(ids) != len(request.prompts) or len(prompts) != len(ids):
            raise ValueError(
                "NemoChonk request_ids, prompts, and prompt_rows must align"
            )
        for row_index, (request_id, prompt_ids) in enumerate(
            zip(ids, prompts, strict=True)
        ):
            if request_id in self._rows or request_id in self._outputs:
                raise ValueError(f"request_id {request_id} is already registered")
            if not prompt_ids:
                raise ValueError("NemoChonk prompt produced no token IDs")
            self.generator._validate_prompt_length(
                len(prompt_ids), int(request.max_tokens)
            )
            self._rows[request_id] = _NemochonkResidentRow(
                request_id=request_id,
                request=request,
                prompt_ids=prompt_ids,
                row_index=row_index,
                sampling=self.generator._row_sampling_state(
                    request, prompt_ids, row_index
                ),
                grammar=self.generator._grammar_session(request),
            )

    def speculative_desired_candidate_count(self, request: GenerationRequest) -> int:
        mtp = self.generator.spec.mtp
        if mtp is None:
            return 0
        return max(1, min(int(mtp.depth), max(1, int(request.max_tokens))))

    def register_speculative_request(
        self,
        request_id: int,
        desired: int,
        *,
        static_eligibility: Any = None,
    ) -> None:
        del static_eligibility
        row = self._row(request_id)
        self.generator._validate_request(row.request, speculative=True)
        mtp = self.generator.spec.mtp
        if mtp is None:
            raise NemochonkCapabilityMiss(
                "checkpoint declares no MTP head; speculative MTP is unavailable"
            )
        with self.generator._lock:
            self._mtp_runner = self.generator._ensure_mtp_runner(
                state_slots=self.capacity
            )
        row.speculative = True
        row.candidate_budget = max(1, min(int(desired), int(mtp.depth)))
        row.depth_controller = _mtp_depth_controller(self.generator, mtp)
        row.mtp_stats = {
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
            "requested_budget": row.depth_controller.max_depth,
            "candidate_budget": row.depth_controller.max_depth,
        }
        row.pending = deque()
        row.verify_root = None
        row.mtp_ready = False
        row.draft_next_token = None
        row.draft_hidden_buf = 0

    def bind_request_lifetime(
        self,
        request_ids: Sequence[int],
        request: GenerationRequest,
    ) -> None:
        for request_id in request_ids:
            row = self._rows.get(int(request_id))
            if row is not None:
                row.lifetime = request

    def request_cancel_reason(self, request_id: int) -> str | None:
        row = self._rows.get(int(request_id))
        if row is None or row.lifetime is None:
            return None
        token = row.lifetime.cancellation_token
        if token is not None and (
            getattr(token, "cancel_requested", False)
            or getattr(token, "cancelled", False)
        ):
            details = getattr(token, "finish_details", None)
            if details is not None and getattr(details, "deadline_exceeded", False):
                return "timeout"
            if details is not None and getattr(details, "reason", None) == "disconnect":
                return "disconnect"
            return "cancel"
        if generation_deadline_expired(row.lifetime.deadline_at):
            return "timeout"
        return None

    def _row(self, request_id: int) -> _NemochonkResidentRow:
        row = self._rows.get(int(request_id))
        if row is None:
            raise KeyError(f"unknown NemoChonk resident request_id {request_id}")
        return row

    def _require_device_runner(self) -> NemochonkDeviceRunner:
        if not self._prepared or self._device_runner is None:
            raise RuntimeError("NemoChonk resident runner is not prepared")
        return self._device_runner

    def reserve_admission(self, request: RequestState) -> None:
        row = self._row(request.request_id)
        if row.slot is not None:
            return
        if not self._free_slots:
            raise RuntimeError("NemoChonk resident runner has no free slot")
        slot = self._free_slots.pop(0)
        device = self._require_device_runner()
        device.reset_slot(slot)
        row.slot = slot
        row.prefill_tokens_seen = 0
        row.position = 0
        row.next_token = None
        row.generated_ids = []
        row.decoded_text = ""
        row.finish_details = None
        row.sampler_mode = "greedy"
        row.reused_tokens = 0
        row.pending = deque()
        row.verify_root = None
        row.mtp_ready = False
        row.draft_next_token = None
        row.draft_hidden_buf = 0
        if row.prompt_hidden_ptr:
            try:
                device.allocator.free(row.prompt_hidden_ptr)
            except KeyError:
                pass
            row.prompt_hidden_ptr = 0
        if row.speculative and self._mtp_runner is not None:
            self._mtp_runner.reset_slot(slot)
        row.sampling = self.generator._row_sampling_state(
            row.request, row.prompt_ids, row.row_index
        )
        row.grammar = self.generator._grammar_session(row.request)

    def rollback_admission(self, request: RequestState) -> None:
        row = self._rows.get(int(request.request_id))
        if row is not None:
            self._release_slot(row)

    def _release_slot(self, row: _NemochonkResidentRow) -> None:
        if self._device_runner is not None:
            for name in ("prompt_hidden_ptr", "draft_hidden_buf"):
                ptr = int(getattr(row, name))
                if ptr:
                    try:
                        self._device_runner.allocator.free(ptr)
                    except KeyError:
                        pass
                    setattr(row, name, 0)
        row.draft_next_token = None
        if row.slot is None:
            return
        slot = row.slot
        row.slot = None
        if row.speculative and self._mtp_runner is not None:
            self._mtp_runner.reset_slot(slot)
        row.pending = deque()
        row.mtp_ready = False
        row.verify_root = None
        if self._device_runner is not None:
            self._device_runner.kv_store.reset_slot(slot)  # the pages are shared with the other slots
        if slot not in self._free_slots:
            self._free_slots.append(slot)
            self._free_slots.sort()

    def _finish_details_for(
        self,
        row: _NemochonkResidentRow,
        token_id: int,
    ) -> FinishDetails | None:
        request = row.request
        stop_ids = set(int(item) for item in request.stop_token_ids)
        configured_eos = (
            self.generator.tokenizer.eos_id
            if request.eos_token_id is None
            else int(request.eos_token_id)
        )
        if token_id in stop_ids:
            return FinishDetails(
                reason="stop",
                eos_token_id=token_id,
                sampler_mode=row.sampler_mode,
                phase="decode",
            )
        if not request.ignore_eos and token_id == configured_eos:
            return FinishDetails(
                reason="stop",
                eos_token_id=token_id,
                sampler_mode=row.sampler_mode,
                phase="decode",
            )
        matched = _matched_stop_sequence(
            row.generated_ids, request.stop_token_sequences
        )
        if matched:
            return FinishDetails(
                reason="stop",
                stop_sequence=matched,
                sampler_mode=row.sampler_mode,
                phase="decode",
            )
        if len(row.generated_ids) >= int(request.max_tokens):
            return FinishDetails(
                reason="length",
                length_limit=int(request.max_tokens),
                sampler_mode=row.sampler_mode,
                phase="decode",
            )
        return None

    def _select_next_single(
        self,
        row: _NemochonkResidentRow,
        logits_ptr: int,
        *,
        row_index: int = 0,
        row_count: int = 1,
    ) -> int:
        device = self._require_device_runner()
        request = row.request
        index = int(row_index)
        if index < 0 or index >= int(row_count):
            raise ValueError("logits row index is outside the selected rows")
        row.next_token_logprob = None
        if _greedy_device_path_allowed(request):
            row_ptr = logits_ptr + index * self.generator.spec.vocab_size * 4
            token_id = int(device.argmax_logits(row_ptr, 1)[0])
            row.sampling.observe(token_id)
            row.sampler_mode = "greedy"
        else:
            logits = device.copy_logits_row(logits_ptr, index, int(row_count))
            selection = self.generator._select_token_for_row(
                logits,
                request,
                row.sampling,
                row.grammar,
            )
            token_id = int(selection.token_id)
            row.sampler_mode = (
                "greedy"
                if request.temperature <= 0.0
                else str(selection.mode.value)
            )
            if request.logprobs or int(request.top_logprobs) > 0:
                row.next_token_logprob = _token_logprob(
                    self.generator.tokenizer,
                    token_id,
                    selection.logprob,
                    selection.top_logprobs,
                )
        row.next_token = token_id
        return token_id

    def _prefix_reuse_tokens(self, row: _NemochonkResidentRow) -> int:
        if getattr(self.generator, "_prefix_cache_mode", "off") == "off":
            return 0
        device = self._require_device_runner()
        speculative = bool(getattr(row, "speculative", False))
        if speculative and not row.prompt_hidden_ptr:
            return 0
        mtp_runner = self._mtp_runner if speculative else None
        if speculative and mtp_runner is None:
            return 0
        entry = device.match_prefix_entry(
            row.prompt_ids,
            require_hidden=speculative,
            require_mtp=speculative,
            ttl_seconds=_NEMOCHONK_PREFIX_CHECKPOINT_TTL_SECONDS,
        )
        if entry is None:
            return 0
        assert row.slot is not None
        if not device.restore_prefix_entry(
            entry,
            slot=row.slot,
            hidden_dst=int(row.prompt_hidden_ptr) if speculative else 0,
            require_hidden=speculative,
            mtp_runner=mtp_runner,
            require_mtp=speculative,
        ):
            return 0
        if speculative:
            row.mtp_prefill_initialized = True
            row.mtp_prefill_count = int(entry.mtp_position)
        self._prefix_checkpoint_tokens = entry.tokens
        self._prefix_checkpoint_key = entry.key
        self._prefix_checkpoint_at = time.monotonic()
        return len(entry.tokens)

    def _maybe_save_prefix_checkpoint(
        self,
        row: _NemochonkResidentRow,
        position: int,
    ) -> None:
        if not self._prefix_checkpoints_wanted(row):
            return
        request = row.request
        device = self._require_device_runner()
        if position <= 0 or position % self._checkpoint_step(device) != 0:
            return
        if position > len(row.prompt_ids) or row.slot is None:
            return
        hidden_prefix_ptr = 0
        mtp_runner = None
        mtp_position = 0
        if row.speculative:
            if not row.prompt_hidden_ptr:
                return
            mtp_runner = self._mtp_runner
            if mtp_runner is None or not row.mtp_prefill_initialized:
                return
            if row.mtp_prefill_count != int(position) - 1:
                raise RuntimeError(
                    "NemoChonk MTP prefill position drifted before prefix save"
                )
            hidden_prefix_ptr = int(row.prompt_hidden_ptr)
            mtp_position = int(row.mtp_prefill_count)
        key = request.resident_session_key
        tokens = tuple(int(token) for token in row.prompt_ids[:position])
        device.save_prefix_tokens(
            tokens,
            position,
            slot=int(row.slot),
            key=None if key is None else str(key),
            hidden_prefix_ptr=hidden_prefix_ptr,
            mtp_runner=mtp_runner,
            mtp_position=mtp_position,
        )
        self._prefix_checkpoint_tokens = tokens
        self._prefix_checkpoint_key = None if key is None else str(key)
        self._prefix_checkpoint_at = time.monotonic()

    def _append_speculative_pending(
        self, row: _NemochonkResidentRow, token_id: int
    ) -> bool:
        token = int(token_id)
        row.pending.append(token)
        request = row.request
        stop_ids = set(int(item) for item in request.stop_token_ids)
        configured_eos = (
            self.generator.tokenizer.eos_id
            if request.eos_token_id is None
            else int(request.eos_token_id)
        )
        if token in stop_ids:
            return True
        if not request.ignore_eos and token == configured_eos:
            return True
        if _matched_stop_sequence(
            (*row.generated_ids, *row.pending), request.stop_token_sequences
        ):
            return True
        total = len(row.generated_ids) + len(row.pending)
        return total >= int(request.max_tokens)

    def _ensure_speculative_mtp_initialized(
        self,
        row: _NemochonkResidentRow,
        mtp_runner: NemochonkMTPDeviceRunner,
    ) -> None:
        if row.mtp_prefill_initialized:
            return
        if row.slot is None:
            raise RuntimeError("NemoChonk speculative row has no slot")
        mtp_runner.reset_slot(int(row.slot))
        row.mtp_prefill_initialized = True
        row.mtp_prefill_count = 0

    def _advance_speculative_mtp_prefill(
        self,
        row: _NemochonkResidentRow,
        device: NemochonkDeviceRunner,
        *,
        up_to: int,
    ) -> None:
        if not row.speculative or not row.prompt_hidden_ptr:
            return
        if int(row.request.max_tokens) == 0:
            return
        mtp_runner = self._mtp_runner
        if mtp_runner is None:
            raise RuntimeError("NemoChonk speculative row has no MTP runner")
        if row.slot is None:
            raise RuntimeError("NemoChonk speculative row has no slot")
        desired = max(0, min(int(up_to), len(row.prompt_ids)) - 1)
        if row.mtp_prefill_count >= desired:
            return
        self._ensure_speculative_mtp_initialized(row, mtp_runner)
        hidden = self.generator.spec.hidden_size
        slot = int(row.slot)
        while row.mtp_prefill_count < desired:
            start_count = int(row.mtp_prefill_count)
            take = min(mtp_runner.max_tokens, desired - start_count)
            tokens = tuple(
                int(token)
                for token in row.prompt_ids[
                    start_count + 1 : start_count + 1 + take
                ]
            )
            if len(tokens) != take:
                raise RuntimeError("NemoChonk MTP prefill token slice drifted")
            row.mtp_stats["mtp_forwards"] = int(
                row.mtp_stats.get("mtp_forwards", 0)
            ) + 1
            mtp_runner.forward_device(
                tokens,
                target_hidden_ptr=row.prompt_hidden_ptr
                + start_count * hidden * 2,
                start_pos=start_count,
                compute_logits=False,
                return_hidden=False,
                slot=slot,
            )
            row.mtp_prefill_count += take

    def _prime_speculative_row(
        self,
        row: _NemochonkResidentRow,
        device: NemochonkDeviceRunner,
        root_token: int,
    ) -> None:
        mtp_runner = self._mtp_runner
        if mtp_runner is None:
            raise RuntimeError("NemoChonk speculative row has no MTP runner")
        if row.slot is None:
            raise RuntimeError("NemoChonk speculative row has no slot")
        spec = self.generator.spec
        hidden = spec.hidden_size
        if not row.prompt_hidden_ptr:
            raise RuntimeError("NemoChonk speculative prefill lost its hidden buffer")
        self._advance_speculative_mtp_prefill(
            row, device, up_to=len(row.prompt_ids)
        )
        self._ensure_speculative_mtp_initialized(row, mtp_runner)
        root_pos = int(row.mtp_prefill_count)
        if root_pos != len(row.prompt_ids) - 1:
            raise RuntimeError(
                "NemoChonk MTP prefill did not reach the root token position"
            )
        slot = int(row.slot)
        row.mtp_stats["mtp_forwards"] = int(
            row.mtp_stats.get("mtp_forwards", 0)
        ) + 1
        logits_ptr, hidden_ptr = mtp_runner.forward_device(
            (int(root_token),),
            target_hidden_ptr=row.prompt_hidden_ptr + root_pos * hidden * 2,
            start_pos=root_pos,
            compute_logits=True,
            return_hidden=True,
            slot=slot,
        )
        row.mtp_prefill_count = root_pos + 1
        if logits_ptr == 0 or hidden_ptr == 0:
            raise RuntimeError("NemoChonk MTP prefill returned no draft logits")
        draft_next_token = int(mtp_runner.argmax_logits(logits_ptr, 1)[0])
        if not row.draft_hidden_buf:
            row.draft_hidden_buf = device.allocator.alloc(hidden * 2)
        mtp_runner.copy_hidden_row(row.draft_hidden_buf, int(hidden_ptr))
        try:
            device.allocator.free(row.prompt_hidden_ptr)
        except KeyError:
            pass
        row.prompt_hidden_ptr = 0
        row.pending = deque([int(root_token)])
        row.verify_root = int(root_token)
        row.draft_next_token = draft_next_token
        row.mtp_ready = True
        row.next_token = None

    def _run_speculative_cycles(
        self,
        rows: Sequence[_NemochonkResidentRow],
        device: NemochonkDeviceRunner,
    ) -> None:
        mtp_runner = self._mtp_runner
        if mtp_runner is None:
            raise RuntimeError("NemoChonk speculative decode has no MTP runner")
        spec = self.generator.spec
        hidden = spec.hidden_size
        # Each item is [row, candidates, budget, current_mtp_position].
        active_rows: list[tuple[_NemochonkResidentRow, int]] = []
        for row in rows:
            if row.slot is None or row.verify_root is None or not row.mtp_ready:
                raise RuntimeError("NemoChonk speculative row is not primed")
            controller = row.depth_controller
            if controller is None:
                raise RuntimeError("NemoChonk speculative row has no depth controller")
            remaining = int(row.request.max_tokens) - len(row.generated_ids)
            if remaining <= 0:
                continue
            active_rows.append((row, remaining))
        # Keep one depth for the whole resident batch so rows stay synchronized
        # and share verification and draft weight passes.
        group_depth = (
            min(int(row.depth_controller.depth) for row, _ in active_rows)
            if active_rows
            else 1
        )
        if len(active_rows) >= 8 and all(
            row.depth_controller is not None and bool(row.depth_controller.adaptive)
            for row, _ in active_rows
        ):
            # At full eight-row capacity depth 1 already amortizes weights and
            # matches or beats depth 3 even with perfect acceptance.
            group_depth = 1
        if active_rows and any(
            bool(row.depth_controller and row.depth_controller.ar_fallback)
            for row, _ in active_rows
        ):
            # One row below the AR-fallback acceptance floor makes the shared
            # target-only cycle faster than verifying drafts for the batch.
            for row, _ in active_rows:
                if row.depth_controller is not None:
                    row.depth_controller.ar_fallback = True
            group_depth = 0
        draft_items: list[list[Any]] = []
        for row, remaining in active_rows:
            controller = row.depth_controller
            assert controller is not None
            stats = row.mtp_stats
            stats["iterations"] = int(stats.get("iterations", 0)) + 1
            histogram = stats.setdefault("depth_histogram", {})
            if group_depth == 0:
                histogram["0"] = int(histogram.get("0", 0)) + 1
                draft_items.append([row, [], 0, int(row.position)])
                continue
            budget = max(1, min(group_depth, remaining))
            stats["drafts_drafted"] = int(stats.get("drafts_drafted", 0)) + budget
            histogram[str(budget)] = int(histogram.get(str(budget), 0)) + 1
            slot = int(row.slot)
            if row.draft_next_token is None or not row.draft_hidden_buf:
                raise RuntimeError("NemoChonk speculative row lost its draft state")
            cur_pos = mtp_runner.position_for(slot)
            if cur_pos != int(row.position):
                raise RuntimeError(
                    f"NemoChonk MTP position {cur_pos} drifted from target {row.position}"
                )
            draft_items.append(
                [row, [int(row.draft_next_token)], budget, cur_pos]
            )
        max_budget = max((int(item[2]) for item in draft_items), default=1)
        for step in range(1, max_budget):
            active = [item for item in draft_items if int(item[2]) > step]
            if not active:
                break
            segments: list[NemochonkMTPBatchSegment] = []
            for item in active:
                row = item[0]
                candidates = item[1]
                stats = row.mtp_stats
                stats["mtp_forwards"] = int(stats.get("mtp_forwards", 0)) + 1
                segments.append(
                    NemochonkMTPBatchSegment(
                        slot=int(row.slot),
                        token_ids=(int(candidates[-1]),),
                        target_hidden_ptr=int(row.draft_hidden_buf),
                        start_pos=int(item[3]),
                    )
                )
            logits_ptr, hidden_ptr = mtp_runner.forward_batch_device(
                segments,
                compute_logits=True,
                return_hidden=True,
            )
            next_tokens = mtp_runner.argmax_logits(
                int(logits_ptr), len(active)
            )
            for index, (item, token_id) in enumerate(
                zip(active, next_tokens, strict=True)
            ):
                row = item[0]
                item[1].append(int(token_id))
                if not row.draft_hidden_buf:
                    row.draft_hidden_buf = device.allocator.alloc(hidden * 2)
                mtp_runner.copy_hidden_row(
                    int(row.draft_hidden_buf),
                    int(hidden_ptr) + index * hidden * 2,
                )
                item[3] = int(item[3]) + 1
        cycle_width = max(1, len(draft_items))
        prepared: list[tuple[_NemochonkResidentRow, list[int], int]] = [
            (item[0], item[1], int(item[0].position)) for item in draft_items
        ]
        # Group verifications so the target all-logits workspace stays within
        # its row capacity; all eight depth-3 requests share one weight pass.
        max_group_rows = int(getattr(device, "MAX_LOGIT_ROWS", 32))
        groups: list[list[tuple[_NemochonkResidentRow, list[int], int]]] = []
        current: list[tuple[_NemochonkResidentRow, list[int], int]] = []
        width = 0
        for item in prepared:
            item_width = len(item[1]) + 1
            if current and width + item_width > max_group_rows:
                groups.append(current)
                current = []
                width = 0
            current.append(item)
            width += item_width
        if current:
            groups.append(current)
        for group in groups:
            segments: list[NemochonkBatchSegment] = []
            offsets: list[int] = []
            total_tokens = 0
            for row, candidates, start_pos in group:
                tokens = (int(row.verify_root),) + tuple(candidates)
                segments.append(
                    NemochonkBatchSegment(
                        slot=int(row.slot),
                        token_ids=tokens,
                        start_pos=int(start_pos),
                    )
                )
                offsets.append(total_tokens)
                total_tokens += len(tokens)
            for row, _candidates, _start_pos in group:
                widths = row.mtp_stats.setdefault("verification_batch_widths", {})
                widths[str(total_tokens)] = int(widths.get(str(total_tokens), 0)) + 1
            greedy_flags = [
                _greedy_device_path_allowed(row.request) for row, _c, _n in group
            ]
            if group_depth == 0:
                logits_ptr, hidden_ptr = device.forward_batch(
                    segments,
                    all_logits=True,
                    compute_logits=True,
                    argmax_only=all(greedy_flags),
                )
            else:
                logits_ptr, hidden_ptr = device.forward_batch(
                    segments,
                    all_logits=True,
                    compute_logits=True,
                    return_hidden=True,
                    exact_arithmetic=True,
                    save_snapshots=True,
                    argmax_only=all(greedy_flags),
                )
            argmax_tokens = (
                device.argmax_logits(logits_ptr, total_tokens)
                if any(greedy_flags)
                else None
            )
            # Each pending item is
            # (row, tokens, target_hidden_ptr, start_pos, last_row_offset).
            pending_mtp_updates: list[
                tuple[_NemochonkResidentRow, list[int], int, int, int]
            ] = []
            mtp_update_rows = 0
            for (row, candidates, start_pos), offset, greedy in zip(
                group, offsets, greedy_flags, strict=True
            ):
                stats = row.mtp_stats
                stats["target_forwards"] = int(stats.get("target_forwards", 0)) + 1
                stats["verification_rows"] = (
                    int(stats.get("verification_rows", 0)) + len(candidates) + 1
                )
                budget = len(candidates)
                accepted_drafts = 0
                stopped = False
                correction: int | None = None

                def select_target(row_index: int) -> int:
                    if greedy:
                        assert argmax_tokens is not None
                        token_id = int(argmax_tokens[offset + row_index])
                        row.sampling.observe(token_id)
                        row.sampler_mode = "greedy"
                        return token_id
                    logits = device.copy_logits_row(
                        logits_ptr, offset + row_index, total_tokens
                    )
                    selection = select_token(
                        logits,
                        row.request,
                        row.sampling,
                        token_text_for_id=self.generator.tokenizer.decode_token,
                    )
                    row.sampler_mode = (
                        "greedy"
                        if row.request.temperature <= 0.0
                        else str(selection.mode.value)
                    )
                    return int(selection.token_id)

                for j in range(budget):
                    target_token = select_target(j)
                    if self._append_speculative_pending(row, target_token):
                        stopped = True
                        break
                    if target_token == candidates[j]:
                        accepted_drafts += 1
                        continue
                    correction = target_token
                    break
                stats["drafts_accepted"] = (
                    int(stats.get("drafts_accepted", 0)) + accepted_drafts
                )
                if stopped:
                    continue
                controller = row.depth_controller
                if controller is not None:
                    controller.update(accepted_drafts, budget, width=cycle_width)
                slot = int(row.slot)
                if correction is not None:
                    stats["corrections"] = int(stats.get("corrections", 0)) + 1
                    stats.setdefault("correction_positions", []).append(accepted_drafts)
                    accepted = 1 + accepted_drafts
                    device.restore_gdp_snapshot(accepted, slot=slot)
                    row.position = int(start_pos) + accepted
                    trim_pos = int(start_pos) + accepted - 1
                    mtp_runner.trim(trim_pos, slot=slot)
                    stats["mtp_forwards"] = int(stats.get("mtp_forwards", 0)) + 1
                    pending_mtp_updates.append(
                        (
                            row,
                            [int(correction)],
                            int(hidden_ptr)
                            + (offset + accepted - 1) * hidden * 2,
                            trim_pos,
                            mtp_update_rows,
                        )
                    )
                    mtp_update_rows += 1
                    row.verify_root = int(correction)
                    continue
                bonus = select_target(budget)
                if budget == 0:
                    # Hand the row to the plain AR decode path after this
                    # target-only step.  ``bonus`` is emitted by decode_batch
                    # in this same tick, so no pending queue or MTP update is
                    # needed and subsequent ticks pay no speculative overhead.
                    stats["ar_fallback_tokens"] = (
                        int(stats.get("ar_fallback_tokens", 0)) + 1
                    )
                    if stats.get("first_fallback_position") is None:
                        stats["first_fallback_position"] = len(row.generated_ids)
                    row.position = int(start_pos) + 1
                    row.pending.clear()
                    row.speculative = False
                    row.mtp_fallback_transitioned = True
                    row.next_token = int(bonus)
                    row.next_token_logprob = None
                    row.verify_root = None
                    continue
                stats["bonus_tokens"] = int(stats.get("bonus_tokens", 0)) + 1
                if self._append_speculative_pending(row, bonus):
                    continue
                batch_rows = budget + 1
                row.position = int(start_pos) + batch_rows
                trim_pos = mtp_runner.position_for(slot)
                mtp_runner.trim(trim_pos, slot=slot)
                stats["mtp_forwards"] = int(stats.get("mtp_forwards", 0)) + 1
                last_draft = int(candidates[-1])
                pending_mtp_updates.append(
                    (
                        row,
                        [last_draft, int(bonus)],
                        int(hidden_ptr)
                        + (offset + batch_rows - 2) * hidden * 2,
                        trim_pos,
                        mtp_update_rows + 1,
                    )
                )
                mtp_update_rows += 2
                row.verify_root = int(bonus)
            if not pending_mtp_updates:
                continue
            update_segments = [
                NemochonkMTPBatchSegment(
                    slot=int(row.slot),
                    token_ids=tuple(tokens),
                    target_hidden_ptr=target_hidden_ptr,
                    start_pos=start_pos,
                )
                for (
                    row,
                    tokens,
                    target_hidden_ptr,
                    start_pos,
                    _last_row,
                ) in pending_mtp_updates
            ]
            update_logits, update_hidden = mtp_runner.forward_batch_device(
                update_segments,
                compute_logits=True,
                return_hidden=True,
            )
            update_next_tokens = mtp_runner.argmax_logits(
                int(update_logits), len(pending_mtp_updates)
            )
            for (
                row,
                _tokens,
                _target_hidden_ptr,
                _start_pos,
                last_row,
            ), token_id in zip(
                pending_mtp_updates, update_next_tokens, strict=True
            ):
                row.draft_next_token = int(token_id)
                if not row.draft_hidden_buf:
                    row.draft_hidden_buf = device.allocator.alloc(hidden * 2)
                mtp_runner.copy_hidden_row(
                    int(row.draft_hidden_buf),
                    int(update_hidden) + last_row * hidden * 2,
                )

    def prefill_batch(self, work: WorkItem, *, commit: bool) -> None:
        if not commit:
            raise ValueError("NemoChonk resident prefill requires commit=True")
        device = self._require_device_runner()
        active_rows: list[_NemochonkResidentRow] = []
        for request_id, token_row in zip(
            work.request_ids, work.token_rows, strict=True
        ):
            row = self._row(request_id)
            deadline_request = row.lifetime or row.request
            raise_if_generation_deadline_expired(deadline_request)
            chunk = tuple(int(token) for token in token_row)
            start = row.prefill_tokens_seen
            if chunk != row.prompt_ids[start : start + len(chunk)]:
                raise RuntimeError(
                    f"NemoChonk prefill chunk drift for request_id {request_id}"
                )
            if row.slot is None:
                raise RuntimeError(
                    f"NemoChonk request {request_id} has no reserved slot"
                )
            if not chunk:
                continue
            if (
                row.speculative
                and row.prompt_hidden_ptr == 0
                and int(row.request.max_tokens) > 0
            ):
                row.prompt_hidden_ptr = device.allocator.alloc(
                    len(row.prompt_ids) * device.spec.hidden_size * 2
                )
            if row.prefill_tokens_seen == 0 and row.position == 0:
                reuse = self._prefix_reuse_tokens(row)
                if reuse:
                    row.position = reuse
                    row.reused_tokens = reuse
            row.prefill_tokens_seen += len(chunk)
            if int(row.request.max_tokens) == 0:
                continue
            active_rows.append(row)
        if not active_rows:
            return
        hidden = device.spec.hidden_size
        chunk_budget = self._device_prefill_budget(device)
        while True:
            batch_entries: list[tuple[_NemochonkResidentRow, tuple[int, ...], bool, int]] = []
            total_tokens = 0
            for row in active_rows:
                deadline_request = row.lifetime or row.request
                raise_if_generation_deadline_expired(deadline_request)
                take = self._prefill_take(row, device)
                if not take:
                    continue
                is_last = row.position + take == len(row.prompt_ids)
                if batch_entries and total_tokens + take > chunk_budget:
                    continue
                part = row.prompt_ids[row.position : row.position + take]
                hidden_dst = (
                    row.prompt_hidden_ptr + int(row.position) * hidden * 2
                    if row.speculative
                    else 0
                )
                batch_entries.append((row, part, is_last, hidden_dst))
                total_tokens += take
                if total_tokens >= chunk_budget:
                    break
            if not batch_entries:
                break
            segments = [
                NemochonkBatchSegment(
                    slot=int(row.slot),
                    token_ids=part,
                    start_pos=int(row.position),
                )
                for row, part, _is_last, _hidden_dst in batch_entries
            ]
            selected_indices = tuple(
                index
                for index, (_row, _part, is_last, _hidden_dst) in enumerate(
                    batch_entries
                )
                if is_last
            )
            logits_ptr, _ = device.forward_batch(
                segments,
                all_logits=False,
                compute_logits=bool(selected_indices),
                segment_hidden_dsts=tuple(
                    hidden_dst for _row, _part, _is_last, hidden_dst in batch_entries
                ),
                logit_segment_indices=(
                    selected_indices if selected_indices else None
                ),
            )
            selected_output_index = {
                batch_index: output_index
                for output_index, batch_index in enumerate(selected_indices)
            }
            for batch_index, (row, part, is_last, _hidden_dst) in enumerate(
                batch_entries
            ):
                row.position += len(part)
                self._advance_speculative_mtp_prefill(
                    row, device, up_to=row.position
                )
                self._maybe_save_prefix_checkpoint(row, row.position)
                if is_last:
                    if logits_ptr == 0:
                        raise RuntimeError(
                            "NemoChonk prompt pass returned no logits"
                        )
                    root_token = self._select_next_single(
                        row,
                        logits_ptr,
                        row_index=selected_output_index[batch_index],
                        row_count=len(selected_indices),
                    )
                    if row.speculative:
                        self._prime_speculative_row(row, device, root_token)
                raise_if_generation_deadline_expired(row.lifetime or row.request)

    @staticmethod
    def _speculative_batch_ready(
        rows: Sequence[_NemochonkResidentRow],
    ) -> bool:
        """Run a resident MTP cycle only when every row's pending queue drained."""
        return all(not row.pending for row in rows)

    def decode_batch(
        self,
        work: WorkItem,
        *,
        commit: bool,
    ) -> tuple[GeneratedToken, ...]:
        if not commit:
            raise ValueError("NemoChonk resident decode requires commit=True")
        device = self._require_device_runner()
        events: list[GeneratedToken] = []
        advancing: list[tuple[_NemochonkResidentRow, int]] = []
        speculative_rows: list[_NemochonkResidentRow] = []
        for request_id in work.request_ids:
            row = self._row(request_id)
            deadline_request = row.lifetime or row.request
            raise_if_generation_deadline_expired(deadline_request)
            if int(row.request.max_tokens) == 0:
                continue
            if row.prefill_tokens_seen != len(row.prompt_ids):
                raise RuntimeError("NemoChonk resident row is not fully prefilled")
            if row.speculative:
                if not row.mtp_ready:
                    raise RuntimeError("NemoChonk speculative row is not primed")
                speculative_rows.append(row)
            elif row.next_token is None:
                raise RuntimeError("NemoChonk resident row has no next token")
        if speculative_rows and self._speculative_batch_ready(speculative_rows):
            self._run_speculative_cycles(speculative_rows, device)
        for request_id in work.request_ids:
            row = self._row(request_id)
            deadline_request = row.lifetime or row.request
            raise_if_generation_deadline_expired(deadline_request)
            if int(row.request.max_tokens) == 0:
                finish = FinishDetails(
                    reason="length",
                    length_limit=0,
                    sampler_mode=row.sampler_mode,
                    phase="decode",
                )
                events.append(
                    GeneratedToken(
                        int(request_id),
                        0,
                        finished=True,
                        stream_chunk=GenerationStreamChunk(
                            text="",
                            finish_details=finish,
                            generated_token_ids=(),
                        ),
                    )
                )
                continue
            if row.speculative:
                if not row.pending:
                    # Wait for the rest of the speculative batch to drain its
                    # pending tokens so the next cycle keeps every row together.
                    continue
                token_id = int(row.pending.popleft())
            else:
                if row.next_token is None:
                    raise RuntimeError("NemoChonk resident row has no next token")
                token_id = int(row.next_token)
            row.generated_ids.append(token_id)
            token_logprob: TokenLogprob | None = None
            if not row.speculative and (
                row.request.logprobs or int(row.request.top_logprobs) > 0
            ):
                token_logprob = row.next_token_logprob
                if token_logprob is None or token_logprob.token_id != token_id:
                    raise RuntimeError(
                        "NemoChonk resident logprob is missing for the emitted token"
                    )
                row.generated_logprobs.append(token_logprob)
                row.next_token_logprob = None
            finish = self._finish_details_for(row, token_id)
            decode_ids = row.generated_ids
            if (
                finish is not None
                and finish.reason == "stop"
                and int(token_id) == int(self.generator.tokenizer.eos_id)
            ):
                decode_ids = row.generated_ids[:-1]
            full_text = self.generator.tokenizer.decode(
                decode_ids, skip_special=False, final=finish is not None
            )
            if not full_text.startswith(row.decoded_text):
                raise RuntimeError(
                    "NemoChonk incremental decode diverged from full decode"
                )
            piece = full_text[len(row.decoded_text) :]
            row.decoded_text = full_text
            if finish is not None:
                row.finish_details = finish
            elif not row.speculative:
                advancing.append((row, token_id))
            events.append(
                GeneratedToken(
                    int(request_id),
                    token_id,
                    finished=finish is not None,
                    stream_chunk=GenerationStreamChunk(
                        text=piece,
                        token_logprobs=(
                            (token_logprob,) if token_logprob is not None else ()
                        ),
                        finish_details=finish,
                        generated_token_ids=(
                            tuple(row.generated_ids)
                            if finish is not None
                            else None
                        ),
                    ),
                )
            )
        if advancing:
            segments = [
                NemochonkBatchSegment(
                    slot=int(row.slot),
                    token_ids=(int(token_id),),
                    start_pos=int(row.position),
                )
                for row, token_id in advancing
            ]
            greedy_allowed = [
                _greedy_device_path_allowed(row.request)
                for row, _token_id in advancing
            ]
            logits_ptr, _ = device.forward_batch(
                segments,
                all_logits=True,
                compute_logits=True,
                argmax_only=all(greedy_allowed),
            )
            for row, _token_id in advancing:
                row.position += 1
            argmax_tokens: list[int] | None = None
            if any(greedy_allowed):
                argmax_tokens = device.argmax_logits(logits_ptr, len(advancing))
            for index, (row, _token_id) in enumerate(advancing):
                row.next_token_logprob = None
                if greedy_allowed[index]:
                    assert argmax_tokens is not None
                    next_token = int(argmax_tokens[index])
                    row.sampling.observe(next_token)
                    row.sampler_mode = "greedy"
                else:
                    logits = device.copy_logits_row(
                        logits_ptr, index, len(advancing)
                    )
                    selection = self.generator._select_token_for_row(
                        logits,
                        row.request,
                        row.sampling,
                        row.grammar,
                    )
                    next_token = int(selection.token_id)
                    row.sampler_mode = (
                        "greedy"
                        if row.request.temperature <= 0.0
                        else str(selection.mode.value)
                    )
                    if row.request.logprobs or int(row.request.top_logprobs) > 0:
                        row.next_token_logprob = _token_logprob(
                            self.generator.tokenizer,
                            next_token,
                            selection.logprob,
                            selection.top_logprobs,
                        )
                row.next_token = next_token
                deadline_request = row.lifetime or row.request
                raise_if_generation_deadline_expired(deadline_request)
        return tuple(events)

    def compact_batch(self, moves: Sequence[SlotMove]) -> None:
        # State slots are owned independently of scheduler physical slots and
        # keyed by request id, so scheduler compaction needs no state copy.
        del moves

    def reclaim(self, completed: CompletedRequest) -> None:
        request_id = int(completed.request_id)
        row = self._rows.pop(request_id, None)
        if row is None:
            return
        finish = row.finish_details
        if completed.finish_reason in {"cancel", "disconnect", "timeout"}:
            finish = completed.finish_details
        if finish is None:
            finish = completed.finish_details
        generated = tuple(int(token) for token in row.generated_ids)
        if row.speculative or row.mtp_fallback_transitioned:
            stats = row.mtp_stats
            stats["emitted_tokens"] = len(generated)
            telemetry = self.generator._mtp_telemetry(
                stats,
                prompt_tokens=len(row.prompt_ids),
                generated_tokens=len(generated),
                sampler_mode=row.sampler_mode,
                execution_path="nemochonk_resident_mtp_batch",
                reused_tokens=row.reused_tokens,
                prefix_cache_mode=self.generator._prefix_cache_mode,
            )
        else:
            telemetry = self.generator._prefix_cache_telemetry(
                prompt_tokens=len(row.prompt_ids),
                generated_tokens=len(generated),
                reused_tokens=row.reused_tokens,
            )
        self._outputs[request_id] = GenerationOutput(
            text=self.generator._decode_generated(
                generated,
                finish_reason=None if finish is None else finish.reason,
            ),
            token_logprobs=(
                ()
                if row.speculative
                else tuple(row.generated_logprobs)
            ),
            generated_token_ids=generated,
            prompt_tokens=len(row.prompt_ids),
            telemetry=telemetry,
            finish_details=finish,
        )
        self._release_slot(row)

    def has_outputs(self, request_ids: Sequence[int]) -> bool:
        return all(int(request_id) in self._outputs for request_id in request_ids)

    def missing_outputs(self, request_ids: Sequence[int]) -> list[int]:
        return [
            int(request_id)
            for request_id in request_ids
            if int(request_id) not in self._outputs
        ]

    def take_outputs(
        self, request_ids: Sequence[int]
    ) -> list[GenerationOutput]:
        return [self._outputs.pop(int(request_id)) for request_id in request_ids]

    def discard(self, request_ids: Sequence[int]) -> None:
        for request_id in request_ids:
            rid = int(request_id)
            row = self._rows.pop(rid, None)
            if row is not None:
                self._release_slot(row)
            self._outputs.pop(rid, None)

    def finalize_batch(
        self,
        request: GenerationRequest,
        request_ids: Sequence[int],
        outputs: Sequence[GenerationOutput],
    ) -> None:
        output_tuple = tuple(outputs)
        self.generator.last_generation_outputs = output_tuple
        self.generator.last_batch_generation = {
            "path": self.EXECUTION_PATH,
            "backend": self.generator.backend,
            "quant": getattr(
                self.generator.model_plugin,
                "default_quant",
                NEMOCHONK_DEFAULT_QUANT,
            ),
            "batch_size": len(output_tuple),
            "group_rows": len(output_tuple),
            "physical_batch_rows": self.capacity,
            "request_ids": [int(request_id) for request_id in request_ids],
            "prompt_lengths": [
                len(request.prompt_token_ids(index, self.generator.tokenize))
                for index in range(len(request.prompts))
            ],
            "generated_lengths": [
                len(output.generated_token_ids or ()) for output in output_tuple
            ],
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with self.generator._lock:
            for row in tuple(self._rows.values()):
                self._release_slot(row)
            self._rows.clear()
            self._outputs.clear()
            if self._device_runner is not None:
                self._device_runner.clear_prefix_checkpoint()
                self._device_runner.close()
                self._device_runner = None
            self._prefix_checkpoint_key = None
            self._prefix_checkpoint_tokens = ()
            self._prefix_checkpoint_at = None
            if getattr(self.generator, "_resident_model_runner", None) is self:
                self.generator._resident_model_runner = None
            self._prepared = False

@dataclass
class NemochonkTernaryGenerator(NemochonkGenerator):
    """NemoChonk text generator on the packed weights of a ternary GGUF."""

    _host: NemochonkGGUFWeights = field(init=False, repr=False)

    def _open_checkpoint(self) -> None:
        if self.execution_profile == "strict":
            raise NemochonkCapabilityMiss(
                "ternary NemoChonk weights have no strict profile: every product uses int8 activations or BF16 weights"
            )
        self.model_path = Path(self.model_path).expanduser().resolve()
        self._host = NemochonkGGUFWeights(self.model_path)
        self.spec = self._host.spec
        self.tokenizer = TekkenTokenizer.from_gguf_metadata(self._host.metadata)
        if self.tokenizer.vocab_size != self.spec.vocab_size:
            raise NemochonkCapabilityMiss(
                f"the GGUF has {self.tokenizer.vocab_size} tokens for a vocabulary of {self.spec.vocab_size}"
            )

    def _load_weights(self, target_arch: str) -> NemochonkDeviceWeights:
        return NemochonkTernaryDeviceWeights(self._host, target_arch=target_arch)


def _make_generator(
    *,
    model_path: str | Path,
    weight_index: WeightIndex,
    model_plugin: Any,
    backend: str,
    max_sequence_length: int | None = None,
    execution_profile: str | None = None,
    generator_type: type[NemochonkGenerator] = NemochonkGenerator,
) -> NemochonkGenerator:
    generator = generator_type(
        model_path=model_path,
        weight_index=weight_index,
        model_plugin=model_plugin,
        backend=backend,
        execution_profile=execution_profile,
    )
    if max_sequence_length is not None:
        generator.declare_max_sequence_length(int(max_sequence_length))
    return generator


def make_nemochonk_generator_gfx1151(**kwargs: Any) -> NemochonkGenerator:
    return _make_generator(backend="hip_gfx1151", **kwargs)


def make_nemochonk_ternary_generator_gfx1151(**kwargs: Any) -> NemochonkGenerator:
    return _make_generator(backend="hip_gfx1151", generator_type=NemochonkTernaryGenerator, **kwargs)


register_text_generator(
    model=NEMOCHONK.name,
    backend="hip_gfx1151",
    quant=NEMOCHONK_DEFAULT_QUANT,
    factory=make_nemochonk_generator_gfx1151,
)
register_text_generator(
    model=NEMOCHONK.name,
    backend="hip_gfx1151",
    quant=NEMOCHONK_TERNARY_QUANT,
    factory=make_nemochonk_ternary_generator_gfx1151,
)

__all__ = [
    "NemochonkGenerator",
    "NemochonkTernaryGenerator",
    "make_nemochonk_generator_gfx1151",
    "make_nemochonk_ternary_generator_gfx1151",
    "render_nemochonk_chat_prompt",
]
