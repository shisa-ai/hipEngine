"""Public generation for NemoChonk / Mistral Large 5 checkpoints."""

from __future__ import annotations

import functools
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from hipengine.chat.nemochonk import MistralV15ToolParser
from hipengine.core.hip import get_hip_runtime
from hipengine.dispatch import RequestState, SlotMove, WorkItem
from hipengine.generation.batch_scheduler import CompletedRequest, GeneratedToken
from hipengine.generation.deadline import (
    generation_deadline_expired,
    raise_if_generation_deadline_expired,
)
from hipengine.generation.finish import answer_end, visible_tokens
from hipengine.generation.prompt_images import (
    ImageRows,
    PromptImage,
    PromptImages,
    RecentImages,
    prompt_images,
)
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
from hipengine.generation.nemochonk_suffix import SuffixDrafter
from hipengine.speculative.draft_policy import ChainPolicy, CopyDrafts, CycleCosts, rows_worth_checking
from hipengine.generation.sampling import (
    RowSamplingState,
    row_seed_for_index,
    sampler_fast_path_blockers,
    select_token,
)
from hipengine.kernels.backends import hip_target_arch_for_backend, resolve_backend
from hipengine.kvcache.prompt_reuse import STORED_PROMPT_BYTES, PromptReuse, PromptRun
from hipengine.loading.nemochonk import load_nemochonk_spec
from hipengine.loading.nemochonk_gguf import NemochonkGGUFWeights
from hipengine.loading.safetensors import WeightIndex
from hipengine.models.nemochonk import (
    NEMOCHONK,
    NEMOCHONK_DEFAULT_QUANT,
    NEMOCHONK_TERNARY_QUANT,
    NemochonkCapabilityMiss,
    NemochonkSpec,
)
from hipengine.runtime.context_length import default_context_length, weight_file_bytes
from hipengine.runtime.nemochonk_device import (
    NemochonkBatchSegment,
    NemochonkDeviceRunner,
    NemochonkDeviceWeights,
    NemochonkMTPBatchSegment,
    NemochonkMTPDeviceRunner,
    NemochonkSlot,
    PromptHiddenRows,
    resolve_lowp_trunk_enabled,
)
from hipengine.runtime.nemochonk_residency import available_host_bytes
from hipengine.runtime.nemochonk_ternary import (
    TERNARY_PREFIX_BYTES, NemochonkTernaryDeviceWeights, ternary_serving_limits,
)
from hipengine.tokenization.nemochonk import TekkenStreamDecoder, TekkenTokenizer

_NEMOCHONK_RESIDENT_PATH = "nemochonk_device_prefill_then_decode"
_SUFFIX_EXTEND_MIN_MATCH = 8
_MAX_SUFFIX_VERIFY_ROWS = 7


# The window without --max-context-tokens where memory is short; otherwise it grows to the model's length.
# KV storage is allocated up front: about 8 KiB per token for the 422B model. It costs no speed.
DEFAULT_CONTEXT_LENGTH = 32768
# Requests share a KV pool of this size, or of one full context if that is larger. Each reserves room for its
# prompt and output limit, and waits in the queue until that is free.
_KV_POOL_BYTES = 4 << 30
# Within the memory budget, aim for this many full contexts while prefixes are stored. A server with one
# slot would otherwise drop one conversation's prefix as soon as another of similar length runs.
_KV_PREFIX_CONTEXTS = 4
# Rejected drafts are written past the last token of a request.
_KV_DRAFT_TOKENS = 16
# Prompt tokens per device call while other requests generate, and between two positions where a prompt can be stored.
_PREFILL_STEP = 512
# The same while none does. The 422B model gains nothing from larger calls, and only between calls can a request
# be cancelled.
_WIDE_PREFILL_TOKENS = 4096


# How deep a request drafts, from the probabilities of the draft head.
_CHAIN = ChainPolicy()
# Nano on a Radeon 8060S, in units of one more row of a check, 3.3 ms: a pass of n requests takes 13.5 ms + 5.0 ms
# each, the rows of their drafts come on top, and the head takes 1.0 ms for a token of each request.
_COSTS = CycleCosts(fixed=4.0, request=0.5)
_HEAD_COST = 0.3
# Most tokens that a request copies from earlier text for one check.
_COPIED_DRAFTS = 7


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
        self.confident_depth = 0  # Set where the probabilities of the drafts choose the depth.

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
        # resident runner reconsiders the decision when the batch narrows.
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
    # LLM publishes a checkpoint default before device placement is known.
    # With mapped banks, rejected suffixes also cost PCIe transfers.
    if explicit is None or getattr(generator, "speculative_candidate_budget_is_default", False):
        weights = getattr(generator, "_weights", None)
        if weights is not None and weights.residency.cold:
            return _AdaptiveMTPDepth(1, adaptive=False)
    if explicit is None:
        return _AdaptiveMTPDepth(int(mtp.depth), adaptive=True)
    controller = _AdaptiveMTPDepth(
        max(1, min(int(mtp.depth), int(explicit))), adaptive=False
    )
    # A depth that somebody asked for is exact.
    if getattr(generator, "speculative_candidate_budget_is_default", False) and controller.max_depth > 1:
        controller.confident_depth = max(_CHAIN.max_drafts, controller.max_depth)
    return controller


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
    _recent_images: RecentImages = field(default_factory=RecentImages, init=False, repr=False)
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)
    _closed: bool = field(default=False, init=False, repr=False)
    _load_seconds: float | None = field(default=None, init=False, repr=False)
    last_generation_seconds: float | None = field(default=None, init=False, repr=False)
    last_mtp_stats: dict[str, Any] | None = field(default=None, init=False, repr=False)
    _reuse: PromptReuse = field(init=False, repr=False)
    _grammar_tokenizer: Any | None = field(default=None, init=False, repr=False)

    chat_tool_parser: MistralV15ToolParser = field(
        default_factory=MistralV15ToolParser, init=False, repr=False
    )
    supports_speculative_mtp = False
    drafts_image_prompts = True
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
    _automatic_prefix_limit = STORED_PROMPT_BYTES
    _automatic_draft_slots = 3  # Most running requests with which one that did not ask for drafts gets them.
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

    @property
    def supports_vision(self) -> bool:
        return self.spec.vision is not None

    def expand_prompt_images(
        self, ids: Sequence[int], images: Sequence[PromptImage],
    ) -> tuple[tuple[int, ...], PromptImages]:
        """The IDs with each ``[IMG]`` expanded to its image's tokens, and where the images sit."""

        from hipengine.generation.nemochonk_multimodal import expand_nemochonk_images

        if self.spec.vision is None:
            raise NotImplementedError("checkpoint declares no vision_encoder")
        return expand_nemochonk_images(ids, images, self.spec.vision)

    def _image_rows(self, prompt: Any, request: Callable[[], GenerationRequest]) -> ImageRows | None:
        """The rows of the prompt's images. ``request()`` is whose deadline and cancellation stop an encode."""

        images = prompt_images(prompt)
        if images is None:
            return None
        from hipengine.generation.nemochonk_multimodal import preprocess_nemochonk_image

        def encode(image: PromptImage) -> np.ndarray:
            vision = self._ensure_vision_runner()
            return vision.encode(preprocess_nemochonk_image(image.pixels, self.spec.vision), request=request())

        return ImageRows(images, encode, self.spec.hidden_size, self._recent_images)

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
        if self.backend not in ("hip_gfx1151", "hip_gfx1100"):
            raise NemochonkCapabilityMiss(
                "NemoChonk device runtime requires hip_gfx1151 or hip_gfx1100, "
                f"got {self.backend!r}"
            )
        # Shared pages are only safe with the thread that runs the model.
        limit = self._automatic_prefix_limit if self.context_length is None else STORED_PROMPT_BYTES
        self._reuse = PromptReuse(0, lock=self._lock, limit=limit)
        self._open_checkpoint()
        if self.execution_profile not in (None, "strict", "default"):
            raise ValueError(
                f"unsupported NemoChonk execution profile {self.execution_profile!r}"
            )
        self.context_length = (
            self._default_context()
            if self.context_length is None
            else self._validate_context(self.context_length)
        )
        self.max_prompt_tokens = self._reuse.context = self.context_length
        self.supports_speculative_mtp = self.spec.mtp is not None

    # -- construction ------------------------------------------------------
    def _open_checkpoint(self) -> None:
        """Set ``model_path``, ``spec`` and ``tokenizer``."""
        self.model_path = Path(self.weight_index.model_path).expanduser().resolve()
        self.spec = load_nemochonk_spec(self.weight_index)
        self.tokenizer = TekkenTokenizer.from_model_path(self.model_path)

    def _load_weights(self, target_arch: str) -> NemochonkDeviceWeights:
        use_w8_trunk = self.execution_profile != "strict"
        resident = self._resident_model_runner
        return NemochonkDeviceWeights(
            self.spec,
            self.weight_index,
            target_arch=target_arch,
            use_w8_trunk=use_w8_trunk,
            use_lowp_trunk=use_w8_trunk and resolve_lowp_trunk_enabled(),
            context_length=self.context_length,
            state_slots=resident.capacity if resident is not None else 1,
            kv_pool_bytes=_KV_POOL_BYTES,
            prefix_contexts=_KV_PREFIX_CONTEXTS if self.prefix_cache_mode != 'off' else 0,
        )

    def _default_context(self) -> int:
        blocks = [block for block in self.spec.blocks if not block.is_gdp]
        per_token = 2 * (len(blocks) * 2 * self.spec.kv_width
                         + sum(block.has_indexer for block in blocks) * self.spec.index_head_dim)
        if self.spec.mtp is not None:  # Its one layer keeps the same.
            per_token += 2 * (2 * self.spec.kv_width + self.spec.mtp.dsa_head_dim)
        return default_context_length(
            self.spec.max_position_embeddings, per_token, self._weight_bytes(),
            at_least=DEFAULT_CONTEXT_LENGTH,
        )

    def _weight_bytes(self) -> int:
        return weight_file_bytes(self.model_path)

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
        self.context_length = self.max_prompt_tokens = self._reuse.context = requested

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
        return self._reuse.mode

    def configure_engine_loop(self, config: Any) -> None:
        """Bind the serving prefix-cache mode (``--prefix-cache``)."""

        self._reuse.configure(config)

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
            self._mtp_runner.close()
            self._mtp_runner = None
        weights = self._ensure_weights()
        if kv_pool_pages is None and weights.runtime_plan is not None:
            kv_pool_pages = weights.runtime_plan.draft_pages
        if kv_pool_pages is None:  # A page of the draft head always goes with one of the target.
            resident = self._resident_model_runner
            target = self._runner if resident is None else resident._device_runner
            kv_pool_pages = None if target is None else target.kv_store.pool_pages
        mtp_runner = self._reuse.with_room(
            lambda: NemochonkMTPDeviceRunner(
                self.spec,
                weights,
                context_length=self.context_length,
                state_slots=requested_slots,
                kv_pool_pages=kv_pool_pages,
            )
        )
        try:
            # Only proposals read this head; the target checks them with its own.
            packed_draft_supported = (
                self.spec.vocab_size % 32 == 0
                and self.spec.hidden_size % 128 == 0
            )
            if packed_draft_supported:
                bits, codes, scales = self._weights.ensure_lowp_lm_head(4)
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

        runner = self._reuse.with_room(
            lambda: NemochonkVisionRunner(
                self.weight_index, self.spec, backend=self.backend, weights=self._vision_weights()
            )
        )
        self._vision_runner = runner
        return runner

    def _vision_weights(self) -> dict[str, np.ndarray] | None:
        """The vision tower's tensors if they are not in ``weight_index``."""
        return None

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
            try:
                self._reuse.close()
            finally:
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
                images = self._image_rows(request.prompts[row_index], lambda: request)
                slot = NemochonkSlot(runner, step=min(_PREFILL_STEP, runner.max_tokens))
                with self._reuse.prompt(
                    slot, prompt_ids[row_index], None if images is None else images.tags
                ) as run:
                    outputs.append(
                        self._generate_row(
                            runner,
                            request,
                            row_index,
                            prompt_ids[row_index],
                            run,
                            images=images,
                        )
                    )
            return tuple(outputs)

    def image_prompt(self, prompt: Any, media: Any) -> PreparedPromptInput:
        """A prompt text and its images. Text that is not a rendered chat becomes one user turn."""

        from hipengine.generation.nemochonk_multimodal import nemochonk_image_rgb, nemochonk_media_images

        if self.spec.vision is None:
            raise NotImplementedError("checkpoint declares no vision_encoder")
        images = [PromptImage(nemochonk_image_rgb(value)) for value in nemochonk_media_images(media)]
        ids = getattr(prompt, "token_ids", None)
        if ids is None:
            texts = str(prompt).split("[IMG]")
            if len(texts) != len(images) + 1:  # No marker for each image: they come before the text.
                texts = [""] * len(images) + [str(prompt)]
            parts: list[dict[str, str]] = [{"type": "text", "text": texts[0]}]
            for text in texts[1:]:
                parts += [{"type": "image"}, {"type": "text", "text": text}]
            prompt = render_nemochonk_chat_prompt(
                [{"role": "user", "content": parts}], self.tokenizer, enable_thinking=True,
            )
            ids = prompt.token_ids
        ids, placed = self.expand_prompt_images(ids, images)
        return PreparedPromptInput(str(prompt), ids, media=placed)

    def count_multimodal_tokens(self, prompt: Any, image: Any) -> int:
        """Count expanded image-prompt tokens without loading the vision tower."""

        with self._lock:
            self._require_open()
            return len(self.image_prompt(prompt, image))

    def generate_multimodal_detailed(
        self,
        prompt: Any,
        image: Any,
        request: GenerationRequest,
    ) -> GenerationOutput:
        """Generate from one prompt and its ordered images."""

        if len(request.prompts) != 1:
            raise ValueError("NemoChonk image generation requires one prompt per request")
        return self.generate_detailed(replace(request, prompts=(self.image_prompt(prompt, image),)))[0]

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

    def _decode_generated(self, generated: Sequence[int], ended: FinishDetails | None) -> str:
        """The text without what ended it.

        Other special tokens stay, so that the chat parser sees ``[THINK]`` and ``[TOOL_CALLS]``.
        """

        return self.tokenizer.decode(visible_tokens([int(token) for token in generated], ended), skip_special=False)

    def _telemetry(self, run: PromptRun, generated_tokens: int) -> GenerationTelemetry:
        return GenerationTelemetry(
            decode_state=DecodeState(
                prompt_tokens=run.prompt_tokens,
                generated_tokens=int(generated_tokens),
                step_index=int(generated_tokens),
                execution_path=self.execution_path,
            ),
            event="generation_complete",
            diagnostics={"prefix_cache": run.diagnostics()},
        )

    def _read_prompt(
        self,
        runner: NemochonkDeviceRunner,
        prompt_ids: Sequence[int],
        run: PromptRun,
        forward: Callable[[Sequence[int], bool], Any],
    ) -> Any:
        """Run ``forward(part, last)`` over what the cache did not restore. Returns its last result."""

        at = run.start
        if not at:
            runner.reset()
        while True:
            part = prompt_ids[at : at + run.take(at, runner.max_tokens)]
            at += len(part)
            last = at == len(prompt_ids)
            result = forward(part, last)
            run.done(at)
            if last:
                return result

    @staticmethod
    def _draft_head_reads(
        mtp_runner: NemochonkMTPDeviceRunner,
        prompt_ids: Sequence[int],
        hidden: PromptHiddenRows,
        start: int,
        end: int,
        stats: dict[str, Any],
        *,
        slot: int = 0,
        images: ImageRows | None = None,
    ) -> None:
        """Take the draft head from ``start`` to ``end``. It reads token n + 1 with the target's hidden row n."""

        for at in range(start, end, mtp_runner.max_tokens):
            stats["mtp_forwards"] = int(stats.get("mtp_forwards", 0)) + 1
            mtp_runner.forward_device(
                tuple(int(token) for token in prompt_ids[at + 1 : min(end, at + mtp_runner.max_tokens) + 1]),
                target_hidden_ptr=hidden.row(at),
                start_pos=at,
                compute_logits=False,
                return_hidden=False,
                slot=slot,
                images=images,
            )

    def _read_prompt_for_drafts(
        self,
        runner: NemochonkDeviceRunner,
        mtp_runner: NemochonkMTPDeviceRunner,
        prompt_ids: Sequence[int],
        hidden: PromptHiddenRows,
        stats: dict[str, Any],
        images: ImageRows | None,
    ) -> tuple[PromptRun, int]:
        """Read the prompt, with the draft head one token behind the target. Returns the target's logits."""

        slot = NemochonkSlot(
            runner, step=min(_PREFILL_STEP, runner.max_tokens), draft=mtp_runner, hidden=hidden
        )

        def forward(part: Sequence[int], last: bool) -> int:
            at = runner.position
            logits_ptr, _ = runner.forward_device(
                part, compute_logits=last, hidden_dst=hidden.write(at, len(part)), images=images
            )
            # Before the state is stored, which has to have both.
            self._draft_head_reads(
                mtp_runner, prompt_ids, hidden, mtp_runner.position, runner.position - 1, stats, images=images
            )
            return logits_ptr

        with self._reuse.prompt(slot, prompt_ids, None if images is None else images.tags) as run:
            if not run.start:
                mtp_runner.reset_slot(0)
            return run, self._read_prompt(runner, prompt_ids, run, forward)

    def _generate_row_mtp_gpu(
        self,
        runner: NemochonkDeviceRunner,
        mtp_runner: NemochonkMTPDeviceRunner,
        request: GenerationRequest,
        row_index: int,
        prompt_ids: Sequence[int],
        images: ImageRows | None = None,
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
        ended = FinishDetails(reason="length", length_limit=request.max_tokens, phase="decode")
        sampler_mode = "greedy"

        def emit(token_id: int) -> bool:
            nonlocal ended
            generated.append(token_id)
            if suffix_drafter is not None:
                suffix_drafter.append(token_id)
            ended = answer_end(request, generated, self.tokenizer.eos_id, phase="decode")
            return ended is not None

        prefill_rows = _prompt_hidden_rows(self, runner, len(prompt_ids), runner.runtime.malloc)
        prefill_hidden = prefill_rows.ptr
        try:
            run, logits_ptr = self._read_prompt_for_drafts(runner, mtp_runner, prompt_ids, prefill_rows, stats, images)
            suffix_drafter = SuffixDrafter(prompt_ids, tokenizer=self.tokenizer)
            root_token = runner.argmax_logits(logits_ptr, 1)[0]
            state.observe(root_token)
            done = emit(root_token)
            if not done:
                root = len(prompt_ids) - 1
                mtp_runner.set_draft_prior(runner.row_scores(logits_ptr, 0))
                stats["mtp_forwards"] += 1
                draft_logits_ptr, draft_hidden_ptr = mtp_runner.forward_device(
                    [root_token],
                    target_hidden_ptr=prefill_rows.row(root),
                    start_pos=root,
                    compute_logits=True,
                    return_hidden=True,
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
                    target_scores = logits_ptr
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
                        mtp_runner.set_draft_prior(runner.row_scores(target_scores, accepted - 1))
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
                    mtp_runner.set_draft_prior(runner.row_scores(target_scores, batch_rows - 1))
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
        text = self._decode_generated(generated, ended)
        stats["emitted_tokens"] = len(generated)
        self.last_mtp_stats = stats
        self.last_generation_seconds = time.perf_counter() - started
        return GenerationOutput(
            text=text,
            generated_token_ids=tuple(generated),
            prompt_tokens=len(prompt_ids),
            telemetry=self._mtp_telemetry(
                stats,
                run,
                generated_tokens=len(generated),
                sampler_mode=sampler_mode,
                execution_path="nemochonk_mtp_device_resident",
            ),
            finish_details=replace(ended, sampler_mode=sampler_mode),
        )

    def _generate_row_mtp(
        self,
        runner: NemochonkDeviceRunner,
        mtp_runner: NemochonkMTPDeviceRunner,
        request: GenerationRequest,
        row_index: int,
        prompt_ids: Sequence[int],
        images: ImageRows | None = None,
    ) -> GenerationOutput:
        if _greedy_device_path_allowed(request):
            return self._generate_row_mtp_gpu(
                runner, mtp_runner, request, row_index, prompt_ids, images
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
        state = RowSamplingState(
            prompt_tokens=prompt_ids,
            seed=row_seed_for_index(request, row_index),
            row_index=row_index,
        )
        generated: list[int] = []
        suffix_drafter: SuffixDrafter | None = None
        ended = FinishDetails(reason="length", length_limit=request.max_tokens, phase="decode")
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
            nonlocal ended
            generated.append(token_id)
            if suffix_drafter is not None:
                suffix_drafter.append(token_id)
            ended = answer_end(request, generated, self.tokenizer.eos_id, phase="decode")
            return ended is not None

        suffix_drafter = SuffixDrafter(prompt_ids, tokenizer=self.tokenizer)
        hidden_rows = _prompt_hidden_rows(self, runner, len(prompt_ids), runner.runtime.malloc)
        try:
            run, logits_ptr = self._read_prompt_for_drafts(runner, mtp_runner, prompt_ids, hidden_rows, stats, images)
            root_token = select(runner.copy_logits_row(logits_ptr, 0, 1))
            done = emit(root_token)
            if not done:
                # The head pairs the root token x_n with h_{n-1} and predicts x_{n+1}.
                root = len(prompt_ids) - 1
                stats["mtp_forwards"] += 1
                step_logits, step_hidden = mtp_runner.forward(
                    [root_token],
                    target_hidden_ptr=hidden_rows.row(root),
                    start_pos=root,
                    compute_logits=True,
                    return_hidden=True,
                )
                draft_logits = np.asarray(step_logits[-1], dtype=np.float32)
                draft_hidden = np.asarray(step_hidden[-1], dtype=np.float32)
        finally:
            runner.runtime.free(hidden_rows.ptr)
        if not done:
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
        text = self._decode_generated(generated, ended)
        stats["emitted_tokens"] = len(generated)
        self.last_mtp_stats = stats
        self.last_generation_seconds = time.perf_counter() - started
        return GenerationOutput(
            text=text,
            generated_token_ids=tuple(generated),
            prompt_tokens=len(prompt_ids),
            telemetry=self._mtp_telemetry(
                stats,
                run,
                generated_tokens=len(generated),
                sampler_mode=sampler_mode,
                execution_path="nemochonk_mtp_host_sampled",
            ),
            finish_details=replace(ended, sampler_mode=sampler_mode),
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
            resident = self._resident_model_runner
            if resident is not None and any(
                row.speculative and row.slot is not None for row in resident._rows.values()
            ):
                raise RuntimeError("the draft head is in use by requests of the engine loop")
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
                        self._image_rows(request.prompts[row_index], lambda: request),
                    )
                )
            return tuple(outputs)

    def _generate_row_greedy_gpu(
        self,
        runner: NemochonkDeviceRunner,
        request: GenerationRequest,
        row_index: int,
        prompt_ids: Sequence[int],
        run: PromptRun,
        *,
        images: ImageRows | None = None,
    ) -> GenerationOutput:
        """Pure greedy AR path keeping logits on device for GPU argmax."""

        started = time.perf_counter()
        logits_ptr, _ = self._read_prompt(
            runner,
            prompt_ids,
            run,
            lambda part, last: runner.forward_device(
                part, compute_logits=last, images=images, argmax_only=last
            ),
        )
        if logits_ptr == 0:
            raise RuntimeError("the NemoChonk prompt pass returned no logits")
        state = RowSamplingState(
            prompt_tokens=prompt_ids,
            seed=row_seed_for_index(request, row_index),
            row_index=row_index,
        )
        generated: list[int] = []
        ended = FinishDetails(reason="length", length_limit=request.max_tokens, phase="decode")
        token_id = int(runner.argmax_logits(logits_ptr, 1)[0])
        state.observe(token_id)
        for step in range(request.max_tokens):
            raise_if_generation_deadline_expired(request)
            generated.append(token_id)
            ended = answer_end(request, generated, self.tokenizer.eos_id, phase="decode")
            if ended is not None:
                break
            logits_ptr, _ = runner.forward_device(
                [token_id], compute_logits=True, argmax_only=True
            )
            token_id = int(runner.argmax_logits(logits_ptr, 1)[0])
            state.observe(token_id)
        text = self._decode_generated(generated, ended)
        self.last_generation_seconds = time.perf_counter() - started
        return GenerationOutput(
            text=text,
            generated_token_ids=tuple(generated),
            prompt_tokens=len(prompt_ids),
            telemetry=self._telemetry(run, len(generated)),
            finish_details=replace(ended, sampler_mode="greedy"),
        )

    def _generate_row(
        self,
        runner: NemochonkDeviceRunner,
        request: GenerationRequest,
        row_index: int,
        prompt_ids: Sequence[int],
        run: PromptRun,
        *,
        images: ImageRows | None = None,
    ) -> GenerationOutput:
        if _greedy_device_path_allowed(request):
            return self._generate_row_greedy_gpu(
                runner,
                request,
                row_index,
                prompt_ids,
                run,
                images=images,
            )
        started = time.perf_counter()
        logits = self._read_prompt(
            runner,
            prompt_ids,
            run,
            lambda part, last: runner.forward(part, compute_logits=last, images=images),
        )
        row_logits = np.asarray(logits[0], dtype=np.float32)
        state = self._row_sampling_state(request, prompt_ids, row_index)
        grammar = self._grammar_session(request)
        generated: list[int] = []
        ended = FinishDetails(reason="length", length_limit=request.max_tokens, phase="decode")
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
            ended = answer_end(request, generated, self.tokenizer.eos_id, phase="decode")
            if ended is not None:
                break
            next_logits = runner.forward([token_id])
            row_logits = np.asarray(next_logits[0], dtype=np.float32)
        text = self._decode_generated(generated, ended)
        self.last_generation_seconds = time.perf_counter() - started
        return GenerationOutput(
            text=text,
            token_logprobs=tuple(visible_tokens(token_logprobs, ended)) if wants_logprobs else (),
            generated_token_ids=tuple(generated),
            prompt_tokens=len(prompt_ids),
            telemetry=self._telemetry(run, len(generated)),
            finish_details=replace(ended, sampler_mode=sampler_mode),
        )

    @staticmethod
    def _mtp_telemetry(
        stats: dict[str, Any],
        run: PromptRun,
        *,
        generated_tokens: int,
        sampler_mode: str,
        execution_path: str,
    ) -> GenerationTelemetry:
        cycles = max(0, int(stats.get("iterations", 0)))
        accepted = max(0, int(stats.get("drafts_accepted", 0)))
        drafted = max(0, int(stats.get("drafts_drafted", 0)))
        # The direct path drafts after prefill. A resident request can pause
        # and resume several times, so it counts deliveries as they happen.
        fallback_tokens = max(0, int(stats.get("ar_fallback_tokens", 0)))
        first_fallback_position = stats.get("first_fallback_position")
        mtp_output_tokens = int(stats.get("mtp_output_tokens", max(0, generated_tokens - 1) if cycles else 0))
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
                prompt_tokens=run.prompt_tokens,
                generated_tokens=generated_tokens,
                step_index=cycles,
                sampler_mode=sampler_mode,
                execution_path=execution_path,
            ),
            event="generation_complete",
            diagnostics={
                "specdec2_mtp2": accounting,
                "prefix_cache": run.diagnostics(),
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
            and request.speculative_mtp_static_eligibility is not None
            and not request.speculative_mtp_automatic  # Such a request can be decoded plainly.
        ):
            blockers.append("speculative MTP")
        if request.kv_storage not in {"auto", "bf16"}:
            blockers.append(f"kv_storage={request.kv_storage!r} (this path stores BF16)")
        if blockers:
            raise NotImplementedError(
                "the NemoChonk path does not implement: " + ", ".join(blockers)
            )


def _prompt_hidden_rows(
    generator: NemochonkGenerator, device: NemochonkDeviceRunner, tokens: int, allocate: Callable[[int], int]
) -> PromptHiddenRows:
    """Room for the target's hidden rows of the latest pass over a prompt of ``tokens``."""

    row, rows = device.spec.hidden_size * 2, min(tokens, int(device.max_tokens) + 1)
    return PromptHiddenRows(device.runtime, generator._reuse.with_room(lambda: allocate(rows * row)), row, rows)


@dataclass(slots=True)
class _PausedDraft:
    """One batch of selected tokens and their preceding target rows, owned by the request."""

    hidden: int
    capacity: int
    tokens: list[int] = field(default_factory=list)


@dataclass(slots=True)
class _NemochonkResidentRow:
    request_id: int
    request: GenerationRequest
    prompt_ids: tuple[int, ...]
    row_index: int
    sampling: RowSamplingState
    grammar: Any | None = None
    images: ImageRows | None = None
    slot: int | None = None
    prefill_tokens_seen: int = 0
    position: int = 0
    next_token: int | None = None
    generated_ids: list[int] = field(default_factory=list)
    generated_logprobs: list[TokenLogprob] = field(default_factory=list)
    next_token_logprob: TokenLogprob | None = None
    text_stream: TekkenStreamDecoder | None = None
    finish_details: FinishDetails | None = None
    sampler_mode: str = "greedy"
    lifetime: GenerationRequest | None = None
    reading: PromptRun | None = None  # Ends when the slot is released, or before.
    speculative: bool = False
    candidate_budget: int = 0
    depth_controller: _AdaptiveMTPDepth | None = None
    pending: deque[int] = field(default_factory=deque)
    verify_root: int | None = None
    mtp_ready: bool = False
    draft_next_token: int | None = None
    draft_next_probability: float | None = None
    copies: CopyDrafts | None = None
    draft_hidden_buf: int = 0
    prompt_hidden: PromptHiddenRows | None = None  # Until the first draft.
    mtp_prefill_count: int = 0
    mtp_prefill_initialized: bool = False
    paused_draft: _PausedDraft | None = None
    mtp_stats: dict[str, Any] = field(default_factory=dict)


def _owns_model(method: Callable[..., Any]) -> Callable[..., Any]:
    """Run a resident step under the generator's lock.

    A step reads stored prefixes and may evict them for KV pages, so a change of the
    cache mode or a shutdown from another thread has to wait until it ends.
    """

    @functools.wraps(method)
    def step(self: Any, *args: Any, **kwargs: Any) -> Any:
        with self.generator._lock:
            return method(self, *args, **kwargs)

    return step


class NemochonkResidentModelRunner:
    """Scheduler-owned per-slot batched AR runner for NemoChonk.

    Each resident request owns a contiguous GDP/MQA state slot and an explicit
    token position. Decode forwards batch independent rows through one weight
    pass while attention and GDP recurrence stay per slot.
    """

    MAX_CAPACITY = 8
    EXECUTION_PATH = "nemochonk_resident_batch"
    supports_buffered_speculative_decode = True

    @property
    def server_mtp_batch_max_active_requests(self) -> int:
        """Requests with and without drafts share the slots, so the server needs no other limit."""

        return self.capacity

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
        generator._reuse.waiting = lambda: [  # They are read one after another, in order of arrival.
            (row.prompt_ids, None if row.images is None else row.images.tags)
            for row in self._rows.values() if not row.prefill_tokens_seen and int(row.request.max_tokens) > 0
        ]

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
            plan = getattr(weights, 'runtime_plan', None)
            self._device_runner = NemochonkDeviceRunner(
                self.generator.spec,
                weights,
                context_length=self.generator.context_length,
                state_slots=self.capacity,
                kv_pool_bytes=_KV_POOL_BYTES,
                kv_pool_pages=plan.target_pages if plan is not None else None,
                kv_pool_contexts=None if self.generator.prefix_cache_mode == "off" else _KV_PREFIX_CONTEXTS,
            )
            self._prepared = True

    @_owns_model
    def configure_engine_loop(self, config: Any) -> None:
        configure = getattr(self.generator, "configure_engine_loop", None)
        if callable(configure):
            configure(config)
        self._prefill_chunk_size = max(
            1, int(getattr(config, "max_prefill_chunk_tokens", 512))
        )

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
    def _prefill_step(device: NemochonkDeviceRunner) -> int:
        return max(1, min(_PREFILL_STEP, int(device.max_tokens)))

    def _prefill_take(self, row: _NemochonkResidentRow, device: NemochonkDeviceRunner) -> int:
        """Tokens of the slices collected for ``row`` to run in one device call; 0 to wait for more."""

        collected = row.prefill_tokens_seen - row.position
        complete = row.prefill_tokens_seen == len(row.prompt_ids)
        if collected <= 0 or (not complete and collected < self._device_prefill_budget(device)):
            return 0
        take = min(collected, int(device.max_tokens))
        if not complete:  # However the slices arrive, the calls are the same.
            step = self._prefill_step(device)
            take = (row.position + take) // step * step - row.position or take
        return row.reading.take(row.position, take)

    def _kv_pages_needed(self, row: _NemochonkResidentRow, device: NemochonkDeviceRunner) -> int:
        tokens = len(row.prompt_ids) + int(row.request.max_tokens) + _KV_DRAFT_TOKENS
        store = device.kv_store
        return min(store.max_pages_per_slot, store.prefix_pages_for_position(tokens))

    def plan_admission(self, pending: Sequence[RequestState], *, max_items: int) -> tuple[int, ...]:
        """The next requests, in order, whose prompt and output limit fit the free part of the KV pool.

        Stops at the first that does not fit, so that small requests cannot starve a large one. Pages held only
        by prefix checkpoints count as free: writing evicts those. A prompt that can soon go on from what another
        one stores waits for that.
        """

        device = self._require_device_runner()
        free = device.kv_store.pool_pages - sum(
            self._kv_pages_needed(row, device) for row in self._rows.values() if row.slot is not None
        )
        selected: list[int] = []
        for request in tuple(pending):
            if len(selected) >= int(max_items):
                break
            row = self._rows.get(int(request.request_id))
            if row is not None and int(row.request.max_tokens) > 0:
                if self.generator._reuse.later(row.prompt_ids, None if row.images is None else row.images.tags):
                    continue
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
        self.generator._validate_request(request, speculative=(
            request.speculative_mtp_static_eligibility is not None and not request.speculative_mtp_automatic
        ))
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
            row = _NemochonkResidentRow(
                request_id=request_id,
                request=request,
                prompt_ids=prompt_ids,
                row_index=row_index,
                sampling=self.generator._row_sampling_state(
                    request, prompt_ids, row_index
                ),
                grammar=self.generator._grammar_session(request),
            )
            row.images = self.generator._image_rows(
                request.prompts[row_index], lambda row=row: row.lifetime or row.request
            )
            self._rows[request_id] = row

    def speculative_desired_candidate_count(self, request: GenerationRequest) -> int:
        mtp = self.generator.spec.mtp
        if mtp is None:
            return 0
        return max(1, min(int(mtp.depth), max(1, int(request.max_tokens))))

    def _crowded(self) -> bool:
        """Whether too many requests run for drafts to help those that did not ask for them.

        Speed with drafts over speed without on gfx1151 under steady load: Nano 1.10 for two
        requests, 1.08 for three, 1.00 for four and 0.93 for six; ternary Flash 1.18 for three
        and 1.03 for four. One pass has eight rows for all of them.
        """

        # Registered requests waiting for a slot or enough KV pages do not run yet.
        return self.capacity - len(self._free_slots) > self.generator._automatic_draft_slots

    def register_speculative_request(
        self,
        request_id: int,
        desired: int,
        *,
        static_eligibility: Any = None,
    ) -> None:
        del static_eligibility
        row = self._row(request_id)
        try:
            self.generator._validate_request(row.request, speculative=True)
        except NotImplementedError:
            if row.request.speculative_mtp_automatic:
                return  # Incompatible requests never draft, even when alone.
            raise
        mtp = self.generator.spec.mtp
        if mtp is None:
            raise NemochonkCapabilityMiss(
                "checkpoint declares no MTP head; speculative MTP is unavailable"
            )
        with self.generator._lock:
            self._mtp_runner = self.generator._ensure_mtp_runner(
                state_slots=self.capacity
            )
        # The budget stays registered while the row is temporarily decoding plainly.
        row.speculative = not (row.request.speculative_mtp_automatic and self._crowded())
        row.candidate_budget = max(1, min(int(desired), int(mtp.depth)))
        row.depth_controller = _mtp_depth_controller(self.generator, mtp)
        row.mtp_stats = {
            "mtp_output_tokens": 0,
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
            "candidate_budget": max(row.depth_controller.max_depth, row.depth_controller.confident_depth),
        }
        row.pending = deque()
        row.verify_root = None
        row.mtp_ready = False
        row.draft_next_token = None
        row.draft_hidden_buf = 0

    def speculative_live_candidate_count(self, request_id: int, registered: int) -> int:
        """The registered depth, or 0 for a row that decodes plainly."""

        row = self._rows.get(int(request_id))
        return registered if row is None or row.speculative else 0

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

    @_owns_model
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
        row.text_stream = self.generator.tokenizer.stream_decoder()
        row.finish_details = None
        row.sampler_mode = "greedy"
        row.pending = deque()
        row.verify_root = None
        row.mtp_ready = False
        row.draft_next_token = None
        row.copies = CopyDrafts(
            row.prompt_ids, sampled=row.request.temperature > 0, tokenizer=self.generator.tokenizer
        ) if row.candidate_budget else None
        row.draft_hidden_buf = 0
        self._free_prompt_hidden(row, device)
        if row.candidate_budget and self._mtp_runner is not None:
            self._mtp_runner.reset_slot(slot)
        row.sampling = self.generator._row_sampling_state(
            row.request, row.prompt_ids, row.row_index
        )
        row.grammar = self.generator._grammar_session(row.request)

    @_owns_model
    def rollback_admission(self, request: RequestState) -> None:
        row = self._rows.get(int(request.request_id))
        if row is not None:
            self._release_slot(row)

    @staticmethod
    def _free_prompt_hidden(row: _NemochonkResidentRow, device: NemochonkDeviceRunner) -> None:
        rows, row.prompt_hidden = row.prompt_hidden, None
        if rows is not None:
            try:
                device.allocator.free(rows.ptr)
            except KeyError:
                pass

    def _release_slot(self, row: _NemochonkResidentRow) -> None:
        if row.reading is not None:
            row.reading.close()
        if self._device_runner is not None:
            self._free_prompt_hidden(row, self._device_runner)
            if row.paused_draft is not None:
                self._device_runner.allocator.free(row.paused_draft.hidden)
                row.paused_draft = None
            if row.draft_hidden_buf:
                try:
                    self._device_runner.allocator.free(int(row.draft_hidden_buf))
                except KeyError:
                    pass
                row.draft_hidden_buf = 0
        row.draft_next_token = None
        if row.slot is None:
            return
        slot = row.slot
        row.slot = None
        if row.candidate_budget and self._mtp_runner is not None:
            self._mtp_runner.reset_slot(slot)
        row.pending = deque()
        row.mtp_ready = False
        row.verify_root = None
        if self._device_runner is not None:
            self._device_runner.kv_store.reset_slot(slot)  # the pages are shared with the other slots
        if slot not in self._free_slots:
            self._free_slots.append(slot)
            self._free_slots.sort()

    def _finish_details_for(self, row: _NemochonkResidentRow) -> FinishDetails | None:
        return answer_end(row.request, row.generated_ids, self.generator.tokenizer.eos_id,
                          sampler_mode=row.sampler_mode, phase="decode")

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

    def _begin_prompt(self, row: _NemochonkResidentRow, device: NemochonkDeviceRunner) -> None:
        """Start ``row`` after the longest stored beginning of its prompt."""

        slot = NemochonkSlot(
            device,
            row.slot,
            step=self._prefill_step(device),
            draft=self._mtp_runner if row.candidate_budget else None,
            hidden=row.prompt_hidden,
        )
        row.reading = self.generator._reuse.begin(
            slot, row.prompt_ids, None if row.images is None else row.images.tags
        )
        row.position = row.reading.start
        # A restored draft head is one token behind. Otherwise its slot is cleared before its first token.
        row.mtp_prefill_initialized = bool(row.candidate_budget) and row.position > 0
        row.mtp_prefill_count = max(0, row.position - 1)

    def _append_speculative_pending(
        self, row: _NemochonkResidentRow, token_id: int
    ) -> bool:
        token = int(token_id)
        row.pending.append(token)
        return answer_end(row.request, (*row.generated_ids, *row.pending), self.generator.tokenizer.eos_id) is not None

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
        if not row.candidate_budget or row.prompt_hidden is None:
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
        self.generator._draft_head_reads(
            mtp_runner, row.prompt_ids, row.prompt_hidden, row.mtp_prefill_count, desired, row.mtp_stats,
            slot=int(row.slot), images=row.images,
        )
        row.mtp_prefill_count = desired

    def _prime_speculative_row(
        self,
        row: _NemochonkResidentRow,
        device: NemochonkDeviceRunner,
        root_token: int,
        scores_ptr: int,
    ) -> None:
        mtp_runner = self._mtp_runner
        if mtp_runner is None:
            raise RuntimeError("NemoChonk speculative row has no MTP runner")
        if row.slot is None:
            raise RuntimeError("NemoChonk speculative row has no slot")
        if row.prompt_hidden is None:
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
        hidden = row.prompt_hidden.row(root_pos)
        if row.request.speculative_mtp_automatic and self._crowded():
            # The target has already selected the first plain token.
            self._defer_draft_token(row, device, root_token, hidden, scores_ptr)
        else:
            mtp_runner.set_draft_prior(scores_ptr, slot=row.slot)
            self._read_draft_rows(row, device, (root_token,), hidden, prime=True)
            row.mtp_prefill_count = root_pos + 1
            row.pending.append(root_token)
        self._free_prompt_hidden(row, device)

    def _read_draft_rows(
        self, row: _NemochonkResidentRow, device: NemochonkDeviceRunner,
        tokens: Sequence[int], hidden: int, *, prime: bool,
    ) -> None:
        """Advance only the head. On resume, the last token is already sampled and delivered."""

        draft = self._mtp_runner
        assert draft is not None and row.slot is not None
        start = draft.position_for(row.slot)
        # A full buffer is flushed just before adding the newest target row.
        if not tokens or start + len(tokens) != row.position - int(not prime):
            raise RuntimeError("NemoChonk draft rows do not reach the target cursor")
        logits, output = draft.forward_device(
            tokens, target_hidden_ptr=hidden, start_pos=start, slot=row.slot,
            compute_logits=prime, return_hidden=prime,
        )
        row.mtp_stats["mtp_forwards"] += 1
        if not prime:
            return
        if not logits or not output:
            raise RuntimeError("NemoChonk MTP returned no draft logits or hidden rows")
        stride = device.spec.hidden_size * 2
        if not row.draft_hidden_buf:
            row.draft_hidden_buf = device.allocator.alloc(stride)
        draft.copy_hidden_row(row.draft_hidden_buf, output + (len(tokens) - 1) * stride)
        row.draft_next_token = int(draft.argmax_logits(logits, 1)[0])
        probabilities = draft.draft_probabilities(1)
        row.draft_next_probability = None if probabilities is None else probabilities[0]
        row.verify_root, row.next_token = tokens[-1], None
        row.speculative = row.mtp_ready = True

    def _defer_draft_token(
        self, row: _NemochonkResidentRow, device: NemochonkDeviceRunner,
        token: int, hidden: int, scores: int,
    ) -> None:
        """Keep at most one head pass, including the target scores for the next prediction."""

        draft = self._mtp_runner
        assert draft is not None and row.slot is not None
        stride = device.spec.hidden_size * 2
        if row.paused_draft is None:
            capacity = min(draft.max_tokens, row.request.max_tokens)
            ptr = self.generator._reuse.with_room(lambda: device.allocator.alloc(capacity * stride))
            row.paused_draft = _PausedDraft(ptr, capacity)
        batch = row.paused_draft
        if len(batch.tokens) == batch.capacity:
            self._read_draft_rows(row, device, batch.tokens, batch.hidden, prime=False)
            batch.tokens.clear()
        draft.copy_hidden_row(batch.hidden + len(batch.tokens) * stride, hidden)
        draft.set_draft_prior(scores, slot=row.slot)
        batch.tokens.append(token)
        row.speculative = row.mtp_ready = False

    def _draft_position(self, row: _NemochonkResidentRow, mtp_runner: NemochonkMTPDeviceRunner) -> int:
        """Where the head stands for this row, which has to be where the target does."""

        if row.draft_next_token is None or not row.draft_hidden_buf:
            raise RuntimeError("NemoChonk speculative row lost its draft state")
        position = mtp_runner.position_for(int(row.slot))
        if position != int(row.position):
            raise RuntimeError(f"NemoChonk MTP position {position} drifted from target {row.position}")
        return position

    def _shared_drafts(
        self,
        active_rows: Sequence[tuple[_NemochonkResidentRow, int]],
        device: NemochonkDeviceRunner,
        mtp_runner: NemochonkMTPDeviceRunner,
    ) -> tuple[list[list[Any]], set[int]]:
        """Drafts of several requests for one pass, whose free rows go to the likeliest of them.

        A pass that checks drafts holds few rows, and a second pass costs more than the drafts in it
        are worth. The head has made the first draft of each request already. A chain goes on only
        while its next token could still win a row.
        """

        most = device.verification_rows
        room = max(0, most - len(active_rows))
        items: list[list[Any]] = []
        likely: list[list[float]] = []
        copies: set[int] = set()
        limits: list[int] = []
        spent = _HEAD_COST * len(active_rows)
        for row, remaining in active_rows:
            position = self._draft_position(row, mtp_runner)
            limit = min(room, remaining - 1)
            copied = () if row.copies is None or limit < 1 else row.copies.propose(
                row.generated_ids, min(_COPIED_DRAFTS, limit), first=row.draft_next_token)
            if copied:
                copies.add(row.request_id)
                tokens, chances = list(copied), [row.copies.confidence ** (i + 1) for i in range(len(copied))]
            else:
                tokens, chances = [int(row.draft_next_token)][:limit], [float(row.draft_next_probability)][:limit]
            items.append([row, tokens, len(tokens), position])
            likely.append(chances)
            limits.append(limit)
        for step in range(1, _CHAIN.max_drafts):
            offered = [chance for chances in likely for chance in chances]
            active = [
                index for index, (item, chances) in enumerate(zip(items, likely, strict=True))
                if item[0].request_id not in copies and len(chances) == step < limits[index]
                and _CHAIN.goes_on(chances[-1], step) and sum(other >= chances[-1] for other in offered) < room
            ]
            if not active:
                break
            spent += _HEAD_COST * len(active)
            tokens, chances = self._next_drafts([items[index] for index in active], device, mtp_runner)
            for index, token, chance in zip(active, tokens, chances, strict=True):
                items[index][1].append(token)
                likely[index].append(likely[index][-1] * chance)
        counts = rows_worth_checking(
            likely, lambda rows: spent + _COSTS.check(len(items), rows), most=most)
        for item, count in zip(items, counts, strict=True):
            item[0].mtp_stats["iterations"] = int(item[0].mtp_stats.get("iterations", 0)) + 1
            item[1], item[2] = item[1][:count], count
            if not count:
                copies.discard(item[0].request_id)
        return items, copies

    def _next_drafts(
        self, items: Sequence[list[Any]], device: NemochonkDeviceRunner, mtp_runner: NemochonkMTPDeviceRunner,
    ) -> tuple[list[int], list[float]]:
        """The head reads the last draft of each item. Returns its next ones and their probabilities."""

        logits_ptr, hidden_ptr = mtp_runner.forward_batch_device(
            [NemochonkMTPBatchSegment(
                slot=int(row.slot), token_ids=(int(tokens[-1]),), target_hidden_ptr=int(row.draft_hidden_buf),
                start_pos=int(position)) for row, tokens, _, position in items],
            compute_logits=True, return_hidden=True)
        tokens = mtp_runner.argmax_logits(int(logits_ptr), len(items))
        chances = mtp_runner.draft_probabilities(len(items)) or [1.0] * len(items)
        size = self.generator.spec.hidden_size * 2
        for index, item in enumerate(items):
            stats = item[0].mtp_stats
            stats["mtp_forwards"] = int(stats.get("mtp_forwards", 0)) + 1
            mtp_runner.copy_hidden_row(int(item[0].draft_hidden_buf), int(hidden_ptr) + index * size)
            item[3] = int(item[3]) + 1
        return [int(token) for token in tokens], chances

    def _run_speculative_cycles(
        self,
        rows: Sequence[_NemochonkResidentRow],
        device: NemochonkDeviceRunner,
    ) -> None:
        mtp_runner = self._mtp_runner
        if mtp_runner is None:
            raise RuntimeError("NemoChonk speculative decode has no MTP runner")
        unasked = [row for row in rows if row.request.speculative_mtp_automatic] if self._crowded() else []
        if unasked:
            asked = [row for row in rows if not row.request.speculative_mtp_automatic]
            if asked:
                self._run_speculative_cycles(asked, device)
            rows = unasked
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
        if len(active_rows) >= 3 and all(
            row.depth_controller.adaptive or row.depth_controller.confident_depth
            for row, _ in active_rows
        ):
            # Three roots with three drafts each need two eight-row weight passes.
            # Shorten only this check, not a pinned depth or the next, narrower group.
            group_depth = 1
        if unasked or any(row.depth_controller.ar_fallback for row, _ in active_rows):
            # The whole group takes one target-only step before joining the plain batch.
            group_depth = 0
        # What the head thinks of a lone request's chain, or None where the depth is fixed.
        chain: float | None = None
        copied: tuple[int, ...] = ()
        copies: set[int] = set()  # The requests whose drafts are copied text.
        shared = len(active_rows) > 1 and group_depth > 0 and all(
            row.depth_controller.confident_depth and row.draft_next_probability is not None for row, _ in active_rows)
        if len(active_rows) == 1 and group_depth > 0:
            row, remaining = active_rows[0]
            if row.copies is not None:
                # An explicit depth holds for these too.
                limit = _COPIED_DRAFTS if row.depth_controller.confident_depth else group_depth
                copied = row.copies.propose(row.generated_ids, min(limit, remaining), first=row.draft_next_token)
            if row.depth_controller.confident_depth and row.draft_next_probability is not None:
                chain = row.draft_next_probability
                group_depth = row.depth_controller.confident_depth
            if copied:
                copies.add(row.request_id)
        draft_items: list[list[Any]] = []
        if shared:
            draft_items, copies = self._shared_drafts(active_rows, device, mtp_runner)
        for row, remaining in () if shared else active_rows:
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
            cur_pos = self._draft_position(row, mtp_runner)
            draft_items.append(
                [row, list(copied), len(copied), cur_pos]
                if copied
                else [row, [int(row.draft_next_token)], budget, cur_pos]
            )
        max_budget = max((int(item[2]) for item in draft_items), default=1)
        for step in range(1, 1 if copied or shared else max_budget):
            active = [item for item in draft_items if int(item[2]) > step]
            if not active or (chain is not None and not _CHAIN.goes_on(chain, step)):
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
            if chain is not None:
                probabilities = mtp_runner.draft_probabilities(1)
                chain *= 1.0 if probabilities is None else probabilities[0]
                if not _CHAIN.keeps(chain):
                    break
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
        for row, candidates, budget, _position in draft_items:
            if budget:
                stats, depth = row.mtp_stats, len(candidates)
                stats["drafts_drafted"] = int(stats.get("drafts_drafted", 0)) + depth
                histogram = stats["depth_histogram"]
                histogram[str(depth)] = int(histogram.get(str(depth), 0)) + 1
        cycle_width = max(1, len(draft_items))
        prepared: list[tuple[_NemochonkResidentRow, list[int], int]] = [
            (item[0], item[1], int(item[0].position)) for item in draft_items
        ]
        # Keep complete draft chains together within the exact verifier's capacity.
        max_group_rows = device.verification_rows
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
            drafted = total_tokens > len(group)  # Otherwise an ordinary step.
            logits_ptr, hidden_ptr = device.forward_batch(
                segments,
                all_logits=True,
                compute_logits=True,
                return_hidden=True,
                exact_arithmetic=drafted,
                save_snapshots=drafted,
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
                was_copied = row.request_id in copies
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
                if was_copied:
                    stats["copied_drafts"] = int(stats.get("copied_drafts", 0)) + budget
                    stats["copied_accepted"] = int(stats.get("copied_accepted", 0)) + accepted_drafts
                if stopped:
                    continue
                if was_copied:
                    row.copies.observe(accepted_drafts, budget)
                controller = row.depth_controller
                if controller is not None and not was_copied and not shared:
                    controller.update(accepted_drafts, budget, width=cycle_width)
                slot = int(row.slot)
                if correction is not None:
                    stats["corrections"] = int(stats.get("corrections", 0)) + 1
                    stats.setdefault("correction_positions", []).append(accepted_drafts)
                    accepted = 1 + accepted_drafts
                    device.restore_gdp_snapshot(accepted, slot=slot)
                    row.position = int(start_pos) + accepted
                    # The head has read the accepted drafts, but nothing of a copy.
                    read = 0 if was_copied else accepted_drafts
                    trim_pos = int(start_pos) + read
                    mtp_runner.trim(trim_pos, slot=slot)
                    mtp_runner.set_draft_prior(device.row_scores(logits_ptr, offset + accepted - 1), slot=slot)
                    stats["mtp_forwards"] = int(stats.get("mtp_forwards", 0)) + 1
                    pending_mtp_updates.append(
                        (
                            row,
                            [*candidates[read:accepted_drafts], int(correction)],
                            int(hidden_ptr) + (offset + read) * hidden * 2,
                            trim_pos,
                            mtp_update_rows + accepted_drafts - read,
                        )
                    )
                    mtp_update_rows += accepted - read
                    row.verify_root = int(correction)
                    continue
                bonus = select_target(budget)
                if group_depth == 0:
                    # Save the preceding target row before another pass reuses it.
                    stats["ar_fallback_tokens"] = (
                        int(stats.get("ar_fallback_tokens", 0)) + 1
                    )
                    if stats.get("first_fallback_position") is None:
                        stats["first_fallback_position"] = len(row.generated_ids)
                    row.position = int(start_pos) + 1
                    row.pending.clear()
                    self._defer_draft_token(row, device, bonus, hidden_ptr + offset * hidden * 2,
                                            device.row_scores(logits_ptr, offset))
                    row.next_token = int(bonus)
                    row.next_token_logprob = None
                    row.verify_root = None
                    continue
                stats["bonus_tokens"] = int(stats.get("bonus_tokens", 0)) + bool(budget)
                if self._append_speculative_pending(row, bonus):
                    continue
                batch_rows = budget + 1
                row.position = int(start_pos) + batch_rows
                # The head may have read the last draft already, to make one that was not checked.
                read = 0 if was_copied else max(0, budget - 1)
                trim_pos = int(start_pos) + read
                mtp_runner.trim(trim_pos, slot=slot)
                mtp_runner.set_draft_prior(device.row_scores(logits_ptr, offset + batch_rows - 1), slot=slot)
                stats["mtp_forwards"] = int(stats.get("mtp_forwards", 0)) + 1
                pending_mtp_updates.append(
                    (
                        row,
                        [*candidates[read:], int(bonus)],
                        int(hidden_ptr) + (offset + read) * hidden * 2,
                        trim_pos,
                        mtp_update_rows + budget - read,
                    )
                )
                mtp_update_rows += batch_rows - read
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
            probabilities = mtp_runner.draft_probabilities(len(pending_mtp_updates))
            for index, ((
                row,
                _tokens,
                _target_hidden_ptr,
                _start_pos,
                last_row,
            ), token_id) in enumerate(zip(
                pending_mtp_updates, update_next_tokens, strict=True
            )):
                row.draft_next_token = int(token_id)
                row.draft_next_probability = None if probabilities is None else probabilities[index]
                if not row.draft_hidden_buf:
                    row.draft_hidden_buf = device.allocator.alloc(hidden * 2)
                mtp_runner.copy_hidden_row(
                    int(row.draft_hidden_buf),
                    int(update_hidden) + last_row * hidden * 2,
                )

    @_owns_model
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
                row.candidate_budget
                and row.prompt_hidden is None
                and int(row.request.max_tokens) > 0
            ):
                row.prompt_hidden = _prompt_hidden_rows(
                    self.generator, device, len(row.prompt_ids), device.allocator.alloc
                )
            starts = row.prefill_tokens_seen == 0
            row.prefill_tokens_seen += len(chunk)
            if int(row.request.max_tokens) == 0:
                continue
            if starts:
                self._begin_prompt(row, device)
            active_rows.append(row)
        if not active_rows:
            return
        hidden = device.spec.hidden_size
        chunk_budget = self._device_prefill_budget(device)
        while True:
            batch_entries: list[tuple[_NemochonkResidentRow, tuple[int, ...], bool, int]] = []
            total_tokens = 0
            pack_limit = chunk_budget
            for row in active_rows:
                deadline_request = row.lifetime or row.request
                raise_if_generation_deadline_expired(deadline_request)
                take = self._prefill_take(row, device)
                if not take:
                    continue
                is_last = row.position + take == len(row.prompt_ids)
                limit = min(pack_limit, device.prefill_pack_limit(take))
                if batch_entries and total_tokens + take > limit:
                    continue
                pack_limit = limit
                part = row.prompt_ids[row.position : row.position + take]
                hidden_dst = (
                    row.prompt_hidden.write(int(row.position), take)
                    if row.candidate_budget
                    else 0
                )
                batch_entries.append((row, part, is_last, hidden_dst))
                total_tokens += take
                if total_tokens >= chunk_budget:
                    break
            if not batch_entries:
                break
            for row, part, _is_last, _hidden_dst in batch_entries:
                if row.images is not None:  # Encode before the pass, which must not fail halfway.
                    row.images.load(int(row.position), len(part))
            segments = [
                NemochonkBatchSegment(
                    slot=int(row.slot),
                    token_ids=part,
                    start_pos=int(row.position),
                    images=row.images,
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
                row.reading.done(row.position)
                if is_last:
                    row.reading.close()
                if is_last and row.images is not None:
                    row.images.release()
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
                    if row.candidate_budget:
                        self._prime_speculative_row(
                            row, device, root_token,
                            device.row_scores(logits_ptr, selected_output_index[batch_index]),
                        )
                raise_if_generation_deadline_expired(row.lifetime or row.request)

    @staticmethod
    def _speculative_batch_ready(
        rows: Sequence[_NemochonkResidentRow],
    ) -> bool:
        """Run a resident MTP cycle only when every row's pending queue drained."""
        return all(not row.pending for row in rows)

    @_owns_model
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
                if row.generated_ids:  # Prefill produced the first token.
                    row.mtp_stats["mtp_output_tokens"] += 1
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
            finish = self._finish_details_for(row)
            # The token that ends the answer is not text. The engine holds back the rest of a stop sequence.
            ends = finish is not None and finish.reason != "length"
            assert row.text_stream is not None
            piece = "" if ends else row.text_stream.push(token_id)
            if finish is not None:
                piece += row.text_stream.finish()
            if finish is not None:
                row.finish_details = finish
            elif not row.speculative:
                batch = row.paused_draft
                if batch is not None and not self._crowded():
                    if batch.tokens[-1] != token_id:
                        raise RuntimeError("NemoChonk paused head lost the delivered token")
                    self._read_draft_rows(row, device, batch.tokens, batch.hidden, prime=True)
                    device.allocator.free(batch.hidden)
                    row.paused_draft = None
                    row.depth_controller = _mtp_depth_controller(self.generator, self.generator.spec.mtp)
                else:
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
            logits_ptr, hidden_ptr = device.forward_batch(
                segments,
                all_logits=True,
                compute_logits=True,
                return_hidden=any(row.paused_draft is not None for row, _ in advancing),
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
                if row.paused_draft is not None:
                    self._defer_draft_token(row, device, next_token,
                                            hidden_ptr + index * device.spec.hidden_size * 2,
                                            device.row_scores(logits_ptr, index))
                deadline_request = row.lifetime or row.request
                raise_if_generation_deadline_expired(deadline_request)
        return tuple(events)

    def compact_batch(self, moves: Sequence[SlotMove]) -> None:
        # State slots are owned independently of scheduler physical slots and
        # keyed by request id, so scheduler compaction needs no state copy.
        del moves

    @_owns_model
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
        reading = row.reading or self.generator._reuse.unread(row.prompt_ids)
        if row.mtp_stats.get("iterations"):  # A full check has no room for drafts, but still counts.
            stats = row.mtp_stats
            stats["emitted_tokens"] = len(generated)
            telemetry = self.generator._mtp_telemetry(
                stats,
                reading,
                generated_tokens=len(generated),
                sampler_mode=row.sampler_mode,
                execution_path="nemochonk_resident_mtp_batch",
            )
        else:
            telemetry = self.generator._telemetry(reading, len(generated))
        self._outputs[request_id] = GenerationOutput(
            text=self.generator._decode_generated(generated, finish),
            token_logprobs=(
                ()
                if row.speculative
                else tuple(visible_tokens(row.generated_logprobs, finish))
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

    @_owns_model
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
                device, self._device_runner = self._device_runner, None
                try:
                    self.generator._reuse.clear()  # What is stored refers to pages of this device runner.
                finally:
                    device.close()
            if getattr(self.generator, "_resident_model_runner", None) is self:
                self.generator._resident_model_runner = None
            self._prepared = False

@dataclass
class NemochonkTernaryGenerator(NemochonkGenerator):
    """NemoChonk generator on the packed weights of a ternary GGUF.

    A draft head and a vision tower are files of their own. They are found next to
    the model or in a folder near it; ``vision_model_path`` names the tower.
    """

    vision_model_path: str | Path | None = None
    requested_capacity: int | None = None
    _automatic_prefix_limit = TERNARY_PREFIX_BYTES
    _automatic_draft_slots = 4
    _host: NemochonkGGUFWeights = field(init=False, repr=False)

    def _open_checkpoint(self) -> None:
        if self.execution_profile == "strict":
            raise NemochonkCapabilityMiss(
                "ternary NemoChonk weights have no strict profile: every product uses int8 activations or BF16 weights"
            )
        self.declare_serving_capacity(self.requested_capacity)
        self.model_path = Path(self.model_path).expanduser().resolve()
        self._host = NemochonkGGUFWeights(self.model_path)
        draft_head = self._host.find_mtp_head()
        if draft_head is not None:
            self._host.add_mtp_head(draft_head)
        vision_tower = self.vision_model_path or self._host.find_vision_tower()
        if vision_tower is not None:
            self._host.add_vision_tower(vision_tower)
        self.spec = self._host.spec
        self.tokenizer = TekkenTokenizer.from_gguf_metadata(self._host.metadata)
        if self.tokenizer.vocab_size != self.spec.vocab_size:
            raise NemochonkCapabilityMiss(
                f"the GGUF has {self.tokenizer.vocab_size} tokens for a vocabulary of {self.spec.vocab_size}"
            )

    def _load_weights(self, target_arch: str) -> NemochonkDeviceWeights:
        return NemochonkTernaryDeviceWeights(
            self._host, target_arch=target_arch, use_lowp_trunk=resolve_lowp_trunk_enabled())

    def _vision_weights(self) -> dict[str, np.ndarray]:
        return self._host.vision_weights()

    def _default_context(self) -> int:
        # A failed query is not evidence that the checkpoint's full window fits.
        free, total = get_hip_runtime().mem_get_info()
        slots, context = ternary_serving_limits(
            self.spec, weight_bytes=self._weight_bytes(), device_bytes=min(free, total),
            host_bytes=available_host_bytes(), capacity=self.requested_capacity,
            pool_bytes=_KV_POOL_BYTES, prefix_contexts=_KV_PREFIX_CONTEXTS,
        )
        self.declare_serving_capacity(slots)
        return context

    def _weight_bytes(self) -> int:
        size = self._host.file_bytes()
        if self.spec.mtp is not None:  # Drafting has a 4-bit copy of the output head, with scales.
            size += self.spec.vocab_size * self.spec.hidden_size * 9 // 16
        return size


def _make_generator(
    *,
    model_path: str | Path,
    weight_index: WeightIndex,
    model_plugin: Any,
    backend: str,
    max_sequence_length: int | None = None,
    execution_profile: str | None = None,
    generator_type: type[NemochonkGenerator] = NemochonkGenerator,
    **settings: Any,
) -> NemochonkGenerator:
    generator = generator_type(
        model_path=model_path,
        weight_index=weight_index,
        model_plugin=model_plugin,
        backend=backend,
        execution_profile=execution_profile,
        **settings,
    )
    if max_sequence_length is not None:
        generator.declare_max_sequence_length(int(max_sequence_length))
    return generator


def make_nemochonk_generator_gfx1100(**kwargs: Any) -> NemochonkGenerator:
    return _make_generator(backend="hip_gfx1100", **kwargs)


def make_nemochonk_generator_gfx1151(**kwargs: Any) -> NemochonkGenerator:
    return _make_generator(backend="hip_gfx1151", **kwargs)


def make_nemochonk_ternary_generator_gfx1151(
    *, max_sequence_length: int | None = None, resident_capacity: int | None = None, **kwargs: Any,
) -> NemochonkGenerator:
    # LLM passes these before construction so a pin never goes through automatic sizing.
    if max_sequence_length is not None:
        kwargs["context_length"] = max_sequence_length
    return _make_generator(backend="hip_gfx1151", generator_type=NemochonkTernaryGenerator,
                           requested_capacity=resident_capacity, **kwargs)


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
register_text_generator(
    model=NEMOCHONK.name,
    backend="hip_gfx1151",
    quant=NEMOCHONK_TERNARY_QUANT,
    factory=make_nemochonk_ternary_generator_gfx1151,
)

__all__ = [
    "NemochonkGenerator",
    "NemochonkTernaryGenerator",
    "make_nemochonk_generator_gfx1100",
    "make_nemochonk_generator_gfx1151",
    "make_nemochonk_ternary_generator_gfx1151",
    "render_nemochonk_chat_prompt",
]
