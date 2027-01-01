"""Public generation for Muse Glimmer GGUF text checkpoints.

Prefill-then-decode on the resident session
(:class:`hipengine.runtime.muse_glimmer.MuseGlimmerResidentSession`). Token
selection is the shared :func:`hipengine.generation.sampling.select_token`, so
temperature, top-k/top-p/min-p, logit bias, and the history penalties mean here
what they mean for every other generator. Requests this path cannot serve are
refused with a named capability instead of being quietly ignored.
"""

from __future__ import annotations

import functools
import logging
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from hipengine.chat.muse_glimmer import (
    MUSE_REASONING_OFF_VALUES, MuseGlimmerReasoningParser, MuseGlimmerToolParser,
    muse_reasoning_effort,
    render_muse_glimmer_chat, render_muse_glimmer_template,
)
from hipengine.generation.deadline import raise_if_generation_stop_requested
from hipengine.generation.frames import Frame, FrameRunner, Pass, TextStream, Written, answer, chunks
from hipengine.generation.muse_glimmer_multimodal import (
    expand_muse_glimmer_images, muse_glimmer_image_text, muse_glimmer_media_images,
)
from hipengine.generation.prompt_images import ImageRows, PromptImage, RecentImages, prompt_images
from hipengine.generation.registry import (
    DecodeState,
    FinishDetails,
    GenerationOutput,
    GenerationRequest,
    GenerationStreamChunk,
    GenerationTelemetry,
    PreparedPromptInput,
    register_text_generator,
)
from hipengine.generation.sampling import RowSamplingState, row_seed_for_index, select_token
from hipengine.kernels.backends import resolve_backend
from hipengine.kvcache.prefix_store import host_available_bytes, prefix_cache_diagnostics
from hipengine.kvcache.prompt_reuse import PromptReuse
from hipengine.loading.gguf import GGUFModelInfo, GGUFReader
from hipengine.loading.muse_glimmer_gguf import (
    MuseGlimmerLoadedWeights,
    config_from_gguf_info,
    materialize_muse_glimmer_weights,
)
from hipengine.runtime.context_length import default_context_length, weight_file_bytes
from hipengine.runtime.muse_glimmer import MuseGlimmerResidentSession
from hipengine.runtime.muse_glimmer_shared import Check, SharedChecks, drafted
from hipengine.tokenization.gguf import MuseGlimmerGGUFTokenizer

_MUSE_GLIMMER_QUANT = "gguf_q4_k_m"
_MUSE_GLIMMER_RESIDENT_PATH = "muse_glimmer_gguf_resident_ar"
#: The window without --max-context-tokens where memory is short; otherwise it
#: grows to the artifact's declared length.
_DEFAULT_CONTEXT = 8192
_LOG = logging.getLogger(__name__)
# What one more conversation leaves free, on the device and on a host that may share its memory.
_KEEP_DEVICE, _KEEP_HOST = 1 << 30, 4 << 30
MOST_REQUESTS = 8
# Rows of a check that read the weights once: the tiles of the INT8 and of the exact projections.
_TILE_ROWS = {True: 16, False: 8}


@dataclass
class _Lane:
    """A target session for one answer at a time, and the drafter that follows it."""

    session: Any
    drafter: Any = None  # Of a sibling session. The first drafter belongs to the provider.
    busy: bool = False
    decoding: bool = False

    def shared(self, ids: np.ndarray) -> int:
        """How many of these tokens it holds."""

        held = self.session.history[:ids.size]
        mismatch = np.flatnonzero(held != ids[:held.size])
        return int(mismatch[0]) if mismatch.size else int(held.size)

    def close(self) -> None:
        drafter, self.drafter = self.drafter, None
        try:
            if drafter is not None:
                drafter.close()
        finally:
            self.session.close()


@dataclass
class MuseGlimmerGGUFGenerator:
    """Muse Glimmer dense decoder with resident weights and a per-request KV."""

    model_path: str | Path
    weight_index: GGUFModelInfo
    model_plugin: Any
    backend: str = "hip_gfx1151"
    context_length: int | None = None
    execution_profile: str | None = None
    vision_model_path: str | Path | None = None
    tokenizer: MuseGlimmerGGUFTokenizer = field(init=False)
    chat_reasoning_parser: MuseGlimmerReasoningParser = field(init=False, repr=False)
    chat_tool_parser: MuseGlimmerToolParser = field(default_factory=MuseGlimmerToolParser, init=False)
    max_prompt_tokens: int = field(init=False)
    _loaded: MuseGlimmerLoadedWeights | None = field(default=None, init=False, repr=False)
    _session: MuseGlimmerResidentSession | None = field(default=None, init=False, repr=False)
    _lanes: list[_Lane] = field(default_factory=list, init=False, repr=False)
    _shared_checks: SharedChecks | None = field(default=None, init=False, repr=False)
    _vision_runner: Any = field(default=None, init=False, repr=False)
    _recent_images: RecentImages = field(default_factory=RecentImages, init=False, repr=False)
    _vision_reader: Any = field(default=None, init=False, repr=False)
    _speculative_provider: Any = field(default=None, init=False, repr=False)
    _reuse: PromptReuse = field(default_factory=lambda: PromptReuse(0), init=False, repr=False)
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)
    _closed: bool = field(default=False, init=False, repr=False)
    _load_seconds: float | None = field(default=None, init=False, repr=False)
    last_generation_seconds: float | None = field(default=None, init=False, repr=False)
    last_prefill_seconds: float | None = field(default=None, init=False, repr=False)
    last_decode_seconds: float | None = field(default=None, init=False, repr=False)

    supports_speculative_mtp = False
    supports_stream_many = False
    supports_resident_session_kv = False
    supports_stream_logprobs = False
    engine_loop_config_defaults = {"prefill_decode_policy": "fair"}
    #: How far a drafted answer may be ahead of its client and still join a check.
    frame_allowance = 16
    chat_template_family = "muse-glimmer"
    model_owned_tool_grammar = True
    chat_template_reasoning_strength = True
    # No text-level JSON-object closer: JSON answers are validated after
    # generation, the same with reasoning on or off.
    supports_json_object_close_forcing = False
    supports_thinking_budget = False
    reasoning_parser_name = tool_parser_name = "muse_glimmer"
    execution_path = _MUSE_GLIMMER_RESIDENT_PATH
    uniform_verify_variant: str | None = None
    #: The same verifier for drafted requests that sample or process logits.
    sampled_verify_variant: str | None = None
    verify_fallback: str | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.model_path = Path(self.weight_index.path).expanduser().resolve()
        self.backend = resolve_backend(self.backend)
        self.config = config_from_gguf_info(self.weight_index)
        self.execution_profile = self._validate_execution_profile(self.execution_profile)
        self.context_length = (
            self._default_context() if self.context_length is None
            else self._validate_context(self.context_length)
        )
        self.tokenizer = MuseGlimmerGGUFTokenizer.from_gguf_info(self.weight_index)
        self.chat_reasoning_parser = MuseGlimmerReasoningParser(self.tokenizer)
        self.max_prompt_tokens = self.context_length
        if self.vision_model_path is not None:
            self.vision_model_path = Path(self.vision_model_path).expanduser().resolve()
            if not self.vision_model_path.exists():
                raise FileNotFoundError(f"vision model not found: {self.vision_model_path}")

    @property
    def supports_vision(self) -> bool:
        return self.vision_model_path is not None

    # -- speculative attachment --------------------------------------------
    @property
    def supports_speculative(self) -> bool:
        return self._speculative_provider is not None

    frames_draft = supports_speculative

    def attach_speculative_provider(self, provider: Any) -> None:
        """Attach one registry-resolved provider before target materialization."""

        if provider is None:
            raise TypeError("speculative provider must not be None")
        for name in ("generate_detailed", "stream_detailed", "capabilities", "close"):
            if not callable(getattr(provider, name, None)):
                raise TypeError(f"speculative provider must implement {name}()")
        with self._lock:
            if self._closed:
                raise RuntimeError("the Muse Glimmer generator is closed")
            if self._session is not None:
                raise RuntimeError("speculative provider must attach before target materialization")
            if self._speculative_provider is not None:
                raise RuntimeError("a speculative provider is already attached")
            self._speculative_provider = provider

    def stop_ids(self, request: GenerationRequest) -> frozenset[int]:
        """The token ids that end ``request``, for this route and the draft route.

        ``eos_token_id`` replaces the tokenizer's EOS. Its end-of-turn id still
        stops, and ``ignore_eos`` turns both off.
        """

        stops = {int(token) for token in request.stop_token_ids}
        if not request.ignore_eos:
            own = set(self.tokenizer.stop_token_ids) | {self.tokenizer.eos_token_id}
            if request.eos_token_id is not None:
                own = (own - {self.tokenizer.eos_token_id}) | {int(request.eos_token_id)}
            stops |= own - {None}
        return frozenset(stops)

    def speculative_capabilities(self) -> dict[str, Any]:
        provider = self._speculative_provider
        return {} if provider is None else dict(provider.capabilities())

    def generate_speculative_detailed(self, request) -> list:
        provider = self._speculative_provider
        if provider is None:
            raise NotImplementedError("Muse Glimmer speculative provider is not configured")
        return list(provider.generate_detailed(request))

    def stream_speculative_detailed(self, request):
        from hipengine.generation.registry import GenerationStreamChunk

        provider = self._speculative_provider
        if provider is None:
            raise NotImplementedError("Muse Glimmer speculative provider is not configured")
        for chunk in provider.stream_detailed(request):
            yield GenerationStreamChunk.from_value(chunk)

    @staticmethod
    def _validate_execution_profile(value: str | None) -> str | None:
        if value is None:
            return None
        from hipengine.execution_profiles import resolve_requested_execution_profile

        return resolve_requested_execution_profile(value).value

    def _default_context(self) -> int:
        config = self.config
        return default_context_length(
            self._declared_context(), config.n_layers * 2 * config.kv_dim * 2,
            weight_file_bytes(self.model_path), at_least=_DEFAULT_CONTEXT,
        )

    def _declared_context(self) -> int:
        return int(self.weight_index.metadata.get("muse-glimmer.context_length", 131072))

    def _validate_context(self, tokens: int) -> int:
        context = int(tokens)
        if context <= 0:
            raise ValueError("context_length must be positive")
        # The artifact's declared context is its trained length, not a kernel
        # bound: RoPE runs only on the window-2048 SWA layers (relative
        # distance never exceeds the window), the global layers are NoPE, and
        # the rope tables are sized to the requested context. Memory is the
        # capability limit and the cache allocation surfaces it. A request
        # beyond the trained length runs; output quality there is unmeasured.
        declared = self._declared_context()
        if context > declared:
            _LOG.warning(
                "Muse Glimmer context_length %d exceeds the artifact's trained %d "
                "positions; running without position scaling (NoPE global layers, "
                "window-bounded RoPE)", context, declared,
            )
        return context

    # -- serving hooks -----------------------------------------------------
    def declare_max_sequence_length(self, tokens: int) -> None:
        requested = self._validate_context(tokens)
        if self._session is not None:
            if requested != self.context_length:
                raise RuntimeError(
                    "the Muse Glimmer context cannot change after the resident cache exists"
                )
            return
        self.context_length = requested
        self.max_prompt_tokens = requested

    @property
    def server_plain_ar_max_active_requests(self) -> int:
        provider = self._speculative_provider
        return 4 if provider is None or getattr(provider, "shares_checks", False) else 1

    def declare_serving_capacity(self, capacity: int | None) -> None:
        most = 1 if self.server_plain_ar_max_active_requests == 1 else MOST_REQUESTS
        if capacity is not None and int(capacity) > most:
            raise NotImplementedError(
                f"Muse Glimmer serves up to {most} requests at once"
                + (f" with {self._speculative_provider.label} drafts" if most == 1 else "") + f", not {int(capacity)}")

    def create_resident_model_runner(self, *, capacity: int | None = None) -> FrameRunner:
        self.declare_serving_capacity(capacity)
        return FrameRunner(self, capacity=self.server_plain_ar_max_active_requests if capacity is None else capacity)

    def prepare(self, *, max_sequence_length: int | None = None, sampling_params: Any = None) -> int:
        """Load the model, and the drafter if there is one. Returns the context length."""

        del sampling_params
        with self._lock:
            self._require_open()
            if max_sequence_length is not None:
                self.declare_max_sequence_length(max_sequence_length)
            self._ensure_session()
            load = getattr(self._speculative_provider, "_ensure_drafter", None)
            if callable(load) and getattr(self._speculative_provider, "shares_checks", False):
                load()
            return self.context_length

    # -- text --------------------------------------------------------------
    # -- prefix reuse and context snapshots --------------------------------
    @property
    def prefix_cache_mode(self) -> str:
        return self._reuse.mode

    def configure_engine_loop(self, config: Any) -> None:
        """Bind the serving prefix-cache mode (``--prefix-cache``)."""

        self._reuse.configure(config)

    def with_room(self, make: Any) -> Any:
        """``make()``, for which stored prompts give way when memory is short."""

        return self._reuse.with_room(make)

    def prefix_reuse_start(self, session: MuseGlimmerResidentSession, prompt_ids: Sequence[int]) -> int:
        """Prepare the session for a prompt, and return how many leading tokens it then holds."""

        with self._reuse.prompt(session, prompt_ids, session._active_visual_tags()) as run:
            return run.start

    def save_context(self, directory: str | Path) -> int:
        """Write the cached context (target KV, plus drafter KV when it holds
        the same prefix) to ``directory``; returns the cached token count."""

        from hipengine.runtime.muse_glimmer_context import write_meta

        with self._lock:
            self._require_open()
            session = self._ensure_session()
            out = Path(directory)
            out.mkdir(parents=True, exist_ok=True)
            tokens = session.history.copy()
            session.save_kv(out / "target.kv")
            drafter_rows = 0
            saver = getattr(self._speculative_provider, "save_draft_context", None)
            if callable(saver):
                drafter_rows = int(saver(out / "drafter.kv", tokens))
            model = Path(self.model_path)
            visual_tags = [
                [index, int(tag)]
                for index, tag in enumerate(session.history_tags.tolist())
                if int(tag) != 0
            ]
            write_meta(out, {
                "tokens": int(tokens.size),
                "target": session.kv_geometry,
                "drafter_tokens": drafter_rows,
                "drafter_kv_start": getattr(self._speculative_provider, "draft_kv_start", 0) if drafter_rows else 0,
                "model": {"name": model.name, "bytes": model.stat().st_size},
                "visual_tags": visual_tags,
            }, tokens)
            return int(tokens.size)

    def load_context(self, directory: str | Path) -> int:
        """Restore a :meth:`save_context` snapshot; returns its token count.

        A later prompt that starts with the snapshot's tokens reuses them
        through the prefix cache.
        """

        from hipengine.runtime.muse_glimmer_context import read_meta

        with self._lock:
            self._require_open()
            src = Path(directory)
            meta, tokens = read_meta(src)
            session = self._ensure_session()
            if meta.get("target") != session.kv_geometry:
                raise ValueError(
                    f"snapshot KV geometry {meta.get('target')} does not match this model's "
                    f"{session.kv_geometry}"
                )
            model = Path(self.model_path)
            recorded = meta.get("model") or {}
            if recorded.get("name") != model.name or recorded.get("bytes") != model.stat().st_size:
                _LOG.warning(
                    "context snapshot %s was taken from %s (%s bytes); loading it into %s",
                    src, recorded.get("name"), recorded.get("bytes"), model.name,
                )
            visual_tags = None
            recorded_tags = meta.get("visual_tags")
            if recorded_tags:
                visual_tags = np.zeros(tokens.size, dtype=np.uint64)
                for item in recorded_tags:
                    if (
                        not isinstance(item, (list, tuple))
                        or len(item) != 2
                    ):
                        raise ValueError("snapshot visual_tags entries must be [position, tag]")
                    position, tag = int(item[0]), int(item[1])
                    if not 0 <= position < tokens.size or tag <= 0:
                        raise ValueError("snapshot visual_tags entry is out of range")
                    visual_tags[position] = np.uint64(tag)
            session.load_kv(src / "target.kv", tokens, visual_tags=visual_tags)
            drafter_rows = int(meta.get("drafter_tokens") or 0)
            loader = getattr(self._speculative_provider, "load_draft_context", None)
            if callable(loader):
                if not 0 <= drafter_rows <= tokens.size:
                    raise ValueError('draft snapshot exceeds target tokens')
                loader(src / "drafter.kv", tokens[:drafter_rows], start=int(meta.get('drafter_kv_start', 0)))
            return int(tokens.size)

    def reasoning_control_spec(self):
        from hipengine.chat.reasoning import (
            ReasoningControlSpec,
            template_reasoning_spec,
        )
        template = getattr(getattr(self, "tokenizer", None), "chat_template", "") or ""
        spec = template_reasoning_spec(template)
        if spec is not None:
            return spec
        # Muse Glimmer 1.0's template reads reasoning_strength directly with
        # default high and no map/validation. The four named levels are the
        # model-card set; live probe still decides minimal/max/off.
        return ReasoningControlSpec(
            native_levels=("low", "medium", "high", "xhigh"),
            supports_off=False,
            default_level="high",
            round_standard_levels=False,
            system_override="system_message_reasoning_strength",
        )

    def render_chat_prompt(
        self, messages: Sequence[Any], *, tools=None, enable_thinking=None,
        add_generation_prompt=True, reasoning_strength=None,
    ) -> str:
        """Render with the GGUF's embedded template.

        ``reasoning_strength`` is a reasoning-effort name (the template maps it
        to its numeric strength). ``enable_thinking`` is tri-state: ``None``
        means the request did not say, ``False`` is an explicit disable, which
        Muse cannot honor and therefore rejects.
        """

        template = getattr(getattr(self, "tokenizer", None), "chat_template", "") or ""
        param = "reasoning_effort"
        if enable_thinking is False and str(reasoning_strength or "").strip().lower() not in (
            MUSE_REASONING_OFF_VALUES
        ):
            reasoning_strength, param = "none", "enable_thinking"
        effort = muse_reasoning_effort(template, reasoning_strength, param=param)
        if template:
            return render_muse_glimmer_template(
                template, messages, tools=tools, reasoning_effort=effort,
                add_generation_prompt=add_generation_prompt,
            )
        return render_muse_glimmer_chat(
            messages, tools=tools, reasoning_strength=effort,
            add_generation_prompt=add_generation_prompt,
        )

    def tokenize(self, text: str) -> tuple[int, ...]:
        return tuple(self.tokenizer.encode(str(text), add_special_tokens=True))

    def count_tokens(self, text: str) -> int:
        return len(self.tokenize(text))

    def decode(self, token_ids, *, skip_special: bool = False) -> str:
        return self.tokenizer.decode(token_ids, skip_special=skip_special)

    detokenize = decode

    # -- lifecycle ---------------------------------------------------------
    def _ensure_session(self) -> MuseGlimmerResidentSession:
        if self._session is not None:
            return self._session
        started = time.perf_counter()
        reader = GGUFReader(self.model_path)
        # Compact tiles save a transpose during INT8 verification but cost
        # single-token throughput. Keep ordinary-only loads on T16.
        loaded = materialize_muse_glimmer_weights(
            reader, backend=self.backend,
            compact_uniform=self.supports_speculative and self.uniform_verify_variant is not None,
        )
        try:
            session = MuseGlimmerResidentSession(
                loaded, max_context=self.context_length,
                graph_policy=getattr(self, 'execution_profile_manifest', {}).get(
                    'graph_policy', 'hipgraph'),
            )
        except Exception:
            loaded.free()
            raise
        # Only materialization knows whether any target projection can
        # consume INT8 activations. Keep ordinary drafting on other layouts.
        if loaded.compact_uniform and not any(w.spec.uniform_t16 for w in loaded.weights.values()):
            self.uniform_verify_variant = self.sampled_verify_variant = None
            self.verify_fallback = 'no uniform Q4_K target projections; using exact verification'
        self._adopt_session(loaded, session, started)
        return session

    def _adopt_session(self, loaded: Any, session: Any, started: float) -> None:
        self._loaded, self._session = loaded, session
        self._reuse.context = self.context_length
        self._load_seconds = time.perf_counter() - started

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            # Weights are graph pointees. If retirement fails, do not free
            # them, even though unrelated owners still need to close.
            def close_target(session, loaded):
                if session is not None:
                    session.close()
                if loaded is not None:
                    loaded.free()

            lanes, self._lanes = self._lanes, []
            shared, self._shared_checks = self._shared_checks, None
            with ExitStack() as steps:
                steps.callback(close_target, self._session, self._loaded)
                steps.callback(self._reuse.close)
                if self._vision_runner is not None:
                    steps.callback(self._vision_runner.close)
                if self._speculative_provider is not None:
                    steps.callback(self._speculative_provider.close)
                for lane in lanes[1:]:  # They work in what the first one owns.
                    steps.callback(lane.close)
                if shared is not None:
                    steps.callback(shared.close)
                self._loaded = self._session = self._vision_runner = None
                self._vision_reader = self._speculative_provider = None

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("the Muse Glimmer generator is closed")

    # -- generation --------------------------------------------------------
    def generate(self, request: GenerationRequest) -> list[str]:
        return [output.text for output in self.generate_detailed(request)]

    def prepare_request(self, request: GenerationRequest) -> GenerationRequest:
        self._validate_request(request)
        return request

    def validate_drafts(self, request: GenerationRequest) -> None:
        """Refuse a drafted request that the provider cannot follow."""

        self._speculative_provider.validate(request)

    def validate_length(self, prompt_tokens: int, max_tokens: int) -> None:
        self._validate_prompt_length(prompt_tokens, max_tokens)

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
            outputs: list[GenerationOutput] = []
            for row_index, ids in enumerate(prompt_ids):
                raise_if_generation_stop_requested(request)
                outputs.append(answer(self.open_frame(request, row_index, ids), self.run_passes))
            return tuple(outputs)

    def stream_detailed(self, request: GenerationRequest) -> Iterator[GenerationStreamChunk]:
        """One answer while it is written. Runs, as ``generate_detailed``, on the thread that drives it."""

        if len(request.prompts) != 1:
            raise ValueError("Muse Glimmer streams one prompt per request")
        self._validate_request(request)
        with self._lock:
            self._require_open()
            prompt_ids = self._prompt_ids(request, 0)
            self._validate_prompt_length(len(prompt_ids), request.max_tokens)
            raise_if_generation_stop_requested(request)
            yield from chunks(self.open_frame(request, 0, prompt_ids), self.run_passes,
                              TextStream(request, self.make_decoder()))

    def make_decoder(self) -> Any:
        return self.tokenizer.incremental_decoder()

    # -- several conversations ---------------------------------------------
    def _new_lane(self) -> _Lane:
        """One more conversation beside the first one, if that leaves memory for everything else."""

        main, runtime = self._session, self._session.runtime
        needed = main.max_context * self.config.n_layers * 2 * self.config.kv_dim * 2
        free, host = int(runtime.mem_get_info()[0]), host_available_bytes()
        if free - needed < _KEEP_DEVICE or (host is not None and host - needed < _KEEP_HOST):
            raise MemoryError(f"another Muse Glimmer conversation of {main.max_context} tokens needs "
                              f"{needed / 2**30:.1f} GiB beside {free / 2**30:.1f} GiB free; lower --max-context-tokens")
        lane = _Lane(main.sibling())
        self._lanes.append(lane)
        return lane

    def _take_lane(self, prompt_ids: Sequence[int]) -> _Lane:
        """The free conversation that has most of this prompt."""

        session = self._ensure_session()
        if not self._lanes:
            self._lanes.append(_Lane(session))
        free = [lane for lane in self._lanes if not lane.busy] or [self.with_room(self._new_lane)]
        ids = np.asarray(prompt_ids, dtype=np.int64)
        lane = max(free, key=lambda lane: (lane.shared(ids), -lane.session.history.size))
        lane.busy = True
        return lane

    def _give_back(self, lane: _Lane) -> None:
        lane.busy = lane.decoding = False
        if lane is not self._lanes[0] and getattr(lane.session, "_decode_poisoned", False):
            self._lanes.remove(lane)
            lane.close()

    def open_frame(self, request: GenerationRequest, row_index: int, prompt_ids: Sequence[int], *,
                   drafts: bool = False) -> Frame:
        """The answer to one prompt as a frame, in a conversation of its own."""

        if request.max_tokens == 0:
            return GenerationOutput(
                text="", generated_token_ids=(), prompt_tokens=len(prompt_ids),
                finish_details=FinishDetails(reason="length", length_limit=0, sampler_mode="greedy"))
        self._require_open()
        raise_if_generation_stop_requested(request)
        lane = self._take_lane(prompt_ids)
        steps = None
        try:
            yield 0
            steps = (self._speculative_provider.frame(request, tuple(prompt_ids), lane) if drafts
                     else self._frame(lane, request, row_index, prompt_ids))
            result = None
            while True:
                try:
                    event = steps.send(result)
                except StopIteration as done:
                    return done.value
                lane.decoding = lane.decoding or not isinstance(event, int)
                result = yield event
        finally:
            try:
                if steps is not None:
                    steps.close()
            finally:
                self._give_back(lane)

    def check_rows(self, tile: int) -> int | None:
        """How many rows of a shared check are for one request. None if it decodes alone."""

        rows = sum(lane.decoding for lane in self._lanes)
        return None if rows < 2 else max(1, tile // rows)

    def run_passes(self, passes: Sequence[Pass]) -> list[tuple[np.ndarray, np.ndarray | None, list[int]]]:
        """Run checks and steps of several conversations, with as many of their rows as one tile takes in each pass.

        For each: its rows of results, its taps if they are on the host, and what the drafter proposed for it.
        """

        checks, proposed = drafted([asked.work for asked in passes])
        groups: list[dict[str, Any]] = []
        for at, check in enumerate(checks):
            integer, rows = check.session._int8_verify is not None, len(check.tokens)
            fits = check.taps is not None and len(check.tap_layers) <= 5 or not check.tap_layers
            group = next((group for group in groups if fits and group["integer"] == integer
                          and group["rows"] + rows <= _TILE_ROWS[integer]), None)
            if group is None:
                group = {"integer": integer, "rows": 0 if fits else 1 << 30, "members": []}
                groups.append(group)
            group["rows"] += rows
            group["members"].append(at)
        found: dict[int, tuple[np.ndarray, np.ndarray | None]] = {}
        for members in (group["members"] for group in groups):
            if len(members) == 1:
                found[members[0]] = checks[members[0]].alone()
                continue
            shared = self._checks_for(next((checks[at].tap_layers for at in members if checks[at].tap_layers), ()))
            for at, rows in zip(members, shared.run([checks[at] for at in members]), strict=True):
                found[at] = rows, None
        return [(*found[at], proposed[at]) for at in range(len(checks))]

    def _checks_for(self, tap_layers: tuple[int, ...]) -> SharedChecks:
        held = self._shared_checks
        if held is None or tap_layers and held.tap_layers != tap_layers:
            self._shared_checks = None
            if held is not None:
                held.close()
            self._shared_checks = self.with_room(lambda: SharedChecks(self._session, tap_layers))
        return self._shared_checks

    def _prompt_ids(self, request: GenerationRequest, row_index: int) -> Sequence[int]:
        prompt_ids = request.prompt_token_ids(row_index, self.tokenize)
        if not prompt_ids:
            raise ValueError("the prompt produced no token ids")
        return prompt_ids

    def _validate_prompt_length(self, prompt_tokens: int, max_tokens: int) -> None:
        if prompt_tokens > self.max_prompt_tokens:
            raise ValueError(
                f"prompt of {prompt_tokens} tokens exceeds the {self.max_prompt_tokens}-token "
                "serving context"
            )
        if prompt_tokens + max_tokens > self.context_length:
            raise ValueError(
                f"prompt of {prompt_tokens} tokens plus {max_tokens} generated "
                f"tokens exceeds the {self.context_length}-token context"
            )

    def _frame(self, lane: _Lane, request: GenerationRequest, row_index: int, prompt_ids: Sequence[int]) -> Frame:
        """One answer without drafts on the session of this lane."""

        session = lane.session
        started = time.perf_counter()
        images = prompt_images(request.prompts[row_index])
        with nullcontext() if images is None else session.image_input(ImageRows(
            images, lambda image: self._ensure_vision_runner().encode(image.pixels, request=request),
            self.config.n_embd, self._recent_images,
        )):
            reused = self.prefix_reuse_start(session, prompt_ids)
            row_logits = yield from session.prefill_steps(
                prompt_ids, start=reused, check_stop=lambda: raise_if_generation_stop_requested(request))

        state = RowSamplingState(
            prompt_tokens=prompt_ids,
            seed=row_seed_for_index(request, row_index),
            row_index=row_index,
        )
        generated: list[int] = []
        finish_reason = "length"
        eos_token_id: int | None = None
        stop_ids = self.stop_ids(request)
        sampler_mode = "greedy"

        decode_started = time.perf_counter()
        self.last_prefill_seconds = decode_started - started
        before = session.decode_launches.copy()
        for step in range(request.max_tokens):
            raise_if_generation_stop_requested(request)
            selection = select_token(
                row_logits,
                request,
                state,
                token_text_for_id=lambda token_id: self.tokenizer.decode([int(token_id)]),
            )
            sampler_mode = "greedy" if request.temperature <= 0.0 else str(selection.mode.value)
            token_id = int(selection.token_id)
            generated.append(token_id)
            if token_id in stop_ids:
                finish_reason = "stop"
                eos_token_id = token_id
                break
            if step + 1 >= request.max_tokens:
                break
            yield Written(generated)
            (row_logits,), *_ = yield Pass(Check(session, (token_id,), greedy=False, remaining=request.max_tokens - step - 1))

        text = self.tokenizer.decode(generated, skip_special=False)
        self.last_decode_seconds = time.perf_counter() - decode_started
        self.last_generation_seconds = time.perf_counter() - started
        return GenerationOutput(
            text=text,
            generated_token_ids=tuple(generated),
            prompt_tokens=len(prompt_ids),
            finish_details=FinishDetails(
                reason=finish_reason,
                eos_token_id=eos_token_id,
                length_limit=request.max_tokens if finish_reason == "length" else None,
                sampler_mode=sampler_mode,
                phase="decode",
            ),
            telemetry=prefix_cache_telemetry(
                mode=self._reuse.mode, prompt_tokens=len(prompt_ids),
                generated_tokens=len(generated), reused_tokens=reused,
                execution_path=self.execution_path,
                decode_graph=session.decode_graph_stats(before),
            ),
        )

    # -- multimodal --------------------------------------------------------
    @functools.cached_property
    def _vision_config(self):
        from hipengine.kernels.cpu_reference.muse_glimmer_vision import MuseGlimmerVisionConfig

        if self.vision_model_path is None:
            raise NotImplementedError("Muse Glimmer images require the mmproj GGUF via vision_model=")
        self._vision_reader = GGUFReader(self.vision_model_path)
        return MuseGlimmerVisionConfig.from_gguf_info(self._vision_reader.info)

    def _ensure_vision_runner(self):
        if self._vision_runner is None:
            from hipengine.runtime.muse_glimmer_vision import MuseGlimmerVisionRunner

            config = self._vision_config
            self._vision_runner = self.with_room(
                lambda: MuseGlimmerVisionRunner(self._vision_reader, config, backend=self.backend))
        return self._vision_runner

    def expand_prompt_images(self, ids, images):
        """The IDs with each ``<|patch|>`` expanded to its image's tokens, and where the images sit."""

        return expand_muse_glimmer_images(ids, images, self.tokenizer.token_to_id, self._vision_config)

    def _load_image_rgb(self, value) -> np.ndarray:
        if isinstance(value, np.ndarray):
            array = np.asarray(value)
        else:
            from PIL import Image

            if isinstance(value, (str, Path)):
                image = Image.open(value)
            elif isinstance(value, Image.Image):
                image = value
            else:
                raise NotImplementedError(
                    "Muse Glimmer images accept an RGB array, PIL image, or file path"
                )
            array = np.asarray(image.convert("RGB"))
        if array.ndim != 3 or array.shape[2] != 3:
            raise ValueError("Muse Glimmer images must be HWC RGB")
        return array.astype(np.uint8)

    def generate_multimodal_detailed(self, prompt, image, request):
        """Generate from one prompt text and its ordered images."""

        if len(request.prompts) != 1:
            raise ValueError("Muse Glimmer image generation requires one prompt per request")
        images = [PromptImage(self._load_image_rgb(value)) for value in muse_glimmer_media_images(image)]
        text = muse_glimmer_image_text(prompt, len(images))
        ids, media = self.expand_prompt_images(self.tokenize(text), images)
        prepared = PreparedPromptInput(text, ids, media=media)
        return self.generate_detailed(replace(request, prompts=(prepared,)))[0]

    # -- refusals ----------------------------------------------------------
    def _validate_request(self, request: GenerationRequest) -> None:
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
        if request.resident_session_key is not None:
            blockers.append("resident session KV")
        if request.speculative_mtp_static_eligibility is not None or request.speculative_mtp_automatic:
            blockers.append("speculative MTP")
        if request.kv_storage not in {"auto", "bf16"}:
            blockers.append(f"kv_storage={request.kv_storage!r} (this path stores BF16)")
        if blockers:
            raise NotImplementedError(
                "the Muse Glimmer bring-up path does not implement: " + ", ".join(blockers)
            )


def prefix_cache_telemetry(
    *, mode: str, prompt_tokens: int, generated_tokens: int, reused_tokens: int,
    execution_path: str, decode_graph: dict | None = None, verify_graph: dict | None = None,
    drafts: dict | None = None, verify_fallback: str | None = None,
) -> GenerationTelemetry:
    """Per-request prefix-cache block (``usage.prompt_tokens_details.cached_tokens``)."""

    return GenerationTelemetry(
        decode_state=DecodeState(
            prompt_tokens=int(prompt_tokens),
            generated_tokens=int(generated_tokens),
            step_index=int(generated_tokens),
            execution_path=execution_path,
        ),
        event="generation_complete",
        diagnostics={
            **({'decode_graph': decode_graph} if decode_graph is not None else {}),
            **({'verify_graph': verify_graph} if verify_graph is not None else {}),
            **({'verify_fallback': verify_fallback} if verify_fallback else {}),
            **({'specdec2_mtp2': drafts} if drafts is not None else {}),
            "prefix_cache": prefix_cache_diagnostics(
                mode=mode, prompt_tokens=prompt_tokens, reused_tokens=reused_tokens,
                source_kind="resident_session"),
        },
    )


def _make_muse_glimmer_gguf_generator(
    *,
    backend: str,
    model_path: str | Path,
    weight_index: GGUFModelInfo,
    model_plugin: Any,
    max_sequence_length: int | None = None,
    execution_profile: str | None = None,
    vision_model_path: str | Path | None = None,
) -> MuseGlimmerGGUFGenerator:
    generator = MuseGlimmerGGUFGenerator(
        model_path=model_path,
        weight_index=weight_index,
        model_plugin=model_plugin,
        backend=backend,
        execution_profile=execution_profile,
        vision_model_path=vision_model_path,
    )
    if max_sequence_length is not None:
        generator.declare_max_sequence_length(int(max_sequence_length))
    return generator


def make_muse_glimmer_gguf_generator_gfx1151(
    *,
    model_path: str | Path,
    weight_index: GGUFModelInfo,
    model_plugin: Any,
    max_sequence_length: int | None = None,
    execution_profile: str | None = None,
    vision_model_path: str | Path | None = None,
) -> MuseGlimmerGGUFGenerator:
    return _make_muse_glimmer_gguf_generator(
        backend="hip_gfx1151",
        model_path=model_path,
        weight_index=weight_index,
        model_plugin=model_plugin,
        max_sequence_length=max_sequence_length,
        execution_profile=execution_profile,
        vision_model_path=vision_model_path,
    )


def make_muse_glimmer_gguf_generator_gfx1100(
    *,
    model_path: str | Path,
    weight_index: GGUFModelInfo,
    model_plugin: Any,
    max_sequence_length: int | None = None,
    execution_profile: str | None = None,
    vision_model_path: str | Path | None = None,
) -> MuseGlimmerGGUFGenerator:
    return _make_muse_glimmer_gguf_generator(
        backend="hip_gfx1100",
        model_path=model_path,
        weight_index=weight_index,
        model_plugin=model_plugin,
        max_sequence_length=max_sequence_length,
        execution_profile=execution_profile,
        vision_model_path=vision_model_path,
    )


def register_muse_glimmer_profiles() -> None:
    """Bind AR graph transport and speculative projection arithmetic by scope."""
    from hipengine.execution_profiles import (
        RuntimeProfileKey, RuntimeProfilePlan, VariantSelection,
        register_runtime_profile_plan, registered_runtime_profile_keys,
    )
    from hipengine.kernels.hip_gfx1100.attention.muse_glimmer_decode_attention import (
        register_muse_glimmer_decode_attention_kernels,
    )
    from hipengine.kernels.registry import KernelKey, is_registered

    variant = 'muse_glimmer_shared'
    if not is_registered(KernelKey('hip_gfx1151', 'attention_decode', 'bf16', variant)):
        register_muse_glimmer_decode_attention_kernels()
    registered = registered_runtime_profile_keys()
    # The integer verifier changes sequences. Strict preserves Glimmer's exact
    # AR contract. Requests that sample or process logits select it on their
    # own: gfx1100 has run the model gate with greedy requests only, so its
    # production draws stay exact until scripts/model_evals.py passes there with
    # `--extra-body '{"temperature": ...}'`.
    from hipengine.kernels.hip_gfx1100.quant import gguf_t16_selected_gemv, gguf_q4_k_uniform
    from hipengine.quant.gguf_q4_k_uniform import UNIFORM_WMMA

    exact = 'dense_rowtile_gemv_bf16_bf16_out'
    quant = 'gguf_q4_k_t16_v1'
    if not is_registered(KernelKey('hip_gfx1100', 'linear', quant, exact)):
        gguf_t16_selected_gemv.register_gguf_t16_selected_gemv_kernels()

    def bind_integer_verifier(generator, resolution):
        chosen = {item['scope']: item['selected_variant'] for item in resolution.manifest['selections']}
        generator.uniform_verify_variant = chosen['dflash_uniform_verify']
        sampled = chosen['dflash_sampled_verify']
        generator.sampled_verify_variant = None if sampled == exact else sampled

    def register_plans(backend, factory, *, graphs, integer, sampled, resident_ar=False):
        identity = dict(model='muse_glimmer_gguf', backend=backend, quant=_MUSE_GLIMMER_QUANT)
        for profile, graph in zip(('strict', 'production', 'fast'), graphs, strict=True):
            if RuntimeProfileKey(**identity, profile=profile) in registered:
                continue
            fallback = None if profile == 'strict' else exact
            uniform = gguf_q4_k_uniform.RESIDENT_VARIANT if profile in integer else exact
            selections = []
            if resident_ar:
                selections.append(VariantSelection('attention_decode', 'resident_ar', variant,
                                                   None if profile == 'strict' else variant, registry_quant='bf16'))
            # A scope has one storage key across profiles. The fallback must read the same
            # layout, including for target draws on an integer verifier load.
            selections.extend((
                VariantSelection('linear', 'dflash_uniform_verify', uniform, fallback, registry_quant=UNIFORM_WMMA),
                VariantSelection('linear', 'dflash_sampled_verify', uniform if profile in sampled else exact,
                                 fallback, registry_quant=UNIFORM_WMMA),
                VariantSelection('linear', 'dflash_uniform_t16_verify', uniform, fallback, registry_quant=quant),
                VariantSelection('linear', 'dflash_t16_verify', exact, fallback, registry_quant=quant),
            ))
            register_runtime_profile_plan(**identity, profile=profile, plan=RuntimeProfilePlan(
                selections=tuple(selections), kv_policy='contiguous_bf16', graph_policy=graph,
                factory=factory, binder=bind_integer_verifier if profile in integer else None,
            ))

    register_plans('hip_gfx1100', make_muse_glimmer_gguf_generator_gfx1100,
                   graphs=('hipgraph', 'pm4_tree16', 'pm4_tree16'), integer=('production', 'fast'), sampled=('fast',))
    register_plans('hip_gfx1151', make_muse_glimmer_gguf_generator_gfx1151,
                   graphs=('hipgraph', 'pm4_min32_tree16', 'pm4_min32_tree16'),
                   integer=('production', 'fast'), sampled=('production', 'fast'), resident_ar=True)


register_text_generator(
    model="muse_glimmer_gguf",
    backend="hip_gfx1151",
    quant=_MUSE_GLIMMER_QUANT,
    factory=make_muse_glimmer_gguf_generator_gfx1151,
)

register_text_generator(
    model="muse_glimmer_gguf",
    backend="hip_gfx1100",
    quant=_MUSE_GLIMMER_QUANT,
    factory=make_muse_glimmer_gguf_generator_gfx1100,
)


__all__ = [
    "MuseGlimmerGGUFGenerator",
    "make_muse_glimmer_gguf_generator_gfx1100",
    "make_muse_glimmer_gguf_generator_gfx1151",
]