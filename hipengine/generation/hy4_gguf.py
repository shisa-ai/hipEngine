"""Native Hy4 Flash text generation with file-backed Engram lookups."""
from __future__ import annotations

from contextlib import ExitStack, closing
from dataclasses import replace
from pathlib import Path
from threading import RLock
from typing import NamedTuple

import numpy as np

from hipengine.chat.hy4 import (
    HY4_GRAMMAR_MARKERS, HY4_THINK_CLOSE, HY4_THINK_OPEN, HY4_TOOL_CALLS_OPEN, Hy4ToolParser,
)
from hipengine.generation.deadline import raise_if_generation_deadline_expired
from hipengine.generation.finish import finish_details_with_sampling_state
from hipengine.generation.prompt_images import prompt_images
from hipengine.generation.registry import (
    DecodeState, FinishDetails, GenerationOutput, GenerationStreamChunk, GenerationTelemetry, TokenLogprob,
    register_text_generator,
)
from hipengine.generation.sampling import row_sampling_state, select_token
from hipengine.core.hip import is_out_of_memory
from hipengine.kvcache.prefix_store import (
    PrefixStore, host_available_bytes, prefix_cache_diagnostics, prefix_keys, save_copy,
)
from hipengine.kvcache.radix import resolve_prefix_cache_mode
from hipengine.loading.hy4_engram import ENGRAM_TABLE, EngramRowReader
from hipengine.loading.hy4_gguf import build_hy4_map, hy4_shards
from hipengine.runtime.context_length import default_context_length, weight_file_bytes
from hipengine.runtime.hy4_device import Hy4DeviceSession, missing_capability, sparse_limit
from hipengine.runtime.hy4_runner import Hy4Session
from hipengine.quant.gguf import GGMLQuantizationType as Q
from hipengine.runtime.hy4_weights import Hy4Weights, RoutedDecode
from hipengine.tokenization.gguf import Hy4GGUFTokenizer

# The GPU allocates system memory. When that runs out the kernel ends other programs, because it
# does not count GPU memory as this one's. Stored prefixes leave the first amount free, and a
# request that would leave less than the second fails instead.
_KEEP_FREE = 8 << 30
_LEAST_FREE = 2 << 30


class _Prediction(NamedTuple):
    logits: np.ndarray


class Hy4ForcingRunner:
    """One teacher-forced request, sharing the generator's weights and prefill schedule."""

    def __init__(self, generator):
        self.generator = generator
        self._session = None

    def reset(self):
        with self.generator._lock:
            session, self._session = self._session, None
            close = getattr(session, 'close', None)
            if close is not None:
                close()

    def prefill(self, ids):
        return self.prefill_for_scoring(ids, steps=self.generator.max_sequence_length - len(ids))

    def prefill_for_scoring(self, ids, *, steps):
        g = self.generator
        with g._lock:
            self.reset()
            if not ids or any(not 0 <= token < g.model.config.vocab for token in ids):
                raise ValueError('Hy4 needs a nonempty prompt with valid token IDs')
            needed = len(ids) + steps
            if steps < 0 or needed > g.max_sequence_length:
                raise ValueError('Hy4 scoring request exceeds context capacity')
            g.prepare()
            self._session = g._make_session(needed, len(ids))
            try:
                return _Prediction(g._prefill(self._session, ids, check=None))
            except BaseException:
                self.reset()
                raise

    def step(self, token):
        with self.generator._lock:
            if self._session is None:
                raise RuntimeError('Hy4 scoring requires prefill before step')
            try:
                return _Prediction(self._session.step(token))
            except BaseException:
                self.reset()
                raise


class Hy4GGUFGenerator:
    supports_stream_many = False
    supports_stream_logprobs = False
    server_plain_ar_max_active_requests = 1
    prefix_cache_mode = resolve_prefix_cache_mode(None)
    _prefixes = None

    def __init__(self, *, model_path, weight_index, backend, max_sequence_length=None):
        self.model, self.tokenizer = self._open_model(Path(model_path), weight_index)
        self.backend = backend
        self.context_length = self.model.config.context
        self.max_sequence_length = self._default_context(model_path) if max_sequence_length is None else max_sequence_length
        self._check_capacity(self.max_sequence_length)
        self._lock = RLock()
        self.runner = Hy4ForcingRunner(self)
        self._owner = None
        self._closed = False
        self._fast_prefill = False
        self._fast_decode = False
        self._fast_routes = False

    @staticmethod
    def _open_model(model_path, weight_index):
        return build_hy4_map(hy4_shards(model_path, weight_index)), Hy4GGUFTokenizer.from_gguf_info(weight_index)

    def _open_engram(self):
        path, tensor = self.model.weights[ENGRAM_TABLE]
        return EngramRowReader(path, tensor, self.model.config.engram)

    def _bind_expert_prefill(self, weights):
        """Switch the routed experts to one FP16 activation part per superblock."""
        from hipengine.kernels.hip_gfx1151.hy4_expert_super import build_hy4_expert_super
        from hipengine.kernels.registry import resolve

        if weights._expert_super is not None:
            weights._expert_super_library = build_hy4_expert_super(single_part=True)
            weights._expert_super = resolve(
                backend=self.backend, layer='linear', quant='gguf_q4_k', variant='single_part_superblock_f32')
            weights._expert_gate_up = resolve(
                backend=self.backend, layer='moe_gate_up', quant='gguf_q4_k', variant='single_part_swiglu_f32')

    def _bind_dense_decode(self, weights):
        """Bind further dense decode kernels next to the one-row panel projection."""

    def _bind_expert_decode(self, weights):
        from hipengine.kernels.registry import resolve

        weights._decode_dot4[Q.Q4_K] = RoutedDecode(
            resolve(backend=self.backend, layer='linear', quant='gguf_q4_k', variant=_ROUTED_DECODE),
            weights._expert_i8_library, lambda k: k == 1536)

    def tokenize(self, text):
        return tuple(self.tokenizer.encode(text))

    def detokenize(self, token_ids, *, skip_special=False):
        return self.tokenizer.decode(token_ids, skip_special=skip_special)

    chat_template_reasoning_effort = True
    # Hy4 reasons between single special tokens, not <think>...</think>.
    thinking_open_marker = HY4_THINK_OPEN
    thinking_close_marker = HY4_THINK_CLOSE
    # Tool calls, JSON schema, regex and choice all run through an llguidance
    # mask (hipengine/generation/grammar.py). The text-level JSON closer could
    # force a token the schema forbids, so it is never requested.
    supports_grammar = True
    supports_json_object_close_forcing = False
    model_owned_tool_grammar = True
    model_owned_tool_grammar_format = "hy4_tools"
    chat_tool_parser = Hy4ToolParser()
    tool_call_start_marker = HY4_TOOL_CALLS_OPEN
    _grammar_tokenizer = None

    @property
    def grammar_special_token_ids(self):
        ids = {role: self.tokenizer.token_to_id.get(token) for role, token in HY4_GRAMMAR_MARKERS.items()}
        missing = [HY4_GRAMMAR_MARKERS[role] for role, token_id in ids.items() if token_id is None]
        if missing:
            raise ValueError("Hy4 tokenizer is missing grammar control tokens: " + ", ".join(missing))
        return {role: int(token_id) for role, token_id in ids.items()}

    @property
    def grammar_tokenizer(self):
        if self._grammar_tokenizer is None:
            from hipengine.generation.grammar import make_tokenizer
            self._grammar_tokenizer = make_tokenizer(self.tokenizer)
        return self._grammar_tokenizer

    @property
    def chat_reasoning_parser(self):
        from hipengine.chat.reasoning import MarkerReasoningParser
        return MarkerReasoningParser(
            self.thinking_open_marker,
            self.thinking_close_marker,
            lambda ids: self.tokenizer.decode(ids, skip_special=False),
        )

    def reasoning_control_spec(self):
        from hipengine.chat.reasoning import ReasoningControlSpec
        # The embedded template validates no_think, high and max.
        return ReasoningControlSpec(
            native_levels=("high", "max"),
            supports_off=True,
            default_level="high",
            off_value="no_think",
        )

    def render_chat_prompt(
        self, messages, *, tools=None, enable_thinking=None,
        add_generation_prompt=True, reasoning_effort=None,
    ):
        from hipengine.chat.embedded_template import render_embedded_chat_template
        if reasoning_effort is None:
            reasoning_effort = "no_think" if enable_thinking is False else "high"
        return render_embedded_chat_template(
            self.tokenizer.chat_template, messages, tools=tools,
            reasoning_effort=reasoning_effort, add_generation_prompt=add_generation_prompt,
        )

    def configure_engine_loop(self, config):
        with self._lock:
            self.prefix_cache_mode = resolve_prefix_cache_mode(getattr(config, "prefix_cache", None))
            if self.prefix_cache_mode == "off" and self._prefixes is not None:
                self._prefixes.clear()

    def _default_context(self, model_path):
        c = self.model.config
        per_token = 4 * ((c.kv_rank + c.rope) * sum(not sliding for sliding in c.sliding)
                         + sum(c.indexed) * c.index_key // c.pool)
        # Score scratch and stored prefixes take at least as much again.
        return default_context_length(c.context, 2 * per_token, weight_file_bytes(model_path), at_least=4096)

    def _check_capacity(self, capacity):
        if not 0 < capacity <= self.context_length:
            raise ValueError(f"Hy4 context must be between 1 and {self.context_length}")

    def prepare(self, *, max_sequence_length=None, sampling_params=None):
        if sampling_params is not None:
            self._validate_kv(sampling_params.kv_storage)
        with self._lock:
            if self._closed:
                raise RuntimeError("Hy4 generator is closed")
            capacity = self.max_sequence_length if max_sequence_length is None else max_sequence_length
            self._check_capacity(capacity)
            if self._owner is None:
                with ExitStack() as owner:
                    self.engram = owner.enter_context(self._open_engram())
                    self.weights = Hy4Weights(self.model, self.backend)
                    owner.callback(self.weights.close)
                    if self._fast_prefill:
                        from hipengine.kernels.registry import resolve

                        self._bind_expert_prefill(self.weights)
                        self.weights._dense_panel_gemm = resolve(
                            backend=self.backend, layer='linear', quant='gguf_q8_0', variant=_SINGLE_PANEL)
                        self.weights._dense_panel_planes = 1
                        if self._fast_routes:
                            self._bind_expert_decode(self.weights)
                        if self._fast_decode:
                            self.weights._decode_panel = resolve(
                                backend=self.backend, layer='linear', quant='gguf_q8_0', variant=_DECODE_PANEL)
                            self._bind_dense_decode(self.weights)
                        self.weights._head_panel_gemm = resolve(
                            backend=self.backend, layer='linear', quant='gguf_q8_0', variant=_SINGLE_HEAD)
                        self.weights._head_panel_planes = 1
                        self.weights._half_scores = resolve(
                            backend=self.backend, layer='attention_score', quant='fp32', variant=_HALF_SCORE)
                        self.weights._pack_values = True
                        self.weights._value_product = resolve(
                            backend=self.backend, layer='attention_value', quant='fp32', variant=_HALF_VALUE)
                    # Each request sets the budget.
                    self._prefixes = PrefixStore(self.weights.runtime.free, 0)
                    owner.callback(self._prefixes.clear)
                    self._owner = owner.pop_all()
            self.max_sequence_length = capacity
            return capacity

    def _make_session(self, needed, prompt_length):
        """The device-resident forward when it covers the request, else the host session.

        The device session covers dense attention and supported sparse geometry.
        Wider index histories use the host session.
        The choice depends only on the request shape and the registered kernels.
        """
        cfg = self.model.config
        if (isinstance(self.weights, Hy4Weights) and needed <= sparse_limit(cfg)
                and missing_capability(self.weights, cfg) is None):
            return self._device_session(needed, prompt_length)
        return Hy4Session(cfg, self.weights, self.engram, needed, prompt_length=prompt_length)

    def _device_session(self, needed, prompt_length):
        return Hy4DeviceSession(self.model.config, self.weights, self.engram, needed, prompt_length=prompt_length,
                                make_room=self._make_room)

    def _free_bytes(self):
        host = host_available_bytes()
        free = int(self.weights.runtime.mem_get_info()[0])
        return free if host is None else min(free, host)

    def _make_room(self, nbytes):
        """Give up stored prefixes so that a session of this size leaves ``_KEEP_FREE``."""
        store, free = self._prefixes, self._free_bytes()
        if store and free - nbytes < _KEEP_FREE:
            store.trim(max(0, store.nbytes + free - nbytes - _KEEP_FREE))
            free = self._free_bytes()
        if free - nbytes < _LEAST_FREE:
            raise MemoryError(f"this Hy4 request needs {nbytes / 2**30:.1f} GiB and {free / 2**30:.1f} GiB is free; "
                              "use a shorter prompt or a lower output limit")

    @staticmethod
    def _validate_kv(storage):
        if storage not in ("auto", "fp32"):
            raise ValueError("Hy4 uses FP32 latent KV; choose --kv-storage auto on the server")

    def validate_request(self, request):
        self._validate_kv(request.kv_storage)
        if request.tool_call_constraint is not None:
            raise NotImplementedError("Hy4 enforces tool calls with its output grammar, not the XML constraint")
        if request.resident_session_key is not None:
            raise NotImplementedError("Hy4 does not implement reusable resident sessions")

    def generate(self, request):
        return [out.text for out in self.generate_detailed(request)]

    def generate_detailed(self, request):
        self.validate_request(request)
        if request.eos_token_id is None:
            request = replace(request, eos_token_id=self.tokenizer.eos_token_id)
        with self._lock:
            return [self._row(request, i) for i in range(len(request.prompts))]

    def stream(self, request):
        for chunk in self.stream_detailed(request):
            yield chunk.text

    def stream_detailed(self, request):
        """Yield text as tokens are chosen. The last chunk carries the finish and every token ID."""
        self.validate_request(request)
        if len(request.prompts) != 1:
            raise ValueError("Hy4 streaming requires exactly one prompt")
        if request.eos_token_id is None:
            request = replace(request, eos_token_id=self.tokenizer.eos_token_id)
        with self._lock:
            yield from self._stream_row(request)

    def _stream_row(self, request):
        prefixes = {stop[:n] for stop in request.stop_token_sequences for n in range(1, len(stop))}
        longest = max(map(len, prefixes), default=0)
        # Text that may still turn out to belong to a stop sequence waits.
        waiting, sent = [], []
        with closing(self._iterate_row(request, 0)) as steps:
            while True:
                try:
                    waiting.append(next(steps))
                except StopIteration as done:
                    output = done.value
                    break
                tokens = tuple(token for token, _ in waiting)
                hold = next((n for n in range(min(len(tokens), longest), 0, -1) if tokens[-n:] in prefixes), 0)
                ready = len(waiting) - hold
                text = "".join(piece for _, piece in waiting[:ready])
                del waiting[:ready]
                if text:
                    sent.append(text)
                    yield GenerationStreamChunk(text=text)
        sent = "".join(sent)
        if not output.text.startswith(sent):
            raise RuntimeError("Hy4 streamed text disagrees with the complete decoding")
        yield GenerationStreamChunk(text=output.text[len(sent):], finish_details=output.finish_details,
                                    telemetry=output.telemetry, generated_token_ids=output.generated_token_ids)

    def _open_session(self, needed, prompt_length):
        try:
            return self._make_session(needed, prompt_length)
        except Exception as error:
            if not self._prefixes or not is_out_of_memory(error):
                raise
        # Stored prefixes are the only memory that can be given back.
        self._prefixes.clear()
        return self._make_session(needed, prompt_length)

    def _prefill_reusing(self, session, ids, media, *, check):
        """``_prefill`` from the longest stored prefix. Returns the logits and the tokens it skipped."""
        store, rows = self._prefixes, getattr(self.weights, "prefill_rows", 1)
        size = getattr(session, "prefix_block_bytes", 0)
        if store is None or self.prefix_cache_mode == "off" or not size:
            return self._prefill(session, ids, check=check), None
        # One full context, or what memory holds beside this request.
        store.budget = min(-(-self.max_sequence_length // rows) * size,
                           store.nbytes + max(0, self._free_bytes() - _KEEP_FREE))
        tags = None if media is None else media.rows.tags
        keys = prefix_keys(ids, range(rows, len(ids) + 1, rows), tags)
        tail, storing = store.find(ids, tags), True
        start = 0 if tail is None else tail.tokens
        if start:
            session.load_prefix([entry.state for entry in tail.chain()], ids[:start])

        def done(end):
            nonlocal tail, storing
            if storing and end in keys:
                tail = store.add(keys[end], end, size, parent=tail,
                                 save=lambda: save_copy(session.runtime, size, session.save_prefix))
                storing = tail is not None

        return self._prefill(session, ids, check=check, start=start, done=done), start

    def _prefix_telemetry(self, prompt_tokens, generated_tokens, reused):
        return GenerationTelemetry(
            decode_state=DecodeState(prompt_tokens=prompt_tokens, generated_tokens=generated_tokens,
                                     step_index=generated_tokens),
            event="generation_complete",
            diagnostics={"prefix_cache": prefix_cache_diagnostics(
                mode=self.prefix_cache_mode, prompt_tokens=prompt_tokens, reused_tokens=reused or 0,
                source_kind="prefill_chunks", lookup=reused is not None)})

    def _prefill(self, session, ids, *, check, start=0, done=None):
        chunk_rows = getattr(self.weights, 'prefill_rows', 1)
        if chunk_rows == 1:
            for i, token in enumerate(ids):
                if check is not None:
                    check()
                logits = session.step(token, logits=i == len(ids) - 1)
        else:
            for start in range(start, len(ids), chunk_rows):
                chunk = ids[start:start + chunk_rows]
                logits = session.prefill_chunk(chunk, logits=start + len(chunk) == len(ids), check=check)
                if done is not None:
                    done(start + len(chunk))
        return logits

    def _row(self, request, row):
        steps = self._iterate_row(request, row)
        while True:
            try:
                next(steps)
            except StopIteration as done:
                return done.value

    def _media(self, prompt, check):
        """What a session needs to read the images of ``prompt``, or None for text."""
        if prompt_images(prompt) is not None:
            raise NotImplementedError("this Hy4 checkpoint has no vision tower")
        return None

    def _iterate_row(self, request, row):
        """Yield (token, new text) for each token that does not end the row; return its GenerationOutput."""
        ids = request.prompt_token_ids(row, self.tokenize)
        if not ids or any(not 0 <= t < self.model.config.vocab for t in ids):
            raise ValueError("Hy4 needs a nonempty prompt with valid token IDs")
        # The last sampled token is not evaluated unless the user requests one more.
        needed = len(ids) + max(0, request.max_tokens - 1)
        if needed > self.max_sequence_length:
            raise ValueError(f"Hy4 needs {needed} positions but context is {self.max_sequence_length}")
        raise_if_generation_deadline_expired(request)
        if not request.max_tokens:
            return GenerationOutput("", finish_details=FinishDetails("length", length_limit=0),
                                    generated_token_ids=(), prompt_tokens=len(ids))
        grammar = None
        if request.grammar is not None:
            from hipengine.generation.grammar import GrammarSession
            grammar = GrammarSession(self.grammar_tokenizer, request.grammar)
        self.prepare()

        def check():
            raise_if_generation_deadline_expired(request)

        media = self._media(request.prompts[row], check)
        session = self._open_session(needed, len(ids))
        try:
            if media is not None:
                if not hasattr(session, "set_media"):
                    raise NotImplementedError("Hy4 images need the device session; this request uses the host session")
                session.set_media(media)
            logits, reused = self._prefill_reusing(session, ids, media, check=check)
            state = row_sampling_state(request, ids, row_index=row)
            details = FinishDetails("length", length_limit=request.max_tokens)
            logprobs = []
            suppressed = 0
            decode = self.detokenize
            incremental = self.tokenizer.incremental_decoder()
            for i in range(request.max_tokens):
                raise_if_generation_deadline_expired(request)
                scores = logits if grammar is None else grammar.mask_logits(logits)
                sample = select_token(scores, request, state, token_text_for_id=lambda token: decode((token,)))
                token = sample.token_id
                if grammar is not None:
                    if not np.isfinite(scores[token]):
                        raise ValueError("Hy4 selected a token outside the output grammar")
                    grammar.accept_token(token)
                piece = incremental.feed((token,))
                state.observe_selected_token_text(piece, remaining_tokens=request.max_tokens - i - 1,
                                                  encode_text=self.tokenize)
                generated = state.generated_tokens
                if request.logprobs:
                    logprobs.append(TokenLogprob(
                        token, decode((token,)), sample.logprob,
                        tuple((t, decode((t,)), p) for t, p in sample.top_logprobs),
                        tuple(self.tokenizer.decode_token_bytes(token)),
                        tuple(tuple(self.tokenizer.decode_token_bytes(t)) for t, _ in sample.top_logprobs),
                    ))
                if grammar is not None and grammar.done:
                    if token == request.eos_token_id:
                        details, suppressed = FinishDetails("eos", eos_token_id=token), 1
                    else:
                        details = FinishDetails("stop")
                    break
                if len(generated) >= request.min_tokens:
                    if not request.ignore_eos and token == request.eos_token_id:
                        details, suppressed = FinishDetails("eos", eos_token_id=token), 1
                        break
                    if token in request.stop_token_ids:
                        details, suppressed = FinishDetails("stop", stop_sequence=(token,)), 1
                        break
                    for stop in request.stop_token_sequences:
                        if len(stop) <= len(generated) and tuple(generated[-len(stop):]) == stop:
                            details, suppressed = FinishDetails("stop", stop_sequence=stop), len(stop)
                            break
                    if suppressed:
                        break
                yield token, piece
                if i + 1 < request.max_tokens:
                    logits = session.step(token)
        finally:
            close = getattr(session, "close", None)
            if close is not None:
                close()
        mode = sample.mode.value
        if grammar is not None:
            mode = "grammar_greedy" if request.temperature == 0 else "grammar_host_logits_sample"
        details = finish_details_with_sampling_state(replace(details, sampler_mode=mode), state)
        visible = len(state.generated_tokens) - suppressed
        return GenerationOutput(
            text=decode(state.generated_tokens[:visible]), token_logprobs=tuple(logprobs[:visible]),
            finish_details=details, generated_token_ids=tuple(state.generated_tokens), prompt_tokens=len(ids),
            telemetry=self._prefix_telemetry(len(ids), len(state.generated_tokens), reused),
        )

    def close(self):
        with self._lock:
            self._closed = True
            self.runner.reset()
            if self._owner is not None:
                owner, self._owner = self._owner, None
                owner.close()


def make_hy4_gfx1151(*, model_path, weight_index, model_plugin, max_sequence_length=None):
    return Hy4GGUFGenerator(model_path=model_path, weight_index=weight_index, backend="hip_gfx1151",
                            max_sequence_length=max_sequence_length)


register_text_generator(model="hy4_gguf", backend="hip_gfx1151", quant="gguf_q4_k_m", factory=make_hy4_gfx1151)

_STRICT_PANEL = 'dense_panel_i8_wmma_prefill_f32_f32'
_SINGLE_PANEL = 'dense_panel_single_i8_wmma_prefill_f32_f32'
_STRICT_HEAD = 'head_panel_i8_wmma_prefill_f32_f32'
_SINGLE_HEAD = 'head_panel_single_i8_wmma_prefill_f32_f32'


_HALF_SCORE = 'wmma_score_fp16_acc32'
_HALF_VALUE = 'wmma_fp16_acc32'
_DECODE_PANEL = 'dense_panel_dot4_group16_decode_f32'
_RAW_DECODE = 'pack8_gemv_f32_f32_out'
_ROUTED_DECODE = 'selected_dot4_decode_f32'
_RAW_ROUTES = 'selected_wavecol_uniform_fixed_gemv_f32_f32_out'


def _bind_fast_prefill(generator, resolution):
    generator._fast_prefill = True
    variants = {s['selected_variant'] for s in resolution.manifest['selections']}
    generator._fast_decode = _DECODE_PANEL in variants
    generator._fast_routes = _ROUTED_DECODE in variants


def register_hy4_profiles(identity=None, *, factory=make_hy4_gfx1151, experts=None, routes=None):
    """Production and fast share the matrix attention prefill and decode plan.

    ``experts`` is the expert quant and its (layer, production variant, strict
    variant) prefill rows; ``routes`` is its (production, strict) decode pair.
    """
    from hipengine.execution_profiles import (
        ExecutionProfile, RuntimeProfileKey, RuntimeProfilePlan, VariantSelection,
        register_runtime_profile_plan, registered_runtime_profile_keys,
    )

    identity = identity or dict(model='hy4_gguf', backend='hip_gfx1151', quant='gguf_q4_k_m')
    expert_quant, expert_variants = experts or ('gguf_q4_k', (
        ('linear', 'single_part_superblock_f32', 'grouped_superblock_wmma_prefill_f32_f32'),
        ('moe_gate_up', 'single_part_swiglu_f32', 'grouped_superblock_swiglu_f32'),
    ))
    routed, raw_routes = routes or (_ROUTED_DECODE, _RAW_ROUTES)
    existing = set(registered_runtime_profile_keys())
    for profile in (ExecutionProfile.STRICT, ExecutionProfile.PRODUCTION, ExecutionProfile.FAST):
        if RuntimeProfileKey(**identity, profile=profile) in existing:
            continue
        fast = profile is not ExecutionProfile.STRICT
        selection = VariantSelection('linear', 'dense_panel_prefill', _SINGLE_PANEL if fast else _STRICT_PANEL,
                                     _STRICT_PANEL if fast else None, registry_quant='gguf_q8_0')
        head = VariantSelection('linear', 'head_panel_prefill', _SINGLE_HEAD if fast else _STRICT_HEAD,
                                _STRICT_HEAD if fast else None, registry_quant='gguf_q8_0')
        scores = VariantSelection('attention_score', 'prefill', _HALF_SCORE if fast else 'strided_fp32',
                                  'strided_fp32' if fast else None, registry_quant='fp32')
        prefill_experts = tuple(
            VariantSelection(layer, 'expert_prefill', single if fast else strict,
                             strict if fast else None, registry_quant=expert_quant)
            for layer, single, strict in expert_variants
        )
        decode = VariantSelection('linear', 'dense_decode',
                                  _DECODE_PANEL if fast else _RAW_DECODE,
                                  _RAW_DECODE if fast else None, registry_quant='gguf_q8_0')
        decode_routes = VariantSelection('linear', 'expert_decode', routed if fast else raw_routes,
                                         raw_routes if fast else None, registry_quant=expert_quant)
        value = VariantSelection('attention_value', 'prefill', _HALF_VALUE if fast else 'full_strided_solution',
                                 'full_strided_solution' if fast else None, registry_quant='fp32')
        selections = (selection, head, scores, value, *prefill_experts, decode, decode_routes)
        register_runtime_profile_plan(**identity, profile=profile, plan=RuntimeProfilePlan(
            selections=selections, kv_policy='latent_fp32', graph_policy='eager',
            factory=factory, binder=_bind_fast_prefill if fast else None))
