"""Native Hy4 Flash text generation with file-backed Engram lookups."""
from __future__ import annotations

from contextlib import ExitStack, nullcontext
from pathlib import Path
from typing import NamedTuple

import numpy as np

from hipengine.chat.hy4 import (
    HY4_GRAMMAR_MARKERS, HY4_THINK_CLOSE, HY4_THINK_OPEN, HY4_TOOL_CALLS_OPEN, Hy4ToolParser,
)
from hipengine.generation.registry import register_text_generator
from hipengine.core.generators import drained
from hipengine.generation.frames import FrameRunner
from hipengine.generation.session_text import SessionTextGenerator
from hipengine.kvcache.prefix_store import host_available_bytes
from hipengine.loading.hy4_engram import ENGRAM_TABLE, EngramRowReader
from hipengine.loading.hy4_gguf import build_hy4_map, hy4_shards
from hipengine.runtime.context_length import default_context_length, weight_file_bytes
from hipengine.runtime.hy4_device import Hy4DeviceSession, Hy4SharedSteps, joins_tail, missing_capability, sparse_limit
from hipengine.runtime.hy4_runner import Hy4Session
from hipengine.quant.gguf import GGMLQuantizationType as Q
from hipengine.runtime.hy4_weights import HY4_PREFILL_ROWS, Hy4Weights, RoutedDecode
from hipengine.tokenization.gguf import Hy4GGUFTokenizer

# The GPU allocates system memory. When that runs out the kernel ends other programs, because it
# does not count GPU memory as this one's. Stored prefixes leave the first amount free, and a
# request that would leave less than the second fails instead.
_KEEP_FREE = 8 << 30
_LEAST_FREE = 2 << 30
_SHARED_ROWS = 8  # What the kernels that share weights take.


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
                return _Prediction(drained(g._prefill(self._session, ids, check=None)))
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


class Hy4GGUFGenerator(SessionTextGenerator):
    family = "Hy4"

    def __init__(self, *, model_path, weight_index, backend, max_sequence_length=None):
        self.model, tokenizer = self._open_model(Path(model_path), weight_index)
        self.backend = backend
        self.context_length = self.model.config.context
        capacity = self._default_context(model_path) if max_sequence_length is None else max_sequence_length
        self._check_capacity(capacity)
        super().__init__(tokenizer, capacity, available=lambda: self._free_bytes() - _KEEP_FREE)
        self.runner = Hy4ForcingRunner(self)
        self._owner = None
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

    @property
    def vocab_size(self):
        return self.model.config.vocab

    chat_template_reasoning_effort = True
    # Hy4 reasons between single special tokens, not <think>...</think>.
    thinking_open_marker = HY4_THINK_OPEN
    thinking_close_marker = HY4_THINK_CLOSE
    # Tool calls, JSON schema, regex and choice all run through an llguidance
    # mask (hipengine/generation/grammar.py). The text-level JSON closer could
    # force a token the schema forbids, so it is never requested.
    supports_grammar = True
    model_owned_tool_grammar = True
    model_owned_tool_grammar_format = "hy4_tools"
    chat_tool_parser = Hy4ToolParser()
    tool_call_start_marker = HY4_TOOL_CALLS_OPEN

    @property
    def grammar_special_token_ids(self):
        ids = {role: self.tokenizer.token_to_id.get(token) for role, token in HY4_GRAMMAR_MARKERS.items()}
        missing = [HY4_GRAMMAR_MARKERS[role] for role, token_id in ids.items() if token_id is None]
        if missing:
            raise ValueError("Hy4 tokenizer is missing grammar control tokens: " + ", ".join(missing))
        return {role: int(token_id) for role, token_id in ids.items()}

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
                            self.weights.screen_head(self.backend)
                        self.weights._head_panel_gemm = resolve(
                            backend=self.backend, layer='linear', quant='gguf_q8_0', variant=_SINGLE_HEAD)
                        self.weights._head_panel_planes = 1
                        self.weights._half_scores = resolve(
                            backend=self.backend, layer='attention_score', quant='fp32', variant=_HALF_SCORE)
                        self.weights._fused_attention = resolve(
                            backend=self.backend, layer='attention_prefill', quant='fp32', variant=_FUSED)
                        self.weights._dense_fp16 = resolve(
                            backend=self.backend, layer='linear', quant='gguf_q8_0', variant=_DENSE_FP16)
                        self.weights._pack_values = True
                        self.weights._value_product = resolve(
                            backend=self.backend, layer='attention_value', quant='fp32', variant=_HALF_VALUE)
                    owner.callback(self.reuse.close)
                    self._owner = owner.pop_all()
            self.max_sequence_length = self.reuse.context = capacity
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
                                rows=self._chunk_rows(prompt_length), make_room=self._make_room)

    def _chunk_rows(self, prompt_length):
        """The largest prefill chunk of a prompt, so that short prompts need no more memory: whole pieces, and
        the last tokens where they can join them."""
        most, piece = getattr(self.weights, 'prefill_rows', 1), HY4_PREFILL_ROWS
        tail = prompt_length % piece if joins_tail(self.weights) else 0
        return max(piece, min(most, prompt_length // piece * piece) + tail)

    # Sessions side by side. Up to eight rows share each weight read.
    server_plain_ar_max_active_requests = 4
    engine_loop_config_defaults = {"prefill_decode_policy": "fair", "max_prefill_chunk_tokens": 1024,
                                   "round_prefill_token_budget": 1024}
    _shared = None

    def create_resident_model_runner(self, *, capacity=None):
        capacity = self.server_plain_ar_max_active_requests if capacity is None else int(capacity)
        if capacity > _SHARED_ROWS:
            raise ValueError(f"Hy4 serves up to {_SHARED_ROWS} requests at once, got {capacity}")
        return FrameRunner(self, capacity=capacity)

    def run_passes(self, passes):
        """One step for each session. Steps that a draft has settled need no pass, and the others share one."""
        works = [asked.work for asked in passes]
        found = {at: session.step(token) for at, (session, token) in enumerate(works)
                 if getattr(session, "has_step", lambda token: False)(token)}
        rest = [at for at in range(len(works)) if at not in found]
        drafting = any(hasattr(works[at][0], "has_step") for at in rest)
        # Checks of their own drafts serve two sessions faster than a shared step without drafts.
        if (len(rest) > (2 if drafting else 1) and self._fast_decode
                and all(isinstance(works[at][0], Hy4DeviceSession) for at in rest)):
            if self._shared is None:
                self._shared = Hy4SharedSteps(self.model.config, self.weights, self.engram, rows=_SHARED_ROWS,
                                              make_room=self._make_room)
            found.update(zip(rest, self._shared.step_rows(*zip(*(works[at] for at in rest), strict=True)), strict=True))
        else:
            found.update((at, works[at][0].step(works[at][1])) for at in rest)
        return [found[at] for at in range(len(works))]

    def _free_bytes(self):
        host = host_available_bytes()
        free = int(self.weights.runtime.mem_get_info()[0])
        return free if host is None else min(free, host)

    def _make_room(self, nbytes):
        """Give up stored prefixes so that a session of this size leaves ``_KEEP_FREE``."""
        store, free = self.reuse, self._free_bytes()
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
        super().validate_request(request)

    def _prefill(self, session, ids, *, check, start=0, run=None):
        chunk_rows = getattr(self.weights, 'prefill_rows', 1)
        chunk_rows = min(chunk_rows, getattr(session, 'rows', chunk_rows))
        piece = min(chunk_rows, HY4_PREFILL_ROWS)
        joins = getattr(session, 'joins_tail', False)
        if chunk_rows == 1:
            for i, token in enumerate(ids):
                if check is not None:
                    check()
                logits = session.step(token, logits=i == len(ids) - 1)
                yield i + 1
        else:
            def end_of(start):
                # The last tokens that fill no piece join the chunk before them, or run alone where that would
                # give other results than after a reused beginning.
                left = len(ids) - start
                whole = min(left // piece, chunk_rows // piece) * piece
                return start + (left if not whole or joins and left - whole < piece else whole)

            read_ahead = getattr(session, 'read_ahead', None)
            while start < len(ids):
                end = end_of(start)
                if read_ahead is not None:
                    read_ahead(ids[end:end_of(end)])
                with nullcontext() if run is None else run.reading(start, end):
                    logits = session.prefill_chunk(ids[start:end], logits=end == len(ids), check=check)
                start = end
                yield end
        return logits

    def close(self):
        with self._lock:
            self._closed = True
            self.runner.reset()
            shared, self._shared = self._shared, None
            if shared is not None:
                shared.close()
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
# Both above serve what these two do not cover: selected histories, few rows and other shapes.
_FUSED = 'shared_history_fused_fp16_acc32'
_DENSE_FP16 = 'panel_fp16_wmma_prefill_f32'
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
