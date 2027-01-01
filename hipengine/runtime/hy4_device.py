"""Device-resident Hy4 forward: activations stay on the GPU for the whole pass.

``Hy4DeviceSession`` mirrors ``Hy4Session`` (the same ``step`` / ``prefill_chunk``
contract, ``position`` and ``history`` bookkeeping) but keeps every activation in
device memory. The host supplies token IDs and Engram rows and reads back the
final logits, so a decode step queues the whole forward and synchronizes once.

The device indexer ranks completed groups and retains the current tail.
Requests beyond the supported sort width use ``Hy4Session``.
"""
from __future__ import annotations

import ctypes

import numpy as np

from hipengine.core.rocblas import get_rocblas
from hipengine.core.runtime import MemcpyKind
from hipengine.generation.row_scores import ScreenedRows
from hipengine.kernels.hip_gfx1151.hy4_glue import (
    FP32_EPS,
    hy4_add,
    hy4_build_query,
    hy4_decode_query_key,
    hy4_copy_rows,
    hy4_embed_bf16,
    hy4_embed_q8_0,
    hy4_decode_attention,
    hy4_engram_delta,
    hy4_f32_gemv,
    hy4_gate_mul,
    hc_gate_packs,
    hy4_hc_gate,
    hy4_indexer_pool,
    hy4_indexer_project,
    hy4_sparse_gather,
    hy4_sparse_history,
    hy4_rms_residual,
    hy4_rms_rows,
    hy4_router_topk,
    hy4_swiglu,
    hy4_write_keys,
    rope_tables,
)
from hipengine.kvcache.prompt_parts import KVRows
from hipengine.quant.gguf import GGMLQuantizationType as Q
from hipengine.quant.int4_g128 import INT4_G128
from hipengine.loading.hy4_engram import engram_prefetch_tasks
from hipengine.loading.row_prefetch import ChunkRowPrefetcher
from hipengine.runtime.hy4_attention import strided_attention
from hipengine.runtime.hy4_weights import HY4_PREFILL_ROWS, _LINEAR_KEYS, _expert_pair_map
from hipengine.runtime.hy4_expert_plan import TILE as EXPERT_TILE, expert_tile_plan
from hipengine.kernels.hip_gfx1151.hy4_expert_i8 import EXPERT_I8_PLANES, hy4_expert_stage_i8
from hipengine.kernels.hip_gfx1151.hy4_expert_super import hy4_expert_stage_super
from hipengine.kernels.hip_gfx1151.attention.hy4_fused import (
    KEY_DIM, KV_RANK, fused_scratch_bytes, fused_selected_attention, index_history, index_scratch_bytes, rope_queries,
    selected_scratch_bytes,
)
from hipengine.kernels.hip_gfx1151.hy4_dense_fp16 import (
    BLOCKS, FLOATS, dense_packed, dense_scratch_bytes, dense_stage, row_pitch,
)
from hipengine.kernels.hip_gfx1151.int4_g128_expert import (
    int4_g128_gather, int4_g128_route_tiles, int4_g128_stage, int4_g128_weighted_sum,
)

_ALIGN = 256
# One request-local pinned buffer. Large Engram uploads can span multiple fills.
_UPLOAD_BYTES = 4 << 20
# Prefill chunks below this many rows keep the pair-rows expert path. Measured on
# whole prompts of 24 and 32 tokens the grouped path takes 0.96x and 1.03x the
# pair-rows time, and it pulls ahead from there (1.23x at 64, 1.68x at 256 and
# 512). Evidence: benchmarks/results/2026-11-26-gfx1151-hy4-grouped-expert-prefill.json.
_GROUPED_MIN_ROWS = 32
# Up to so many rows, reading a shared expert once for each route costs less than planning on the host.
_DIRECT_ROWS = 3
# INT4 group-128 experts pick the input rows of so many tokens from one copy. Measured with random routes, that saves
# 9% of the experts' time at 512 tokens and 2 to 5% at 1,024, and costs 1% at 2,048 and 4% at 4,096.
_PICK_ROWS = 1024
# Rows from which the FP16 products, with tiles of 64 and 128 rows, take over.
# A prompt whose last tokens join the chunk before them uses these products for any number of rows.
_FP16_MIN_ROWS = 32

_EMBED = {Q.Q8_0: hy4_embed_q8_0, Q.BF16: hy4_embed_bf16}

_LAYER_CONSTANTS = (
    "attn_norm.weight", "post_attention_norm.weight", "ffn_norm.weight", "post_ffw_norm.weight",
    "hc_attn_fn.weight", "hc_attn_scale.weight", "hc_attn_base.weight",
    "hc_ffn_fn.weight", "hc_ffn_scale.weight", "hc_ffn_base.weight",
    "attn_q_a_norm.weight", "attn_kv_a_norm.weight", "attn_sinks.weight", "exp_probs_b.bias",
    "ffn_gate_inp.weight",
    "engram_lookup_norm.weight", "engram_kv_b.weight", "engram_gate.weight", "engram_pre_gamma.weight",
    "engram_hc_scale.weight",
    "indexer.k_norm.weight", "indexer.proj.weight", "indexer_compressor_value.weight", "indexer_compressor_gate.weight",
    "indexer_compressor_ape.weight", "indexer_compressor_norm.weight",
)
# Global attention rows run in groups whose [heads, rows, positions] scores fit this many floats.
_SCORE_FLOATS = 1 << 28

_ROOT_CONSTANTS = ("output_hc_fn.weight", "output_hc_scale.weight", "output_hc_base.weight",
                   "output_norm.weight")


def sparse_limit(cfg) -> int:
    """Device capacity: the model's own length where the sparse history kernels fit its geometry."""
    if not any(cfg.indexed):
        return cfg.context
    if (cfg.index_top_k == 2048 and cfg.pool == 4 and cfg.index_key == 128 and cfg.index_heads == 16
            and cfg.kv_rank == 512 and cfg.rope == 64 and cfg.window <= 2048
            and all(a != b for a, b in zip(cfg.indexed, cfg.sliding, strict=True))):
        return cfg.context
    return cfg.index_top_k


def missing_capability(weights, cfg) -> str | None:
    """Name the kernel the device forward lacks, or None when it can run."""
    lacking = [_LINEAR_KEYS[codec][1] for codec in weights.expert_codecs if codec not in weights._selected]
    if lacking:
        return f"selected {', '.join(sorted(lacking))} expert projections"
    if weights.embedding_codec not in _EMBED:
        return f"token embedding gather for {weights.embedding_codec}"
    if weights._routed_sum is None:
        return "hy4_routed_sum"
    if weights._head_pairs is None:
        return "per-head Q8_0 projections"
    if Q.BF16 not in weights._launch:
        return "BF16 dense output projection"
    return None


def _align(size: int) -> int:
    return (size + _ALIGN - 1) & -_ALIGN


class Hy4DeviceConstants:
    """Small FP32 tensors and the token embedding table, uploaded once per weight set."""

    def __init__(self, weights, cfg):
        names = [f"blk.{i}.{suffix}" for i in range(cfg.layers) for suffix in _LAYER_CONSTANTS]
        names += list(_ROOT_CONSTANTS)
        names += [name for name in weights._host if name.startswith("dfly.")]
        plan, total = {}, 0
        for name in names:
            array = weights._host.get(name)
            if array is None:
                continue
            array = np.ascontiguousarray(array, dtype=np.float32)
            plan[name] = (total, array)
            total += _align(array.nbytes)
        runtime = self.runtime = weights.runtime
        self._buffer = 0
        self.embedding = 0
        packed = bytearray(total)
        offsets = {}
        for name, (offset, array) in plan.items():
            packed[offset:offset + array.nbytes] = array.tobytes()
            offsets[name] = offset
        try:
            self._buffer = runtime.malloc(total)
            runtime.memcpy(self._buffer, np.frombuffer(packed, dtype=np.uint8).ctypes.data, total,
                           MemcpyKind.HOST_TO_DEVICE)
            self.ptr = {name: self._buffer + offset for name, offset in offsets.items()}
            # Token embeddings are file-backed for the host path; the device gathers them.
            _, tensor = weights._embedding
            self.embedding = runtime.malloc(tensor.nbytes)
            weights.upload_embedding(self.embedding)
        except BaseException:
            self.close()
            raise

    def close(self):
        buffer, self._buffer = self._buffer, 0
        embedding, self.embedding = self.embedding, 0
        if buffer:
            self.runtime.free(buffer)
        if embedding:
            self.runtime.free(embedding)


def device_constants(weights, cfg) -> Hy4DeviceConstants:
    """Constants for ``weights``, built on first use and released with the weights."""
    constants = getattr(weights, "_device_constants", None)
    if constants is None:
        constants = weights._device_constants = Hy4DeviceConstants(weights, cfg)
        weights._owned.callback(constants.close)
    return constants


def joins_tail(weights):
    """Whether every product over a whole chunk has a kernel whose rows do not depend on how many there are."""
    return all(getattr(weights, name, None) is not None for name in ("_g128_gemm", "_dense_fp16", "_fused_attention"))


class Hy4DeviceSession:
    """One request's Hy4 forward with every activation resident on the device."""

    # Extra ring rows kept past the sliding window, for positions that may be rolled back.
    _ring_slack = 0
    # Advances the sparse indexer; a pass that may be rolled back records its slots later.
    _pool_launch = staticmethod(hy4_indexer_pool)

    def __init__(self, cfg, weights, engram, capacity: int, *, prompt_length: int | None = None,
                 rows: int = HY4_PREFILL_ROWS, make_room=None):
        """Same argument order as ``Hy4Session``; `rows` is the largest prefill chunk.

        A chunk above ``HY4_PREFILL_ROWS`` holds pieces of that size, and a shorter last one where
        ``joins_tail``. Attention runs piece by piece and the feed-forward over the whole chunk, with
        the results of one chunk per piece.

        ``make_room`` is called with the bytes this session is about to allocate.
        """
        limit = sparse_limit(cfg)
        if not 0 < rows <= 65535:
            raise ValueError("Hy4 device session rows must be between 1 and 65535")
        if not 0 < capacity <= cfg.context:
            raise ValueError(f"Hy4 context must be between 1 and {cfg.context}")
        if capacity > limit:
            raise ValueError(f"Hy4 device sessions cover up to {limit} positions; request needs {capacity}")
        if prompt_length is not None and not 0 < prompt_length <= capacity:
            raise ValueError("Hy4 prompt length must fit the session capacity")
        self._media = None
        self.w, self.cfg, self.engram = weights, cfg, engram
        self.capacity = capacity
        self._prompt_length = capacity if prompt_length is None else prompt_length
        self.position = 0
        self.history = ()
        self.failed = False
        self._closed = False
        self.rows, self._piece = rows, min(rows, HY4_PREFILL_ROWS)
        self._least_rows = _FP16_MIN_ROWS
        self.captures = None
        self._history_packed = None
        self._blas = get_rocblas()
        self._const = device_constants(weights, cfg)
        self._arena = 0
        self._routes_ptr = self._routes_ready = 0
        self._rows_ahead, self._rows_next = None, ()  # Engram rows being read early, and for which tokens.
        self._upload_ptr = self._upload_used = 0
        self._make_room = make_room
        self.likely_at = None
        screen = getattr(weights, 'head_screen', None)
        self._screened = None if screen is None else ScreenedRows(screen, self._whole_row)
        try:
            self._allocate()
        except BaseException:
            self.close()
            raise

    def _allocate(self):
        c, runtime = self.cfg, self.w.runtime
        self.runtime = runtime
        # Attention scratch covers one piece, feed-forward scratch the whole chunk.
        # Kernels work on tiles of up to 64 rows.
        hidden, hc, chunk, rows = c.hidden, c.hc, self.rows if self.rows <= self._piece else row_pitch(self.rows), self._piece
        heads = max(c.heads)
        self._rank = c.kv_rank + c.rope
        routes, all_routes = rows * c.top_k, chunk * c.top_k
        # The last piece shares its projections with the tokens after it. Their packed FP16 fits where one piece has FP32.
        joint = rows + (self.rows % rows if self.rows > rows else 0)
        wide = max(c.dense_ff, c.expert_ff * c.shared, c.latent)
        indexed = sum(c.indexed)
        self._engram_width = c.engram.columns * c.engram.width
        # A chunk writes all its keys before attention. Preserve the previous
        # window for its first query even after the last key has been written.
        slack = max(rows - 1 if self._prompt_length > c.window else 0, self._ring_slack)
        ring = min(self.capacity, c.window + slack)
        self._key_rows = [ring if sliding else self.capacity for sliding in c.sliding]
        wide_heads = max((h for h, sliding in zip(c.heads, c.sliding, strict=True) if not sliding), default=1)
        fit = _SCORE_FLOATS // (wide_heads * self.capacity)
        self._score_rows = rows if fit >= rows else max(1, fit // 32 * 32 or fit)
        # (heads, rows, positions) of the largest score matrices.
        shapes = [(wide_heads, self._score_rows, self.capacity)]
        shapes += [(h, rows, ring) for h, sliding in zip(c.heads, c.sliding, strict=True) if sliding]
        float_bytes = {
            "x": chunk * hc * hidden, "y": chunk * hidden, "post": chunk * hc,
            "q_a": joint * c.q_rank, "kv": joint * self._rank, "gate": rows * heads * c.value,
            "q": rows * heads * c.qk, "q_nope_in": rows * heads * (c.qk - c.rope),
            "q_nope": rows * heads * c.kv_rank, "query": rows * heads * self._rank,
            "scores": max(h * n * seq for h, n, seq in shapes),
            "v": rows * heads * c.kv_rank, "vout": rows * heads * c.value, "attn_out": chunk * hidden,
            "idx_k": rows * c.index_key, "idx_v": rows * c.index_key, "idx_g": rows * c.index_key,
            "slots": indexed * 2 * c.pool * c.index_key,
            "pools": indexed * (self.capacity // c.pool) * c.index_key,
            "router": chunk * c.experts, "router_w": c.experts * hidden // 2, "route_w": all_routes,
            "z": chunk * c.latent, "eg": routes * c.expert_ff, "eu": routes * c.expert_ff,
            "act": max(routes * c.expert_ff, chunk * wide), "down": all_routes * c.expert_ff,
            "sum": chunk * c.expert_ff, "routed": chunk * hidden,
            "mlp_g": chunk * wide, "mlp_u": chunk * wide, "shared": chunk * hidden, "ffn_out": chunk * hidden,
            "eng_rows": chunk * self._engram_width, "eng_kv": rows * (hc + 1) * hidden,
            "logits": c.vocab,
            "cos_dense": self.capacity * (c.rope // 2), "sin_dense": self.capacity * (c.rope // 2),
            "cos_sliding": self.capacity * (c.rope // 2), "sin_sliding": self.capacity * (c.rope // 2),
        }
        other_bytes = {
            "ids": all_routes * 8, "pairs": all_routes * 12, "eng_token": chunk * 4, "tokens": chunk * 4,
        }
        if indexed and self.capacity > c.index_top_k:
            groups = self.capacity // c.pool
            float_bytes.update(idx_prefix=rows * c.index_heads * (c.index_key - c.rope),
                               idx_raw=rows * c.index_heads * c.index_key, idx_query=rows * c.index_heads * c.index_key,
                               idx_weights=rows * c.index_heads, idx_scores=rows * groups,
                               compact=c.index_top_k * self._rank)
            other_bytes['idx_selected'] = rows * groups * 4
        if getattr(self.w, '_half_scores', None) is not None and rows > 1:
            from hipengine.kernels.hip_gfx1151.attention.hy4_value import value_scratch_bytes

            scratch = max(2 * (n * h + seq) * self._rank for h, n, seq in shapes)
            if getattr(self.w, '_pack_values', False):
                # Scores are complete before the value product reuses the panels.
                scratch = max(scratch, *(value_scratch_bytes(n, h, c.kv_rank, seq) for h, n, seq in shapes))
            if getattr(self.w, '_fused_attention', None) is not None:
                scratch = max(scratch, *(fused_scratch_bytes(rows, h, min(seq, c.index_top_k) + rows) for h, n, seq in shapes))
                if indexed and self.capacity > c.index_top_k:
                    # The packed history stays while the pieces of a chunk rank their groups behind it.
                    scratch = max(scratch, selected_scratch_bytes(self.capacity) + index_scratch_bytes(rows, self.capacity))
            other_bytes['score_scratch'] = scratch
        self._expert_rows_max = 0
        self._grouped_experts = {}
        if self.w._expert_grouped_i8 is not None:
            # Scratch for the grouped expert path: tiles of 16 compact rows, at
            # most routes // 16 + experts of them per chunk. A chunk that needs
            # more keeps the pair-rows path.
            self._expert_tiles_max = all_routes // EXPERT_TILE + c.experts + 2
            self._expert_rows_max = (self._expert_tiles_max + 1 & ~1) * EXPERT_TILE
            width = max(c.latent, c.expert_ff)
            rmax, blocks = self._expert_rows_max, c.latent // 32
            # Tiles of 16 compact rows are planned per expert codec.
            self._grouped_experts[Q.Q4_K] = self._experts_grouped
            float_bytes.update({
                "eg_c": rmax * c.expert_ff, "eu_c": rmax * c.expert_ff, "act_c": rmax * c.expert_ff,
                "exp_da": rmax * blocks * EXPERT_I8_PLANES, "exp_xs": rmax * blocks,
            })
            # Both variants share the same scratch. Superblocks require two halves per
            # element; their scales and sub-block sums fit in the int8 da/xsum buffers.
            part_bytes = 4 if self.w._expert_super is not None else EXPERT_I8_PLANES
            other_bytes.update({
                "exp_planes": part_bytes * rmax * width,
                "exp_te": self._expert_tiles_max * 4, "exp_tr": self._expert_tiles_max * 4,
                "exp_tc": self._expert_tiles_max * 4,
                "exp_rr": rmax * 4, "exp_rs": rmax * 4, "exp_rm": rmax * 4,
            })
        if getattr(self.w, "_g128_gemm", None) is not None:
            self._expert_tiles_max = all_routes // EXPERT_TILE + c.experts + 2
            rmax = self._expert_rows_max = (self._expert_tiles_max + 1 & ~1) * EXPERT_TILE
            width = max(c.latent, c.expert_ff)
            self._grouped_experts[INT4_G128.name] = self._experts_g128
            # Compact rows, then the tokens they are picked from.
            float_bytes.update(act_c=rmax * c.expert_ff, exp_da=(rmax + chunk) * (width // 256))
            other_bytes.update(exp_planes=2 * (rmax * width + chunk * (width + 64)), exp_te=self._expert_tiles_max * 4, exp_units=self._expert_tiles_max * 16,
                               exp_tr=self._expert_tiles_max * 4, exp_tc=self._expert_tiles_max * 4,
                               exp_rr=rmax * 4, exp_rs=rmax * 4, exp_rm=rmax * 4)
        self._dense_plan_ready = False
        self._head_plans = {}
        self._half_streams = False  # Whether the streams in ``x`` are FP16.
        self._packed_y = None  # Blocks, scales and row pitch of the last gate's result, if it is packed.
        self._route_plan = None  # Rows of the plan in the expert buffers, if each route has a tile of its own.
        self._head_plan_uploaded = None
        self._head_cm_uploaded = None
        if self.w._head_grouped_i8 is not None:
            # Scratch for per-head projections on the same tiling: expert = head.
            dense = max(hidden, wide)  # Widest input of a feed-forward projection.
            self._head_tiles_max = max(c.heads) * ((rows + EXPERT_TILE - 1) // EXPERT_TILE) + 2
            hmax = (self._head_tiles_max + 1 & ~1) * EXPERT_TILE
            wide = max(c.kv_rank, c.qk - c.rope)  # per-head input widths: value and key projections
            float_bytes.update({
                "head_da": max(hmax * wide, chunk * dense) // 32 * EXPERT_I8_PLANES,
                "head_xs": max(hmax * wide, chunk * dense) // 32,
            })
            other_bytes.update({
                # Dense projections borrow the arithmetic scratch above, never the head plan.
                "dense_te": (chunk // EXPERT_TILE) * 4, "dense_tr": (chunk // EXPERT_TILE) * 4,
                "dense_tc": (chunk // EXPERT_TILE) * 4, "dense_mask": chunk * 4,
                "head_planes": EXPERT_I8_PLANES * max(hmax * wide, chunk * dense),
                "head_te": self._head_tiles_max * 4, "head_tr": self._head_tiles_max * 4,
                "head_tc": self._head_tiles_max * 4,
                "head_rr": hmax * 4, "head_rs": hmax * 4, "head_rm": hmax * 4,
                # the staging column offset is head * k, so each projection
                # width needs its own buffer (key and value projections alternate)
                "head_cm_k": hmax * 4, "head_cm_v": hmax * 4,
            })
        if getattr(self.w, '_dense_fp16', None) is not None:
            other_bytes['packed_y'] = row_pitch(chunk) * (2 * hidden + 4)
        self._plan_buffers(float_bytes, other_bytes)
        plan, total = [], 0
        for group, item_size in ((float_bytes, 4), (other_bytes, 1)):
            for name, size in group.items():
                plan.append((name, total, size * item_size))
                total += _align(size * item_size)
        self._keys = []
        for count in self._key_rows:
            self._keys.append(total)
            total += _align(count * self._rank * 4)
        if self._make_room is not None:
            self._make_room(total)
        self._arena = runtime.malloc(total)
        self._buf = {name: self._arena + offset for name, offset, _ in plan}
        self._bytes = {name: size for name, _, size in plan}
        self._keys = [self._arena + offset for offset in self._keys]
        self._upload_tables(rope_tables)
        self._indexed = [i for i, is_indexed in enumerate(c.indexed) if is_indexed]

    def _plan_buffers(self, float_counts, byte_counts):
        """Let a subclass add buffers to the session arena."""

    def _decodes(self, count, pos0):
        """Whether these rows use the decode kernels, with routes staying on the device."""
        return count == 1 and pos0 >= self._prompt_length

    def _indexer_rows(self, i):
        """Buffers for this chunk's compressor values and gates of layer ``i``."""
        return self._buf["idx_v"], self._buf["idx_g"]

    def _selected_history(self, i, count, pos0):
        """Called after layer ``i`` selected its sparse history for ``count`` rows."""

    def _upload_tables(self, tables):
        for side, base in (("dense", self.cfg.rope_base), ("sliding", self.cfg.swa_rope_base)):
            for name, table in zip(("cos_", "sin_"), tables(base, self.cfg.rope, self.capacity), strict=True):
                table = np.ascontiguousarray(table)  # Held until the copy returns.
                self.runtime.memcpy(self._buf[name + side], table.ctypes.data, table.nbytes, MemcpyKind.HOST_TO_DEVICE)

    def set_media(self, media):
        """Give the prompt's image spans their embedding rows and 3D positions, before any token runs."""
        if self.position or self._closed:
            raise RuntimeError("Hy4 media must be set on a fresh session")
        self._media = media
        self._upload_tables(media.rope_tables)

    # ------------------------------------------------------------- prefixes

    # What prompt reuse needs to know. See ``PromptSession`` in ``kvcache/prompt_reuse.py``.
    stays = False  # Each request has a session of its own.

    @property
    def prefill_rows(self):
        return self._piece

    @property
    def joins_tail(self):
        """Whether prompt rows get the same bits in a chunk of any size, so that the last ones need no chunk of their own."""
        return joins_tail(self.w)

    @property
    def held_tokens(self):
        return np.empty(0, np.int64), None

    def kv_rows(self):
        c, groups, width = self.cfg, self.capacity // self.cfg.pool, self.cfg.index_key * 4
        return [*(KVRows(keys, self._rank * 4, held, window=c.window if sliding else 0)
                  for keys, held, sliding in zip(self._keys, self._key_rows, c.sliding, strict=True)),
                *(KVRows(self._buf["pools"] + n * groups * width, width, groups, c.pool)
                  for n in range(len(self._indexed)))]

    def resume(self, tokens, tags=None):
        if self._closed or self.failed or len(tokens) >= self.capacity:
            raise RuntimeError("a Hy4 session cannot continue after these tokens")
        self.position = len(tokens)
        self.history = tuple(int(token) for token in tokens[-(self.cfg.engram.ngram_size - 1):])

    def close(self):
        self._closed = True
        ahead, self._rows_ahead = self._rows_ahead, None
        if ahead is not None:
            ahead[1].close()
        if self._upload_used or self._routes_ready:
            self._synchronize()
        if self._routes_ready:
            self.runtime.event_destroy(self._routes_ready)
            self.runtime.host_free(self._routes_ptr)
            self._routes_ready = self._routes_ptr = 0
        if self._upload_ptr:
            self.runtime.host_free(self._upload_ptr)
            self._upload_ptr = 0
        if self._arena:
            self.runtime.free(self._arena)
            self._arena = 0

    # ------------------------------------------------------------- staging

    def _synchronize(self):
        self.runtime.stream_synchronize(0)
        self._upload_used = 0  # Every earlier upload on this stream has now retired.

    def _stage(self, array, dst):
        """Queue a host upload; never rewrite its source bytes before stream completion."""
        array = np.ascontiguousarray(array)
        if not array.nbytes:
            return
        if not self._upload_ptr:
            self._upload_ptr = self.runtime.host_malloc(_UPLOAD_BYTES)
        src = array.ctypes.data
        for start in range(0, array.nbytes, _UPLOAD_BYTES):
            size = min(array.nbytes - start, _UPLOAD_BYTES)
            if self._upload_used + size > _UPLOAD_BYTES:
                self._synchronize()
            host = self._upload_ptr + self._upload_used
            ctypes.memmove(host, src + start, size)
            self._upload_used += _align(size)
            self.runtime.memcpy_async(dst + start, host, size, MemcpyKind.HOST_TO_DEVICE, 0)

    def _queue_routes(self, routes):
        """Queue the copy of a chunk's routes to the host. ``_routes`` waits for it, not for what is queued after."""
        if not self._routes_ready:
            self._routes_ptr = self.runtime.host_malloc(self._bytes["ids"])
            self._routes_ready = self.runtime.event_create()
        self.runtime.memcpy_async(self._routes_ptr, self._buf["ids"], routes * 8, MemcpyKind.DEVICE_TO_HOST, 0)
        self.runtime.event_record(self._routes_ready)
        return self._upload_used

    def _routes(self, routes, uploaded):
        self.runtime.event_synchronize(self._routes_ready)
        if self._upload_used == uploaded:
            self._upload_used = 0  # All of it was queued before the copy.
        ids = np.empty(routes, dtype=np.int64)
        ctypes.memmove(ids.ctypes.data, self._routes_ptr, ids.nbytes)
        return ids

    # -------------------------------------------------------------- helpers

    def _c(self, layer, suffix):
        name = suffix if layer is None else f"blk.{layer}.{suffix}"
        return self._const.ptr.get(name, 0)

    def _library(self, qtype):
        return self.w._libraries[qtype]

    def _dense(self, name, src, dst, rows):
        """Project `rows` device rows: dst = x @ name.T."""
        ptr, shape, qtype, _ = self.w._device[name]
        n, k = shape
        if self._decode_panel(ptr, dst, src, n, k, rows=rows):
            return
        if qtype == Q.BF16 and self._decode_rows(qtype, rows) and n % 8 == 0 and k % 256 == 0:
            self._decode_rows(qtype, rows)(src, ptr, dst, rows, k, n, runtime=self.runtime)
            return
        if self._least_rows == 1:
            if self._fp16_product(src, self.w._dense_panels.get(ptr), dst, rows, n, k):
                return
            if rows > HY4_PREFILL_ROWS:  # The other products depend on the number of rows, so each piece has its own.
                for first, count in self._pieces(rows):
                    self._dense(name, src + first * k * 4, dst + first * n * 4, count)
                return
        launch = self.w._dense_launch(qtype, min(rows, HY4_PREFILL_ROWS), k, n)
        if launch is self.w._dense_iu8 and self._dense_staged(src, ptr, dst, rows, k, n):
            return
        for first, count in self._pieces(rows):
            launch = self.w._dense_launch(qtype, count, k, n)
            launch(src + first * k * 4, ptr, dst + first * n * 4, count, k, n, runtime=self.runtime,
                   library=self._library(qtype))

    @staticmethod
    def _pieces(rows):
        """(first row, rows) of each launch of a kernel or a buffer that covers one piece."""
        return [(first, min(HY4_PREFILL_ROWS, rows - first)) for first in range(0, rows, HY4_PREFILL_ROWS)]

    def _decode_rows(self, codec, rows):
        """Projection whose 2 to 8 rows share each weight read, or None."""
        if not 2 <= rows <= 8 or self.position < self._prompt_length:
            return None
        return getattr(self.w, '_decode_rows', {}).get(codec)

    def _decode_panel(self, ptr, dst, src, n, k, *, rows=1, pair=None):
        launch = getattr(self.w, '_decode_panel', None) if rows == 1 else self._decode_rows(Q.Q8_0, rows)
        if launch is None or self.position < self._prompt_length:
            return False
        packed = self.w._dense_panels.get(ptr)
        if packed is None or self._bytes.get('head_planes', 0) < rows * (k // 16) * 20:
            return False
        opts = {} if pair is None else {'pair': pair}
        launch(src, packed, self._buf['head_planes'], dst, *(() if rows == 1 else (rows,)), n, k, runtime=self.runtime,
               library=self.w._expert_i8_library, **opts)
        return True

    def _dense_staged(self, src, ptr, dst, rows, k, n):
        """Stage the activations once for all output columns of a wide projection."""
        panels = self.w._dense_panels.get(ptr)
        if self._fp16_product(src, panels, dst, rows, n, k):
            return True
        gemm = self.w._head_grouped_i8
        if gemm is None or rows < 128 or rows > self.rows or rows % 32 or k % 64 or n < 1024 or n % 16:
            return False
        size = rows * k
        buf = self._buf
        if (self._bytes['head_planes'] < size * EXPERT_I8_PLANES
                or self._bytes['head_da'] < (size // 32) * EXPERT_I8_PLANES * 4
                or self._bytes['head_xs'] < (size // 32) * 4):
            return False
        if not self._dense_plan_ready:
            # One immutable identity plan for every complete prefix; allocate no GPU buffers here.
            tiles = self.rows // EXPERT_TILE
            for key, array in (("dense_te", np.zeros(tiles, np.int32)),
                               ("dense_tr", np.arange(tiles, dtype=np.int32) * EXPERT_TILE),
                               ("dense_tc", np.full(tiles, EXPERT_TILE, np.int32)),
                               ("dense_mask", np.ones(self.rows, np.int32))):
                self.runtime.memcpy(buf[key], array.ctypes.data, array.nbytes, MemcpyKind.HOST_TO_DEVICE)
            self._dense_plan_ready = True
        opts = dict(runtime=self.runtime, library=self.w._expert_i8_library)
        panel_ptr = self.w._dense_panels.get(ptr)
        planes = EXPERT_I8_PLANES
        if panel_ptr is not None:
            gemm, ptr = self.w._dense_panel_gemm, panel_ptr
            planes = getattr(self.w, '_dense_panel_planes', EXPERT_I8_PLANES)
            # Use the same encoding for stage and GEMM. Smaller chunks and the
            # feed-forward down projection keep the independently scaled planes.
            if planes == 3 and rows == HY4_PREFILL_ROWS and (n, k) in ((16384, 3072), (3072, 16384), (3072, 8192)):
                opts['shared_scale'] = True
        hy4_expert_stage_i8(src, None, buf['dense_mask'], buf['head_planes'], buf['head_da'], buf['head_xs'],
                            rows, k, planes, **opts)
        gemm(buf['head_planes'], buf['head_da'], ptr, buf['dense_te'], buf['dense_tr'], buf['dense_tc'], None,
             dst, rows, n, k, rows // EXPERT_TILE, planes, **opts)
        return True

    def _fp16_product(self, src, panels, dst, rows, n, k, heads=1):
        launch = getattr(self.w, '_dense_fp16', None)
        if (launch is None or not panels or rows < self._least_rows
                or self._bytes.get('head_planes', 0) < dense_scratch_bytes(rows, heads, k)):
            return False
        launch(src, panels, dst, self._buf['head_planes'], rows, n, k, heads=heads, runtime=self.runtime)
        return True

    def _dense_group(self, names, src, dsts, rows):
        # Gate/up and query/gate share an input. The middle KV projection can
        # be too narrow for panels and still runs independently.
        if len(names) >= 2 and rows <= 8:
            first, (n, k), _, _ = self.w._device[names[0]]
            last, (m, width), _, _ = self.w._device[names[-1]]
            packed = getattr(self.w, '_dense_panels', {}).get(last)
            if (k == width and packed is not None
                    and self._decode_panel(first, dsts[0], src, n, k, rows=rows, pair=(packed, dsts[-1], m))):
                names, dsts = names[1:-1], dsts[1:-1]
        for name, dst in zip(names, dsts, strict=True):
            self._dense(name, src, dst, rows)

    def _heads(self, name, src, dst, tokens, heads, k, n):
        """Per-head projection of token-major [tokens, heads, k] input."""
        ptr, shape, qtype, _ = self.w._device[name]
        decode = getattr(self.w, '_decode_heads', None)
        packed = getattr(self.w, '_head_panels', {}).get(ptr)
        if (decode is not None and packed is not None and tokens <= 8 and self.position >= self._prompt_length
                and self._bytes.get('head_planes', 0) >= tokens * heads * (k // 16) * 20):
            decode(src, packed, self._buf['head_planes'], dst, tokens, heads, k, n, runtime=self.runtime,
                   library=self.w._expert_i8_library)
            return
        if self._fp16_product(src, packed, dst, tokens, n, k, heads):
            return
        if self._heads_grouped(ptr, src, dst, tokens, heads, k, n):
            return
        if self.w._head_fourrows is not None and tokens % 4 == 0:
            launch = self.w._head_fourrows
        else:
            launch = self.w._head_pairs
        launch(src, ptr, dst, tokens, heads, k, n, runtime=self.runtime, library=self._library(qtype))

    def _heads_grouped(self, ptr, src, dst, tokens, heads, k, n):
        """Per-head projection through the grouped int8 path (expert = head).

        Returns ``False`` (and does nothing) when the shape is not served, so
        the caller keeps the scalar per-head kernels. The tile plan depends only
        on (tokens, heads); it is uploaded when that plan changes.
        """
        w, buf, runtime = self.w, self._buf, self.runtime
        gemm = w._head_grouped_i8
        if gemm is None or tokens < _GROUPED_MIN_ROWS or k % 64 or n % 16:
            return False
        cm_name = "head_cm_v" if k == self.cfg.kv_rank else "head_cm_k"
        # The tile arrays and the column offsets are small, and the device holds
        # one plan at a time: upload them when the (tokens, heads) plan on the
        # device changes, and the offsets when the projection width changes.
        plan_key, cm_key = (tokens, heads), (tokens, heads, k)
        base = self._head_plans.get(plan_key)
        if base is None:
            ids = np.broadcast_to(np.arange(heads, dtype=np.int64), (tokens, heads))
            base = expert_tile_plan(ids, max_tiles=self._head_tiles_max)
            if base is None:
                return False
            self._head_plans[plan_key] = base
        if self._head_plan_uploaded != plan_key:
            for name, field in (("head_te", "tile_expert"), ("head_tr", "tile_row0"), ("head_tc", "tile_cnt"),
                               ("head_rr", "row_route"), ("head_rs", "row_src"), ("head_rm", "rowmask")):
                self._stage(base[field], buf[name])
            self._head_plan_uploaded, self._head_cm_uploaded = plan_key, None
        if self._head_cm_uploaded != cm_key:
            tiles = base["tiles"]
            # the head of each tile selects its input columns: col_map = head * k
            self._stage(np.repeat(base["tile_expert"][:tiles], EXPERT_TILE) * k, buf[cm_name])
            self._head_cm_uploaded = cm_key
        plan = base
        library = w._expert_i8_library
        packed = w._head_panels.get(ptr)
        planes = EXPERT_I8_PLANES
        if packed is not None:
            gemm, ptr = w._head_panel_gemm, packed
            planes = getattr(w, '_head_panel_planes', EXPERT_I8_PLANES)
        hy4_expert_stage_i8(src, buf["head_rs"], buf["head_rm"], buf["head_planes"], buf["head_da"], buf["head_xs"],
                            plan["rows"], k, planes, col_map=buf[cm_name], pitch=heads * k,
                            runtime=runtime, library=library)
        gemm(buf["head_planes"], buf["head_da"], ptr, buf["head_te"], buf["head_tr"], buf["head_tc"], buf["head_rr"],
             dst, plan["rows"], n, k, plan["tiles"], planes, runtime=runtime, library=library)
        return True

    def _decode_launch(self, qtype, n, k, rows, tokens=1):
        """Borrow idle projection scratch for shared or route-specific inputs."""
        dot = getattr(self.w, '_decode_dot4', {}).get(qtype)
        if (dot is not None and dot.supports(k)
                and self._bytes.get('head_planes', 0) >= rows * (k // 32) * 36):
            opts = dict(library=dot.library, scratch=self._buf['head_planes'])
            if dot.shared is not None and 'members' in self._buf and 1 < tokens <= 8:
                return dot.shared, dict(opts, members=self._buf['members'], tokens=tokens)
            return dot.launch, opts
        if qtype == Q.Q4_K and n % 8 == 0 and self.w._decode_wavecol is not None:
            return self.w._decode_wavecol, {}
        return self.w._selected_launch(qtype, n), {}

    # -------------------------------------------------------------- public

    def step(self, token: int, *, logits: bool = True):
        if self._closed:
            raise RuntimeError("Hy4 device session is closed")
        if self.failed:
            raise RuntimeError("Hy4 session cannot be reused after an incomplete step")
        if not 0 <= token < self.cfg.vocab:
            raise ValueError(f"Hy4 token {token} is outside the vocabulary")
        if self.position >= self.capacity:
            raise ValueError(f"Hy4 context capacity of {self.capacity} tokens exhausted")
        self.failed = True
        result = self._forward((token,), logits=logits)
        self.failed = False
        return result

    def begin_shared(self, token):
        """Refuse what ``step`` would, before ``Hy4SharedSteps`` takes the next step of this session."""
        if self._closed or self.failed:
            raise RuntimeError("a Hy4 session that is closed or incomplete cannot take a shared step")
        if not 0 <= token < self.cfg.vocab or self.position >= self.capacity:
            raise ValueError("a shared Hy4 step needs a token of the vocabulary and room for it")

    def adopt_hidden(self, row):
        """Called with the output state of a shared step, for what drafts from it."""

    def prefill_chunk(self, tokens, *, logits=True, check=None):
        """Evaluate prompt rows layer-first, committing the cursor only on success."""
        tokens = tuple(tokens)
        if self._closed:
            raise RuntimeError("Hy4 device session is closed")
        if self.failed:
            raise RuntimeError("Hy4 session cannot be reused after an incomplete step")
        if not tokens or self.position + len(tokens) > self.capacity:
            raise ValueError("Hy4 prefill chunk must be nonempty and fit the remaining context")
        if len(tokens) > self.rows or (len(tokens) > self._piece and len(tokens) % self._piece and not self.joins_tail):
            raise ValueError(f"a Hy4 prefill chunk above {self._piece} tokens needs a multiple of it, up to {self.rows}")
        if any(not 0 <= t < self.cfg.vocab for t in tokens):
            raise ValueError("Hy4 prefill chunk contains a token outside the vocabulary")
        self.failed = True
        self._least_rows = 1 if self.joins_tail else _FP16_MIN_ROWS
        try:
            result = self._forward(tokens, logits=logits, check=check)
        finally:
            self._least_rows = _FP16_MIN_ROWS
        self.failed = False
        return result

    # ------------------------------------------------------------- forward

    def _forward(self, tokens, *, logits, check=None):
        c, buf = self.cfg, self._buf
        count, pos0 = len(tokens), self.position
        self._history_packed, self._half_streams = None, False
        if self._screened is not None:
            self._screened.before_overwriting()
        self._stage(np.asarray(tokens, dtype=np.int32), buf["tokens"])
        _EMBED[self.w.embedding_codec](self._const.embedding, buf["tokens"], buf["x"], count, c.hc, c.hidden,
                                       runtime=self.runtime)
        if self._media is not None:
            for offset, rows in self._media.rows.runs(pos0, count):
                streams = np.broadcast_to(rows[:, None], (len(rows), c.hc, c.hidden))
                self._stage(streams, buf["x"] + offset * c.hc * c.hidden * 4)
        prefetch = None
        if count > 1 and c.engram.layers:
            (known, prefetch), self._rows_ahead = self._rows_ahead or (None, None), None
            if prefetch is not None and known != (self.history, tokens):
                prefetch.close()
                prefetch = None
            if prefetch is None:
                prefetch = self._read_engram(self.history, tokens)
        try:
            # Each block's residual is folded into the next gate. `pending` is (output, norm, second part of
            # the output or 0) of the block whose residual is not applied yet.
            pending = None
            for i in range(c.layers):
                if check is not None:
                    check()
                if i in c.engram.layers:
                    if pending is not None:
                        # Engram reads the streams, so the previous block lands first.
                        self._residual(count, *pending)
                        pending = None
                    prefetched = prefetch.take(i) if prefetch is not None else None
                    self._engram(i, tokens, count, prefetched=prefetched)
                    if i == c.engram.layers[-1] and len(self._rows_next) > 1:
                        history = self._history_after(tokens)
                        self._rows_ahead = (history, self._rows_next), self._read_engram(history, self._rows_next)
                        self._rows_next = ()
                self._gate(i, "attn", count, pos0, pending)
                for first, rows in self._attention_parts(count):
                    self._attention(i, rows, pos0 + first, first)
                self._gate(i, "ffn", count, pos0, (buf["attn_out"], self._c(i, "post_attention_norm.weight"), 0))
                out, more = self._feedforward(i, count, decode=self._decodes(count, pos0))
                pending = (out, self._c(i, "post_ffw_norm.weight"), more)
            if check is not None:
                check()
            if logits:
                result = self._output(count, pending)
            else:
                self._residual(count, *pending)
                result = None
            self.history = self._history_after(tokens)
            self.position += count
            return result
        finally:
            if prefetch is not None:
                prefetch.close()

    def _history_after(self, tokens):
        return (*self.history, *tokens)[-(self.cfg.engram.ngram_size - 1):]

    def _read_engram(self, history, tokens):
        """Read the Engram rows of one chunk on a helper thread."""
        layout = self.cfg.engram
        tasks = engram_prefetch_tasks(layout, self.engram, layout.layers, tokens, history=history)
        return ChunkRowPrefetcher(tasks, name="hy4-engram-prefetch").start()

    def read_ahead(self, tokens):
        """Name the chunk after the next one. Its Engram rows are read while the next one runs."""
        self._rows_next = tuple(tokens)

    def _attention_parts(self, count):
        """(first row, rows) of each call of ``_attention``. The last one takes the rest of a tail along."""
        parts = max(count // self._piece, 1)
        return [(at * self._piece, self._piece if at + 1 < parts else count - at * self._piece) for at in range(parts)]

    def _joined(self, out, more, rows, first=0):
        """The block output from row ``first`` on, for kernels that do not add its second part themselves."""
        at = first * self.cfg.hidden * 4
        if not more:
            return out + at
        hy4_add(out + at, more + at, self._buf["ffn_out"] + at, rows * self.cfg.hidden, runtime=self.runtime)
        return self._buf["ffn_out"] + at

    def _residual(self, count, out, norm, more):
        """x[t, h] += rms(out[t], eps, norm) * post[t, h]."""
        c, buf = self.cfg, self._buf
        out = self._joined(out, more, count)
        hy4_rms_residual(buf["x"], out, buf["post"], norm, count, c.hidden, c.hc, c.eps, runtime=self.runtime)

    def _gate(self, i, site, count, pos0, pending):
        """Apply `pending`'s residual and mix the streams for block `site` of layer i.

        The result goes to ``y``, or packed to ``_packed_y`` where all that reads it takes FP16 blocks.
        """
        c, buf = self.cfg, self._buf
        out, norm, more = pending or (0, 0, 0)
        self._packed_y, y, packs = None, buf["y"], {}
        halves, self._half_streams = int(self._half_streams), False
        if hc_gate_packs(out, c.hidden, c.hc):
            # Rows that go through FP16 products keep FP16 streams too, up to the next kernel that reads FP32.
            self._half_streams = (count >= self._least_rows and getattr(self.w, '_dense_fp16', None) is not None
                                  and (site == "attn" or not (i + 1 == c.layers or i + 1 in c.engram.layers)))
            packs.update(more=more, halves=halves + 2 * self._half_streams)
            if self._feed_panels(i, count) if site == "ffn" else all(
                    self._attention_panels(i, rows, pos0 + first) for first, rows in self._attention_parts(count)):
                pitch = row_pitch(count)
                self._packed_y = buf["packed_y"], buf["packed_y"] + pitch * c.hidden * 2, pitch
                packs.update(zip(("packed", "packed_scale", "pitch"), self._packed_y, strict=True))
                if site == "ffn" or not c.indexed[i] or pos0 + count <= c.index_top_k:
                    y = 0  # Only the indexer reads FP32 rows.
        else:
            out = self._joined(out, more, count)
        hy4_hc_gate(buf["x"], out, buf["post"] if pending else 0, norm, self._c(i, f"hc_{site}_fn.weight"),
                    self._c(i, f"hc_{site}_scale.weight"), self._c(i, f"hc_{site}_base.weight"),
                    self._c(i, f"{site}_norm.weight"), y, buf["post"], count, c.hidden, c.hc, 0, c.eps,
                    c.hc_eps, c.hc_magnitude, runtime=self.runtime, **packs)

    def _output(self, count, pending):
        """Output gate of the last token (after its final residual), then the vocabulary projection."""
        logits, = self._output_rows(count - 1, 1, pending)
        return logits

    def _output_rows(self, first, rows, pending):
        self._output_hidden(first, rows, pending)
        wanted = self._likely(rows)
        if self._screened is not None and None not in wanted and rows <= self._screened.most:
            found = self._screened.rows(self._buf["y"], wanted)
            self._synchronize()
            return found
        return self._whole_scores(0, rows)

    def _likely(self, rows):
        """``likely_at`` of the request of each row."""
        return [self.likely_at] * rows

    def _output_hidden(self, first, rows, pending):
        """The inputs of the vocabulary projection for so many rows, in ``y``."""
        c, buf = self.cfg, self._buf
        self._least_rows = _FP16_MIN_ROWS  # The last token of a prompt is projected like every token after it.
        hy4_hc_gate(buf["x"] + first * c.hc * c.hidden * 4, self._joined(pending[0], pending[2], rows, first),
                    buf["post"] + first * c.hc * 4, pending[1], self._c(None, "output_hc_fn.weight"),
                    self._c(None, "output_hc_scale.weight"), self._c(None, "output_hc_base.weight"),
                    self._c(None, "output_norm.weight"), buf["y"], buf["post"], rows, c.hidden, c.hc, 1, c.eps,
                    c.hc_eps, 0., runtime=self.runtime)

    def _whole_row(self, row):
        return self._whole_scores(row, 1)[0]

    def _whole_scores(self, first, rows):
        """Logits of rows whose inputs are in ``y``."""
        self._dense("output.weight", self._buf["y"] + first * self.cfg.hidden * 4, self._buf["logits"], rows)
        self._synchronize()
        logits = np.empty((rows, self.cfg.vocab), dtype=np.float32)
        self.runtime.memcpy(logits.ctypes.data, self._buf["logits"], logits.nbytes, MemcpyKind.DEVICE_TO_HOST)
        return logits

    def _engram(self, i, tokens, count, *, prefetched=None):
        c, buf = self.cfg, self._buf
        if prefetched is None:
            ids, valid = c.engram.hash_rows(i, tokens, history=self.history)
            found = int(valid.sum())
            if not found:
                return
            rows = self.engram.read_rows(ids, valid)[valid]
        else:
            valid, rows = prefetched
            found = int(valid.sum())
            if not found:
                return
        self._stage(rows, buf["eng_rows"])
        at = np.flatnonzero(valid)
        self._stage(at.astype(np.int32), buf["eng_token"])
        width, columns = c.engram.width, c.engram.columns
        hy4_rms_rows(buf["eng_rows"], width, self._c(i, "engram_lookup_norm.weight"), buf["eng_rows"], width,
                     found * columns, width, FP32_EPS, weight_rows=columns, runtime=self.runtime)
        for piece, tokens_in in self._pieces(count):
            first, last = np.searchsorted(at, (piece, piece + tokens_in)).tolist()
            if first == last:
                continue
            self._dense(f"blk.{i}.engram_kv.weight", buf["eng_rows"] + first * columns * width * 4, buf["eng_kv"],
                        last - first)
            hy4_engram_delta(buf["x"], buf["eng_kv"], self._c(i, "engram_kv_b.weight"), buf["eng_token"] + first * 4,
                             self._c(i, "engram_gate.weight"), self._c(i, "engram_pre_gamma.weight"),
                             self._c(i, "engram_hc_scale.weight"), last - first, c.hidden, c.hc, runtime=self.runtime)

    def _rotations(self, i):
        side = "sliding" if self.cfg.sliding[i] else "dense"
        return self._buf[f"cos_{side}"], self._buf[f"sin_{side}"]

    def _attention(self, i, count, pos0, first=0):
        """Attention of ``count`` tokens from position ``pos0``, row ``first`` of the chunk: a piece, and with the last
        one the tokens after it."""
        c, buf = self.cfg, self._buf
        cos, sin = self._rotations(i)
        if self._attention_packed(i, count, pos0, first, cos, sin):
            return
        self._history_packed = None  # The kernels below write to the same scratch.
        if count > self._piece:
            for at, rows in self._pieces(count):
                self._attention(i, rows, pos0 + at, first + at)
            return
        y, attn_out = buf["y"] + first * c.hidden * 4, buf["attn_out"] + first * c.hidden * 4
        self._attention_inputs(i, count, y)
        self._attend(i, count, pos0, cos, sin, y, buf)
        self._attention_output(i, count, attn_out)

    def _attention_inputs(self, i, count, y):
        """Project the rows ``y`` to what attention reads: ``q_a``, ``q``, ``q_nope``, ``kv`` and ``gate``."""
        c, buf, heads, nope = self.cfg, self._buf, self.cfg.heads[i], self.cfg.qk - self.cfg.rope
        self._dense_group((f"blk.{i}.attn_q_a.weight", f"blk.{i}.attn_kv_a_mqa.weight", f"blk.{i}.attn_gate.weight"),
                          y, (buf["q_a"], buf["kv"], buf["gate"]), count)
        hy4_rms_rows(buf["q_a"], c.q_rank, self._c(i, "attn_q_a_norm.weight"), buf["q_a"], c.q_rank, count,
                     c.q_rank, c.eps, runtime=self.runtime)
        self._dense(f"blk.{i}.attn_q_b.weight", buf["q_a"], buf["q"], count)
        hy4_copy_rows(buf["q"], c.qk, buf["q_nope_in"], nope, count * heads, nope, runtime=self.runtime)
        self._heads(f"blk.{i}.attn_k_b.weight", buf["q_nope_in"], buf["q_nope"], count, heads, nope, c.kv_rank)
        hy4_rms_rows(buf["kv"], self._rank, self._c(i, "attn_kv_a_norm.weight"), buf["kv"], self._rank, count,
                     c.kv_rank, c.eps, runtime=self.runtime)

    def _attend(self, i, count, pos0, cos, sin, y, rows):
        """Write the keys of ``count`` tokens and attend to this session's history. ``rows`` has what ``_attention_inputs``
        made of them, and room for the result ``v``."""
        c, w, buf = self.cfg, self.w, self._buf
        heads, sliding, v = c.heads[i], c.sliding[i], rows["v"]
        ring_rows = self._key_rows[i] if sliding else 0
        if count == 1 and self.position >= self._prompt_length:
            hy4_decode_query_key(rows["q_nope"], rows["q"], rows["kv"], cos, sin, buf["query"], self._keys[i],
                                 heads, c.qk, c.rope, c.kv_rank, pos0, ring_rows, runtime=self.runtime)
        else:
            hy4_write_keys(rows["kv"], self._rank, rows["kv"] + c.kv_rank * 4, self._rank, self._keys[i], self._rank,
                           ring_rows, c.kv_rank, c.rope, pos0, cos, sin, count, runtime=self.runtime)
            hy4_build_query(rows["q_nope"], rows["q"], cos, sin, buf["query"], count, heads, c.qk, c.rope, c.kv_rank,
                            pos0, runtime=self.runtime)
        active = self._indexer(i, count, pos0, cos, sin, y, rows["q_a"]) if c.indexed[i] else None
        pos_last = pos0 + count - 1
        seq = min(pos_last + 1, self._key_rows[i]) if sliding else pos_last + 1
        window = c.window if sliding else 0
        scale = float(np.float32(1 / np.sqrt(c.qk)))
        if count == 1 and (active or seq <= 2048):
            keys = self._keys[i]
            if active:
                hy4_sparse_gather(keys, active, buf['compact'], pos0, runtime=self.runtime)
                keys = buf['compact']
                seq = c.index_top_k - c.pool + pos0 % c.pool + 1
            hy4_decode_attention(buf["query"], keys, self._c(i, "attn_sinks.weight"), v, heads, seq,
                                 pos0, window, ring_rows, c.kv_rank, self._rank, scale, runtime=self.runtime)
        elif self._fused(i, count, pos0, window, ring_rows, scale, active, v):
            pass
        else:
            step = count if sliding else min(count, self._score_rows)
            stride = pos_last // c.pool
            for at in range(0, count, step):
                some = min(step, count - at)
                strided_attention(
                    self._blas, buf["query"] + at * heads * self._rank * 4, self._keys[i], buf["scores"],
                    v + at * heads * c.kv_rank * 4, self._c(i, "attn_sinks.weight"), some, heads, self._rank,
                    c.kv_rank, seq if sliding else pos0 + at + some, pos0 + at, window, ring_rows, scale,
                    runtime=self.runtime, value_product=w._value_product,
                    active=active and active + at * stride * 4, active_stride=stride,
                    score_product=getattr(w, '_half_scores', None), score_scratch=buf.get('score_scratch'))
        self._keys_written(i, pos0 + count)

    def _attention_output(self, i, count, attn_out):
        """Project and gate what the heads have read."""
        c, w, buf, heads = self.cfg, self.w, self._buf, self.cfg.heads[i]
        self._heads(f"blk.{i}.attn_v_b.weight", buf["v"], buf["vout"], count, heads, c.kv_rank, c.value)
        hy4_gate_mul(buf["vout"], buf["gate"], buf["vout"], count * heads * c.value, runtime=self.runtime)
        ptr, (n, k), qtype, _ = w._device[f"blk.{i}.attn_output.weight"]
        if self._decode_panel(ptr, attn_out, buf['vout'], n, k, rows=count):
            return
        launch = w._attention_output_launch(count, k, n)
        if launch is w._dense_iu8 and self._dense_staged(buf['vout'], ptr, attn_out, count, k, n):
            return
        launch(buf["vout"], ptr, attn_out, count, k, n, runtime=self.runtime, library=self._library(qtype))
        # The residual kernel applies post_attention_norm once, as the reference does inside the add.

    def _keys_written(self, i, end):
        """The keys up to ``end`` are there, and those that the next piece overwrites are no longer needed."""
        if self.captures is not None and self.cfg.sliding[i]:
            self.captures(self._keys[i], end)

    def _attention_packed(self, i, count, pos0, first, cos, sin):
        """``_attention`` with FP16 blocks handed from kernel to kernel and scores, softmax and values in one pass.

        The projections cover all rows at once. Scores do not: which keys a pass reads changes their rounding, and a
        prompt that resumes at the end of a piece has to get the same bits.
        """
        panels = self._attention_panels(i, count, pos0)
        if not panels:
            return False
        c, w, buf, opts = self.cfg, self.w, self._buf, dict(runtime=self.runtime)
        heads, sliding, attend, packs = c.heads[i], c.sliding[i], w._fused_attention, row_pitch(count)
        window, pieces, keys_values = c.window if sliding else 0, self._pieces(count), w._device[f"blk.{i}.attn_kv_a_mqa.weight"][0]
        q_a, gate, q_b, output, k_b, v_b = panels
        y, rank, nope = buf["y"] + first * c.hidden * 4, self._rank, c.qk - c.rope
        packed, scale = buf['head_planes'], buf['head_planes'] + packs * c.hidden * 2
        source = packed, scale
        if self._packed_y:
            blocks, scales, pitch = self._packed_y
            source, taken = (blocks + first * 32, scales + first * 4), dict(opts, pitch=pitch)
        else:
            dense_stage(y, packed, scale, count, c.hidden, **opts)
            taken = opts
        dense_packed(*source, q_a, buf["q_a"], count, c.q_rank, c.hidden, packed=False, **taken)
        dense_packed(*source, keys_values, buf["kv"], count, rank, c.hidden, packed=False, weights=BLOCKS, **taken)
        dense_packed(*source, gate, buf["gate"], count, heads * c.value, c.hidden, **taken)
        hy4_rms_rows(buf["q_a"], c.q_rank, self._c(i, "attn_q_a_norm.weight"), buf["q_a"], c.q_rank, count, c.q_rank,
                     c.eps, **opts)
        hy4_rms_rows(buf["kv"], rank, self._c(i, "attn_kv_a_norm.weight"), buf["kv"], rank, count, c.kv_rank, c.eps,
                     **opts)
        dense_stage(buf["q_a"], packed, scale, count, c.q_rank, **opts)
        dense_packed(packed, scale, q_b, buf["q"], count, heads * c.qk, c.q_rank, **opts)
        # The latent part fills the first blocks of each query and the rotary part the rest.
        dense_packed(buf["q"], 0, k_b, buf["query"], count, KV_RANK, nope, heads=heads, steps=c.qk // 16,
                     out_steps=rank // 16, **opts)
        ring_rows = self._key_rows[i] if sliding else 0
        sinks, factor = self._c(i, "attn_sinks.weight"), float(np.float32(1 / np.sqrt(c.qk)))
        (layer, done), self._history_packed = self._history_packed or (i, 0), None
        done = done if layer == i else 0  # Positions of this layer's history that earlier pieces left in the scratch.
        for at, rows in pieces:
            pos, kv = pos0 + at, buf["kv"] + at * rank * 4
            q, query, v = (buf[name] + at * 32 for name in ("q", "query", "v"))  # Blocks of 16 FP16 values per row.
            rope_queries(q, query, cos, sin, rows, heads, c.qk, c.rope, pos, pitch=packs, **opts)
            hy4_write_keys(kv, rank, kv + KV_RANK * 4, rank, self._keys[i], rank, ring_rows, KV_RANK, c.rope,
                           pos, cos, sin, rows, **opts)
            active = (self._indexer(i, rows, pos, cos, sin, y + at * c.hidden * 4, buf["q_a"] + at * c.q_rank * 4,
                                    spare=selected_scratch_bytes(self.capacity)) if c.indexed[i] else None)
            if active:
                # A few rows select less than there is left to pack.
                sparse = rows * c.index_top_k < pos + rows - done
                fused_selected_attention(query, self._keys[i], active, sinks, v, buf["score_scratch"], rows,
                                         pos, (pos + rows - 1) // c.pool, factor, pitch=packs,
                                         packed=-1 if sparse else done, room=self.capacity, **opts)
                done = 0 if sparse else pos + rows
            else:
                done = 0
                attend(query, self._keys[i], sinks, v, buf["score_scratch"], rows, heads, pos, window,
                       ring_rows, factor, packed=True, pitch=packs, **opts)
            self._keys_written(i, pos + rows)
        self._history_packed = (i, done)
        dense_packed(buf["v"], 0, v_b, buf["vout"], count, c.value, KV_RANK, heads=heads, gate=buf["gate"], **opts)
        dense_packed(buf["vout"], 0, output, buf["attn_out"] + first * c.hidden * 4, count, c.hidden, heads * c.value,
                     packed=False, **opts)
        return True

    def _attention_panels(self, i, count, pos0):
        """The packed weights for ``_attention_packed``, or None if it does not cover these rows."""
        c, w, scratch = self.cfg, self.w, self._bytes.get('head_planes', 0)
        heads, sliding = c.heads[i], c.sliding[i]
        attend, packs = getattr(w, '_fused_attention', None), row_pitch(count)
        names = ("attn_q_a", "attn_gate", "attn_q_b", "attn_output", "attn_k_b", "attn_v_b")
        panels = [(w._head_panels if name.endswith(("k_b", "v_b")) else w._dense_panels).get(
            w._device[f"blk.{i}.{name}.weight"][0]) for name in names] if attend else [None]
        _, _, layout, _ = w._device[f"blk.{i}.attn_kv_a_mqa.weight"]  # Too narrow for panels.
        window, covered, needed = c.window if sliding else 0, True, 0
        for at, rows in self._pieces(count):
            pos = pos0 + at
            if c.indexed[i] and pos + rows > c.index_top_k:
                covered &= pos >= c.index_top_k and (heads, c.index_top_k, c.pool) == (32, 2048, 4)
                needed = max(needed, selected_scratch_bytes(self.capacity) + index_scratch_bytes(rows, pos + rows))
            else:
                needed = max(needed, fused_scratch_bytes(rows, heads, min(pos, window or pos) + rows))
        if (not all(panels) or layout != Q.Q8_0 or count < self._least_rows or (self._rank, c.kv_rank) != (KEY_DIM, KV_RANK)
                or not covered or scratch < packs * (2 * c.hidden + 4)
                or self._bytes.get('score_scratch', 0) < needed):
            return None
        return panels

    def _fused(self, i, count, pos0, window, ring_rows, scale, active, v):
        """Attention over a history that all queries share, where the one-pass kernel covers it."""
        launch, buf, heads = getattr(self.w, '_fused_attention', None), self._buf, self.cfg.heads[i]
        keys = min(pos0, window or pos0) + count
        if (launch is None or active or count < self._least_rows or (self._rank, self.cfg.kv_rank) != (KEY_DIM, KV_RANK)
                or self._bytes.get('score_scratch', 0) < fused_scratch_bytes(count, heads, keys)):
            return False
        launch(buf["query"], self._keys[i], self._c(i, "attn_sinks.weight"), v, buf["score_scratch"], count,
               heads, pos0, window, ring_rows, scale, runtime=self.runtime)
        return True

    def _indexer(self, i, count, pos0, cos, sin, y, q_a, spare=0):
        """The groups each row attends to. The first ``spare`` bytes of the scratch are in use."""
        c, buf = self.cfg, self._buf
        width = c.index_key
        self._dense(f"blk.{i}.indexer.attn_k.weight", y, buf["idx_k"], count)
        hy4_rms_rows(buf["idx_k"], width, self._c(i, "indexer.k_norm.weight"), buf["idx_k"], width, count, width,
                     c.eps, runtime=self.runtime)
        values, gates = self._indexer_rows(i)
        hy4_indexer_project(buf["idx_k"], self._c(i, "indexer_compressor_value.weight"),
                            self._c(i, "indexer_compressor_gate.weight"), values, gates, count, width,
                            runtime=self.runtime)
        n = self._indexed.index(i)
        slots = buf["slots"] + n * (2 * c.pool * width * 4)
        pools = buf["pools"] + n * ((self.capacity // c.pool) * width * 4)
        self._pool_launch(values, gates, slots, pools, self._c(i, "indexer_compressor_ape.weight"),
                         self._c(i, "indexer_compressor_norm.weight"), cos, sin, count, width, c.pool, c.rope,
                         pos0, eps=c.eps, runtime=self.runtime)
        if pos0 + count <= c.index_top_k:
            return None
        self._dense(f'blk.{i}.indexer.attn_q_b.weight', q_a, buf['idx_raw'], count)
        hy4_copy_rows(buf['idx_raw'], width, buf['idx_prefix'], width - c.rope, count * c.index_heads,
                      width - c.rope, runtime=self.runtime)
        hy4_build_query(buf['idx_prefix'], buf['idx_raw'], cos, sin, buf['idx_query'], count, c.index_heads,
                        width, c.rope, width - c.rope, pos0, runtime=self.runtime)
        projection = self._c(i, 'indexer.proj.weight')
        if count <= 32:
            hy4_f32_gemv(y, projection, buf['idx_weights'], count, c.hidden, c.index_heads, runtime=self.runtime)
        else:
            self._blas.sgemm_rowmajor_nt(y, projection, buf['idx_weights'], rows=count,
                                         in_features=c.hidden, out_features=c.index_heads)
        if (getattr(self.w, '_fused_attention', None) is not None and count >= self._least_rows and pos0 >= 2048
                and (c.index_heads, width, c.pool, c.index_top_k) == (16, 128, 4, 2048)
                and self._bytes.get('score_scratch', 0) >= spare + index_scratch_bytes(count, pos0 + count)):
            index_history(buf['idx_query'], buf['idx_weights'], pools, buf['idx_scores'], buf['idx_selected'],
                          buf['score_scratch'] + spare, count, pos0, runtime=self.runtime)
            self._selected_history(i, count, pos0)
            return buf['idx_selected']
        hy4_sparse_history(buf['idx_query'], buf['idx_weights'], pools, buf['idx_scores'], buf['idx_selected'],
                           pos0, count, runtime=self.runtime)
        self._selected_history(i, count, pos0)
        return buf['idx_selected']

    def _stage_routes(self, qtype, n, ids):
        """Upload the prefill route map; paired routes share one weight pass when possible."""
        w = self.w
        pair_rows = w._pair_rows
        if (pair_rows is not None and qtype == Q.Q4_K and ids.ndim == 2 and ids.shape[0] > 1
                and ids.size <= np.iinfo(np.int32).max and ids.max() <= np.iinfo(np.int32).max):
            pairs = _expert_pair_map(ids)
            if len(pairs) < ids.size and pairs.nbytes <= self._bytes["pairs"] and len(pairs) <= 65535:
                self._stage(pairs, self._buf["pairs"])
                return pair_rows, {"pair_count": len(pairs)}
        # The router already wrote these int64 routes into the index buffer.
        return w._selected_launch(qtype, n), {}

    def _experts_grouped(self, layer, ids, gate_ptr, up_ptr, down_ptr, n, k):
        """Run one mixture layer's routed experts through the grouped projection.

        Returns ``False`` (and does nothing) when the chunk needs more tiles than
        the session holds, so the caller keeps the pair-rows path. Output lands
        in ``down`` in route order, ready for the ordered weighted sum.
        """
        c, w, buf, runtime = self.cfg, self.w, self._buf, self.runtime
        plan = expert_tile_plan(ids, max_tiles=self._expert_tiles_max)
        if plan is None:
            return False
        if w._expert_super is not None:
            gemm, stage = w._expert_super, hy4_expert_stage_super
            opts = dict(runtime=runtime, library=w._expert_super_library)
        else:
            gemm, stage = w._expert_grouped_i8, hy4_expert_stage_i8
            opts = dict(runtime=runtime, library=w._expert_i8_library, planes_n=EXPERT_I8_PLANES)
        self._stage_expert_plan(plan)
        rows, tiles = plan["rows"], plan["tiles"]
        planes, da, xs = buf["exp_planes"], buf["exp_da"], buf["exp_xs"]
        te, tr, tc = buf["exp_te"], buf["exp_tr"], buf["exp_tc"]
        stage(buf["z"], buf["exp_rs"], buf["exp_rm"], planes, da, xs, rows, k, **opts)
        if w._expert_super is not None and w._expert_gate_up is not None and ids.shape[0] % HY4_PREFILL_ROWS == 0:
            w._expert_gate_up(planes, da, xs, gate_ptr, up_ptr, te, tr, tc, buf["act_c"], rows, n, k, tiles,
                              c.clamps[layer], **opts)
        else:
            gemm(planes, da, xs, gate_ptr, te, tr, tc, None, buf["eg_c"], rows, n, k, tiles, **opts)
            gemm(planes, da, xs, up_ptr, te, tr, tc, None, buf["eu_c"], rows, n, k, tiles, **opts)
            hy4_swiglu(buf["eg_c"], buf["eu_c"], buf["act_c"], rows * n, c.clamps[layer], runtime=runtime)
        stage(buf["act_c"], None, buf["exp_rm"], planes, da, xs, rows, n, **opts)
        # Only the full-chunk Q4_K down projection shares weights between adjacent tiles.
        if w._expert_super is not None and ids.shape[0] % HY4_PREFILL_ROWS == 0:
            opts['pair_tiles'] = True
        gemm(planes, da, xs, down_ptr, te, tr, tc, buf["exp_rr"], buf["down"], rows, n, n, tiles, **opts)
        return True

    def _stage_expert_plan(self, plan):
        for name, key in (("exp_te", "tile_expert"), ("exp_tr", "tile_row0"), ("exp_tc", "tile_cnt"),
                          ("exp_rr", "row_route"), ("exp_rs", "row_src"), ("exp_rm", "rowmask")):
            self._stage(plan[key], self._buf[name])

    def _experts_g128(self, layer, ids, gate_ptr, up_ptr, down_ptr, n, k, tokens=None):
        """``_experts_grouped`` for INT4 group-128 weights: no sums, one activation part.

        "summed" says that the weighted sum is done too. Without ``ids``, the routes of ``tokens`` rows stay on the
        device and each reads its expert for itself.
        """
        w, buf = self.w, self._buf
        if k % 256 or n % 256:
            return False
        tokens, top_k = tokens or len(ids), self.cfg.top_k
        opts = dict(runtime=self.runtime, library=self._library(INT4_G128.name))
        if ids is not None or self._route_plan != tokens:
            plan = expert_tile_plan(np.arange(tokens * top_k).reshape(tokens, top_k) if ids is None else ids,
                                    max_tiles=self._expert_tiles_max)
            if plan is None:
                return False
            self._stage_expert_plan(plan)
            self._stage(plan["units"], buf["exp_units"])
            self._route_plan = tokens if ids is None else None
            rows, count = plan["rows"], len(plan["units"])
        else:
            rows, count = tokens * top_k * EXPERT_TILE, tokens * top_k
        if ids is None:
            int4_g128_route_tiles(buf["ids"], buf["exp_te"], tokens * top_k, **opts)
        parts, scale, act = buf["exp_planes"], buf["exp_da"], buf["act_c"]
        te, units, tc = buf["exp_te"], buf["exp_units"], buf["exp_tc"]
        # The input of a token is staged once. Few tokens are picked by the products themselves; many are faster copied
        # into the tiles of their experts first.
        pick, limit = tokens <= _PICK_ROWS, self.cfg.clamps[layer]
        packed = getattr(w, '_fused_attention', None) is not None and 0 < limit < 1e4
        source, source_scale = (parts, scale) if pick else (parts + rows * k * 2, scale + rows * (k // 256) * 4)
        int4_g128_stage(buf["z"], 0, source, source_scale, tokens, k, by_row=True, **opts)
        if not pick:
            int4_g128_gather(source, source_scale, buf["exp_rs"], parts, scale, tokens, rows, k, **opts)
        out_scale = act + rows * n * 2 if packed else 0
        w._g128_gate_up(parts, scale, gate_ptr, up_ptr, te, units, tc, act, rows, n, k, count, limit,
                        row_src=buf["exp_rs"] if pick else 0, tokens=tokens, packed_scale=out_scale, **opts)
        if packed:
            parts, scale = act, out_scale
        else:
            int4_g128_stage(act, buf["exp_rm"], parts, scale, rows, n, **opts)
        w._g128_gemm(parts, scale, down_ptr, te, units, tc, buf["exp_rr"], buf["down"], rows, n, n, count,
                     half=packed, **opts)
        if packed:
            int4_g128_weighted_sum(buf["down"], buf["route_w"], buf["sum"], tokens, top_k, n, **opts)
            return "summed"
        return True

    def _feed_panels(self, i, count):
        """Weights of the router's three neighbours if they and the router can take packed FP16, or None."""
        w, pitch, hidden = self.w, row_pitch(count), self.cfg.hidden
        if i < self.cfg.dense_layers:
            return None
        panels = [getattr(w, '_dense_panels', {}).get(w._device[f"blk.{i}.{name}.weight"][0])
                  for name in ("ffn_routed_down", "ffn_gate_shexp", "ffn_up_shexp")]
        if (getattr(w, '_dense_fp16', None) is None or not all(panels) or count < self._least_rows
                or self._bytes.get('head_planes', 0) < pitch * (2 * hidden + 4)):
            return None
        return panels

    def _packed_input(self, i, count):
        """The feed-forward input as packed FP16: blocks, scales, row pitch and ``_feed_panels``."""
        buf, pitch, hidden, panels = self._buf, row_pitch(count), self.cfg.hidden, self._feed_panels(i, count)
        if not panels:
            return None
        if self._packed_y:
            return *self._packed_y, panels
        packed, scale = buf['head_planes'], buf['head_planes'] + pitch * hidden * 2
        dense_stage(buf["y"], packed, scale, count, hidden, runtime=self.runtime)
        return packed, scale, pitch, panels

    def _shared_expert(self, p, count):
        """The shared expert from its two input projections on."""
        c, buf = self.cfg, self._buf
        hy4_swiglu(buf["mlp_g"], buf["mlp_u"], buf["act"], count * c.expert_ff * c.shared, 0., runtime=self.runtime)
        self._dense(p + "ffn_down_shexp.weight", buf["act"], buf["shared"], count)

    def _feedforward(self, i, count, decode):
        """The two parts of the block output, or one and 0."""
        c, w, buf, runtime = self.cfg, self.w, self._buf, self.runtime
        hidden, p = c.hidden, f"blk.{i}."
        if i < c.dense_layers:
            self._dense_group((p + "ffn_gate.weight", p + "ffn_up.weight"), buf["y"], (buf["mlp_g"], buf["mlp_u"]),
                              count)
            hy4_swiglu(buf["mlp_g"], buf["mlp_u"], buf["act"], count * c.dense_ff, 0., runtime=runtime)
            self._dense(p + "ffn_down.weight", buf["act"], buf["ffn_out"], count)
            return buf["ffn_out"], 0
        else:
            shared_input = self._packed_input(i, count)
            gate_ptr, gate_shape, gate_q, _ = w._device[p + "ffn_gate_exps.weight"]
            up_ptr = w._device[p + "ffn_up_exps.weight"][0]
            down_ptr, down_shape, down_q, _ = w._device[p + "ffn_down_exps.weight"]
            experts, n, k = gate_shape
            run_grouped = self._grouped_experts.get(gate_q) if gate_q == down_q else None
            direct = bool(shared_input) and count <= _DIRECT_ROWS and run_grouped == self._experts_g128
            # rocBLAS picks a GEMM tile for this one-row FP32 product; a streaming GEMV reads the 6 MB weight once.
            if shared_input:
                packed, scale, pitch, panels = shared_input
                dense_packed(packed, scale, self._c(i, "ffn_gate_inp.weight"), buf["router"], count, c.experts, hidden,
                             packed=False, weights=FLOATS, spare=buf["router_w"], pitch=pitch, runtime=runtime)
            else:
                for first, rows in self._pieces(count):
                    if rows <= 32:
                        hy4_f32_gemv(buf["y"] + first * hidden * 4, self._c(i, "ffn_gate_inp.weight"),
                                     buf["router"] + first * c.experts * 4, rows, hidden, c.experts, runtime=runtime)
                        continue
                    self._blas.sgemm_rowmajor_nt(buf["y"] + first * hidden * 4, self._c(i, "ffn_gate_inp.weight"),
                                                 buf["router"] + first * c.experts * 4, rows=rows, in_features=hidden,
                                                 out_features=c.experts)
            hy4_router_topk(buf["router"], self._c(i, "exp_probs_b.bias"), buf["ids"], buf["route_w"], count,
                            c.experts, c.top_k, c.expert_scale, runtime=runtime)
            if shared_input:
                # The device computes all that does not need the routes while the host plans the routed experts.
                uploaded = None if direct else self._queue_routes(count * c.top_k)
                for ptr, name, width in zip(panels, ("z", "mlp_g", "mlp_u"),
                                            (w._device[p + "ffn_routed_down.weight"][1][0], *(2 * [c.expert_ff * c.shared])), strict=True):
                    dense_packed(packed, scale, ptr, buf[name], count, width, hidden, packed=False, pitch=pitch, runtime=runtime)
                self._shared_expert(p, count)
            else:
                self._dense(p + "ffn_routed_down.weight", buf["y"], buf["z"], count)
            routes = count * c.top_k
            grouped = direct and run_grouped(i, None, gate_ptr, up_ptr, down_ptr, n, k, tokens=count)
            if grouped:
                pass
            elif decode:
                grouped = False
                # Routes are already staged as int64 [top_k]; nothing crosses to the host.
                launch, gate_opts = self._decode_launch(gate_q, n, k, count, count)
                gate_indices = down_indices = buf["ids"]
            else:
                # Pairing needs the route map on the host: the one host read of a prefill chunk.
                if shared_input and not direct:
                    ids = self._routes(routes, uploaded)
                else:
                    self._synchronize()
                    ids = np.empty(routes, dtype=np.int64)
                    runtime.memcpy(ids.ctypes.data, buf["ids"], ids.nbytes, MemcpyKind.DEVICE_TO_HOST)
                grouped = (
                    run_grouped is not None and count >= min(self._least_rows, _GROUPED_MIN_ROWS)
                    and run_grouped(i, ids.reshape(count, c.top_k), gate_ptr, up_ptr, down_ptr, n, k)
                )
                if not grouped:
                    launch, gate_opts = self._stage_routes(gate_q, n, ids.reshape(count, c.top_k))
                    gate_indices = buf["pairs"] if gate_opts else buf["ids"]
                    if gate_opts:
                        down_launch, down_opts = launch, gate_opts
                        down_indices = buf["pairs"]
                    else:
                        down_launch, down_opts = launch, {}
                        down_indices = buf["ids"]
            if not grouped:
                gate_opts = {'library': self._library(gate_q), **gate_opts}
                if decode and 'scratch' in gate_opts:
                    launch(buf['z'], gate_indices, gate_ptr, buf['act'], count, routes, experts, k, n,
                           up=up_ptr, limit=c.clamps[i], runtime=runtime, **gate_opts)
                else:
                    for out, ptr in ((buf['eg'], gate_ptr), (buf['eu'], up_ptr)):
                        launch(buf['z'], gate_indices, ptr, out, count, routes, experts, k, n,
                               runtime=runtime, **gate_opts)
                    hy4_swiglu(buf['eg'], buf['eu'], buf['act'], routes * n, c.clamps[i], runtime=runtime)
                if decode:
                    down_launch, down_opts = self._decode_launch(down_q, n, n, routes, count)
                down_opts = {'library': self._library(down_q), **down_opts}
                down_launch(buf["act"], down_indices, down_ptr, buf["down"], routes, routes, experts, n, n,
                            runtime=runtime, **down_opts)
            if grouped != "summed":
                w._routed_sum(buf["down"], buf["route_w"], buf["sum"], count, c.top_k, n, runtime=runtime,
                              library=w._routed_sum_library)
            self._dense(p + "ffn_routed_up.weight", buf["sum"], buf["routed"], count)
            if not shared_input:
                self._dense_group((p + "ffn_gate_shexp.weight", p + "ffn_up_shexp.weight"), buf["y"],
                                  (buf["mlp_g"], buf["mlp_u"]), count)
                self._shared_expert(p, count)
            return buf["routed"], buf["shared"]


class _EngramOfSessions:
    """The Engram rows of one token of each session, in place of those of a chunk."""

    def __init__(self, layout, table, members, tokens):
        self._layout, self._table, self._rows = layout, table, [(member.history, (token,))
                                                                for member, token in zip(members, tokens, strict=True)]

    def take(self, layer):
        found = [self._layout.hash_rows(layer, tokens, history=history) for history, tokens in self._rows]
        ids, valid = (np.concatenate(part) for part in zip(*found, strict=True))
        return valid, self._table.read_rows(ids, valid)[valid]

    def close(self):
        pass


class Hy4SharedSteps(Hy4DeviceSession):
    """Steps for up to ``rows`` sessions of one token each, which read the weights once.

    It has the scratch of a small session. What belongs to a conversation stays with its session: keys, indexer state,
    Engram history and positions. So projections, experts and the output head run on all rows, and attention on
    one after the other.
    """

    def __init__(self, cfg, weights, engram, *, rows=8, make_room=None):
        self._members = ()
        super().__init__(cfg, weights, engram, 2 * rows, prompt_length=1, rows=rows, make_room=make_room)

    def _plan_buffers(self, float_counts, byte_counts):
        float_counts["logits"] = self.rows * self.cfg.vocab
        byte_counts["members"] = self.rows * self.cfg.top_k * 36

    def _decodes(self, count, pos0):
        return True

    def _likely(self, rows):
        wanted = [member.likely_at for member in self._members]
        # A list for a draw also has the likeliest token.
        return [at or 1.0 for at in wanted] if None not in wanted and any(wanted) else wanted

    def _read_engram(self, history, tokens):
        return _EngramOfSessions(self.cfg.engram, self.engram, self._members, tokens)

    def _attention(self, i, count, pos0, first=0):
        c, item = self.cfg, 4
        y, widths = self._buf["y"], {
            "q_a": c.q_rank, "kv": self._rank, "q": c.heads[i] * c.qk, "q_nope": c.heads[i] * c.kv_rank,
            "v": c.heads[i] * c.kv_rank}
        self._attention_inputs(i, count, y)
        for row, member in enumerate(self._members):
            member._history_packed = None
            member._attend(i, 1, member.position, *member._rotations(i), y + row * c.hidden * item,
                           {name: self._buf[name] + row * width * item for name, width in widths.items()})
        self._attention_output(i, count, self._buf["attn_out"])

    def _output(self, count, pending):
        scores = self._output_rows(0, count, pending)
        for row, member in enumerate(self._members):
            member.adopt_hidden(self._buf["y"] + row * self.cfg.hidden * 4)
        return scores

    def step_rows(self, members, tokens):
        """The logits after one token for each of these sessions. They go on from there, as after a step of their own."""
        for member, token in zip(members, tokens, strict=True):
            member.begin_shared(token)
        if not 2 <= len(members) <= self.rows:
            raise ValueError(f"a shared step takes 2 to {self.rows} sessions, got {len(members)}")
        self._members = tuple(members)
        for member in members:
            member.failed = True
        try:
            self.position = 1
            scores = self._forward(tuple(tokens), logits=True)
        finally:
            self._members = ()
        for member, token in zip(members, tokens, strict=True):
            member.history, member.position = member._history_after((token,)), member.position + 1
            member.failed = False
        return scores
