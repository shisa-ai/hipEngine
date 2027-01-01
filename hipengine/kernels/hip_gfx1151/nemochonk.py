"""ctypes launchers for the NemoChonk / Mistral Large 5 glue kernels."""

from __future__ import annotations

import ctypes
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import get_hip_runtime
from hipengine.kvcache import KVLiveSpans

_V = ctypes.c_void_p
_I = ctypes.c_int
_I64 = ctypes.c_int64
_F = ctypes.c_float
_S = ctypes.c_void_p

_LIBRARIES: dict[str, ctypes.CDLL] = {}
_FUNCTIONS: dict[tuple[str, str], object] = {}


def build_nemochonk_glue(target_arch: str = "gfx1151") -> ctypes.CDLL:
    library = _LIBRARIES.get(target_arch)
    if library is None:
        library = build_hip(
            sources=[Path(__file__).with_suffix(".hip")],
            family="nemochonk_glue",
            target_arch=target_arch,
            extra_flags=("-ffp-contract=off",),
        )
        _LIBRARIES[target_arch] = library
    return library


def _fn(target_arch: str, symbol: str, argtypes, *, library=None, runtime=None):
    if library is not None:
        return signed_kernel_fn(library, symbol, (*argtypes, _S), ctypes.c_int)
    key = (target_arch, symbol)
    fn = _FUNCTIONS.get(key)
    if fn is None:
        fn = _FUNCTIONS[key] = signed_kernel_fn(
            build_nemochonk_glue(target_arch), symbol, (*argtypes, _S), ctypes.c_int
        )
    return fn


def _launch(fn, args, runtime):
    status = fn(*args, 0)
    if status:
        if runtime is None:
            runtime = get_hip_runtime()
        runtime.check(status)


class NemochonkGlue:
    """Bound launchers for one target architecture and HIP stream."""

    def __init__(self, target_arch: str = "gfx1151", *, stream: int = 0, library=None, runtime=None):
        self.target_arch = target_arch
        self.stream = stream
        self.library = library
        self.runtime = runtime

    def _call(self, symbol: str, argtypes, args) -> None:
        fn = _fn(self.target_arch, symbol, argtypes, library=self.library, runtime=self.runtime)
        status = fn(*args, self.stream)
        if status:
            runtime = self.runtime or get_hip_runtime()
            runtime.check(status)

    def rms_norm(self, x, weight, out, rows, hidden, eps):
        self._call(
            "hipengine_nemochonk_rms_norm_bf16",
            (_V, _V, _V, _I, _I, _F),
            (x, weight, out, rows, hidden, eps),
        )

    def group_rms_norm_gated(self, x, gate, weight, out, rows, heads, head_dim, eps, gate_stride=0):
        self._call(
            "hipengine_nemochonk_group_rms_norm_gated_bf16",
            (_V, _V, _V, _V, _I, _I, _I, _I, _F),
            (x, gate, weight, out, rows, heads, head_dim, int(gate_stride), eps),
        )

    def layer_norm(self, x, weight, bias, out, rows, width, eps):
        self._call(
            "hipengine_nemochonk_layer_norm_bf16",
            (_V, _V, _V, _V, _I, _I, _F),
            (x, weight, bias, out, rows, width, eps),
        )

    def wide_read(self, streams, read_logit, norm_weight, out, rows, hidden, stream_count, eps,
                  shortcut_read_logit=0, shortcut_norm_weight=0, shortcut_out=0):
        self._call(
            "hipengine_nemochonk_wide_read_bf16",
            (_V, _V, _V, _V, _I, _I, _I, _F, _V, _V, _V),
            (streams, read_logit, norm_weight, out, rows, hidden, stream_count, eps,
             shortcut_read_logit, shortcut_norm_weight, shortcut_out),
        )

    def wide_write(self, streams, update, extra_update, write_logit, retention_logit, max_forget, out,
                   rows, hidden, stream_count, has_extra, next_read_logit=0, next_norm_weight=0,
                   next_normed=0, next_shortcut_logit=0, next_shortcut_norm_weight=0,
                   next_shortcut_normed=0, eps=0.0):
        self._call(
            "hipengine_nemochonk_wide_write_bf16",
            (_V, _V, _V, _V, _V, _F, _V, _I, _I, _I, _I, _V, _V, _V, _V, _V, _V, _F),
            (streams, update, extra_update, write_logit, retention_logit, max_forget, out,
             rows, hidden, stream_count, has_extra, next_read_logit, next_norm_weight,
             next_normed, next_shortcut_logit, next_shortcut_norm_weight, next_shortcut_normed,
             eps),
        )

    def add_bf16(self, a, b, out, count):
        self._call("hipengine_nemochonk_add_bf16", (_V, _V, _V, _I64), (a, b, out, count))

    def concat_two(self, a, b, out, rows, width):
        self._call("hipengine_nemochonk_concat_two_bf16", (_V, _V, _V, _I, _I), (a, b, out, rows, width))

    def clamped_relu2(self, x, out, count, clamp_scale):
        self._call(
            "hipengine_nemochonk_clamped_relu2_bf16",
            (_V, _V, _I64, _F),
            (x, out, count, clamp_scale),
        )

    def f32_to_bf16(self, x, out, count):
        self._call("hipengine_nemochonk_f32_to_bf16", (_V, _V, _I64), (x, out, count))

    def weighted_accum(self, x, accum, weight, count):
        self._call(
            "hipengine_nemochonk_weighted_accum_f32",
            (_V, _V, _F, _I64),
            (x, accum, weight, count),
        )

    def embed(self, table, ids, out, tokens, hidden):
        self._call(
            "hipengine_nemochonk_embed_bf16",
            (_V, _V, _V, _I, _I),
            (table, ids, out, tokens, hidden),
        )

    def repeat_streams(self, embed, streams, tokens, hidden, stream_count):
        self._call(
            "hipengine_nemochonk_repeat_streams_bf16",
            (_V, _V, _I, _I, _I),
            (embed, streams, tokens, hidden, stream_count),
        )

    def copy_rows(self, src, src_stride, dst, dst_stride, tokens, width, src_offset=0):
        self._call(
            "hipengine_nemochonk_copy_rows_bf16",
            (_V, _I64, _V, _I64, _I, _I, _I),
            (src, src_stride, dst, dst_stride, tokens, width, src_offset),
        )

    def gdp_restore(self, table, layers, index, conv_bytes, state_bytes):
        self._call(
            "hipengine_nemochonk_gdp_restore",
            (_V, _I, _I, _I, _I),
            (table, layers, index, conv_bytes, state_bytes),
        )

    def gdp_conv(self, mixed, conv_weight, history, out, tokens, conv_dim, kernel_size,
                 mixed_stride=None, history_snapshots=0, snapshot_tokens=0):
        if mixed_stride is None:
            mixed_stride = conv_dim
        self._call(
            "hipengine_nemochonk_gdp_conv_bf16",
            (_V, _V, _V, _V, _I, _I, _I, _I, _V, _I),
            (mixed, conv_weight, history, out, tokens, conv_dim, kernel_size, mixed_stride,
             history_snapshots, snapshot_tokens),
        )

    def gdp_recurrence(self, convolved, decay_logits, beta_logits, a_log, dt_bias, state, out,
                       tokens, v_heads, qk_dim, v_dim, householder, decay_stride=None, beta_stride=None,
                       state_snapshots=0, snapshot_tokens=0,
                       decay_min=float("-inf")):
        if decay_stride is None:
            decay_stride = v_heads
        if beta_stride is None:
            beta_stride = v_heads * householder
        self._call(
            "hipengine_nemochonk_gdp_recurrence_bf16",
            (_V, _V, _V, _V, _V, _V, _V, _I, _I, _I, _I, _I, _I, _I, _V, _I, _F),
            (convolved, decay_logits, beta_logits, a_log, dt_bias, state, out,
             tokens, v_heads, qk_dim, v_dim, householder, decay_stride, beta_stride,
             state_snapshots, snapshot_tokens, decay_min),
        )

    def gdp_recurrence_prefill(self, convolved, decay_logits, beta_logits, a_log, dt_bias, state, out,
                               tokens, v_heads, qk_dim, v_dim, householder, decay_stride=None,
                               beta_stride=None, state_snapshots=0, snapshot_tokens=0,
                       decay_min=float("-inf")):
        if decay_stride is None:
            decay_stride = v_heads
        if beta_stride is None:
            beta_stride = v_heads * householder
        self._call(
            "hipengine_nemochonk_gdp_recurrence_prefill_bf16",
            (_V, _V, _V, _V, _V, _V, _V, _I, _I, _I, _I, _I, _I, _I, _V, _I, _F),
            (convolved, decay_logits, beta_logits, a_log, dt_bias, state, out,
             tokens, v_heads, qk_dim, v_dim, householder, decay_stride, beta_stride,
             state_snapshots, snapshot_tokens, decay_min),
        )

    def mqa_kv_append(self, k, v, k_cache, v_cache, start_pos, tokens, width):
        self._call(
            "hipengine_nemochonk_mqa_kv_append_bf16",
            (_V, _V, _V, _V, _I, _I, _I),
            (k, v, k_cache, v_cache, start_pos, tokens, width),
        )

    def mqa_kv_append_fp8(self, k, v, k_cache, v_cache, k_scales, v_scales,
                          start_pos, tokens, width, blocks, scale_floor):
        self._call(
            "hipengine_nemochonk_mqa_kv_append_fp8",
            (_V, _V, _V, _V, _V, _V, _I, _I, _I, _I, _F),
            (k, v, k_cache, v_cache, k_scales, v_scales, start_pos, tokens,
             width, blocks, scale_floor),
        )

    def indexer_k_append(self, k, cache, start_pos, tokens, width):
        self._call(
            "hipengine_nemochonk_indexer_k_append_bf16",
            (_V, _V, _I, _I, _I),
            (k, cache, start_pos, tokens, width),
        )

    def indexer_k_append_fp8(self, k, cache, scales, start_pos, tokens, width, amax_floor):
        self._call(
            "hipengine_nemochonk_indexer_k_append_fp8",
            (_V, _V, _V, _I, _I, _I, _F),
            (k, cache, scales, start_pos, tokens, width, amax_floor),
        )

    def indexer_k_norm_append_fp8(self, raw, norm_weight, norm_bias, cache, scales,
                                  start_pos, tokens, width, eps, amax_floor):
        self._call(
            "hipengine_nemochonk_indexer_k_norm_append_fp8",
            (_V, _V, _V, _V, _V, _I, _I, _I, _F, _F),
            (raw, norm_weight, norm_bias, cache, scales, start_pos, tokens,
             width, eps, amax_floor),
        )

    def indexer_score(self, q, k_cache, weights, out, tokens, start_pos, n_heads, head_dim, capacity,
                      weights_scale):
        self._call(
            "hipengine_nemochonk_indexer_score_bf16",
            (_V, _V, _V, _V, _I, _I, _I, _I, _I, _F),
            (q, k_cache, weights, out, tokens, start_pos, n_heads, head_dim, capacity, weights_scale),
        )

    def indexer_score_fp8(self, q, k_cache, k_scales, weights, out, tokens, start_pos,
                          n_heads, head_dim, capacity, weights_scale, amax_floor):
        self._call(
            "hipengine_nemochonk_indexer_score_fp8",
            (_V, _V, _V, _V, _V, _I, _I, _I, _I, _I, _F, _F),
            (q, k_cache, k_scales, weights, out, tokens, start_pos, n_heads,
             head_dim, capacity, weights_scale, amax_floor),
        )

    def indexer_topk(self, scores, indices, rows, start_pos, capacity, topk):
        self._call(
            "hipengine_nemochonk_indexer_topk_f32",
            (_V, _V, _I, _I, _I, _I),
            (scores, indices, rows, start_pos, capacity, topk),
        )

    def prefix_indices(self, indices, tokens, start_pos, topk):
        self._call(
            "hipengine_nemochonk_prefix_indices_i32",
            (_V, _I, _I, _I),
            (indices, tokens, start_pos, topk),
        )

    def argmax_f32(self, logits, out, rows, vocab_size, partial_values=0, partial_indices=0, splits=1):
        self._call(
            "hipengine_nemochonk_argmax_f32",
            (_V, _V, _I, _I, _V, _V, _I),
            (logits, out, rows, vocab_size, partial_values, partial_indices, splits),
        )

    def mqa_flash_attention(self, q, k_cache, v_cache, indices, out, tokens, start_pos,
                            num_heads, head_dim, topk, scale, sparse):
        self._call(
            "hipengine_nemochonk_mqa_flash_attention_bf16",
            (_V, _V, _V, _V, _V, _I, _I, _I, _I, _I, _F, _I),
            (q, k_cache, v_cache, indices, out, tokens, start_pos, num_heads, head_dim,
             topk, scale, sparse),
        )

    def mqa_flash_attention_fp8(self, q, k_cache, v_cache, k_scales, v_scales,
                                indices, out, tokens, start_pos, num_heads,
                                head_dim, topk, scale, sparse):
        self._call(
            "hipengine_nemochonk_mqa_flash_attention_fp8",
            (_V, _V, _V, _V, _V, _V, _V, _I, _I, _I, _I, _I, _F, _I),
            (q, k_cache, v_cache, k_scales, v_scales, indices, out, tokens,
             start_pos, num_heads, head_dim, topk, scale, sparse),
        )

    def mqa_dense_attention(self, q, k_cache, v_cache, out, tokens, start_pos, num_heads, head_dim, scale):
        self._call(
            "hipengine_nemochonk_mqa_dense_attention_bf16",
            (_V, _V, _V, _V, _I, _I, _I, _I, _F),
            (q, k_cache, v_cache, out, tokens, start_pos, num_heads, head_dim, scale),
        )

    def mqa_dense_attention_fp8(self, q, k_cache, v_cache, k_scales, v_scales,
                                out, tokens, start_pos, num_heads, head_dim, scale):
        self._call(
            "hipengine_nemochonk_mqa_dense_attention_fp8",
            (_V, _V, _V, _V, _V, _V, _I, _I, _I, _I, _F),
            (q, k_cache, v_cache, k_scales, v_scales, out, tokens, start_pos,
             num_heads, head_dim, scale),
        )

    def mqa_sparse_attention(self, q, k_cache, v_cache, indices, out, tokens, num_heads, head_dim, topk,
                             scale):
        self._call(
            "hipengine_nemochonk_mqa_sparse_attention_bf16",
            (_V, _V, _V, _V, _V, _I, _I, _I, _I, _F),
            (q, k_cache, v_cache, indices, out, tokens, num_heads, head_dim, topk, scale),
        )

    def mqa_sparse_attention_fp8(self, q, k_cache, v_cache, k_scales, v_scales,
                                 indices, out, tokens, num_heads, head_dim, topk, scale):
        self._call(
            "hipengine_nemochonk_mqa_sparse_attention_fp8",
            (_V, _V, _V, _V, _V, _V, _V, _I, _I, _I, _I, _F),
            (q, k_cache, v_cache, k_scales, v_scales, indices, out, tokens,
             num_heads, head_dim, topk, scale),
        )

    def router_topk(self, logits, bias, ids, weights, tokens, n_experts, top_k, scoring,
                    use_bias, bias_space, routed_scale):
        self._call(
            "hipengine_nemochonk_router_topk",
            (_V, _V, _V, _V, _I, _I, _I, _I, _I, _I, _F),
            (logits, bias, ids, weights, tokens, n_experts, top_k, scoring, use_bias,
             bias_space, routed_scale),
        )

    def mxfp4_grouped_relu2(self, x, w, scale, selected, out, tokens, top_k, k, n, clamp_scale):
        self._call(
            "hipengine_nemochonk_mxfp4_grouped_relu2",
            (_V, _V, _V, _V, _V, _I, _I, _I, _I, _F),
            (x, w, scale, selected, out, tokens, top_k, k, n, clamp_scale),
        )

    def mxfp4_grouped_accum(self, x, w, scale, selected, weights, accum, tokens, top_k, k, n):
        self._call(
            "hipengine_nemochonk_mxfp4_grouped_accum",
            (_V, _V, _V, _V, _V, _V, _I, _I, _I, _I),
            (x, w, scale, selected, weights, accum, tokens, top_k, k, n),
        )

    def mxfp4_dedup_relu2(self, x, w, scale, selected, out, pairs, top_k, k,
                           n, clamp_scale):
        self._call(
            "hipengine_nemochonk_mxfp4_dedup_relu2",
            (_V, _V, _V, _V, _V, _I, _I, _I, _I, _F),
            (x, w, scale, selected, out, pairs, top_k, k, n, clamp_scale),
        )

    def mxfp4_dedup_accum(self, x, w, scale, selected, weights, accum, pairs,
                           k, n):
        self._call(
            "hipengine_nemochonk_mxfp4_dedup_accum",
            (_V, _V, _V, _V, _V, _V, _I, _I, _I),
            (x, w, scale, selected, weights, accum, pairs, k, n),
        )

    def sort_pairs_by_expert(self, selected, weights, pairs, n_experts, top_k,
                             expert_offsets, sorted_tokens, sorted_weights, sorted_orig,
                             chunk_expert, chunk_start, chunk_rows, chunk_count,
                             chunk_rows_max=64):
        self._call(
            "hipengine_nemochonk_sort_pairs_by_expert",
            (_V, _V, _I, _I, _I, _V, _V, _V, _V, _V, _V, _V, _V, _I),
            (selected, weights, pairs, n_experts, top_k, expert_offsets,
             sorted_tokens, sorted_weights, sorted_orig, chunk_expert,
             chunk_start, chunk_rows, chunk_count, chunk_rows_max),
        )

    def sorted_mxfp4_relu2(self, routed_in, w, scale, sorted_tokens,
                           chunk_expert, chunk_start, chunk_rows, chunk_count,
                           pair_hidden, k, n, clamp_scale):
        self._call(
            "hipengine_nemochonk_sorted_mxfp4_relu2",
            (_V, _V, _V, _V, _V, _V, _V, _V, _V, _I, _I, _F),
            (routed_in, w, scale, sorted_tokens, chunk_expert, chunk_start,
             chunk_rows, chunk_count, pair_hidden, k, n, clamp_scale),
        )

    def sorted_mxfp4_accum(self, pair_hidden, w, scale, sorted_orig, sorted_weights,
                           chunk_expert, chunk_start, chunk_rows, chunk_count,
                           pair_accum, k, n):
        self._call(
            "hipengine_nemochonk_sorted_mxfp4_accum",
            (_V, _V, _V, _V, _V, _V, _V, _V, _V, _V, _I, _I),
            (pair_hidden, w, scale, sorted_orig, sorted_weights, chunk_expert,
             chunk_start, chunk_rows, chunk_count, pair_accum, k, n),
        )

    def init_moe_activation(self, table, clamp_scale):
        self._call(
            "hipengine_nemochonk_init_activation_table",
            (_V, _F),
            (table, float(clamp_scale)),
        )

    def promote_experts(self, ids, state, source, dest, keys, slots, pairs, vectors, base, columns=False):
        self._call(
            "hipengine_nemo_promote",
            (_V,) * 7 + (_I,) * 6,
            (ids, state, *source, dest, keys, slots, pairs, vectors, base, int(columns)),
        )

    def copy_experts(self, slots_ptr, experts_ptr, source, dest, slots, pairs, vectors, columns=False):
        self._call(
            "hipengine_nemo_copy_experts",
            (_V,) * 7 + (_I,) * 4,
            (slots_ptr, experts_ptr, *source, dest, slots, pairs, vectors, int(columns)),
        )

    def split_routes(self, ids, weights, latent, state, mail, copies, *, keys, slots, pairs, tokens, width,
                     experts, base, most, sequence, cooling, margin, floor):
        self._call(
            "hipengine_nemo_split_routes",
            (_V,) * 6 + (_I,) * 9 + (_F,) * 3,
            (ids, weights, latent, state, mail, copies, keys, slots, pairs, tokens, width, experts, base, most,
             sequence, cooling, margin, floor),
        )

    def settle_lookup(self, state, keys):
        self._call("hipengine_nemo_settle_lookup", (_V, _I), (state, keys))

    def place_sums(self, mail, sums, place, accum, pairs, width, sequence):
        self._call(
            "hipengine_nemo_place_sums",
            (_V,) * 4 + (_I,) * 3,
            (mail, sums, place, accum, pairs, width, sequence),
        )

    def join_experts(self, accum, ids, mail, weight, out, tokens, top_k, width, sequence, eps):
        self._call(
            "hipengine_nemo_join_experts",
            (_V,) * 5 + (_I,) * 4 + (_F,),
            (accum, ids, mail, weight, out, tokens, top_k, width, sequence, eps),
        )

    def split_chunks(self, chunk_expert, chunk_count, lookup, pooled, host, max_chunks):
        self._call(
            "hipengine_nemo_split_chunks",
            (_V,) * 5 + (_I,),
            (chunk_expert, chunk_count, lookup, pooled, host, max_chunks),
        )

    def repack_mxfp4_weights(self, w_src, s_src, w_dst, s_dst, count, n, k):
        self._call(
            "hipengine_nemochonk_repack_mxfp4_weights",
            (_V, _V, _V, _V, _I, _I, _I),
            (w_src, s_src, w_dst, s_dst, count, n, k),
        )

    def sorted_mxfp4_panel_relu2(self, routed_in, w, scale, sorted_tokens,
                                 chunk_expert, chunk_start, chunk_rows,
                                 chunk_count, activation, pair_hidden, k, n,
                                 slots, max_chunks):
        self._call(
            "hipengine_nemochonk_sorted_mxfp4_panel_relu2",
            (_V, _V, _V, _V, _V, _V, _V, _V, _V, _V, _I, _I, _I, _I),
            (routed_in, w, scale, sorted_tokens, chunk_expert, chunk_start,
             chunk_rows, chunk_count, activation, pair_hidden, k, n, slots,
             max_chunks),
        )

    def sorted_mxfp4_panel_accum(self, pair_hidden, w, scale, sorted_orig,
                                 sorted_weights, chunk_expert, chunk_start,
                                 chunk_rows, chunk_count, pair_accum, k, n,
                                 slots, max_chunks):
        self._call(
            "hipengine_nemochonk_sorted_mxfp4_panel_accum",
            (_V, _V, _V, _V, _V, _V, _V, _V, _V, _V, _I, _I, _I, _I),
            (pair_hidden, w, scale, sorted_orig, sorted_weights, chunk_expert,
             chunk_start, chunk_rows, chunk_count, pair_accum, k, n, slots,
             max_chunks),
        )


    def grouped_reduce(self, accum, out, tokens, top_k, width):
        self._call(
            "hipengine_nemochonk_grouped_reduce_f32_to_bf16",
            (_V, _V, _I, _I, _I),
            (accum, out, tokens, top_k, width),
        )

    def grouped_reduce_rms_norm(self, accum, weight, out, tokens, top_k, width, eps):
        self._call(
            "hipengine_nemochonk_grouped_reduce_rms_norm_bf16",
            (_V, _V, _V, _I, _I, _I, _F),
            (accum, weight, out, tokens, top_k, width, eps),
        )

    def mxfp4_gemv(self, x, w, scale, out, k, n):
        self._call(
            "hipengine_nemochonk_mxfp4_gemv_bf16",
            (_V, _V, _V, _V, _I, _I),
            (x, w, scale, out, k, n),
        )

    def gemv_bf16_f32_multirow(self, x, weight, out, rows, k, n):
        self._call(
            "hipengine_nemochonk_gemv_bf16_f32_multirow",
            (_V, _V, _V, _I, _I, _I),
            (x, weight, out, rows, k, n),
        )

    def mxfp4_gemv_accum(self, x, w, scale, accum, weight, k, n):
        self._call(
            "hipengine_nemochonk_mxfp4_gemv_accum_f32",
            (_V, _V, _V, _V, _F, _I, _I),
            (x, w, scale, accum, weight, k, n),
        )


    # -- paged sparse MQA (KVLiveSpans block-table ABI) --------------------
    def _span_ptrs(self, spans: KVLiveSpans) -> tuple[int, int]:
        if not isinstance(spans, KVLiveSpans):
            raise TypeError("paged NemoChonk kernels require KVLiveSpans")
        if spans.base_offsets.dtype.value != "int32":
            raise ValueError("KVLiveSpans base_offsets must be int32")
        if spans.live_counts.dtype.value != "int64":
            raise ValueError("KVLiveSpans live_counts must be int64")
        if spans.base_offsets.numel <= 0 or spans.live_counts.numel != 1:
            raise ValueError("KVLiveSpans paged tables need a non-empty block table and one count")
        return int(spans.base_offsets.ptr), int(spans.live_counts.ptr)

    def set_live_count(self, spans: KVLiveSpans, value: int) -> None:
        _, live_counts = self._span_ptrs(spans)
        self._call(
            "hipengine_nemochonk_set_live_i64",
            (_V, _I64),
            (live_counts, int(value)),
        )

    def mqa_kv_append_paged(self, k, v, k_cache, v_cache, spans, start_pos, tokens, width,
                            block_shift, max_blocks):
        block_table, live_counts = self._span_ptrs(spans)
        self._call(
            "hipengine_nemochonk_mqa_kv_append_bf16_paged",
            (_V, _V, _V, _V, _V, _V, _I, _I, _I, _I, _I),
            (k, v, k_cache, v_cache, block_table, live_counts, start_pos, tokens, width,
             block_shift, max_blocks),
        )

    def mqa_kv_append_fp8_paged(self, k, v, k_cache, v_cache, k_scales, v_scales, spans,
                                start_pos, tokens, width, blocks, scale_floor,
                                block_shift, max_blocks):
        block_table, live_counts = self._span_ptrs(spans)
        self._call(
            "hipengine_nemochonk_mqa_kv_append_fp8_paged",
            (_V, _V, _V, _V, _V, _V, _V, _V, _I, _I, _I, _I, _F, _I, _I),
            (k, v, k_cache, v_cache, k_scales, v_scales, block_table, live_counts,
             start_pos, tokens, width, blocks, scale_floor, block_shift, max_blocks),
        )

    def indexer_k_append_paged(self, k, cache, spans, start_pos, tokens, width,
                               block_shift, max_blocks):
        block_table, live_counts = self._span_ptrs(spans)
        self._call(
            "hipengine_nemochonk_indexer_k_append_bf16_paged",
            (_V, _V, _V, _V, _I, _I, _I, _I, _I),
            (k, cache, block_table, live_counts, start_pos, tokens, width,
             block_shift, max_blocks),
        )

    def indexer_k_append_fp8_paged(self, k, cache, scales, spans, start_pos, tokens,
                                   width, amax_floor, block_shift, max_blocks):
        block_table, live_counts = self._span_ptrs(spans)
        self._call(
            "hipengine_nemochonk_indexer_k_append_fp8_paged",
            (_V, _V, _V, _V, _V, _I, _I, _I, _F, _I, _I),
            (k, cache, scales, block_table, live_counts, start_pos, tokens, width,
             amax_floor, block_shift, max_blocks),
        )

    def indexer_k_norm_append_fp8_paged(self, raw, norm_weight, norm_bias, cache, scales,
                                        spans, start_pos, tokens, width, eps, amax_floor,
                                        block_shift, max_blocks):
        block_table, live_counts = self._span_ptrs(spans)
        self._call(
            "hipengine_nemochonk_indexer_k_norm_append_fp8_paged",
            (_V, _V, _V, _V, _V, _V, _V, _I, _I, _I, _F, _F, _I, _I),
            (raw, norm_weight, norm_bias, cache, scales, block_table, live_counts,
             start_pos, tokens, width, eps, amax_floor, block_shift, max_blocks),
        )

    def indexer_score_paged(self, q, k_cache, weights, out, tokens, start_pos, n_heads,
                            head_dim, capacity, weights_scale, spans, block_shift,
                            max_blocks):
        block_table, live_counts = self._span_ptrs(spans)
        self._call(
            "hipengine_nemochonk_indexer_score_bf16_paged",
            (_V, _V, _V, _V, _I, _I, _I, _I, _I, _F, _V, _V, _I, _I),
            (q, k_cache, weights, out, tokens, start_pos, n_heads, head_dim, capacity,
             weights_scale, block_table, live_counts, block_shift, max_blocks),
        )

    def indexer_score_fp8_paged(self, q, k_cache, k_scales, weights, out, tokens, start_pos,
                                n_heads, head_dim, capacity, weights_scale, amax_floor,
                                spans, block_shift, max_blocks):
        block_table, live_counts = self._span_ptrs(spans)
        self._call(
            "hipengine_nemochonk_indexer_score_fp8_paged",
            (_V, _V, _V, _V, _V, _I, _I, _I, _I, _I, _F, _F, _V, _V, _I, _I),
            (q, k_cache, k_scales, weights, out, tokens, start_pos, n_heads, head_dim,
             capacity, weights_scale, amax_floor, block_table, live_counts,
             block_shift, max_blocks),
        )

    def mqa_flash_attention_paged(self, q, k_cache, v_cache, indices, out, tokens, start_pos,
                                  num_heads, head_dim, topk, scale, sparse, spans,
                                  block_shift, max_blocks):
        block_table, live_counts = self._span_ptrs(spans)
        self._call(
            "hipengine_nemochonk_mqa_flash_attention_bf16_paged",
            (_V, _V, _V, _V, _V, _I, _I, _I, _I, _I, _F, _I, _V, _V, _I, _I),
            (q, k_cache, v_cache, indices, out, tokens, start_pos, num_heads, head_dim,
             topk, scale, sparse, block_table, live_counts, block_shift, max_blocks),
        )

    def mqa_flash_attention_fp8_paged(self, q, k_cache, v_cache, k_scales, v_scales,
                                      indices, out, tokens, start_pos, num_heads,
                                      head_dim, topk, scale, sparse, spans,
                                      block_shift, max_blocks):
        block_table, live_counts = self._span_ptrs(spans)
        self._call(
            "hipengine_nemochonk_mqa_flash_attention_fp8_paged",
            (_V, _V, _V, _V, _V, _V, _V, _I, _I, _I, _I, _I, _F, _I, _V, _V, _I, _I),
            (q, k_cache, v_cache, k_scales, v_scales, indices, out, tokens, start_pos,
             num_heads, head_dim, topk, scale, sparse, block_table, live_counts,
             block_shift, max_blocks),
        )

    def decode_kv_fp8_paged(self, k_cache, v_cache, k_scales, v_scales, decoded,
                            spans, rows_limit, block_shift, max_blocks):
        block_table, live_counts = self._span_ptrs(spans)
        self._call(
            "hipengine_nemochonk_decode_kv_fp8_paged",
            (_V, _V, _V, _V, _V, _V, _V, _I, _I, _I),
            (k_cache, v_cache, k_scales, v_scales, decoded, block_table,
             live_counts, rows_limit, block_shift, max_blocks),
        )

    def mqa_wmma_attention_decoded_paged(self, q, decoded, indices, out, tokens,
                                         start_pos, num_heads, head_dim, topk,
                                         scale, sparse, spans):
        _, live_counts = self._span_ptrs(spans)
        self._call(
            "hipengine_nemochonk_mqa_wmma_attention_decoded_paged",
            (_V, _V, _V, _V, _I, _I, _I, _I, _I, _F, _I, _V),
            (q, decoded, indices, out, tokens, start_pos, num_heads, head_dim,
             topk, scale, sparse, live_counts),
        )

    def mqa_wmma_attention_fp8_paged(self, q, k_cache, v_cache, k_scales, v_scales,
                                     indices, out, tokens, start_pos, num_heads,
                                     head_dim, topk, scale, sparse, spans,
                                     block_shift, max_blocks):
        block_table, live_counts = self._span_ptrs(spans)
        self._call(
            "hipengine_nemochonk_mqa_wmma_attention_fp8_paged",
            (_V, _V, _V, _V, _V, _V, _V, _I, _I, _I, _I, _I, _F, _I, _V, _V, _I, _I),
            (q, k_cache, v_cache, k_scales, v_scales, indices, out, tokens,
             start_pos, num_heads, head_dim, topk, scale, sparse, block_table,
             live_counts, block_shift, max_blocks),
        )

    def mqa_dense_attention_paged(self, q, k_cache, v_cache, out, tokens, start_pos,
                                  num_heads, head_dim, scale, spans, block_shift,
                                  max_blocks):
        block_table, live_counts = self._span_ptrs(spans)
        self._call(
            "hipengine_nemochonk_mqa_dense_attention_bf16_paged",
            (_V, _V, _V, _V, _I, _I, _I, _I, _F, _V, _V, _I, _I),
            (q, k_cache, v_cache, out, tokens, start_pos, num_heads, head_dim, scale,
             block_table, live_counts, block_shift, max_blocks),
        )

    def mqa_dense_attention_fp8_paged(self, q, k_cache, v_cache, k_scales, v_scales,
                                      out, tokens, start_pos, num_heads, head_dim, scale,
                                      spans, block_shift, max_blocks):
        block_table, live_counts = self._span_ptrs(spans)
        self._call(
            "hipengine_nemochonk_mqa_dense_attention_fp8_paged",
            (_V, _V, _V, _V, _V, _V, _I, _I, _I, _I, _F, _V, _V, _I, _I),
            (q, k_cache, v_cache, k_scales, v_scales, out, tokens, start_pos, num_heads,
             head_dim, scale, block_table, live_counts, block_shift, max_blocks),
        )

    def mqa_sparse_attention_paged(self, q, k_cache, v_cache, indices, out, tokens,
                                   num_heads, head_dim, topk, scale, spans,
                                   block_shift, max_blocks):
        block_table, live_counts = self._span_ptrs(spans)
        self._call(
            "hipengine_nemochonk_mqa_sparse_attention_bf16_paged",
            (_V, _V, _V, _V, _V, _I, _I, _I, _I, _F, _V, _V, _I, _I),
            (q, k_cache, v_cache, indices, out, tokens, num_heads, head_dim, topk,
             scale, block_table, live_counts, block_shift, max_blocks),
        )

    def mqa_sparse_attention_fp8_paged(self, q, k_cache, v_cache, k_scales, v_scales,
                                       indices, out, tokens, num_heads, head_dim, topk,
                                       scale, spans, block_shift, max_blocks):
        block_table, live_counts = self._span_ptrs(spans)
        self._call(
            "hipengine_nemochonk_mqa_sparse_attention_fp8_paged",
            (_V, _V, _V, _V, _V, _V, _V, _I, _I, _I, _I, _F, _V, _V, _I, _I),
            (q, k_cache, v_cache, k_scales, v_scales, indices, out, tokens, num_heads,
             head_dim, topk, scale, block_table, live_counts, block_shift, max_blocks),
        )

    def lm_head_screen_pack(self, weight, codes, scales, radius, vocab, hidden):
        self._call(
            "hipengine_nemochonk_lm_head_screen_pack",
            (_V, _V, _V, _V, _I, _I),
            (weight, codes, scales, radius, vocab, hidden),
        )

    def lm_head_screen_argmax(
        self, x, weight, codes, scales, radius, coarse, seed_scores, seed_ids,
        cutoff, seed_best, survivors, out_ids, out_values, rows, hidden, vocab,
    ):
        self._call(
            "hipengine_nemochonk_lm_head_screen_argmax",
            (_V, _V, _V, _V, _V, _V, _V, _V, _V, _V, _V, _V, _V, _I, _I, _I),
            (
                x, weight, codes, scales, radius, coarse, seed_scores, seed_ids,
                cutoff, seed_best, survivors, out_ids, out_values, rows, hidden,
                vocab,
            ),
        )

__all__ = ["NemochonkGlue", "build_nemochonk_glue"]
