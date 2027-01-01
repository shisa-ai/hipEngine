"""Device-resident NemoChonk / Mistral Large 5 text runtime.

The trunk stays on device; overflow MXFP4 banks use mapped host RAM. Activations
are BF16 at the same boundaries as the NumPy reference. Projections use dense
BF16 GEMV/WMMA kernels; exact verification batches use the row-tile GEMV
reduction order so speculative decoding matches single-token decode bitwise.
Routed experts run through the MXFP4 GEMV/multirow glue kernels. The sparse
indexer and KV caches follow the checkpoint FP8 flags unless overridden.
"""

from __future__ import annotations

import ctypes
import logging
import mmap
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Iterator, Sequence

import numpy as np

from hipengine.runtime.nemochonk_residency import (
    KV_PAGE_SIZE, ExpertResidency, RuntimePlan, host_expert_budget, host_spill_fits,
    plan_runtime, pool_page_count,
)
from hipengine.core.device import Device
from hipengine.core.dtype import DType
from hipengine.core.failure import is_device_fault
from hipengine.core.hip import HipMemcpyKind, get_hip_runtime
from hipengine.core.tensor import Tensor
from hipengine.kernels.hip_gfx1100.linear.lm_head import (
    lm_head_argmax_stage1_blocks,
    w8a16_lm_head_argmax_rows_bf16,
)
from hipengine.kernels.hip_gfx1100.quant.w8a16_linear import (
    w8a16_linear_bf16_lowp_out,
    w8a16_prefill_wmma128_out_bf16,
    w8a16_prefill_wmma256x64_out_bf16,
    w8a16_rowtile16_out_bf16,
    w8a16_rowtile4_out_bf16,
    w8a16_rowtile8_out_bf16,
)
from hipengine.kernels.hip_gfx1100.linear.dense_gemv import (
    dense_gemv_bf16_f32_out,
    dense_gemv_bf16_f32_out_rowtile4,
    dense_gemv_bf16_f32_out_rowtile4_full,
    dense_gemv_bf16_f32_out_rowtile8_full,
    dense_gemv_out_bf16,
    dense_gemv_rowtile4_full_out_bf16,
    dense_gemv_rowtile8_out_bf16,
    dense_gemv_rowtile16_out_bf16,
    dense_gemv_rowtile_out_bf16,
    dense_prefill_bf16_wmma_bf16_out,
    dense_prefill_bf16_wmma256x64_out_bf16,
    dense_prefill_bf16_wmma_f32_out,
    dense_prefill_bf16_wmma_out_bf16,
    dense_prefill_bf16_wmma_out_bf16_m64,
)
from hipengine.kernels.hip_gfx1151.nemochonk import NemochonkGlue, build_nemochonk_glue
from hipengine.kernels.hip_gfx1151.nemochonk_lowp import (
    build_nemochonk_lowp,
    nemochonk_lowp_draft_argmax,
    nemochonk_lowp_gemv,
    nemochonk_lowp_prefill,
    nemochonk_pack_g32,
)
from hipengine.kernels.hip_gfx1151.nemochonk_expand import (
    build_nemochonk_expand,
    nemochonk_bf16_pack_input,
    nemochonk_bf16_tile_product_packed,
    nemochonk_bf16_tile_product_packed_act,
    nemochonk_lowp_expand,
)
from hipengine.kernels.hip_gfx1151.nemochonk_index import (
    build_nemochonk_index,
    INDEX_PANEL_BYTES,
    INDEX_PANEL_KEYS,
    nemochonk_index_pack_key_panels,
    nemochonk_index_pack_query_panels,
    nemochonk_index_panel_scores,
    nemochonk_index_topk,
)
from hipengine.kvcache.prompt_parts import CopiedArrays, SharedPages, StatePart
from hipengine.kvcache.spans import KVLiveSpans
from hipengine.loading.nemochonk import (
    NemochonkWeightError,
    bf16_bits_to_float32,
    float32_to_bf16_bits,
    plan_nemochonk_mtp_tensor_sources,
    plan_nemochonk_tensor_sources,
)
from hipengine.loading.safetensors import (
    TensorInfo,
    WeightIndex,
    _parse_safetensors_header_and_data_start,
)
from hipengine.models.nemochonk import (
    NemochonkCapabilityMiss,
    NemochonkSpec,
    map_nemochonk_weight_name,
)

if TYPE_CHECKING:
    from hipengine.generation.prompt_images import ImageRows


class NemochonkDeviceError(RuntimeError):
    pass


NEMO_SORTED_MOE_EXACT_CHUNK_ROWS = 16
NEMO_SORTED_MOE_WMMA_CHUNK_ROWS = 64
NEMO_SORTED_MOE_PANEL_CHUNK_ROWS = 128
NEMO_DEDUP_MOE_MAX_TOKENS = 8
# Largest prompt batch while experts are in host memory.
_OFFLOAD_PROMPT_TOKENS = 8192


def _stage_grouped_experts(weights, block, ws, glue, tokens, top_k, latent, hidden, clamp):
    """Run grouped routes beside the CPU, or oversized ones in cache-sized slices on the owning stream."""
    tier = weights.residency
    if tier.split_batch(block, ws, glue):
        w1, s1, w2, s2 = tier.pool
        glue.mxfp4_grouped_relu2(ws['routed_in'], w1, s1, ws['router_ids'], ws['grouped_hidden'],
                                tokens, top_k, latent, hidden, clamp)
        glue.mxfp4_grouped_accum(ws['grouped_hidden'], w2, s2, ws['router_ids'], ws['router_weights'],
                                ws['grouped_accum'], tokens, top_k, hidden, latent)
        tier.add_sums(ws['grouped_accum'], glue)
        return True
    if block not in tier.caches or glue.stream or tokens * top_k <= tier.limit:
        return False
    step = tier.limit // top_k
    if not step:
        return False
    for start in range(0, tokens, step):
        count = min(step, tokens - start)
        pair = start * top_k
        ids = ws['router_ids'] + pair * 4
        mid = ws['grouped_hidden'] + pair * hidden * 2
        # Promotion rewrites only this slice's IDs. Finish both projections
        # before the next promotion can evict any of their weights.
        w1, s1, w2, s2 = tier.banks(weights, block, ids, count * top_k, glue)
        glue.mxfp4_grouped_relu2(ws['routed_in'] + start * latent * 2, w1, s1, ids,
                                mid, count, top_k, latent, hidden, clamp)
        glue.mxfp4_grouped_accum(mid, w2, s2, ids, ws['router_weights'] + pair * 4,
                                ws['grouped_accum'] + pair * latent * 4,
                                count, top_k, hidden, latent)
    return True


def _run_mxfp4_dedup_small(
    glue: Any,
    ws: dict[str, int],
    bank_w1: int,
    bank_s1: int,
    bank_w2: int,
    bank_s2: int,
    tokens: int,
    top_k: int,
    latent: int,
    expert_hidden: int,
    clamp_scale: float,
) -> None:
    """Group small verification batches by expert and reuse decoded weights."""

    pairs = tokens * top_k
    glue.mxfp4_dedup_relu2(
        ws["routed_in"],
        bank_w1,
        bank_s1,
        ws["router_ids"],
        ws["pair_hidden"],
        pairs,
        top_k,
        latent,
        expert_hidden,
        clamp_scale,
    )
    glue.mxfp4_dedup_accum(
        ws["pair_hidden"],
        bank_w2,
        bank_s2,
        ws["router_ids"],
        ws["router_weights"],
        ws["pair_accum"],
        pairs,
        expert_hidden,
        latent,
    )


def _run_sorted_experts(runner, block, tokens, top_k, latent, expert_hidden) -> None:
    """Sort a large batch by expert and read each expert's weights once."""
    glue, ws, spec, weights = runner.glue, runner.ws, runner.spec, runner.weights
    exact, pairs = runner._exact_arithmetic, tokens * top_k
    glue.sort_pairs_by_expert(
        ws["router_ids"], ws["router_weights"], pairs, spec.num_experts, top_k,
        ws["expert_offsets"], ws["sorted_tokens"], ws["sorted_weights"], ws["sorted_orig"],
        ws["chunk_expert"], ws["chunk_start"], ws["chunk_rows"], ws["chunk_count"],
        NEMO_SORTED_MOE_EXACT_CHUNK_ROWS if exact else NEMO_SORTED_MOE_PANEL_CHUNK_ROWS,
    )
    max_chunks = max(
        1, spec.num_experts + (pairs + NEMO_SORTED_MOE_PANEL_CHUNK_ROWS - 1) // NEMO_SORTED_MOE_PANEL_CHUNK_ROWS
    )
    for (w1, s1, w2, s2), experts in weights.residency.sorted_banks(
            weights, block, ws, pairs, glue, exact=exact):
        chunks = experts, ws["chunk_start"], ws["chunk_rows"], ws["chunk_count"]
        if exact:
            glue.sorted_mxfp4_relu2(
                ws["routed_in"], w1, s1, ws["sorted_tokens"], *chunks,
                ws["pair_hidden"], latent, expert_hidden, spec.activation_clamp_scale,
            )
            glue.sorted_mxfp4_accum(
                ws["pair_hidden"], w2, s2, ws["sorted_orig"], ws["sorted_weights"], *chunks,
                ws["pair_accum"], expert_hidden, latent,
            )
        else:
            glue.sorted_mxfp4_panel_relu2(
                ws["routed_in"], w1, s1, ws["sorted_tokens"], *chunks, ws["moe_activation"],
                ws["pair_hidden"], latent, expert_hidden, pairs, max_chunks,
            )
            glue.sorted_mxfp4_panel_accum(
                ws["pair_hidden"], w2, s2, ws["sorted_orig"], ws["sorted_weights"], *chunks,
                ws["pair_accum"], expert_hidden, latent, pairs, max_chunks,
            )
    weights.residency.add_sums(ws["pair_accum"], glue)


def _target_batch_arrays(spec: NemochonkSpec, tokens: int) -> dict[str, int]:
    """Bytes of the arrays that the target needs for one batch and nothing reads after it."""
    hidden, latent, pairs = spec.hidden_size, spec.expert_latent_dim, tokens * spec.num_experts_per_tok
    gdp_out, gdp_conv = spec.gdp_output_dim, spec.gdp_conv_dim
    halves = {
        **dict.fromkeys(("embed", "normed", "shortcut_normed", "ffn_input", "update", "ffn_update",
                         "routed_update", "idx_q_input"), hidden),
        **dict.fromkeys(("streams_a", "streams_b"), hidden * spec.num_residual_streams),
        "gdp_in": gdp_conv + gdp_out,
        "gdp_conv": gdp_conv,
        **dict.fromkeys(("gdp_gate", "gdp_core", "gdp_gated"), gdp_out),
        "decay_beta": spec.gdp_v_heads + spec.gdp_v_heads * spec.gdp_num_householder,
        "qkv": spec.q_width + 2 * spec.kv_width,
        **dict.fromkeys(("q", "attn_out"), spec.q_width),
        **dict.fromkeys(("k", "v"), spec.kv_width),
        "ffn_hidden": max(spec.intermediate_size, spec.expert_hidden_dim * spec.num_shared_experts),
        **dict.fromkeys(("routed_in", "routed_latent", "routed_latent_norm"), latent),
        "idx_q": spec.index_n_heads * spec.index_head_dim,
        "idx_wk_weights": spec.index_head_dim + spec.index_n_heads,
        **dict.fromkeys(("idx_k_raw", "idx_k"), spec.index_head_dim),
        "idx_weights": spec.index_n_heads,
    }
    return {
        **{name: tokens * width * 2 for name, width in halves.items()},
        "router_logits": tokens * spec.num_experts * 4,
        "indices": tokens * spec.index_topk * 4,
        "pair_hidden": pairs * spec.expert_hidden_dim * 2,
        "pair_accum": pairs * latent * 4,
        # Chunks: one for each expert, and more for those with many rows.
        **dict.fromkeys(_PAIR_ARRAYS, (pairs + spec.num_experts) * 4),
    }


def _draft_batch_arrays(spec: NemochonkSpec, tokens: int) -> dict[str, int]:
    """The same for the draft head."""
    mtp, hidden, latent = spec.mtp, spec.hidden_size, spec.expert_latent_dim
    pairs = tokens * spec.num_experts_per_tok
    halves = {
        **dict.fromkeys(("embed", "norm_e", "norm_h", "target_hidden", "x", "normed", "attn_update", "residual",
                         "normed_ffn", "shortcut_normed", "routed_update", "shared_update", "ffn_out",
                         "idx_q_input"), hidden),
        "concat": 2 * hidden,
        "qkv": spec.q_width + 2 * spec.kv_width,
        **dict.fromkeys(("q", "attn_out"), spec.q_width),
        **dict.fromkeys(("k", "v"), spec.kv_width),
        "ffn_hidden": max(spec.intermediate_size, spec.expert_hidden_dim * spec.num_shared_experts),
        **dict.fromkeys(("routed_in", "routed_latent", "routed_latent_norm"), latent),
        "idx_q": mtp.dsa_n_heads * mtp.dsa_head_dim,
        "idx_wk_weights": mtp.dsa_head_dim + mtp.dsa_n_heads,
        **dict.fromkeys(("idx_k_raw", "idx_k"), mtp.dsa_head_dim),
        "idx_weights": mtp.dsa_n_heads,
    }
    return {
        **{name: tokens * width * 2 for name, width in halves.items()},
        "router_logits": tokens * spec.num_experts * 4,
        "indices": tokens * mtp.dsa_topk * 4,
        "pair_hidden": pairs * spec.expert_hidden_dim * 2,
        "pair_accum": pairs * latent * 4,
        # Chunks: one for each expert, and more for those with many rows.
        **dict.fromkeys(_PAIR_ARRAYS, (pairs + spec.num_experts) * 4),
    }


_PAIR_ARRAYS = (
    "router_ids", "router_weights", "sorted_tokens", "sorted_weights", "sorted_orig",
    "chunk_expert", "chunk_start", "chunk_rows", "chunk_pooled", "chunk_host",
)


def _allocate_batch_arrays(runner: Any, arrays: Callable[[NemochonkSpec, int], dict[str, int]]) -> None:
    """Add the arrays that a batch needs only while it runs to ``runner.ws``.

    If the expert pool lends memory, those of large batches lie in slots that
    hold experts at other times, and small batches have arrays of their own.
    """
    size, lent = runner.GROUPED_MAX_TOKENS, {}
    while size < runner.max_tokens:
        size = min(2 * size, runner.max_tokens)
        lent[size] = runner.weights.residency.lend(arrays(runner.spec, size))
    small = runner.max_tokens if None in lent.values() else min(runner.GROUPED_MAX_TOKENS, runner.max_tokens)
    own = {name: runner.allocator.alloc(max(1, size)) for name, size in arrays(runner.spec, small).items()}
    runner.ws.update(own)
    # Largest batch -> its arrays, and the slots of the pool that they take.
    runner._batch_arrays = {small: (own, 0)} if small == runner.max_tokens else {small: (own, 0), **lent}


def _select_batch_arrays(runner: Any, tokens: int) -> None:
    """Point ``runner.ws`` at the arrays for a batch of ``tokens``."""
    if len(runner._batch_arrays) > 1:
        arrays, slots = next(found for size, found in runner._batch_arrays.items() if tokens <= size)
        runner.weights.residency.reclaim(slots, runner.glue)
        runner.ws.update(arrays)


def _reduce_moe_output(
    glue: Any,
    ws: dict[str, int],
    accum_ptr: int,
    norm_weight_ptr: int,
    tokens: int,
    top_k: int,
    latent: int,
    eps: float,
) -> None:
    """Sum top-k routed accumulators and RMS-normalize the routed latent."""

    if latent <= 1024:
        glue.grouped_reduce_rms_norm(
            accum_ptr,
            norm_weight_ptr,
            ws["routed_latent_norm"],
            tokens,
            top_k,
            latent,
            eps,
        )
    else:
        glue.grouped_reduce(
            accum_ptr,
            ws["routed_latent"],
            tokens,
            top_k,
            latent,
        )
        glue.rms_norm(
            ws["routed_latent"],
            norm_weight_ptr,
            ws["routed_latent_norm"],
            tokens,
            latent,
            eps,
        )


def _w8_trunk_key(key: str) -> bool:
    if key in {"embed", "lm_head"}:
        return False
    leaf = key.rsplit(".", 1)[-1]
    if key.startswith("mtp."):
        return leaf in {
            "linear",
            "qkv",
            "o_proj",
            "idx_wq_b",
            "idx_wk_weights",
            "routed_down",
            "routed_up",
            "shared_w1",
            "shared_w2",
            "ffn_w1",
            "ffn_w2",
            "gate_w",
        }
    return leaf in {
        "gdp_in_proj",
        "gdp_o_proj",
        "gdp_decay_beta",
        "shared_w1",
        "shared_w2",
        "ffn_w1",
        "ffn_w2",
        "qkv",
        "attn_o_proj",
        "idx_wq_b",
        "idx_wk_weights",
        "routed_down",
        "routed_up",
        "gate_w",
    }


def _lowp_trunk_bits(key: str) -> int | None:
    """Return the packed G32 bit width for a production trunk projection."""

    leaf = key.rsplit(".", 1)[-1]
    if key.startswith("mtp."):
        if leaf in {
            "linear",
            "qkv",
            "o_proj",
            "idx_wq_b",
            "idx_wk_weights",
            "routed_down",
            "routed_up",
            "shared_w1",
            "shared_w2",
            "ffn_w1",
            "ffn_w2",
        }:
            return 4
        if leaf == "gate_w":
            return 8
        return None
    if leaf == "gdp_in_proj":
        return 4
    if leaf in {
        "gdp_o_proj",
        "gdp_decay_beta",
        "qkv",
        "attn_o_proj",
        "idx_wq_b",
        "idx_wk_weights",
    }:
        return 6
    if leaf in {
        "ffn_w1",
        "ffn_w2",
        "shared_w1",
        "shared_w2",
        "routed_down",
        "routed_up",
    }:
        return 5
    if leaf == "gate_w":
        return 8
    return None


def resolve_lowp_trunk_enabled() -> bool:
    """Resolve the NemoChonk packed-trunk rollback lever."""

    raw = os.environ.get("HIPENGINE_NEMOCHONK_LOWP_TRUNK", "on").strip().lower()
    if raw in {"1", "true", "yes", "on", "auto"}:
        return True
    if raw in {"0", "false", "no", "off", ""}:
        return False
    raise ValueError(
        "HIPENGINE_NEMOCHONK_LOWP_TRUNK must be 1/on/auto or 0/off; "
        f"got {raw!r}"
    )


def _write_image_rows(
    runner: NemochonkDeviceRunner | NemochonkMTPDeviceRunner, images: ImageRows, start_pos: int, tokens: int, *,
    row: int = 0,
) -> None:
    """Replace the embeddings of the image tokens among ``tokens`` positions, the first of them at ``row``."""

    from hipengine.core.memory import DeviceBuffer, copy_host_array_to_device
    from hipengine.loading.nemochonk import float32_to_bf16_bits

    width = runner.spec.hidden_size * 2
    for offset, rows in images.runs(start_pos, tokens):
        bits = float32_to_bf16_bits(np.ascontiguousarray(rows))
        copy_host_array_to_device(
            DeviceBuffer(runner.ws["embed"] + (row + offset) * width, bits.nbytes), bits, runtime=runner.runtime,
        )


def _memcpy_async_or_sync(
    runtime: Any,
    dst: int,
    src: int,
    nbytes: int,
    kind: HipMemcpyKind,
) -> None:
    """Enqueue a stream-ordered copy without stalling the host when supported."""

    if hasattr(runtime, "memcpy_async"):
        runtime.memcpy_async(dst, src, nbytes, kind, 0)
    else:
        runtime.memcpy(dst, src, nbytes, kind)


def _upload_token_ids(
    runtime: Any,
    dst: int,
    host_buf: np.ndarray,
    ids: np.ndarray,
) -> None:
    tokens = len(ids)
    host_buf[:tokens] = ids
    if tokens == 1:
        _memcpy_async_or_sync(
            runtime,
            dst,
            host_buf.ctypes.data,
            tokens * 4,
            HipMemcpyKind.HOST_TO_DEVICE,
        )
    else:
        runtime.memcpy(
            dst,
            host_buf.ctypes.data,
            tokens * 4,
            HipMemcpyKind.HOST_TO_DEVICE,
        )


def _gemm_bf16_w8(
    runtime: Any,
    x: int,
    qweight: int,
    qscale: int,
    out: int,
    rows: int,
    in_features: int,
    out_features: int,
) -> None:
    if rows == 1:
        w8a16_linear_bf16_lowp_out(
            x,
            qweight,
            qscale,
            out,
            1,
            in_features,
            out_features,
            threads=128,
            runtime=runtime,
        )
    elif rows <= 4:
        w8a16_rowtile4_out_bf16(
            x,
            qweight,
            qscale,
            out,
            rows,
            in_features,
            out_features,
            runtime=runtime,
        )
    elif rows <= 8:
        w8a16_rowtile8_out_bf16(
            x,
            qweight,
            qscale,
            out,
            rows,
            in_features,
            out_features,
            runtime=runtime,
        )
    else:
        w8a16_rowtile16_out_bf16(
            x,
            qweight,
            qscale,
            out,
            rows,
            in_features,
            out_features,
            runtime=runtime,
        )


def _gemm_bf16_rowtile4(
    runtime: Any,
    x: int,
    weight: int,
    out: int,
    rows: int,
    in_features: int,
    out_features: int,
) -> None:
    """Chunked four-row BF16 GEMV preserving single-token reduction order."""

    for offset in range(0, rows, 4):
        part = min(4, rows - offset)
        xo = x + offset * in_features * 2
        oo = out + offset * out_features * 2
        if part == 1:
            dense_gemv_out_bf16(
                xo, weight, oo, 1, in_features, out_features, runtime=runtime
            )
        elif part == 4 and in_features % 8 == 0:
            dense_gemv_rowtile4_full_out_bf16(
                xo, weight, oo, in_features, out_features, runtime=runtime
            )
        else:
            dense_gemv_rowtile_out_bf16(
                xo, weight, oo, part, in_features, out_features, runtime=runtime
            )


def _gemm_bf16_rowtile_small(
    runtime: Any,
    x: int,
    weight: int,
    out: int,
    rows: int,
    in_features: int,
    out_features: int,
) -> None:
    """2..24 row BF16 GEMV using the widest safe rowtile.

    The 8-row and 16-row kernels keep the per-row k traversal and reduction
    tree identical to the four-row tile, so short prefill rows stay bitwise
    compatible with the chunked path while reading weights fewer times.
    """

    def chunk(offset: int, count: int) -> None:
        if count <= 4:
            _gemm_bf16_rowtile4(
                runtime,
                x + offset * in_features * 2,
                weight,
                out + offset * out_features * 2,
                count,
                in_features,
                out_features,
            )
            return
        if count <= 8:
            dense_gemv_rowtile8_out_bf16(
                x + offset * in_features * 2,
                weight,
                out + offset * out_features * 2,
                count,
                in_features,
                out_features,
                runtime=runtime,
            )
            return
        dense_gemv_rowtile16_out_bf16(
            x + offset * in_features * 2,
            weight,
            out + offset * out_features * 2,
            16,
            in_features,
            out_features,
            runtime=runtime,
        )
        if count > 16:
            chunk(offset + 16, count - 16)

    if rows <= 8:
        chunk(0, rows)
        return
    if rows <= 15:
        dense_gemv_rowtile8_out_bf16(
            x,
            weight,
            out,
            8,
            in_features,
            out_features,
            runtime=runtime,
        )
        chunk(8, rows - 8)
        return
    chunk(0, rows)


def _prefill_wmma_uses_m64(rows: int, out_features: int) -> bool:
    """Select the 64-column WMMA tile when it gives more CU parallelism."""

    if out_features < 1024:
        return True
    return rows <= 128 and out_features < 8192


def _prefill_skinny_rows_use_rowtile(rows: int, out_features: int) -> bool:
    """Tiny output widths under-fill the WMMA grid at short prefill rows."""

    return out_features < 256 and rows <= 128


def _prefill_narrow_uses_w32(rows: int, out_features: int) -> bool:
    """Pick the 32x64 tile when a 128-row tile would under-fill the grid."""

    if out_features < 256:
        return True
    return rows <= 128 or (rows <= 512 and out_features <= 512)


def _prefill_w8_uses_256x64(rows: int, out_features: int) -> bool:
    """Pick the 256-row W8 tile when weight traffic outweighs barrier hiding."""

    if out_features >= 8192:
        return False
    if out_features <= 2048:
        return rows > 768
    return rows <= 768


def _prefill_w8_eligible(rows: int, out_features: int) -> bool:
    """W8 on-the-fly dequantization wins for wide or tall prefill shapes."""

    if out_features >= 8192:
        return True
    if out_features >= 1024:
        return out_features <= 2048
    return rows >= 1024 and out_features >= 640


def _prefill_bf16_uses_256x64(rows: int, out_features: int) -> bool:
    """Wide BF16 projections amortize weight reads with a 256-row tile."""

    return rows >= 256 and out_features >= 8192


def _small_rows_wmma_uses_m64(
    rows: int, in_features: int, out_features: int
) -> bool:
    """17..24 row prefill uses WMMA when its 64-row tile wins on short K."""

    return (
        rows >= 17
        and in_features <= 3072
        and 1024 <= out_features <= 4608
    )

class DeviceAllocator:
    """Track HIP allocations and release them together."""

    def __init__(self, runtime=None) -> None:
        self.runtime = runtime or get_hip_runtime()
        self._allocations: list[tuple[int, int]] = []

    def alloc(self, nbytes: int, *, zero: bool = False) -> int:
        if nbytes <= 0:
            return 0
        try:
            ptr = self.runtime.malloc(int(nbytes))
        except Exception as exc:  # pragma: no cover - driver error path
            raise NemochonkDeviceError(
                f"hipMalloc({nbytes} bytes) failed after {self.total_bytes} bytes allocated: {exc}"
            ) from exc
        self._allocations.append((ptr, int(nbytes)))
        if zero:
            self.runtime.memset(ptr, 0, int(nbytes))
        return ptr

    @property
    def total_bytes(self) -> int:
        return sum(size for _, size in self._allocations)

    def free(self, ptr: int) -> None:
        ptr = int(ptr)
        for index, (candidate, _size) in enumerate(self._allocations):
            if candidate == ptr:
                self.runtime.free(ptr)
                self._allocations.pop(index)
                return
        raise KeyError(f"pointer {ptr} is not owned by this allocator")

    def free_all(self) -> None:
        for ptr, _ in reversed(self._allocations):
            try:
                self.runtime.free(ptr)
            except Exception:
                pass
        self._allocations.clear()


@dataclass
class _ShardMapping:
    fd: int
    mapping: mmap.mmap
    header: dict[str, Any]
    data_start: int
    address: int


_PREAD_CHUNK_BYTES = 32 * 1024 * 1024
_PREAD_FN = None


def _pread_into(fd: int, dst_ptr: int, nbytes: int, offset: int) -> None:
    global _PREAD_FN
    if _PREAD_FN is None:
        libc = ctypes.CDLL(None, use_errno=True)
        fn = libc.pread
        fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_longlong]
        fn.restype = ctypes.c_ssize_t
        _PREAD_FN = fn
    done = 0
    while done < nbytes:
        read = int(_PREAD_FN(fd, dst_ptr + done, nbytes - done, offset + done))
        if read < 0:
            err = ctypes.get_errno()
            if err == 4:  # EINTR
                continue
            raise NemochonkDeviceError(
                f"pread({nbytes} bytes at {offset}) failed: {os.strerror(err)}"
            )
        if read == 0:
            raise NemochonkDeviceError(
                f"pread({nbytes} bytes at {offset}) reached end of shard"
            )
        done += read


class _ShardReader:
    """Read tensor payloads out of safetensors shards.

    Small and large uploads stream through a reusable pinned staging buffer
    with ``pread`` plus one H2D copy per chunk.  Copying directly from a
    file-backed mmap was much slower on the validated host and left the page
    cache cold for the W8 quantization pass.
    """

    def __init__(self) -> None:
        self._shards: dict[Path, _ShardMapping] = {}
        self._staging_buffers: list[int] = []
        self._staging_owners: list[object | None] = []
        self._staging_pending: list[bool] = []
        self._staging_slot = 0
        self._staging_size = 0
        self._staging_runtime = None
        self._staging_pinned = False
        self._staging_async = False

    def _shard(self, path: Path) -> _ShardMapping:
        cached = self._shards.get(path)
        if cached is not None:
            return cached
        header, data_start = _parse_safetensors_header_and_data_start(path)
        fd = os.open(path, os.O_RDONLY)
        mapping = mmap.mmap(fd, 0, access=mmap.ACCESS_COPY)
        address = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
        entry = _ShardMapping(fd=fd, mapping=mapping, header=header, data_start=data_start, address=address)
        self._shards[path] = entry
        return entry

    def _locate(self, info: TensorInfo) -> tuple[_ShardMapping, int, int]:
        shard = self._shard(info.shard_path)
        meta = shard.header.get(info.name)
        if meta is None:
            raise NemochonkDeviceError(f"tensor {info.name!r} missing from {info.shard_path}")
        offsets = meta.get("data_offsets")
        if not isinstance(offsets, list) or len(offsets) != 2:
            raise NemochonkDeviceError(f"tensor {info.name!r} has invalid data_offsets")
        begin = shard.data_start + int(offsets[0])
        end = shard.data_start + int(offsets[1])
        if end < begin:
            raise NemochonkDeviceError(f"tensor {info.name!r} has negative byte range")
        return shard, begin, end - begin

    def _ensure_staging(self, runtime) -> list[int]:
        if self._staging_buffers and self._staging_runtime is runtime:
            return self._staging_buffers
        self._release_staging()
        size = _PREAD_CHUNK_BYTES
        can_async = callable(getattr(runtime, "memcpy_async", None)) and callable(
            getattr(runtime, "stream_synchronize", None)
        )
        slots = 2 if can_async else 1
        host_malloc = getattr(runtime, "host_malloc", None)
        buffers: list[int] = []
        owners: list[object | None] = []
        pinned = callable(host_malloc)
        for _ in range(slots):
            ptr = 0
            if pinned:
                try:
                    ptr = int(host_malloc(size))
                except Exception:
                    ptr = 0
                if not ptr:
                    pinned = False
            if ptr:
                buffers.append(ptr)
                owners.append(None)
            else:
                owner = ctypes.create_string_buffer(size)
                buffers.append(ctypes.addressof(owner))
                owners.append(owner)
        self._staging_buffers = buffers
        self._staging_owners = owners
        self._staging_pending = [False] * slots
        self._staging_slot = 0
        self._staging_size = size
        self._staging_runtime = runtime
        self._staging_pinned = pinned
        self._staging_async = can_async
        return buffers

    def _wait_staging(self) -> None:
        if (
            self._staging_async
            and self._staging_runtime is not None
            and any(self._staging_pending)
        ):
            self._staging_runtime.stream_synchronize(0)
            self._staging_pending = [False] * len(self._staging_pending)

    def _release_staging(self) -> None:
        try:
            self._wait_staging()
        except Exception:
            pass
        if self._staging_pinned and self._staging_runtime is not None:
            for ptr in self._staging_buffers:
                try:
                    self._staging_runtime.host_free(ptr)
                except Exception:
                    pass
        self._staging_buffers = []
        self._staging_owners = []
        self._staging_pending = []
        self._staging_slot = 0
        self._staging_size = 0
        self._staging_runtime = None
        self._staging_pinned = False
        self._staging_async = False

    def copy_to_device(self, info: TensorInfo, dst_ptr: int, dst_offset: int, runtime) -> int:
        shard, begin, nbytes = self._locate(info)
        if nbytes <= 0:
            return 0
        buffers = self._ensure_staging(runtime)
        chunk_size = self._staging_size
        done = 0
        while done < nbytes:
            count = min(chunk_size, nbytes - done)
            if self._staging_async:
                slot = self._staging_slot
                if self._staging_pending[slot]:
                    runtime.stream_synchronize(0)
                    self._staging_pending = [False] * len(self._staging_pending)
                staging = buffers[slot]
                _pread_into(shard.fd, staging, count, begin + done)
                runtime.memcpy_async(
                    dst_ptr + int(dst_offset) + done,
                    staging,
                    count,
                    HipMemcpyKind.HOST_TO_DEVICE,
                    0,
                )
                self._staging_pending[slot] = True
                self._staging_slot = 1 - slot
            else:
                staging = buffers[0]
                _pread_into(shard.fd, staging, count, begin + done)
                runtime.memcpy(
                    dst_ptr + int(dst_offset) + done,
                    staging,
                    count,
                    HipMemcpyKind.HOST_TO_DEVICE,
                )
            done += count
        return nbytes

    def read_bytes(self, info: TensorInfo) -> bytes:
        shard, begin, nbytes = self._locate(info)
        return ctypes.string_at(shard.address + begin, nbytes)

    def read_chunk(self, info: TensorInfo, offset: int, nbytes: int) -> bytes:
        shard, begin, total = self._locate(info)
        if offset < 0 or nbytes < 0 or offset + nbytes > total:
            raise NemochonkDeviceError(
                f"tensor {info.name!r} chunk [{offset}, {offset + nbytes}) "
                f"outside {total} bytes"
            )
        return ctypes.string_at(shard.address + begin + offset, nbytes)

    def close(self) -> None:
        self._release_staging()
        for shard in self._shards.values():
            try:
                shard.mapping.close()
            finally:
                os.close(shard.fd)
        self._shards.clear()


def _tensor_shape(info: TensorInfo) -> tuple[int, ...]:
    return tuple(int(dim) for dim in info.shape)


class NemochonkDeviceWeights:
    """Uploaded trunk weights, packed projection matrices, and MXFP4 banks."""

    def __init__(
        self,
        spec: NemochonkSpec,
        index: WeightIndex,
        *,
        target_arch: str = "gfx1151",
        runtime=None,
        allocator: DeviceAllocator | None = None,
        progress: bool = False,
        use_w8_trunk: bool = False,
        use_lowp_trunk: bool = False,
        context_length: int | None = None,
        state_slots: int = 1,
        kv_pool_bytes: int = 4 << 30,
        prefix_contexts: int = 0,
    ) -> None:
        self.runtime_plan: RuntimePlan | None = None
        self._context_length = context_length
        self._state_slots = state_slots
        self._kv_pool_bytes = kv_pool_bytes
        self._prefix_contexts = prefix_contexts
        self.spec = spec
        self.index = index
        self.target_arch = target_arch
        self.runtime = runtime or get_hip_runtime()
        self.allocator = allocator or DeviceAllocator(self.runtime)
        self.residency = ExpertResidency(self.runtime)
        self.ptrs: dict[str, int] = {}
        self.sizes: dict[str, int] = {}
        self.host_f32: dict[str, np.ndarray] = {}
        self._reader = _ShardReader()
        self._lm_head_info: TensorInfo | None = None
        self._w8_lm_head: tuple[int, int] | None = None
        self._lowp_lm_head: tuple[int, int, int] | None = None
        self.use_w8_trunk = bool(use_w8_trunk)
        self.use_lowp_trunk = bool(use_lowp_trunk)
        self._w8_by_bf16_ptr: dict[int, tuple[int, int]] = {}
        self._lowp_by_bf16_ptr: dict[int, tuple[int, int, int]] = {}
        self.w8_lm_head_seconds = 0.0
        self.lowp_lm_head_seconds = 0.0
        self.w8_trunk_seconds = 0.0
        self.lowp_trunk_seconds = 0.0
        self._quant_pool: ThreadPoolExecutor | None = None
        self._quant_workers = min(16, os.cpu_count() or 1)
        self._progress = progress
        self.load_seconds = 0.0
        self._reclaim_lock = threading.Lock()
        self._reclaimer = None
        try:
            self._load()
        except BaseException:
            self.free()
            raise

    def ptr(self, key: str) -> int:
        try:
            return self.ptrs[key]
        except KeyError as exc:
            raise KeyError(f"NemoChonk device weight {key!r} is not loaded") from exc

    def _alloc(self, key: str, nbytes: int, *, zero: bool = False) -> int:
        ptr = self.allocator.alloc(nbytes, zero=zero)
        self.ptrs[key] = ptr
        self.sizes[key] = int(nbytes)
        return ptr

    def _load(self) -> None:
        started = time.perf_counter()
        spec = self.spec
        index = self.index
        sources = plan_nemochonk_tensor_sources(index, spec)
        info: dict[str, TensorInfo] = {}
        for source in sources:
            if ".mlp.experts." in source.runtime_name:
                continue
            info[source.runtime_name] = source.info
        mtp_sources = plan_nemochonk_mtp_tensor_sources(index, spec)
        for source in mtp_sources:
            if ".mlp.experts." in source.runtime_name:
                continue
            info[source.runtime_name] = source.info
        self._lm_head_info = info["lm_head.weight"]

        # Small F32 tensors.
        def upload_f32(canonical: str, key: str | None = None) -> None:
            source = info[canonical]
            raw = self._reader.read_bytes(source)
            if source.dtype == "BF16":
                values = bf16_bits_to_float32(np.frombuffer(raw, dtype=np.uint16))
            elif source.dtype == "F32":
                values = np.frombuffer(raw, dtype=np.float32).copy()
            elif source.dtype == "F16":
                values = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
            else:
                raise NemochonkDeviceError(f"unsupported dtype {source.dtype} for {canonical}")
            values = np.ascontiguousarray(values, dtype=np.float32)
            if "router_bias" in canonical:
                self.host_f32[key or canonical] = values.copy()
            ptr = self._alloc(key or canonical, values.nbytes)
            self.runtime.memcpy(
                ptr,
                values.ctypes.data,
                values.nbytes,
                HipMemcpyKind.HOST_TO_DEVICE,
            )

        # Direct BF16 tensors.
        def upload_bf16(canonical: str, key: str | None = None) -> int:
            source = info[canonical]
            shape = _tensor_shape(source)
            nbytes = int(np.prod(shape)) * 2
            if source.dtype != "BF16":
                raise NemochonkDeviceError(
                    f"{canonical} expected BF16, checkpoint has {source.dtype}"
                )
            name = key or canonical
            if len(shape) == 2 and self._packed_only(name, [(source, 0)], shape[1], shape[0]):
                self._maybe_quantize_bf16(name, [(source, 0)], shape[1], shape[0])
                return self.ptrs[name]
            ptr = self._alloc(name, nbytes)
            self._reader.copy_to_device(source, ptr, 0, self.runtime)
            if len(shape) == 2:
                self._maybe_quantize_bf16(name, [(source, 0)], shape[1], shape[0])
            return ptr

        # Packed BF16 matrices built by copying rows from multiple sources.
        def upload_packed(
            key: str,
            sources: Sequence[tuple[TensorInfo, int]],
            cols: int,
            rows: int,
        ) -> int:
            packed_only = self._packed_only(key, sources, cols, rows)
            ptr = 0 if packed_only else self._alloc(key, rows * cols * 2)
            for source, row_offset in sources:
                shape = _tensor_shape(source)
                if len(shape) != 2 or shape[1] != cols:
                    raise NemochonkDeviceError(
                        f"packed source {source.name} has shape {shape}, expected (*, {cols})"
                    )
                if source.dtype != "BF16":
                    raise NemochonkDeviceError(
                        f"packed source {source.name} expected BF16, got {source.dtype}"
                    )
                if not packed_only:
                    self._reader.copy_to_device(
                        source, ptr, row_offset * cols * 2, self.runtime
                    )
            self._maybe_quantize_bf16(key, sources, cols, rows)
            return self.ptrs[key]

        upload_bf16("lm_head.weight", "lm_head")
        upload_f32("model.norm.weight", "final_norm")
        upload_f32("model.wide_residual_readout.read_logit", "final_read")

        # Raw expert tensor map.
        expert_entries: dict[int, dict[str, dict[int, dict[str, TensorInfo]]]] = {}
        for raw_name, tensor_info in index.tensors.items():
            if not raw_name.startswith("layers."):
                continue
            parts = raw_name.split(".")
            if len(parts) < 6 or parts[2] != "experts" or not parts[3].isdigit():
                continue
            sublayer = int(parts[1])
            if sublayer >= len(spec.sublayer_blocks):
                continue
            block = spec.sublayer_blocks[sublayer]
            expert = int(parts[3])
            rest = ".".join(parts[4:])
            if rest not in ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale"):
                continue
            projection, part = rest.split(".", 1)
            expert_entries.setdefault(block, {}).setdefault(projection, {}).setdefault(
                expert, {}
            )[part] = tensor_info

        streams = spec.num_residual_streams
        for block in spec.blocks:
            b = block.index
            prefix = f"model.layers.{b}"
            upload_f32(f"{prefix}.input_layernorm.weight", f"b{b}.input_norm")
            for leaf, short in (
                ("read_logit", "attn_read"),
                ("write_logit", "attn_write"),
                ("retention_logit", "attn_ret"),
            ):
                upload_f32(f"{prefix}.attention_wide_residual.{leaf}", f"b{b}.{short}")
            if block.is_gdp:
                attn = f"{prefix}.self_attn"
                q_dim = spec.gdp_q_dim
                k_dim = spec.gdp_k_dim
                v_dim = spec.gdp_v_dim
                out_dim = spec.gdp_output_dim
                rows = q_dim + k_dim + v_dim + out_dim
                upload_packed(
                    f"b{b}.gdp_in_proj",
                    [
                        (info[f"{attn}.wq.weight"], 0),
                        (info[f"{attn}.wk.weight"], q_dim),
                        (info[f"{attn}.wv.weight"], q_dim + k_dim),
                        (info[f"{attn}.wo_gate.weight"], q_dim + k_dim + v_dim),
                    ],
                    spec.hidden_size,
                    rows,
                )
                upload_packed(
                    f"b{b}.gdp_conv_w",
                    [
                        (info[f"{attn}.q_conv1d.weight"], 0),
                        (info[f"{attn}.k_conv1d.weight"], q_dim),
                        (info[f"{attn}.v_conv1d.weight"], q_dim + k_dim),
                    ],
                    spec.gdp_conv_kernel,
                    spec.gdp_conv_dim,
                )
                upload_packed(
                    f"b{b}.gdp_decay_beta",
                    [
                        (info[f"{attn}.w_decay.weight"], 0),
                        (info[f"{attn}.w_beta.weight"], spec.gdp_v_heads),
                    ],
                    spec.hidden_size,
                    spec.gdp_v_heads + spec.gdp_v_heads * spec.gdp_num_householder,
                )
                upload_bf16(f"{attn}.o_proj.weight", f"b{b}.gdp_o_proj")
                upload_f32(f"{attn}.o_norm.weight", f"b{b}.gdp_o_norm")
                upload_f32(f"{attn}.A_log", f"b{b}.gdp_a_log")
                upload_f32(f"{attn}.dt_bias", f"b{b}.gdp_dt_bias")
            else:
                attn = f"{prefix}.self_attn"
                q_width = spec.q_width
                kv_width = spec.kv_width
                upload_packed(
                    f"b{b}.qkv",
                    [
                        (info[f"{attn}.wq.weight"], 0),
                        (info[f"{attn}.wk.weight"], q_width),
                        (info[f"{attn}.wv.weight"], q_width + kv_width),
                    ],
                    spec.hidden_size,
                    q_width + 2 * kv_width,
                )
                upload_bf16(f"{attn}.o_proj.weight", f"b{b}.attn_o_proj")
                if block.has_indexer:
                    indexer = f"{attn}.indexer"
                    upload_f32(f"{indexer}.q_input_norm.weight", f"b{b}.idx_q_norm_w")
                    upload_f32(f"{indexer}.q_input_norm.bias", f"b{b}.idx_q_norm_b")
                    upload_bf16(f"{indexer}.wq_b.weight", f"b{b}.idx_wq_b")
                    upload_packed(
                        f"b{b}.idx_wk_weights",
                        [
                            (info[f"{indexer}.wk.weight"], 0),
                            (info[f"{indexer}.weights_proj.weight"], spec.index_head_dim),
                        ],
                        spec.hidden_size,
                        spec.index_head_dim + spec.index_n_heads,
                    )
                    upload_f32(f"{indexer}.k_norm.weight", f"b{b}.idx_k_norm_w")
                    upload_f32(f"{indexer}.k_norm.bias", f"b{b}.idx_k_norm_b")
            if block.has_ffn:
                upload_f32(f"{prefix}.post_attention_layernorm.weight", f"b{b}.post_norm")
                for leaf, short in (
                    ("read_logit", "ffn_read"),
                    ("write_logit", "ffn_write"),
                    ("retention_logit", "ffn_ret"),
                ):
                    upload_f32(f"{prefix}.ffn_wide_residual.{leaf}", f"b{b}.{short}")
                if block.ffn == "dense":
                    upload_bf16(f"{prefix}.mlp.w1.weight", f"b{b}.ffn_w1")
                    upload_bf16(f"{prefix}.mlp.w2.weight", f"b{b}.ffn_w2")
                else:
                    mlp = f"{prefix}.mlp"
                    upload_f32(f"{mlp}.shortcut_norm.weight", f"b{b}.shortcut_norm")
                    upload_f32(
                        f"{mlp}.shortcut_wide_residual.read_logit", f"b{b}.shortcut_read"
                    )
                    upload_bf16(f"{mlp}.gate.weight", f"b{b}.gate_w")
                    upload_f32(f"{mlp}.router_biases", f"b{b}.router_bias")
                    upload_bf16(
                        f"{mlp}.routed_expert_down_proj.weight", f"b{b}.routed_down"
                    )
                    upload_f32(f"{mlp}.routed_expert_norm.weight", f"b{b}.routed_norm")
                    upload_bf16(f"{mlp}.routed_expert_up_proj.weight", f"b{b}.routed_up")
                    upload_bf16(f"{mlp}.shared_experts.w1.weight", f"b{b}.shared_w1")
                    upload_bf16(f"{mlp}.shared_experts.w2.weight", f"b{b}.shared_w2")

        if spec.mtp is not None:
            mtp = spec.mtp
            if mtp.n_layers != 1:
                raise NemochonkDeviceError(
                    f"MTP n_layers={mtp.n_layers} is not implemented"
                )
            mtp_expert_entries: dict[str, dict[int, dict[str, TensorInfo]]] = {}
            for raw_name, tensor_info in index.tensors.items():
                if not raw_name.startswith("mtp_layers."):
                    continue
                parts = raw_name.split(".")
                if len(parts) < 6 or parts[2] != "experts" or not parts[3].isdigit():
                    continue
                rest = ".".join(parts[4:])
                if rest not in ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale"):
                    continue
                projection, part = rest.split(".", 1)
                mtp_expert_entries.setdefault(projection, {}).setdefault(
                    int(parts[3]), {}
                )[part] = tensor_info
            upload_bf16("mtp.linear.weight", "mtp.linear")
            upload_f32("mtp.norm_e.weight", "mtp.norm_e")
            upload_f32("mtp.norm_h.weight", "mtp.norm_h")
            upload_f32("mtp.norm.weight", "mtp.norm")
            mp = "mtp.layers.0"
            upload_f32(f"{mp}.input_layernorm.weight", "mtp.attn_norm")
            upload_f32(f"{mp}.post_attention_layernorm.weight", "mtp.ffn_norm")
            attn = f"{mp}.self_attn"
            upload_packed(
                "mtp.qkv",
                [
                    (info[f"{attn}.wq.weight"], 0),
                    (info[f"{attn}.wk.weight"], spec.q_width),
                    (info[f"{attn}.wv.weight"], spec.q_width + spec.kv_width),
                ],
                spec.hidden_size,
                spec.q_width + 2 * spec.kv_width,
            )
            upload_bf16(f"{attn}.o_proj.weight", "mtp.o_proj")
            indexer = f"{attn}.indexer"
            upload_f32(f"{indexer}.q_input_norm.weight", "mtp.idx_q_norm_w")
            upload_f32(f"{indexer}.q_input_norm.bias", "mtp.idx_q_norm_b")
            upload_bf16(f"{indexer}.wq_b.weight", "mtp.idx_wq_b")
            upload_packed(
                "mtp.idx_wk_weights",
                [
                    (info[f"{indexer}.wk.weight"], 0),
                    (info[f"{indexer}.weights_proj.weight"], mtp.dsa_head_dim),
                ],
                spec.hidden_size,
                mtp.dsa_head_dim + mtp.dsa_n_heads,
            )
            upload_f32(f"{indexer}.k_norm.weight", "mtp.idx_k_norm_w")
            upload_f32(f"{indexer}.k_norm.bias", "mtp.idx_k_norm_b")
            mlp = f"{mp}.mlp"
            if mtp.is_moe:
                if mtp.shortcut_moe:
                    upload_f32(f"{mlp}.shortcut_norm.weight", "mtp.shortcut_norm")
                upload_bf16(f"{mlp}.gate.weight", "mtp.gate_w")
                upload_f32(f"{mlp}.router_biases", "mtp.router_bias")
                upload_bf16(f"{mlp}.routed_expert_down_proj.weight", "mtp.routed_down")
                upload_f32(f"{mlp}.routed_expert_norm.weight", "mtp.routed_norm")
                upload_bf16(f"{mlp}.routed_expert_up_proj.weight", "mtp.routed_up")
                upload_bf16(f"{mlp}.shared_experts.w1.weight", "mtp.shared_w1")
                upload_bf16(f"{mlp}.shared_experts.w2.weight", "mtp.shared_w2")
                self._upload_expert_banks("mtp", mtp_expert_entries, "MTP")
            else:
                upload_bf16(f"{mlp}.w1.weight", "mtp.ffn_w1")
                upload_bf16(f"{mlp}.w2.weight", "mtp.ffn_w2")
        blocks = [block.index for block in spec.blocks if block.ffn == "moe"]
        embed = info["model.embed_tokens.weight"]
        embed_bytes = int(np.prod(_tensor_shape(embed))) * 2
        embed_mapped = False
        if blocks:
            # Two 4-bit projections with one byte of scale per 32 elements.
            bank = spec.num_experts * spec.expert_hidden_dim * spec.expert_latent_dim * 17 // 16
            free, _ = self.runtime.mem_get_info()
            reserve = max(2 * bank, 11 << 29)
            if self._context_length is not None:
                self.runtime_plan = _plan_resident_state(
                    spec, context=self._context_length, slots=self._state_slots,
                    pool_bytes=self._kv_pool_bytes, prefix_contexts=self._prefix_contexts,
                    bank_bytes=bank, spare=free - len(blocks) * bank - embed_bytes,
                )
                reserve = self.runtime_plan.reserve
            # A prompt token reads one embedding row, so when the experts and the
            # table do not both fit, the table is the cheaper one to keep in RAM.
            embed_mapped = free - reserve < len(blocks) * bank + embed_bytes
            context = self._context_length or _OFFLOAD_PROMPT_TOKENS
            rows = min(context, _OFFLOAD_PROMPT_TOKENS)
            grouped = NemochonkDeviceRunner.GROUPED_MAX_TOKENS
            batches = []
            if rows > grouped:
                batches.append(_target_batch_arrays(spec, rows))
                if spec.mtp is not None:
                    batches.append(_draft_batch_arrays(spec, min(context, NemochonkMTPDeviceRunner.MAX_PREFILL_TOKENS)))
            self.residency.plan(
                blocks, bank_bytes=bank, budget=free - reserve, batches=batches,
                saved=sum(batches[0].values()) - sum(_target_batch_arrays(spec, grouped).values()) if batches else 0,
                experts=spec.num_experts, top_k=spec.num_experts_per_tok,
                host_budget=None if (host := host_expert_budget()) is None else host - embed_bytes,
            )
            for b in blocks:
                self._upload_expert_banks(
                    f"b{b}", expert_entries.get(b, {}), f"block {b}", mapped=b in self.residency.cold
                )
            self.residency.enable(self)
            logging.getLogger('hipengine.residency').info(
                'NemoChonk: %d/%d expert banks on host (%.2f GiB), embedding=%s, '
                '%d GPU expert slots (%.2f GiB, %d of them lent to prompts), runtime reserve=%.2f GiB',
                len(self.residency.cold), len(blocks), len(self.residency.cold) * bank / 2**30,
                'host' if embed_mapped else 'GPU', self.residency.slots,
                self.residency.slots * bank / spec.num_experts / 2**30, self.residency.lent, reserve / 2**30,
            )
        if embed.dtype != "BF16":
            raise NemochonkDeviceError(f"{embed.name} expected BF16, checkpoint has {embed.dtype}")
        if embed_mapped:
            self.ptrs["embed"] = self.residency.mapped(embed_bytes)
            self.sizes["embed"] = embed_bytes
        else:
            self._alloc("embed", embed_bytes)
        self._reader.copy_to_device(embed, self.ptrs["embed"], 0, self.runtime)
        self._reader.close()
        self._register_reclaimer()
        self.load_seconds = time.perf_counter() - started

    def _register_reclaimer(self) -> None:
        """Let later allocations spill a hot expert bank when memory runs out."""
        if self._reclaimer is not None or self.residency.next_hot_block() is None:
            return
        reclaimers = getattr(self.runtime, "reclaimers", None)
        if reclaimers is None:
            return
        self._reclaimer = self._reclaim_expert_bank
        reclaimers.append(self._reclaimer)

    def _unregister_reclaimer(self) -> None:
        if self._reclaimer is None:
            return
        reclaimers = getattr(self.runtime, "reclaimers", ())
        try:
            reclaimers.remove(self._reclaimer)
        except ValueError:
            pass
        self._reclaimer = None

    def _reclaim_expert_bank(self) -> bool:
        """Move one device-resident expert bank to mapped host memory.

        Called by the HIP allocator when an allocation runs out of device
        memory, so vision and draft workspace can reclaim an expert bank on
        demand instead of reserving that room for every model.
        """
        with self._reclaim_lock:
            block = self.residency.next_hot_block()
            if block is None:
                return False
            prefix = f"b{block}.expert_"
            bank = sum(int(self.sizes.get(prefix + key, 0) or 0)
                       for key in ("w1", "w1_scale", "w2", "w2_scale"))
            if not host_spill_fits(bank):
                return False
            if not self.residency.demote(self, block):
                return False
            logging.getLogger("hipengine.residency").info(
                "NemoChonk: moved expert bank %d to host memory on demand "
                "(%.2f GiB, %d GPU banks remain)",
                block, bank / 2**30, self.residency.hot_block_count,
            )
            return True

    def _upload_expert_banks(
        self,
        key_prefix: str,
        entries: dict[str, dict[int, dict[str, TensorInfo]]],
        label: str,
        *,
        mapped: bool = False,
    ) -> None:
        spec = self.spec
        count = spec.num_experts
        layouts: dict[
            str, tuple[int, int, int, int, int, int, int, dict[int, dict[str, TensorInfo]]]
        ] = {}
        for projection, rows, cols in (
            ("w1", spec.expert_hidden_dim, spec.expert_latent_dim // 2),
            ("w2", spec.expert_latent_dim, spec.expert_hidden_dim // 2),
        ):
            per_expert = entries.get(projection)
            if per_expert is None or len(per_expert) != count:
                raise NemochonkDeviceError(
                    f"{label} {projection}: expected {count} experts, "
                    f"found {0 if per_expert is None else len(per_expert)}"
                )
            weight_bytes = rows * cols
            scale_cols = cols // 16
            scale_bytes = rows * scale_cols
            weight_ptr = self._alloc(
                f"{key_prefix}.expert_{projection}", count * weight_bytes
            )
            scale_ptr = self._alloc(
                f"{key_prefix}.expert_{projection}_scale", count * scale_bytes
            )
            layouts[projection] = (
                rows,
                cols,
                weight_bytes,
                scale_cols,
                scale_bytes,
                weight_ptr,
                scale_ptr,
                per_expert,
            )
        # The checkpoint stores each expert's w1 weight/scale then w2
        # weight/scale.  Upload in that file order so the shard reads stay
        # sequential instead of making a second strided pass over w2.
        for expert in range(count):
            for projection in ("w1", "w2"):
                (
                    rows,
                    cols,
                    weight_bytes,
                    scale_cols,
                    scale_bytes,
                    weight_ptr,
                    scale_ptr,
                    per_expert,
                ) = layouts[projection]
                parts = per_expert.get(expert)
                if parts is None or "weight" not in parts or "weight_scale" not in parts:
                    raise NemochonkDeviceError(
                        f"{label} {projection} expert {expert} is incomplete"
                    )
                weight_info = parts["weight"]
                scale_info = parts["weight_scale"]
                if _tensor_shape(weight_info) != (rows, cols):
                    raise NemochonkDeviceError(
                        f"{label} {projection} expert {expert} weight shape "
                        f"{_tensor_shape(weight_info)} != {(rows, cols)}"
                    )
                if _tensor_shape(scale_info) != (rows, scale_cols):
                    raise NemochonkDeviceError(
                        f"{label} {projection} expert {expert} scale shape "
                        f"{_tensor_shape(scale_info)} != {(rows, scale_cols)}"
                    )
                self._reader.copy_to_device(
                    weight_info, weight_ptr, expert * weight_bytes, self.runtime
                )
                self._reader.copy_to_device(
                    scale_info, scale_ptr, expert * scale_bytes, self.runtime
                )
        # W1 and W2 are consumed by strip-major panel/decode/exact kernels;
        # repack each bank once at load so every K strip is read as one
        # coalesced 16B block per output row.  Peak extra memory is one
        # projection's bank; the row-major allocation is released immediately
        # after the repack.
        from hipengine.kernels.hip_gfx1151.nemochonk import NemochonkGlue

        glue = NemochonkGlue(self.target_arch, stream=0, runtime=self.runtime)
        for projection in ("w1", "w2"):
            rows, cols = layouts[projection][:2]
            self._repack_expert_bank(glue, f"{key_prefix}.expert_{projection}", count, rows, cols, mapped=mapped)

    def _repack_expert_bank(
        self, glue: Any, key: str, count: int, rows: int, cols: int, *, mapped: bool = False
    ) -> None:
        """Replace the uploaded row-major bank ``key`` (``cols`` bytes a row) with its strip-major form."""
        weight_ptr, scale_ptr = self.ptrs[key], self.ptrs[f"{key}_scale"]
        weight_bytes, scale_bytes = count * rows * cols, count * rows * (cols // 16)
        allocate = self.residency.mapped if mapped else self.allocator.alloc
        packed_weight = allocate(weight_bytes)
        packed_scale = allocate(scale_bytes)
        glue.repack_mxfp4_weights(weight_ptr, scale_ptr, packed_weight, packed_scale, count, rows, cols * 2)
        self.runtime.stream_synchronize(0)
        self.allocator.free(weight_ptr)
        self.allocator.free(scale_ptr)
        self.ptrs[key], self.sizes[key] = packed_weight, weight_bytes
        self.ptrs[f"{key}_scale"], self.sizes[f"{key}_scale"] = packed_scale, scale_bytes

    def _shutdown_quant_pool(self) -> None:
        pool = self._quant_pool
        self._quant_pool = None
        if pool is not None:
            pool.shutdown(wait=True)

    def _quantize_bf16_rows(
        self, bits: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        from hipengine.quant.w8a16 import quantize_w8a16_per_output

        count = int(bits.shape[0])
        parts = min(self._quant_workers, max(1, count // 64)) if count >= 128 else 1
        if parts <= 1:
            packed = quantize_w8a16_per_output(bf16_bits_to_float32(bits))
            return packed.qweight, packed.scales
        if self._quant_pool is None:
            self._quant_pool = ThreadPoolExecutor(
                max_workers=self._quant_workers,
                thread_name_prefix="nemochonk-w8",
            )
        bounds = np.linspace(0, count, parts + 1, dtype=np.int64)

        def quantize_slice(bounds_pair: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
            begin, end = bounds_pair
            packed = quantize_w8a16_per_output(
                bf16_bits_to_float32(bits[begin:end])
            )
            return packed.qweight, packed.scales

        results = list(
            self._quant_pool.map(
                quantize_slice,
                zip(bounds[:-1].tolist(), bounds[1:].tolist()),
            )
        )
        return (
            np.concatenate([result[0] for result in results], axis=0),
            np.concatenate([result[1] for result in results], axis=0),
        )

    def _packed_bits(
        self, key: str, sources: Sequence[tuple[TensorInfo, int]], cols: int, rows: int
    ) -> int | None:
        """G32 width for a matrix, or None if it keeps the W8/BF16 fallback.

        The G32 panel/tile kernels target production trunk matrices; tiny
        fixtures keep the fallback so their token-parity tests do not mix
        arithmetic classes across paths.
        """
        if not self.use_w8_trunk or not self.use_lowp_trunk or not _w8_trunk_key(key):
            return None
        if (
            int(rows) < 128
            or int(cols) < 128
            or int(rows) % 32 != 0
            or int(cols) % 128 != 0
            or any(_tensor_shape(source)[0] % 32 != 0 for source, _ in sources)
        ):
            return None
        return _lowp_trunk_bits(key)

    def _packed_only(
        self, key: str, sources: Sequence[tuple[TensorInfo, int]], cols: int, rows: int
    ) -> bool:
        """True if no route reads the BF16 matrix, so only its G32 form is stored.

        ``NemochonkDeviceRunner._gemm_bf16`` uses G32 at every row count for
        these shapes. Wide router prefill and the draft still read BF16.
        """
        return (
            self._packed_bits(key, sources, cols, rows) is not None
            and int(rows) % 128 == 0
            and not key.startswith("mtp.")
            and key.rsplit(".", 1)[-1] != "gate_w"
        )

    def _maybe_quantize_bf16(
        self,
        key: str,
        sources: Sequence[tuple[TensorInfo, int]],
        cols: int,
        rows: int,
        *,
        chunk_rows: int = 4096,
    ) -> None:
        if not self.use_w8_trunk or not _w8_trunk_key(key):
            return
        started = time.perf_counter()
        lowp_bits = self._packed_bits(key, sources, cols, rows)
        # Aligned target projections always use G32 for both GEMV and prefill.
        # The draft runner can still use W8 for batches of 9–16 rows.
        need_w8 = lowp_bits is None or rows % 128 != 0 or key.startswith("mtp.")
        if need_w8:
            qweight_ptr = self._alloc(f"{key}.w8", int(rows) * int(cols))
            scale_ptr = self._alloc(f"{key}.w8_scale", int(rows) * 4)
        lowp_codes_ptr = 0
        lowp_scales_ptr = 0
        lowp_low_plane = 0
        lowp_staging_ptr = 0
        lowp_started = time.perf_counter()
        if lowp_bits is not None:
            lowp_codes_ptr = self._alloc(
                f"{key}.lowp_codes", int(rows) * int(cols) * lowp_bits // 8
            )
            lowp_scales_ptr = self._alloc(
                f"{key}.lowp_scales", int(rows) * (int(cols) // 32) * 2
            )
            if self._packed_only(key, sources, cols, rows):
                self.ptrs[key] = lowp_codes_ptr
            lowp_low_plane = int(rows) * int(cols) // 2
            lowp_staging_ptr = self._alloc(
                f"{key}.lowp_staging",
                int(min(chunk_rows, int(rows))) * int(cols) * 2,
            )
        try:
            for source, row_offset in sources:
                shape = _tensor_shape(source)
                if len(shape) != 2 or shape[1] != cols or source.dtype != "BF16":
                    raise NemochonkDeviceError(
                        f"W8A16 source {source.name!r} must be BF16 (*, {cols})"
                    )
                source_rows = shape[0]
                if row_offset < 0 or row_offset + source_rows > rows:
                    raise NemochonkDeviceError(
                        f"W8A16 source {source.name!r} rows exceed {rows}"
                    )
                for start in range(0, source_rows, chunk_rows):
                    count = min(chunk_rows, source_rows - start)
                    raw = self._reader.read_chunk(
                        source, start * cols * 2, count * cols * 2
                    )
                    bits = np.frombuffer(raw, dtype=np.uint16).reshape(count, cols)
                    dst_row = row_offset + start
                    if lowp_bits is not None:
                        self.runtime.memcpy(
                            lowp_staging_ptr,
                            bits.ctypes.data,
                            bits.nbytes,
                            HipMemcpyKind.HOST_TO_DEVICE,
                        )
                        low_dst = lowp_codes_ptr + dst_row * cols // 2
                        extra_dst = 0
                        if lowp_bits > 4:
                            extra_dst = (
                                lowp_codes_ptr
                                + lowp_low_plane
                                + dst_row * cols * (lowp_bits - 4) // 8
                            )
                        scales_dst = lowp_scales_ptr + dst_row * (cols // 32) * 2
                        nemochonk_pack_g32(
                            lowp_staging_ptr,
                            low_dst,
                            extra_dst,
                            scales_dst,
                            count,
                            cols,
                            bits=lowp_bits,
                            runtime=self.runtime,
                            library=build_nemochonk_lowp(self.target_arch),
                        )
                    if not need_w8:
                        continue
                    qweight, scales = self._quantize_bf16_rows(bits)
                    self.runtime.memcpy(
                        qweight_ptr + dst_row * cols,
                        qweight.ctypes.data,
                        qweight.nbytes,
                        HipMemcpyKind.HOST_TO_DEVICE,
                    )
                    self.runtime.memcpy(
                        scale_ptr + dst_row * 4,
                        scales.ctypes.data,
                        scales.nbytes,
                        HipMemcpyKind.HOST_TO_DEVICE,
                    )
        finally:
            if lowp_staging_ptr:
                self.allocator.free(lowp_staging_ptr)
        if need_w8:
            self._w8_by_bf16_ptr[int(self.ptrs[key])] = (qweight_ptr, scale_ptr)
            self.w8_trunk_seconds += time.perf_counter() - started
        if lowp_bits is not None:
            self._lowp_by_bf16_ptr[int(self.ptrs[key])] = (
                lowp_bits,
                lowp_codes_ptr,
                lowp_scales_ptr,
            )
            self.lowp_trunk_seconds += time.perf_counter() - lowp_started

    def w8_for(self, weight_ptr: int) -> tuple[int, int] | None:
        return self._w8_by_bf16_ptr.get(int(weight_ptr))

    # True when ptr("lm_head") is not BF16 and only packed_logits() can read it.
    packed_head = False

    def packed_product(self, x, weight, out, rows, in_features, out_features, *, exact_arithmetic=False) -> bool:
        """Multiply by a packed matrix if present. Exact checks use the decode reduction order."""
        return False

    def packed_logits(self, x, weight, out, rows) -> bool:
        """FP32 products with the output head, if it is ``weight`` and held in a packed format."""
        return False

    def embed_tokens(self, glue, ids, out, tokens) -> None:
        glue.embed(self.ptr("embed"), ids, out, tokens, self.spec.hidden_size)

    def packed_experts(self, block, ws, tokens, glue) -> bool:
        """Weighted expert outputs into ``pair_accum``, if this block's experts are in a packed format."""
        return False

    def reserve(self, max_tokens: int) -> int:
        """Allocate scratch for prompt batches; returns the largest batch these weights accept."""
        # Offload keeps prompt calls inside the 5.5 GiB runtime reserve: scratch is
        # 3.4 GiB at 8192 rows, of which the expert pool holds 2.7 GiB if it can.
        return min(max_tokens, _OFFLOAD_PROMPT_TOKENS) if self.residency.cold else max_tokens

    def lowp_for(self, weight_ptr: int) -> tuple[int, int, int] | None:
        return self._lowp_by_bf16_ptr.get(int(weight_ptr))

    def ensure_w8_lm_head(self, *, chunk_rows: int = 4096) -> tuple[int, int]:
        """Build a resident W8A16 copy of the LM head for MTP draft argmax.

        The target verifier keeps using the BF16 LM head; only draft candidates
        come from this quantized copy, so target output quality is unchanged.
        """

        if self._w8_lm_head is not None:
            return self._w8_lm_head
        from hipengine.quant.w8a16 import quantize_w8a16_per_output

        spec = self.spec
        info = self._lm_head_info
        vocab = int(spec.vocab_size)
        hidden = int(spec.hidden_size)
        if info is None or info.dtype != "BF16" or tuple(_tensor_shape(info)) != (vocab, hidden):
            raise NemochonkDeviceError(
                "W8A16 draft LM head requires a BF16 lm_head.weight source"
            )
        if chunk_rows <= 0:
            raise ValueError("chunk_rows must be positive")
        started = time.perf_counter()
        weight_ptr = self._alloc("lm_head_w8", vocab * hidden)
        scale_ptr = self._alloc("lm_head_w8_scale", vocab * 4)
        reader = _ShardReader()
        try:
            for start in range(0, vocab, chunk_rows):
                end = min(vocab, start + chunk_rows)
                rows = end - start
                raw = reader.read_chunk(info, start * hidden * 2, rows * hidden * 2)
                bits = np.frombuffer(raw, dtype=np.uint16).reshape(rows, hidden)
                packed = quantize_w8a16_per_output(bf16_bits_to_float32(bits))
                self.runtime.memcpy(
                    weight_ptr + start * hidden,
                    packed.qweight.ctypes.data,
                    packed.qweight.nbytes,
                    HipMemcpyKind.HOST_TO_DEVICE,
                )
                self.runtime.memcpy(
                    scale_ptr + start * 4,
                    packed.scales.ctypes.data,
                    packed.scales.nbytes,
                    HipMemcpyKind.HOST_TO_DEVICE,
                )
        finally:
            reader.close()
        self.w8_lm_head_seconds = time.perf_counter() - started
        self._w8_lm_head = (weight_ptr, scale_ptr)
        return self._w8_lm_head

    def _lm_head_chunks(self, step: int) -> Iterator[tuple[int, np.ndarray]]:
        """The output head's BF16 bits, ``step`` rows at a time."""

        info, shape = self._lm_head_info, (int(self.spec.vocab_size), int(self.spec.hidden_size))
        if info is None or info.dtype != "BF16" or _tensor_shape(info) != shape:
            raise NemochonkDeviceError("the draft LM head requires a BF16 lm_head.weight source")
        vocab, stride = shape[0], shape[1] * 2
        reader = _ShardReader()
        try:
            for start in range(0, vocab, step):
                raw = reader.read_chunk(info, start * stride, min(step, vocab - start) * stride)
                yield start, np.frombuffer(raw, dtype=np.uint16).reshape(-1, shape[1])
        finally:
            reader.close()

    def ensure_lowp_lm_head(
        self, bits: int = 4, *, chunk_rows: int = 4096
    ) -> tuple[int, int, int]:
        """Build a resident packed G32 copy of the LM head for MTP drafts."""

        if self._lowp_lm_head is not None and self._lowp_lm_head[0] == int(bits):
            return self._lowp_lm_head
        if int(bits) not in (4, 5, 6):
            raise ValueError("lowp LM head bits must be 4, 5, or 6")
        spec = self.spec
        vocab = int(spec.vocab_size)
        hidden = int(spec.hidden_size)
        if vocab % 32 != 0 or hidden % 128 != 0:
            raise NemochonkDeviceError(
                "lowp draft LM head requires vocab%32==0 and hidden%128==0"
            )
        if chunk_rows <= 0 or chunk_rows % 32 != 0:
            raise ValueError("chunk_rows must be a positive multiple of 32")
        started = time.perf_counter()
        low_plane = vocab * hidden // 2
        codes_ptr = self._alloc(
            "lm_head_lowp_codes", vocab * hidden * int(bits) // 8
        )
        scales_ptr = self._alloc(
            "lm_head_lowp_scales", vocab * (hidden // 32) * 2
        )
        stage_rows = min(chunk_rows, vocab)
        staging_ptr = self._alloc(
            "lm_head_lowp_staging", stage_rows * hidden * 2
        )
        try:
            for start, chunk in self._lm_head_chunks(chunk_rows):
                rows = len(chunk)
                self.runtime.memcpy(
                    staging_ptr,
                    chunk.ctypes.data,
                    chunk.nbytes,
                    HipMemcpyKind.HOST_TO_DEVICE,
                )
                extra_dst = 0
                if bits > 4:
                    extra_dst = (
                        codes_ptr
                        + low_plane
                        + start * hidden * (int(bits) - 4) // 8
                    )
                nemochonk_pack_g32(
                    staging_ptr,
                    codes_ptr + start * hidden // 2,
                    extra_dst,
                    scales_ptr + start * (hidden // 32) * 2,
                    rows,
                    hidden,
                    bits=int(bits),
                    runtime=self.runtime,
                    library=build_nemochonk_lowp(self.target_arch),
                )
        finally:
            self.allocator.free(staging_ptr)
        self.lowp_lm_head_seconds = time.perf_counter() - started
        self._lowp_lm_head = (int(bits), codes_ptr, scales_ptr)
        return self._lowp_lm_head

    def free(self) -> None:
        self._unregister_reclaimer()
        self._shutdown_quant_pool()
        self._reader.close()
        self.residency.close()
        self.allocator.free_all()
        self.ptrs.clear()
        self._w8_by_bf16_ptr.clear()
        self._lowp_by_bf16_ptr.clear()
        self._w8_lm_head = None
        self._lowp_lm_head = None


def _validate_token_ids(token_ids: Sequence[int], vocab_size: int) -> np.ndarray:
    """Validate token ids against the model vocabulary before embedding."""
    ids = np.asarray(token_ids, dtype=np.int64)
    if ids.size:
        low = int(ids.min())
        high = int(ids.max())
        if low < 0 or high >= vocab_size:
            raise ValueError(
                f"token ids must be in [0, {vocab_size}), got range [{low}, {high}]"
            )
    return ids.astype(np.int32)


def _fp8_kv_block_count(width: int) -> int:
    return max(1, (int(width) + 127) // 128)


def _resolve_fp8_flags(
    spec_indexer: bool,
    spec_kv_cache: bool,
    fp8_indexer: bool | None,
    fp8_kv_cache: bool | None,
) -> tuple[bool, bool]:
    """Resolve checkpoint FP8 flags with an explicit or env override."""

    raw = os.environ.get("HIPENGINE_NEMOCHONK_FP8", "auto").strip().lower()
    if raw in ("", "auto", "checkpoint"):
        indexer, kv_cache = bool(spec_indexer), bool(spec_kv_cache)
    elif raw in ("0", "off", "bf16", "false", "no"):
        indexer, kv_cache = False, False
    elif raw in ("1", "on", "both", "fp8", "true", "yes"):
        indexer, kv_cache = True, True
    elif raw in ("indexer", "idx"):
        indexer, kv_cache = True, False
    elif raw == "kv":
        indexer, kv_cache = False, True
    else:
        raise ValueError(
            "HIPENGINE_NEMOCHONK_FP8 must be auto, off, indexer, kv, or both; "
            f"got {raw!r}"
        )
    if fp8_indexer is not None:
        indexer = bool(fp8_indexer)
    if fp8_kv_cache is not None:
        kv_cache = bool(fp8_kv_cache)
    return indexer, kv_cache



_SNAPSHOT_TOKENS = 8


def _kv_bytes(spec: NemochonkSpec, indexer: bool, kv: bool, *, draft: bool = False) -> int:
    """Bytes per token including the scales allocated by add_layer."""
    size = 2 * spec.kv_width * (1 if kv else 2)
    if kv:
        size += 2 * _fp8_kv_block_count(spec.kv_width) * 4
    width = spec.mtp.dsa_head_dim if draft else spec.index_head_dim
    index = width + 4 if indexer else width * 2
    if draft:
        return size + index
    layers = [block for block in spec.blocks if not block.is_gdp]
    return max(1, len(layers) * size + sum(block.has_indexer for block in layers) * index)


def _gdp_sizes(spec: NemochonkSpec) -> tuple[int, int]:
    return ((spec.gdp_conv_kernel - 1) * spec.gdp_conv_dim * 2,
            spec.gdp_v_heads * spec.gdp_v_head_dim * spec.gdp_qk_head_dim * 4)


def _resident_state_bytes(spec: NemochonkSpec) -> tuple[int, int, int]:
    """Target and draft bytes per page, and recurrent bytes per slot including rollback."""
    flags = _resolve_fp8_flags(spec.dsa_fp8_indexer, spec.dsa_fp8_kv_cache, None, None)
    target = _kv_bytes(spec, *flags)
    draft = 0
    if spec.mtp is not None:
        mtp = spec.mtp
        flags = _resolve_fp8_flags(mtp.dsa_fp8_indexer, mtp.dsa_fp8_kv_cache, None, None)
        draft = _kv_bytes(spec, *flags, draft=True)
    layers = sum(block.is_gdp for block in spec.blocks)
    per_layer = sum(_gdp_sizes(spec))
    if draft:
        per_layer = per_layer * (1 + _SNAPSHOT_TOKENS) + 4 * 8
    return target * KV_PAGE_SIZE, draft * KV_PAGE_SIZE, layers * per_layer


def _plan_resident_state(spec, *, context, slots, pool_bytes, prefix_contexts, bank_bytes, spare):
    target, draft, recurrent = _resident_state_bytes(spec)
    pages = (context + KV_PAGE_SIZE - 1) // KV_PAGE_SIZE
    tables = (4 * pages + 8) * (2 if draft else 1)
    return plan_runtime(
        context=context, slots=slots, target_page=target,
        draft_page=draft, state_bytes=slots * (recurrent + tables),
        pool_bytes=pool_bytes, prefix_contexts=prefix_contexts, bank_bytes=bank_bytes, spare=spare,
    )


@dataclass(slots=True)
class _PagedKVLayer:
    key: int
    kv_width: int
    indexer_width: int
    has_indexer: bool
    fp8_kv: bool
    fp8_indexer: bool
    k_cache: int
    v_cache: int
    k_scales: int
    v_scales: int
    idx_cache: int
    idx_scales: int


class _NemochonkPagedKVStore:
    """Shared fixed-page KV pool with per-slot KVLiveSpans block tables.

    Every MQA layer (and indexer K cache) stores tokens in physical pages of
    ``page_size`` tokens. Slots own block tables into the shared physical pool;
    prefix pages can be retained and shared by multiple slots through page
    reference counts, with copy-on-write on the first write to a shared page.
    """

    def __init__(
        self,
        allocator: "DeviceAllocator",
        runtime: Any,
        *,
        context_length: int,
        page_size: int,
        max_pages_per_slot: int,
        num_slots: int,
        pool_pages: int,
        storage_dtype: DType,
        glue: NemochonkGlue,
    ) -> None:
        self.allocator = allocator
        self.runtime = runtime
        self.context_length = int(context_length)
        self.page_size = int(page_size)
        if self.page_size <= 0 or self.page_size & (self.page_size - 1):
            raise ValueError("KV page size must be a positive power of two")
        self.block_shift = self.page_size.bit_length() - 1
        self.max_pages_per_slot = int(max_pages_per_slot)
        self.num_slots = int(num_slots)
        self.pool_pages = int(pool_pages)
        if self.pool_pages < self.max_pages_per_slot:
            raise ValueError(
                "KV pool pages must cover at least one slot's maximum page table"
            )
        self.storage_dtype = DType.parse(storage_dtype)
        self.glue = glue
        self.layers: dict[int, _PagedKVLayer] = {}
        self._free_pages: list[int] = list(reversed(range(self.pool_pages)))
        self._refcounts: list[int] = [0] * self.pool_pages
        self._stored = [0] * self.pool_pages  # How many of these belong to stored prompts.
        self._block_tables: list[list[int]] = [
            [-1] * self.max_pages_per_slot for _ in range(self.num_slots)
        ]
        self._block_table_ptrs: list[int] = []
        self._live_count_ptrs: list[int] = []
        self._live_counts = [0] * self.num_slots
        self._stale = set(range(self.num_slots))  # Slots whose page table the device does not have yet.
        for _slot in range(self.num_slots):
            self._block_table_ptrs.append(
                self.allocator.alloc(self.max_pages_per_slot * 4)
            )
            self._live_count_ptrs.append(self.allocator.alloc(8, zero=True))
        self._device = Device("hip", 0)
        self._spans: list[KVLiveSpans] = []
        for slot in range(self.num_slots):
            block_tensor = Tensor.from_handle(
                self._block_table_ptrs[slot],
                (self.max_pages_per_slot,),
                DType.INT32,
                self._device,
            )
            live_tensor = Tensor.from_handle(
                self._live_count_ptrs[slot], (1,), DType.INT64, self._device
            )
            self._spans.append(
                KVLiveSpans.paged_uniform(
                    block_table=block_tensor,
                    live_counts=live_tensor,
                    max_live_count=self.context_length,
                    storage_dtype=self.storage_dtype,
                )
            )
        for slot in range(self.num_slots):
            self._upload_block_table(slot)
        # Called when no page is free, with the page that a writer needs for itself, if it is about one.
        # Returns whether it gave something up. Stored prompts set it: see ``SharedPages``.
        self.reclaim: Callable[[int | None], bool] = lambda shared: False

    @property
    def used_pages(self) -> int:
        return self.pool_pages - len(self._free_pages)

    @property
    def free_page_count(self) -> int:
        return len(self._free_pages)

    def add_layer(
        self,
        key: int,
        *,
        kv_width: int,
        fp8_kv: bool,
        has_indexer: bool,
        indexer_width: int,
        fp8_indexer: bool,
    ) -> None:
        if key in self.layers:
            raise ValueError(f"duplicate paged KV layer {key}")
        page_tokens = self.pool_pages * self.page_size
        kv_itemsize = 1 if fp8_kv else 2
        idx_itemsize = 1 if fp8_indexer else 2
        kv_blocks = _fp8_kv_block_count(kv_width)
        layer = _PagedKVLayer(
            key=int(key),
            kv_width=int(kv_width),
            indexer_width=int(indexer_width),
            has_indexer=bool(has_indexer),
            fp8_kv=bool(fp8_kv),
            fp8_indexer=bool(fp8_indexer),
            k_cache=self.allocator.alloc(page_tokens * kv_width * kv_itemsize, zero=True),
            v_cache=self.allocator.alloc(page_tokens * kv_width * kv_itemsize, zero=True),
            k_scales=(
                self.allocator.alloc(page_tokens * kv_blocks * 4, zero=True)
                if fp8_kv
                else 0
            ),
            v_scales=(
                self.allocator.alloc(page_tokens * kv_blocks * 4, zero=True)
                if fp8_kv
                else 0
            ),
            idx_cache=(
                self.allocator.alloc(
                    page_tokens * indexer_width * idx_itemsize, zero=True
                )
                if has_indexer
                else 0
            ),
            idx_scales=(
                self.allocator.alloc(page_tokens * 4, zero=True)
                if has_indexer and fp8_indexer
                else 0
            ),
        )
        self.layers[layer.key] = layer

    def layer(self, key: int) -> _PagedKVLayer:
        return self.layers[int(key)]

    def spans(self, slot: int) -> KVLiveSpans:
        return self._spans[int(slot)]

    def block_table(self, slot: int) -> tuple[int, ...]:
        return tuple(self._block_tables[int(slot)])

    def set_live_count(self, slot: int, value: int) -> None:
        self._live_counts[int(slot)] = int(value)
        self.glue.set_live_count(self._spans[int(slot)], int(value))

    def _set_block_table(self, slot: int, table: list[int]) -> None:
        self._stale.add(slot)
        self._block_tables[slot] = table

    def _upload_block_table(self, slot: int) -> None:
        """Give the device the page table, if it has another one. After an error the next write tries again."""

        if slot not in self._stale:
            return
        host = np.asarray(self._block_tables[slot], dtype=np.int32)
        self.runtime.memcpy(
            self._block_table_ptrs[slot],
            host.ctypes.data,
            host.nbytes,
            HipMemcpyKind.HOST_TO_DEVICE,
        )
        self._stale.discard(slot)

    def _new_page(self, shared: int | None = None) -> int | None:
        """A page for the caller. None once the caller is the only one left that refers to ``shared``."""

        while not self._free_pages:
            if not self.reclaim(shared):
                raise MemoryError(
                    f"NemoChonk paged KV pool exhausted ({self.pool_pages} pages)"
                )
            if shared is not None and self._refcounts[shared] == 1:
                return None
        page = self._free_pages.pop()
        self._refcounts[page] = 1
        return page

    def _copy_page(self, old_page: int, new_page: int) -> None:
        for array, size in self._arrays():
            page = size * self.page_size
            _memcpy_async_or_sync(
                self.runtime, array + new_page * page, array + old_page * page, page, HipMemcpyKind.DEVICE_TO_DEVICE)

    def _arrays(self) -> Iterator[tuple[int, int]]:
        """The address of each array, and the bytes of one token in it."""

        for layer in self.layers.values():
            kv_bytes, blocks = layer.kv_width * (1 if layer.fp8_kv else 2), _fp8_kv_block_count(layer.kv_width)
            yield from ((layer.k_cache, kv_bytes), (layer.v_cache, kv_bytes))
            if layer.fp8_kv:
                yield from ((layer.k_scales, blocks * 4), (layer.v_scales, blocks * 4))
            if layer.has_indexer:
                yield layer.idx_cache, layer.indexer_width * (1 if layer.fp8_indexer else 2)
                if layer.fp8_indexer:
                    yield layer.idx_scales, 4

    def blank(self, slot: int, start: int, end: int) -> None:
        """Give the slot rows of zeros from ``start`` to ``end``."""

        self.prepare_write(slot, start, end - start)
        while start < end:
            page, row = divmod(start, self.page_size)
            count = min(end - start, self.page_size - row)
            row += self._block_tables[slot][page] * self.page_size
            for array, size in self._arrays():
                self.runtime.memset(array + row * size, 0, count * size)
            start += count

    def ensure_pages(self, slot: int, upto_position: int) -> None:
        slot = int(slot)
        upto = int(upto_position)
        if upto <= 0:
            return
        if upto > self.context_length:
            raise ValueError(
                f"KV position {upto} exceeds context length {self.context_length}"
            )
        needed = (upto + self.page_size - 1) // self.page_size
        table = self._block_tables[slot]
        for logical in range(needed):
            if table[logical] < 0:
                page = self._new_page()
                self._stale.add(slot)
                table[logical] = page
        self._upload_block_table(slot)

    def _own_pages(self, slot: int, first: int, last: int) -> None:
        """Give the slot a copy of each of these pages that others refer to as well, or leave it as it is.

        A page whose copy failed can be used again: a copy that was queued runs before what is queued later.
        After a device fault that is not certain, and the page stays in use.
        """

        table, copies = self._block_tables[slot], {}
        try:
            for logical in range(first, last + 1):
                shared = table[logical]
                page = self._new_page(shared) if self._refcounts[shared] > 1 else None
                if page is not None:
                    copies[logical] = page
                    self._copy_page(shared, page)
            if copies:
                self._set_block_table(slot, [copies.get(logical, page) for logical, page in enumerate(table)])
                self._upload_block_table(slot)
        except BaseException as error:
            if copies:
                self._set_block_table(slot, table)
            if not is_device_fault(error):
                self._unref(tuple(copies.values()))
            raise
        self._unref([table[logical] for logical in copies])

    def prepare_write(self, slot: int, start_pos: int, tokens: int) -> None:
        slot = int(slot)
        start = int(start_pos)
        count = int(tokens)
        if count <= 0:
            return
        self.ensure_pages(slot, start + count)
        self._own_pages(slot, start // self.page_size, (start + count - 1) // self.page_size)

    def clear_slot(self, slot: int) -> None:
        slot = int(slot)
        pages = [page for page in self._block_tables[slot] if page >= 0]
        if pages:
            self._set_block_table(slot, [-1] * self.max_pages_per_slot)
            self._unref(pages)
        self._upload_block_table(slot)

    def reset_slot(self, slot: int) -> None:
        try:
            self.clear_slot(slot)
        finally:
            self.set_live_count(slot, 0)

    def retain_prefix(self, slot: int, position: int) -> tuple[int, ...]:
        """One more reference to each page of the first ``position`` tokens, which the slot has to hold."""

        position = int(position)
        if position <= 0:
            return ()
        if position > self.context_length:
            raise ValueError("prefix position exceeds context length")
        if position > self._live_counts[int(slot)]:
            raise RuntimeError(f"the slot holds {self._live_counts[int(slot)]} tokens of a prefix of {position}")
        pages_needed = (position + self.page_size - 1) // self.page_size
        table = self._block_tables[int(slot)]
        pages = tuple(table[:pages_needed])
        if any(page < 0 for page in pages):
            raise RuntimeError("prefix pages are not resident in the slot")
        for page in pages:
            self._refcounts[page] += 1
            self._stored[page] += 1
        return pages

    def release_pages(self, pages: Sequence[int]) -> None:
        """Give up what ``retain_prefix`` returned: one reference to each page, or to none of them."""

        if any(self._stored[page] <= 0 for page in pages):
            raise RuntimeError("releasing an unreferenced KV page")
        for page in pages:
            self._stored[page] -= 1
        self._unref(pages)

    def _unref(self, pages: Sequence[int]) -> None:
        for page in pages:
            self._refcounts[page] -= 1
            if self._refcounts[page] == 0:
                self._free_pages.append(page)

    def in_use(self, page: int) -> bool:
        """Whether a slot holds the page."""

        return self._refcounts[page] > self._stored[page]

    def restore_prefix(self, slot: int, pages: Sequence[int]) -> bool:
        slot = int(slot)
        page_tuple = tuple(int(page) for page in pages)
        if len(page_tuple) > self.max_pages_per_slot:
            return False
        if any(page < 0 or page >= self.pool_pages or self._refcounts[page] <= 0 for page in page_tuple):
            return False
        self.clear_slot(slot)
        for page in page_tuple:
            self._refcounts[page] += 1
        self._set_block_table(slot, [*page_tuple, *[-1] * (self.max_pages_per_slot - len(page_tuple))])
        self._upload_block_table(slot)
        return True

    def refcount(self, page: int) -> int:
        return self._refcounts[int(page)]

    def prefix_pages_for_position(self, position: int) -> int:
        return (int(position) + self.page_size - 1) // self.page_size

@dataclass(frozen=True)
class NemochonkBatchSegment:
    """One request's contiguous token slice in a batched resident forward."""

    slot: int
    token_ids: tuple[int, ...]
    start_pos: int
    images: ImageRows | None = None


@dataclass(frozen=True)
class NemochonkMTPBatchSegment:
    """One slot's MTP draft slice and its device target-hidden rows."""

    slot: int
    token_ids: tuple[int, ...]
    target_hidden_ptr: int
    start_pos: int


class NemochonkDeviceRunner:
    """Single-sequence device runner for the NemoChonk text model."""

    MAX_LOGIT_ROWS = 32

    @property
    def verification_rows(self) -> int:
        # Wider packed-trunk verification changed sampled target tokens on
        # mixed requests. Keep the exact small MoE route for each group.
        return NEMO_DEDUP_MOE_MAX_TOKENS if self._packed_router else self.MAX_LOGIT_ROWS

    def prefill_pack_limit(self, rows: int) -> int:
        """Keep packed requests on their individual projection paths."""
        if self._packed_router:
            for limit in (4, 8, 24, 64):  # W8, router Q8, BF16 rowtile, packed GEMV
                if rows <= limit:
                    return limit
        return self.max_tokens

    MAX_PREFILL_TOKENS = 16384
    SCORE_BUFFER_BYTES = 64 * 1024 * 1024
    GROUPED_MAX_TOKENS = 64
    GDP_PREFILL_MIN_TOKENS = 1
    GDP_PREFILL_MAX_HOUSEHOLDER = 6
    MQA_FLASH_MIN_TOKENS = 16
    MQA_WMMA_MIN_TOKENS = 16

    def __init__(
        self,
        spec: NemochonkSpec,
        weights: NemochonkDeviceWeights,
        *,
        context_length: int | None = None,
        glue: NemochonkGlue | None = None,
        fp8_indexer: bool | None = None,
        fp8_kv_cache: bool | None = None,
        state_slots: int = 1,
        kv_page_size: int = KV_PAGE_SIZE,
        kv_pool_pages: int | None = None,
        kv_pool_bytes: int | None = None,
        kv_pool_contexts: int | None = None,
    ) -> None:
        self.spec = spec
        self.weights = weights
        self.runtime = weights.runtime
        self.fp8_indexer, self.fp8_kv_cache = _resolve_fp8_flags(
            spec.dsa_fp8_indexer, spec.dsa_fp8_kv_cache, fp8_indexer, fp8_kv_cache
        )
        self.state_slots = int(state_slots)
        self.kv_page_size = int(kv_page_size)
        if self.kv_page_size <= 0 or self.kv_page_size & (self.kv_page_size - 1):
            raise ValueError("kv_page_size must be a positive power of two")
        self.kv_pool_pages = None if kv_pool_pages is None else int(kv_pool_pages)
        self.kv_pool_bytes = None if kv_pool_bytes is None else int(kv_pool_bytes)
        # Full contexts the pool holds, one for each slot by default. More leave room for stored prefixes.
        self.kv_pool_contexts = max(self.state_slots, int(kv_pool_contexts or 0))
        if self.state_slots < 1 or self.state_slots > 8:
            raise ValueError("state_slots must be in 1..8")
        if spec.index_topk > 2048:
            raise NemochonkCapabilityMiss(
                f"index_topk={spec.index_topk} exceeds the 2048-key attention tile"
            )
        if spec.gdp_qk_head_dim > 128 or spec.gdp_v_head_dim > 64:
            raise NemochonkCapabilityMiss(
                "GDP head geometry exceeds the device kernel limits (qk<=128, v<=64)"
            )
        if spec.head_dim > 256:
            raise NemochonkCapabilityMiss("sparse MQA head_dim exceeds 256")
        if spec.num_key_value_heads != 1:
            raise NemochonkCapabilityMiss("NemoChonk sparse MQA requires n_kv_heads == 1")
        self.context_length = int(
            context_length
            if context_length is not None
            else min(spec.max_position_embeddings, 8192)
        )
        if self.context_length <= 0:
            raise ValueError("context_length must be positive")
        if self.context_length > spec.max_position_embeddings:
            raise ValueError(
                f"context_length {self.context_length} exceeds checkpoint limit "
                f"{spec.max_position_embeddings}"
            )
        self.glue = glue or NemochonkGlue(weights.target_arch, runtime=self.runtime)
        # Stream of the routed branch, and its two events.
        self._branch: tuple[Any, int, int] | None = None
        self.max_tokens = weights.reserve(min(self.MAX_PREFILL_TOKENS, self.context_length))
        self._packed_router = weights.use_lowp_trunk and any(
            weights.lowp_for(weights.ptr(f"b{block.index}.gate_w")) is not None
            for block in spec.blocks if block.ffn == "moe"
        )
        self.allocator = DeviceAllocator(self.runtime)
        self.position = 0
        self._exact_arithmetic = False
        self._decay_min = (
            float("-inf") if spec.gdp_decay_lower_bound is None else spec.gdp_decay_lower_bound
        )
        self._w8_max_rows = 4
        self._lowp_expand_ptr = 0
        self._lowp_expand_bytes = 0
        self._lowp_pack_ptr = 0
        self._lowp_pack_bytes = 0
        self._lowp_pack2_ptr = 0
        self._lowp_pack2_bytes = 0
        # Retired scratch buffers stay allocated until reset so growing a
        # scratch buffer mid-prefill never calls hipFree while the stream is
        # busy (hipFree synchronizes and was draining ~0.5 s at 16K tokens).
        self._lowp_retired: list[int] = []
        self._decode_batch_active = False
        try:
            self._allocate_workspace()
            workspace = self.allocator.total_bytes
            self._allocate_state()
        except BaseException:
            self.close()
            raise
        kv = self.kv_store.pool_pages * self.kv_page_size * self._kv_bytes_per_token()
        logging.getLogger('hipengine.residency').info(
            'NemoChonk GPU: weights including expert pool=%.2f GiB, workspace=%.2f GiB, '
            'target KV=%.2f GiB, recurrent state and page tables=%.2f MiB (%d slots)',
            weights.allocator.total_bytes / 2**30, workspace / 2**30, kv / 2**30,
            (self.allocator.total_bytes - workspace - kv) / 2**20, self.state_slots,
        )

    # -- allocation --------------------------------------------------------
    def _alloc_bf16(self, name: str, count: int) -> int:
        ptr = self.allocator.alloc(max(1, int(count)) * 2)
        self.ws[name] = ptr
        return ptr

    def _alloc_f32(self, name: str, count: int) -> int:
        ptr = self.allocator.alloc(max(1, int(count)) * 4)
        self.ws[name] = ptr
        return ptr

    def _alloc_i32(self, name: str, count: int) -> int:
        ptr = self.allocator.alloc(max(1, int(count)) * 4)
        self.ws[name] = ptr
        return ptr

    def _allocate_workspace(self) -> None:
        spec = self.spec
        self.ws: dict[str, int] = {}
        t = self.max_tokens
        hidden = spec.hidden_size
        latent = spec.expert_latent_dim
        expert_hidden = spec.expert_hidden_dim

        self._alloc_i32("ids", t)
        self._alloc_bf16("final_hidden", t * hidden)
        self._alloc_bf16("lm_rows", self.MAX_LOGIT_ROWS * hidden)
        self._alloc_i32("expert_offsets", spec.num_experts + 1)
        self._alloc_i32("chunk_count", 1)
        grouped_t = self.GROUPED_MAX_TOKENS
        self._alloc_bf16(
            "grouped_hidden",
            grouped_t * spec.num_experts_per_tok * expert_hidden,
        )
        self._alloc_f32(
            "grouped_accum", grouped_t * spec.num_experts_per_tok * latent
        )
        logit_rows = self.MAX_LOGIT_ROWS
        self._alloc_f32("logits", logit_rows * spec.vocab_size)
        max_score_rows = max(
            1,
            min(t, self.SCORE_BUFFER_BYTES // max(1, 4 * self.context_length)),
        )
        self.sparse_score_rows = max_score_rows
        self._alloc_f32("scores", max_score_rows * self.context_length)
        self._decoded_kv_rows = 0
        if (
            self.fp8_kv_cache
            and spec.num_attention_heads % 16 == 0
            and spec.head_dim == 256
        ):
            self._decoded_kv_rows = min(self.context_length, 32768)
            self.ws["decoded_kv"] = self.allocator.alloc(
                self._decoded_kv_rows * 512 * 2
            )
        if self.fp8_indexer:
            query_panels = max(1, (max_score_rows + 3) // 4)
            self._index_query_panel_bytes = query_panels * INDEX_PANEL_BYTES
            key_panels = (INDEX_PANEL_KEYS + 15) // 16
            self.ws["index_query_panels"] = self.allocator.alloc(
                max(1, spec.index_n_heads // 4) * self._index_query_panel_bytes
            )
            self.ws["index_key_panels"] = self.allocator.alloc(
                key_panels * INDEX_PANEL_BYTES
            )
            self._alloc_f32("index_query_weights", max_score_rows * spec.index_n_heads)
            self._alloc_f32("index_key_scales", INDEX_PANEL_KEYS)
        self._alloc_i32("argmax_ids", logit_rows)
        self._alloc_f32("argmax_values", logit_rows * 16)
        self._alloc_i32("argmax_indices", logit_rows * 16)
        self._lm_head_screen_enabled = (
            hidden % 32 == 0 and spec.vocab_size > 0 and not self.weights.packed_head
        )
        if self._lm_head_screen_enabled:
            screen_rows = min(logit_rows, 8)
            shards = min(64, spec.vocab_size)
            self.ws["screen_codes"] = self.allocator.alloc(
                spec.vocab_size * hidden * 5 // 8
            )
            self.ws["screen_scales"] = self.allocator.alloc(
                spec.vocab_size * (hidden // 32) * 2
            )
            self._alloc_f32("screen_radius", spec.vocab_size)
            self._alloc_f32("screen_coarse", screen_rows * spec.vocab_size)
            self._alloc_f32("screen_seed_scores", screen_rows * shards)
            self._alloc_i32("screen_seed_ids", screen_rows * shards)
            self._alloc_f32("screen_cutoff", screen_rows * 2)
            self._alloc_i32("screen_seed_best", screen_rows)
            self._alloc_i32("screen_survivors", screen_rows * spec.vocab_size)
            self.glue.lm_head_screen_pack(
                self.weights.ptr("lm_head"),
                self.ws["screen_codes"],
                self.ws["screen_scales"],
                self.ws["screen_radius"],
                spec.vocab_size,
                hidden,
            )

        self._alloc_bf16("moe_activation", 65536)
        self.glue.init_moe_activation(
            self.ws["moe_activation"], float(spec.activation_clamp_scale)
        )
        _allocate_batch_arrays(self, _target_batch_arrays)
        self._ids_host = np.zeros(t, dtype=np.int32)
        self._logits_host = np.zeros((spec.vocab_size,), dtype=np.float32)
        self._logits_multi_host = np.zeros((8, spec.vocab_size), dtype=np.float32)
        self._argmax_host = np.zeros(logit_rows, dtype=np.int32)

    def _allocate_state_slot(self) -> dict[str, Any]:
        spec = self.spec
        state: dict[str, Any] = {"gdp": {}, "mqa": {}}
        for block in spec.blocks:
            if not block.is_gdp:
                state["mqa"][block.index] = block.index
                continue
            conv_bytes, state_bytes = _gdp_sizes(spec)
            conv_history = self.allocator.alloc(conv_bytes, zero=True)
            gdp_state = self.allocator.alloc(state_bytes, zero=True)
            state["gdp"][block.index] = (conv_history, gdp_state, 0, 0)
        return state

    def _ensure_snapshots(self, state: dict[str, Any]) -> None:
        """Allocate rollback storage on the first speculative write to this slot."""
        layers = state['gdp']
        if not layers or 'gdp_table' in state:
            return
        conv, recurrent = _gdp_sizes(self.spec)
        stride = self.max_snapshot_tokens * (conv + recurrent)
        table_bytes = len(layers) * 4 * 8
        # The kernels overwrite each saved row before it can be restored.
        base = self.allocator.alloc(table_bytes + len(layers) * stride)
        try:
            entries = {}
            for i, (block, (history, current, _, _)) in enumerate(layers.items()):
                start = base + table_bytes + i * stride
                entries[block] = (history, current, start, start + self.max_snapshot_tokens * conv)
            self._memcpy_h2d(base, np.array(list(entries.values()), dtype=np.uint64))
        except BaseException:
            self.allocator.free(base)
            raise
        state.update(gdp=entries, gdp_table=base)

    def _kv_bytes_per_token(self) -> int:
        """Bytes of one position over all layers, as laid out by ``_NemochonkPagedKVStore.add_layer``."""
        return _kv_bytes(self.spec, self.fp8_indexer, self.fp8_kv_cache)

    def _allocate_state(self) -> None:
        # Only rejected drafts are rolled back, so a model without a draft head needs no snapshots.
        self.max_snapshot_tokens = _SNAPSHOT_TOKENS if self.spec.mtp is not None else 0
        max_pages = (
            self.context_length + self.kv_page_size - 1
        ) // self.kv_page_size
        pool_pages = (
            self.kv_pool_contexts * max_pages
            if self.kv_pool_pages is None
            else self.kv_pool_pages
        )
        if self.kv_pool_bytes is not None:
            page_bytes = self.kv_page_size * self._kv_bytes_per_token()
            pool_pages = pool_page_count(max_pages, pool_pages, self.kv_pool_bytes, page_bytes)
        self.kv_store = _NemochonkPagedKVStore(
            self.allocator,
            self.runtime,
            context_length=self.context_length,
            page_size=self.kv_page_size,
            max_pages_per_slot=max_pages,
            num_slots=self.state_slots,
            pool_pages=pool_pages,
            storage_dtype=DType.INT8 if self.fp8_kv_cache else DType.BF16,
            glue=self.glue,
        )
        for block in self.spec.blocks:
            if block.is_gdp:
                continue
            self.kv_store.add_layer(
                block.index,
                kv_width=self.spec.kv_width,
                fp8_kv=self.fp8_kv_cache,
                has_indexer=block.has_indexer,
                indexer_width=self.spec.index_head_dim,
                fp8_indexer=self.fp8_indexer,
            )
        self._state_slots = [self._allocate_state_slot() for _ in range(self.state_slots)]
        self.state = self._state_slots[0]

    def recurrent_arrays(self, slot: int) -> list[tuple[int, int]]:
        """Address and size of each array of the slot's recurrent state."""

        spec = self.spec
        state = self._state_slots[int(slot)]
        entries: list[tuple[int, int]] = []
        conv_bytes, state_bytes = _gdp_sizes(spec)
        for conv_history, gdp_state, _conv_snap, _state_snap in state["gdp"].values():
            entries.append((conv_history, conv_bytes))
            entries.append((gdp_state, state_bytes))
        return entries

    # -- lifecycle ---------------------------------------------------------
    def reset_slot(self, slot: int = 0) -> None:
        state = self._state_slots[int(slot)]
        for conv_history, gdp_state, _conv_snap, _state_snap in state["gdp"].values():
            self.runtime.memset(
                conv_history, 0, (self.spec.gdp_conv_kernel - 1) * self.spec.gdp_conv_dim * 2
            )
            self.runtime.memset(
                gdp_state,
                0,
                self.spec.gdp_v_heads
                * self.spec.gdp_v_head_dim
                * self.spec.gdp_qk_head_dim
                * 4,
            )
        self.kv_store.reset_slot(int(slot))

    def set_position(self, position: int, *, slot: int = 0) -> None:
        """Continue after ``position`` tokens, whose state is in the slot."""

        self.kv_store.set_live_count(slot, position)
        if int(slot) == 0:
            self.position = int(position)

    def reset(self) -> None:
        self._release_lowp_retired()
        self.position = 0
        for slot in range(self.state_slots):
            self.reset_slot(slot)

    def _release_lowp_retired(self) -> None:
        if not self._lowp_retired:
            return
        for ptr in self._lowp_retired:
            self.allocator.free(ptr)
        self._lowp_retired.clear()

    def restore_gdp_snapshot(self, accepted_tokens: int, *, slot: int = 0) -> None:
        """Restore GDP conv/recurrence state to after ``accepted_tokens`` rows."""

        spec = self.spec
        accepted = int(accepted_tokens)
        state = self._state_slots[int(slot)]
        conv_bytes, state_bytes = _gdp_sizes(spec)
        if accepted > self.max_snapshot_tokens:
            raise ValueError(
                f"accepted_tokens {accepted} exceeds snapshot capacity "
                f"{self.max_snapshot_tokens}"
            )
        layers = state["gdp"].values()
        if accepted > 0 and layers and 'gdp_table' not in state:
            raise ValueError('no GDP snapshots saved for this slot')
        if accepted > 0 and layers and not (conv_bytes % 16 or state_bytes % 16):
            # One launch for all layers instead of two copies for each.
            self.glue.gdp_restore(state["gdp_table"], len(layers), accepted - 1, conv_bytes, state_bytes)
            return
        for conv_history, gdp_state, conv_snap, state_snap in layers:
            if accepted <= 0:
                self.runtime.memset(conv_history, 0, conv_bytes)
                self.runtime.memset(gdp_state, 0, state_bytes)
                continue
            index = accepted - 1
            _memcpy_async_or_sync(
                self.runtime,
                conv_history,
                conv_snap + index * conv_bytes,
                conv_bytes,
                HipMemcpyKind.DEVICE_TO_DEVICE,
            )
            _memcpy_async_or_sync(
                self.runtime,
                gdp_state,
                state_snap + index * state_bytes,
                state_bytes,
                HipMemcpyKind.DEVICE_TO_DEVICE,
            )

    def close(self) -> None:
        if self._branch is not None:
            (glue, *events), self._branch = self._branch, None
            self.runtime.stream_synchronize(glue.stream)
            for event in events:
                self.runtime.event_destroy(event)
            self.runtime.stream_destroy(glue.stream)
        self.allocator.free_all()

    # -- helpers -----------------------------------------------------------
    def _memcpy_h2d(self, dst: int, array: np.ndarray) -> None:
        array = np.ascontiguousarray(array)
        self.runtime.memcpy(dst, array.ctypes.data, array.nbytes, HipMemcpyKind.HOST_TO_DEVICE)

    def _memcpy_d2h(self, array: np.ndarray, src: int) -> None:
        array = np.ascontiguousarray(array)
        self.runtime.memcpy(array.ctypes.data, src, array.nbytes, HipMemcpyKind.DEVICE_TO_HOST)

    def _gemm_bf16_rowtile(self, x: int, weight: int, out: int, rows: int,
                           in_features: int, out_features: int) -> None:
        _gemm_bf16_rowtile4(
            self.runtime, x, weight, out, rows, in_features, out_features
        )

    def _lowp_scratch(
        self, expand_bytes: int, pack_bytes: int, pack2_bytes: int = 0
    ) -> tuple[int, int, int]:
        if expand_bytes > self._lowp_expand_bytes:
            if self._lowp_expand_ptr:
                self._lowp_retired.append(self._lowp_expand_ptr)
            self._lowp_expand_ptr = self.allocator.alloc(expand_bytes)
            self._lowp_expand_bytes = int(expand_bytes)
        if pack_bytes > self._lowp_pack_bytes:
            if self._lowp_pack_ptr:
                self._lowp_retired.append(self._lowp_pack_ptr)
            self._lowp_pack_ptr = self.allocator.alloc(pack_bytes)
            self._lowp_pack_bytes = int(pack_bytes)
        if pack2_bytes > self._lowp_pack2_bytes:
            if self._lowp_pack2_ptr:
                self._lowp_retired.append(self._lowp_pack2_ptr)
            self._lowp_pack2_ptr = self.allocator.alloc(pack2_bytes)
            self._lowp_pack2_bytes = int(pack2_bytes)
        return self._lowp_expand_ptr, self._lowp_pack_ptr, self._lowp_pack2_ptr

    def _lowp_dense_pair(
        self,
        x: int,
        w1: int,
        w2: int,
        out: int,
        rows: int,
        hidden: int,
        inter: int,
    ) -> bool:
        if (
            self._exact_arithmetic
            or rows < 1024
            or hidden % 128 != 0
            or inter % 128 != 0
        ):
            return False
        lowp1 = self.weights.lowp_for(w1)
        lowp2 = self.weights.lowp_for(w2)
        activation = self.ws.get("moe_activation", 0)
        if lowp1 is None or lowp2 is None or not activation:
            return False
        bits1, codes1, scales1 = lowp1
        bits2, codes2, scales2 = lowp2
        padded_rows = ((rows + 255) // 256) * 256
        expand_ptr, pack_ptr, pack2_ptr = self._lowp_scratch(
            inter * hidden * 2,
            padded_rows * hidden * 2,
            padded_rows * inter * 2,
        )
        nemochonk_lowp_expand(
            codes1,
            scales1,
            expand_ptr,
            hidden,
            inter,
            bits=bits1,
            runtime=self.runtime,
            library=build_nemochonk_expand(self.weights.target_arch),
        )
        nemochonk_bf16_pack_input(
            x, pack_ptr, rows, hidden, runtime=self.runtime,
            library=build_nemochonk_expand(self.weights.target_arch),
        )
        nemochonk_bf16_tile_product_packed_act(
            pack_ptr,
            expand_ptr,
            pack2_ptr,
            activation,
            rows,
            hidden,
            inter,
            runtime=self.runtime,
            library=build_nemochonk_expand(self.weights.target_arch),
        )
        nemochonk_lowp_expand(
            codes2,
            scales2,
            expand_ptr,
            inter,
            hidden,
            bits=bits2,
            runtime=self.runtime,
            library=build_nemochonk_expand(self.weights.target_arch),
        )
        nemochonk_bf16_tile_product_packed(
            pack2_ptr,
            expand_ptr,
            out,
            rows,
            inter,
            hidden,
            rows_tile=128,
            runtime=self.runtime,
            library=build_nemochonk_expand(self.weights.target_arch),
        )
        return True

    def _gemm_bf16(self, x: int, weight: int, out: int, rows: int, in_features: int, out_features: int) -> None:
        if self.weights.packed_product(x, weight, out, rows, in_features, out_features,
                                       exact_arithmetic=self._exact_arithmetic):
            return
        lowp = self.weights.lowp_for(weight)
        if (
            lowp is not None
            and in_features % 128 == 0
            and (rows <= 64 or self._exact_arithmetic)
        ):
            bits, codes, scales = lowp
            # The lowp GEMV preserves each row's reduction order for up to
            # eight rows. Verification batches wider than eight rows are
            # chunked so greedy speculative decoding stays token-identical to
            # the single-row autoregressive path.
            for offset in range(0, rows, 8):
                part = min(8, rows - offset)
                nemochonk_lowp_gemv(
                    x + offset * in_features * 2,
                    codes,
                    scales,
                    out + offset * out_features * 2,
                    part,
                    in_features,
                    out_features,
                    bits=bits,
                    runtime=self.runtime,
                    library=build_nemochonk_lowp(self.weights.target_arch),
                )
            return
        if (
            lowp is not None
            and rows > 8
            and not self._exact_arithmetic
            and in_features % 128 == 0
            and out_features % 128 == 0
        ):
            bits, codes, scales = lowp
            if rows >= 1024 and (out_features >= 1024 or rows <= 2048):
                padded_rows = ((rows + 255) // 256) * 256
                expand_ptr, pack_ptr, _ = self._lowp_scratch(
                    out_features * in_features * 2,
                    padded_rows * in_features * 2,
                )
                nemochonk_lowp_expand(
                    codes,
                    scales,
                    expand_ptr,
                    in_features,
                    out_features,
                    bits=bits,
                    runtime=self.runtime,
                    library=build_nemochonk_expand(self.weights.target_arch),
                )
                nemochonk_bf16_pack_input(
                    x,
                    pack_ptr,
                    rows,
                    in_features,
                    runtime=self.runtime,
                    library=build_nemochonk_expand(self.weights.target_arch),
                )
                nemochonk_bf16_tile_product_packed(
                    pack_ptr,
                    expand_ptr,
                    out,
                    rows,
                    in_features,
                    out_features,
                    rows_tile=128,
                    runtime=self.runtime,
                    library=build_nemochonk_expand(self.weights.target_arch),
                )
                return
            nemochonk_lowp_prefill(
                x,
                codes,
                scales,
                out,
                rows,
                in_features,
                out_features,
                bits=bits,
                runtime=self.runtime,
                library=build_nemochonk_lowp(self.weights.target_arch),
            )
            return
        w8 = self.weights.w8_for(weight)
        if w8 is not None and rows <= self._w8_max_rows:
            _gemm_bf16_w8(
                self.runtime,
                x,
                w8[0],
                w8[1],
                out,
                rows,
                in_features,
                out_features,
            )
            return
        if (
            w8 is not None
            and self._exact_arithmetic
            and self._w8_max_rows >= 16
        ):
            # Exact verification batches wider than the 16-row W8 tile keep
            # the single-token W8 arithmetic and stream the quantized weight
            # once per 16-row chunk instead of falling back to BF16 weights.
            for offset in range(0, rows, 16):
                part = min(16, rows - offset)
                _gemm_bf16_w8(
                    self.runtime,
                    x + offset * in_features * 2,
                    w8[0],
                    w8[1],
                    out + offset * out_features * 2,
                    part,
                    in_features,
                    out_features,
                )
            return
        if rows == 1:
            dense_gemv_out_bf16(
                x, weight, out, 1, in_features, out_features, runtime=self.runtime
            )
            return
        if self._exact_arithmetic:
            # Verification batches must reproduce the single-token decode
            # kernels' reduction order so greedy speculative decoding agrees
            # token-for-token with autoregressive decoding.
            if rows <= 32:
                _gemm_bf16_rowtile_small(
                    self.runtime, x, weight, out, rows, in_features, out_features
                )
            else:
                self._gemm_bf16_rowtile(x, weight, out, rows, in_features, out_features)
            return
        if rows <= 24:
            # Short prompts use rowtile unless the 64-row WMMA tile wins on a
            # short-K geometry; the 8/16-row tiles keep single-token order.
            if _small_rows_wmma_uses_m64(rows, in_features, out_features):
                dense_prefill_bf16_wmma_out_bf16_m64(
                    x, weight, out, rows, in_features, out_features, runtime=self.runtime
                )
            else:
                _gemm_bf16_rowtile_small(
                    self.runtime, x, weight, out, rows, in_features, out_features
                )
            return
        if in_features % 32 == 0:
            if _prefill_skinny_rows_use_rowtile(rows, out_features):
                self._gemm_bf16_rowtile(x, weight, out, rows, in_features, out_features)
            elif _prefill_wmma_uses_m64(rows, out_features):
                if out_features < 1024:
                    if _prefill_narrow_uses_w32(rows, out_features):
                        dense_prefill_bf16_wmma_bf16_out(
                            x, weight, out, rows, in_features, out_features,
                            runtime=self.runtime,
                        )
                    elif w8 is not None and rows >= 1024 and out_features >= 640:
                        w8a16_prefill_wmma128_out_bf16(
                            x, w8[0], w8[1], out, rows, in_features, out_features,
                            runtime=self.runtime,
                        )
                    else:
                        dense_prefill_bf16_wmma_out_bf16(
                            x, weight, out, rows, in_features, out_features,
                            runtime=self.runtime,
                        )
                else:
                    dense_prefill_bf16_wmma_out_bf16_m64(
                        x, weight, out, rows, in_features, out_features, runtime=self.runtime
                    )
            elif w8 is not None and _prefill_w8_eligible(rows, out_features):
                if _prefill_w8_uses_256x64(rows, out_features):
                    w8a16_prefill_wmma256x64_out_bf16(
                        x,
                        w8[0],
                        w8[1],
                        out,
                        rows,
                        in_features,
                        out_features,
                        runtime=self.runtime,
                    )
                else:
                    w8a16_prefill_wmma128_out_bf16(
                        x,
                        w8[0],
                        w8[1],
                        out,
                        rows,
                        in_features,
                        out_features,
                        runtime=self.runtime,
                    )
            elif _prefill_bf16_uses_256x64(rows, out_features):
                dense_prefill_bf16_wmma256x64_out_bf16(
                    x, weight, out, rows, in_features, out_features, runtime=self.runtime
                )
            else:
                dense_prefill_bf16_wmma_out_bf16(
                    x, weight, out, rows, in_features, out_features, runtime=self.runtime
                )
            return
        self._gemm_bf16_rowtile(x, weight, out, rows, in_features, out_features)

    def _gemm_f32(self, x: int, weight: int, out: int, rows: int, in_features: int, out_features: int) -> None:
        if self.weights.packed_logits(x, weight, out, rows):
            return
        lowp = self.weights.lowp_for(weight)
        # A wide verifier must route with the same Q8 gate as serial decode.
        # Keep ordinary wide prefill on its existing BF16 path.
        if lowp is not None and (rows <= 8 or self._exact_arithmetic) and in_features % 128 == 0:
            bits, codes, scales = lowp
            for offset in range(0, rows, 8):
                part = min(8, rows - offset)
                nemochonk_lowp_gemv(
                    x + offset * in_features * 2,
                    codes,
                    scales,
                    out + offset * out_features * 4,
                    part,
                    in_features,
                    out_features,
                    bits=bits,
                    out_f32=True,
                    runtime=self.runtime,
                    library=build_nemochonk_lowp(self.weights.target_arch),
                )
            return
        if rows == 1:
            dense_gemv_bf16_f32_out(
                x, weight, out, 1, in_features, out_features, runtime=self.runtime
            )
            return
        if self._exact_arithmetic or self._decode_batch_active:
            # Row tiles keep each row's K traversal and reduction order
            # identical to the single-row kernel while reading the weight once
            # per tile; this is both faster and bit-compatible with c1 decode.
            if rows >= 8 and rows % 8 == 0 and in_features % 8 == 0:
                for offset in range(0, rows, 8):
                    dense_gemv_bf16_f32_out_rowtile8_full(
                        x + offset * in_features * 2,
                        weight,
                        out + offset * out_features * 4,
                        in_features,
                        out_features,
                        runtime=self.runtime,
                    )
                return
            for offset in range(0, rows, 4):
                part = min(4, rows - offset)
                xo = x + offset * in_features * 2
                oo = out + offset * out_features * 4
                if part == 1:
                    dense_gemv_bf16_f32_out(
                        xo, weight, oo, 1, in_features, out_features, runtime=self.runtime
                    )
                elif part == 4 and in_features % 8 == 0:
                    dense_gemv_bf16_f32_out_rowtile4_full(
                        xo, weight, oo, in_features, out_features, runtime=self.runtime
                    )
                else:
                    dense_gemv_bf16_f32_out_rowtile4(
                        xo, weight, oo, part, in_features, out_features, runtime=self.runtime
                    )
            return
        if rows > 24 and in_features % 32 == 0:
            dense_prefill_bf16_wmma_f32_out(
                x,
                weight,
                out,
                rows,
                in_features,
                out_features,
                runtime=self.runtime,
            )
            return
        # Short production rows keep the established generic multirow order so
        # prefill chunking does not change router/projection arithmetic.
        chunk = 8
        for offset in range(0, rows, chunk):
            part = min(chunk, rows - offset)
            self.glue.gemv_bf16_f32_multirow(
                x + offset * in_features * 2,
                weight,
                out + offset * out_features * 4,
                part,
                in_features,
                out_features,
            )

    def _copy_rows(self, src: int, src_stride: int, dst: int, dst_stride: int, tokens: int,
                   width: int, src_offset: int = 0) -> None:
        self.glue.copy_rows(src, src_stride, dst, dst_stride, tokens, width, src_offset)

    # -- sparse attention selection ---------------------------------------
    def _prepare_indexer_k(
        self,
        block: int,
        normed_ptr: int,
        start_pos: int,
        tokens: int,
        *,
        slot: int = 0,
    ) -> None:
        spec = self.spec
        w = self.weights
        b = block
        idx_wk_width = spec.index_head_dim + spec.index_n_heads
        self._gemm_bf16(
            normed_ptr,
            w.ptr(f"b{b}.idx_wk_weights"),
            self.ws["idx_wk_weights"],
            tokens,
            spec.hidden_size,
            idx_wk_width,
        )
        self._copy_rows(
            self.ws["idx_wk_weights"],
            idx_wk_width,
            self.ws["idx_k_raw"],
            spec.index_head_dim,
            tokens,
            spec.index_head_dim,
            0,
        )
        layer = self.kv_store.layer(b)
        spans = self.kv_store.spans(int(slot))
        block_shift = self.kv_store.block_shift
        max_pages = self.kv_store.max_pages_per_slot
        if self.fp8_indexer:
            if spec.index_head_dim <= 256:
                self.glue.indexer_k_norm_append_fp8_paged(
                    self.ws["idx_k_raw"],
                    w.ptr(f"b{b}.idx_k_norm_w"),
                    w.ptr(f"b{b}.idx_k_norm_b"),
                    layer.idx_cache,
                    layer.idx_scales,
                    spans,
                    start_pos,
                    tokens,
                    spec.index_head_dim,
                    spec.indexer_norm_eps,
                    spec.dsa_fp8_indexer_k_amax_floor,
                    block_shift,
                    max_pages,
                )
            else:
                self.glue.layer_norm(
                    self.ws["idx_k_raw"],
                    w.ptr(f"b{b}.idx_k_norm_w"),
                    w.ptr(f"b{b}.idx_k_norm_b"),
                    self.ws["idx_k"],
                    tokens,
                    spec.index_head_dim,
                    spec.indexer_norm_eps,
                )
                self.glue.indexer_k_append_fp8_paged(
                    self.ws["idx_k"],
                    layer.idx_cache,
                    layer.idx_scales,
                    spans,
                    start_pos,
                    tokens,
                    spec.index_head_dim,
                    spec.dsa_fp8_indexer_k_amax_floor,
                    block_shift,
                    max_pages,
                )
        else:
            self.glue.layer_norm(
                self.ws["idx_k_raw"],
                w.ptr(f"b{b}.idx_k_norm_w"),
                w.ptr(f"b{b}.idx_k_norm_b"),
                self.ws["idx_k"],
                tokens,
                spec.index_head_dim,
                spec.indexer_norm_eps,
            )
            self.glue.indexer_k_append_paged(
                self.ws["idx_k"],
                layer.idx_cache,
                spans,
                start_pos,
                tokens,
                spec.index_head_dim,
                block_shift,
                max_pages,
            )

    def _select_indices(
        self,
        block: int,
        normed_ptr: int,
        start_pos: int,
        tokens: int,
        *,
        slot: int = 0,
    ) -> int:
        spec = self.spec
        block_spec = spec.blocks[block]
        indices_ptr = self.ws["indices"]
        if start_pos + tokens <= spec.index_topk:
            self.glue.prefix_indices(indices_ptr, tokens, start_pos, spec.index_topk)
            return indices_ptr
        if not block_spec.has_indexer:
            raise NemochonkCapabilityMiss(
                "sparse MQA block without its own indexer cannot serve context > topk"
            )
        w = self.weights
        b = block_spec.index
        idx_wq_b = w.ptr(f"b{b}.idx_wq_b")
        layer = self.kv_store.layer(b)
        spans = self.kv_store.spans(int(slot))
        block_shift = self.kv_store.block_shift
        max_pages = self.kv_store.max_pages_per_slot
        idx_width = spec.index_n_heads * spec.index_head_dim
        idx_wk_width = spec.index_head_dim + spec.index_n_heads
        weights_scale = float(
            (spec.index_head_dim ** -0.5) * (spec.index_n_heads ** -0.5)
        )
        self._copy_rows(
            self.ws["idx_wk_weights"], idx_wk_width, self.ws["idx_weights"],
            spec.index_n_heads, tokens, spec.index_n_heads, spec.index_head_dim,
        )
        chunk = self.sparse_score_rows
        for offset in range(0, tokens, chunk):
            rows = min(chunk, tokens - offset)
            row_start = start_pos + offset
            if row_start + rows <= spec.index_topk:
                self.glue.prefix_indices(
                    indices_ptr + offset * spec.index_topk * 4,
                    rows,
                    row_start,
                    spec.index_topk,
                )
                continue
            normed_chunk = normed_ptr + offset * spec.hidden_size * 2
            self.glue.layer_norm(
                normed_chunk,
                w.ptr(f"b{b}.idx_q_norm_w"),
                w.ptr(f"b{b}.idx_q_norm_b"),
                self.ws["idx_q_input"],
                rows,
                spec.hidden_size,
                spec.indexer_norm_eps,
            )
            self._gemm_bf16(
                self.ws["idx_q_input"], idx_wq_b, self.ws["idx_q"], rows,
                spec.hidden_size, idx_width,
            )
            if self.fp8_indexer:
                weights_chunk = self.ws["idx_weights"] + offset * spec.index_n_heads * 2
                if (
                    spec.index_n_heads % 4 == 0
                    and spec.index_head_dim == 128
                    and rows >= 8
                ):
                    block_table, live_counts = self.glue._span_ptrs(spans)
                    # Panels and scores cover four heads per pass.
                    passes = [
                        (
                            head,
                            self.ws["index_query_panels"]
                            + head // 4 * self._index_query_panel_bytes,
                            self.ws["index_query_weights"] + head * self.sparse_score_rows * 4,
                        )
                        for head in range(0, spec.index_n_heads, 4)
                    ]
                    for head, query_panels, query_weights in passes:
                        nemochonk_index_pack_query_panels(
                            self.ws["idx_q"],
                            weights_chunk,
                            query_panels,
                            query_weights,
                            rows,
                            spec.index_n_heads,
                            head,
                            weights_scale,
                            spec.dsa_fp8_indexer_q_amax_floor,
                            library=build_nemochonk_index(self.weights.target_arch),
                        )
                    key_end = min(self.context_length, row_start + rows)
                    for win_start in range(0, key_end, INDEX_PANEL_KEYS):
                        win_end = min(win_start + INDEX_PANEL_KEYS, key_end)
                        nemochonk_index_pack_key_panels(
                            layer.idx_cache,
                            layer.idx_scales,
                            block_table,
                            live_counts,
                            self.ws["index_key_panels"],
                            self.ws["index_key_scales"],
                            win_start,
                            win_end,
                            block_shift,
                            max_pages,
                            library=build_nemochonk_index(self.weights.target_arch),
                        )
                        for head, query_panels, query_weights in passes:
                            nemochonk_index_panel_scores(
                                query_weights,
                                self.ws["index_key_panels"],
                                query_panels,
                                self.ws["index_key_scales"],
                                self.ws["scores"],
                                rows,
                                row_start,
                                self.context_length,
                                win_start,
                                win_end,
                                accumulate=head > 0,
                                library=build_nemochonk_index(self.weights.target_arch),
                            )
                else:
                    self.glue.indexer_score_fp8_paged(
                        self.ws["idx_q"],
                        layer.idx_cache,
                        layer.idx_scales,
                        weights_chunk,
                        self.ws["scores"],
                        rows,
                        row_start,
                        spec.index_n_heads,
                        spec.index_head_dim,
                        self.context_length,
                        weights_scale,
                        spec.dsa_fp8_indexer_q_amax_floor,
                        spans,
                        block_shift,
                        max_pages,
                    )
            else:
                self.glue.indexer_score_paged(
                    self.ws["idx_q"],
                    layer.idx_cache,
                    self.ws["idx_weights"] + offset * spec.index_n_heads * 2,
                    self.ws["scores"],
                    rows,
                    row_start,
                    spec.index_n_heads,
                    spec.index_head_dim,
                    self.context_length,
                    weights_scale,
                    spans,
                    block_shift,
                    max_pages,
                )
            if spec.index_topk <= 2048:
                nemochonk_index_topk(
                    self.ws["scores"],
                    indices_ptr + offset * spec.index_topk * 4,
                    rows,
                    row_start,
                    self.context_length,
                    spec.index_topk,
                    library=build_nemochonk_index(self.weights.target_arch),
                )
            else:
                self.glue.indexer_topk(
                    self.ws["scores"],
                    indices_ptr + offset * spec.index_topk * 4,
                    rows,
                    row_start,
                    self.context_length,
                    spec.index_topk,
                )
        return indices_ptr

    def _pick_experts(self, glue: Any, block: int, tokens: int) -> None:
        spec, weights = self.spec, self.weights
        bias_ptr = (
            weights.ptr(f"b{block}.router_bias")
            if spec.use_load_balancing_bias
            else 0
        )
        glue.router_topk(
            self.ws["router_logits"],
            bias_ptr,
            self.ws["router_ids"],
            self.ws["router_weights"],
            tokens,
            spec.num_experts,
            spec.num_experts_per_tok,
            1 if spec.scoring_func == "softmax" else 0,
            1 if spec.use_load_balancing_bias else 0,
            1 if spec.router_bias_space == "logit" else 0,
            spec.routed_scale,
        )

    def _route_experts(self, block: int, tokens: int, in_order: bool) -> tuple[int, ...] | None:
        """Pick a block's experts and load the missing ones.

        Returns the pool when the batch reads it in routing order; larger
        batches sort by original expert ID and find pooled weights themselves.
        """
        spec, weights = self.spec, self.weights
        self._gemm_bf16(
            self.ws["shortcut_normed"], weights.ptr(f"b{block}.routed_down"),
            self.ws["routed_in"], tokens, spec.hidden_size, spec.expert_latent_dim,
        )
        self._gemm_f32(
            self.ws["shortcut_normed"], weights.ptr(f"b{block}.gate_w"),
            self.ws["router_logits"], tokens, spec.hidden_size, spec.num_experts,
        )
        self._pick_experts(self.glue, block, tokens)
        planned = weights.residency.prepare_block(block, self.ws, tokens, spec.num_experts_per_tok, self.glue)
        if planned or not in_order or block not in weights.residency.caches:
            return None
        return weights.residency.banks(
            weights, block, self.ws["router_ids"], tokens * spec.num_experts_per_tok, self.glue
        )

    def _start_routed_branch(self, block: int, tokens: int) -> bool:
        """Run a small batch's routed experts beside the mixer and shared FFN.

        The branch reads the streams as they were before the mixer and meets
        the rest of the block only at its final write, so it gets its own
        stream. ``_join_routed_branch`` must run before ``routed_update`` is
        read. Returns False when the batch has to run in line.
        """
        spec, weights, ws = self.spec, self.weights, self.ws
        down, gate, up = (
            weights.lowp_for(weights.ptr(f"b{block}.{name}")) for name in ("routed_down", "gate_w", "routed_up")
        )
        if tokens > NEMO_DEDUP_MOE_MAX_TOKENS or not (down and gate and up) or spec.expert_latent_dim > 1024:
            return False
        if self._branch is None:
            stream = self.runtime.stream_create()
            self._branch = (
                NemochonkGlue(weights.target_arch, stream=stream, runtime=self.runtime),
                self.runtime.event_create(), self.runtime.event_create(),
            )
        glue, ready, done = self._branch
        library = build_nemochonk_lowp(weights.target_arch)

        def gemv(x, weight, out, inputs, outputs, f32=False):
            bits, codes, scales = weight
            nemochonk_lowp_gemv(x, codes, scales, out, tokens, inputs, outputs, bits=bits, out_f32=f32,
                                stream=glue.stream, runtime=self.runtime, library=library)

        hidden, latent, inner, top_k = (
            spec.hidden_size, spec.expert_latent_dim, spec.expert_hidden_dim, spec.num_experts_per_tok
        )
        self.runtime.event_record(ready, 0)
        self.runtime.stream_wait_event(glue.stream, ready)
        gemv(ws["shortcut_normed"], down, ws["routed_in"], hidden, latent)
        gemv(ws["shortcut_normed"], gate, ws["router_logits"], hidden, spec.num_experts, True)
        self._pick_experts(glue, block, tokens)
        shared = weights.residency.share(block, ws, tokens, glue)
        w1, s1, w2, s2 = shared.bank if shared else weights.residency.banks(
            weights, block, ws["router_ids"], tokens * top_k, glue)
        if tokens >= 3:
            _run_mxfp4_dedup_small(glue, ws, w1, s1, w2, s2, tokens, top_k, latent, inner,
                                   spec.activation_clamp_scale)
            accum = ws["pair_accum"]
        else:
            accum = ws["grouped_accum"]
            glue.mxfp4_grouped_relu2(ws["routed_in"], w1, s1, ws["router_ids"], ws["grouped_hidden"],
                                     tokens, top_k, latent, inner, spec.activation_clamp_scale)
            glue.mxfp4_grouped_accum(ws["grouped_hidden"], w2, s2, ws["router_ids"], ws["router_weights"],
                                     accum, tokens, top_k, inner, latent)
        norm = weights.ptr(f"b{block}.routed_norm")
        if shared:
            glue.join_experts(accum, ws["router_ids"], shared.mail, norm, ws["routed_latent_norm"],
                              tokens, top_k, latent, shared.sequence, spec.rms_norm_eps)
        else:
            _reduce_moe_output(glue, ws, accum, norm, tokens, top_k, latent, spec.rms_norm_eps)
        gemv(ws["routed_latent_norm"], up, ws["routed_update"], latent, hidden)
        self.runtime.event_record(done, glue.stream)
        return True

    def _join_routed_branch(self) -> None:
        self.runtime.stream_wait_event(0, self._branch[2])

    def _run_mqa_attention(
        self,
        block: int,
        q_ptr: int,
        out_ptr: int,
        start_pos: int,
        tokens: int,
        *,
        slot: int = 0,
        normed_ptr: int,
    ) -> None:
        spec = self.spec
        layer = self.kv_store.layer(block)
        spans = self.kv_store.spans(int(slot))
        block_shift = self.kv_store.block_shift
        max_pages = self.kv_store.max_pages_per_slot
        k_cache = layer.k_cache
        v_cache = layer.v_cache
        k_scales = layer.k_scales
        v_scales = layer.v_scales
        scale = float(spec.head_dim ** -0.5)
        use_flash = tokens >= self.MQA_FLASH_MIN_TOKENS and spec.head_dim % 8 == 0
        use_wmma = (
            use_flash
            and self.fp8_kv_cache
            and not self._exact_arithmetic
            and tokens >= self.MQA_WMMA_MIN_TOKENS
            and spec.num_attention_heads % 16 == 0
            and spec.head_dim == 256
        )
        dense_limit = min(spec.index_topk, 2048)
        sparse_topk = spec.index_topk
        decoded_kv = self.ws.get("decoded_kv", 0)
        decoded_ok = bool(
            decoded_kv and use_wmma and start_pos + tokens <= self._decoded_kv_rows
        )
        if decoded_ok:
            self.glue.decode_kv_fp8_paged(
                k_cache,
                v_cache,
                k_scales,
                v_scales,
                decoded_kv,
                spans,
                min(self.context_length, start_pos + tokens),
                block_shift,
                max_pages,
            )
        if start_pos + tokens <= dense_limit:
            if decoded_ok:
                self.glue.mqa_wmma_attention_decoded_paged(
                    q_ptr, decoded_kv, 0, out_ptr, tokens, start_pos,
                    spec.num_attention_heads, spec.head_dim, 0, scale, 0, spans,
                )
            elif use_wmma:
                self.glue.mqa_wmma_attention_fp8_paged(
                    q_ptr, k_cache, v_cache, k_scales, v_scales, 0, out_ptr,
                    tokens, start_pos, spec.num_attention_heads, spec.head_dim,
                    0, scale, 0, spans, block_shift, max_pages,
                )
            elif use_flash:
                if self.fp8_kv_cache:
                    self.glue.mqa_flash_attention_fp8_paged(
                        q_ptr, k_cache, v_cache, k_scales, v_scales, 0, out_ptr,
                        tokens, start_pos, spec.num_attention_heads, spec.head_dim,
                        0, scale, 0, spans, block_shift, max_pages,
                    )
                else:
                    self.glue.mqa_flash_attention_paged(
                        q_ptr, k_cache, v_cache, 0, out_ptr, tokens, start_pos,
                        spec.num_attention_heads, spec.head_dim, 0, scale, 0,
                        spans, block_shift, max_pages,
                    )
            elif self.fp8_kv_cache:
                self.glue.mqa_dense_attention_fp8_paged(
                    q_ptr, k_cache, v_cache, k_scales, v_scales, out_ptr, tokens,
                    start_pos, spec.num_attention_heads, spec.head_dim, scale,
                    spans, block_shift, max_pages,
                )
            else:
                self.glue.mqa_dense_attention_paged(
                    q_ptr, k_cache, v_cache, out_ptr, tokens, start_pos,
                    spec.num_attention_heads, spec.head_dim, scale, spans,
                    block_shift, max_pages,
                )
        else:
            indices = self._select_indices(
                block, normed_ptr, start_pos, tokens, slot=slot
            )
            if decoded_ok:
                self.glue.mqa_wmma_attention_decoded_paged(
                    q_ptr, decoded_kv, indices, out_ptr, tokens, 0,
                    spec.num_attention_heads, spec.head_dim, sparse_topk,
                    scale, 1, spans,
                )
            elif use_wmma:
                self.glue.mqa_wmma_attention_fp8_paged(
                    q_ptr, k_cache, v_cache, k_scales, v_scales, indices, out_ptr,
                    tokens, 0, spec.num_attention_heads, spec.head_dim, sparse_topk,
                    scale, 1, spans, block_shift, max_pages,
                )
            elif use_flash:
                if self.fp8_kv_cache:
                    self.glue.mqa_flash_attention_fp8_paged(
                        q_ptr, k_cache, v_cache, k_scales, v_scales, indices, out_ptr,
                        tokens, 0, spec.num_attention_heads, spec.head_dim,
                        sparse_topk, scale, 1, spans, block_shift, max_pages,
                    )
                else:
                    self.glue.mqa_flash_attention_paged(
                        q_ptr, k_cache, v_cache, indices, out_ptr, tokens, 0,
                        spec.num_attention_heads, spec.head_dim, sparse_topk, scale,
                        1, spans, block_shift, max_pages,
                    )
            elif self.fp8_kv_cache:
                self.glue.mqa_sparse_attention_fp8_paged(
                    q_ptr, k_cache, v_cache, k_scales, v_scales, indices, out_ptr,
                    tokens, spec.num_attention_heads, spec.head_dim, sparse_topk,
                    scale, spans, block_shift, max_pages,
                )
            else:
                self.glue.mqa_sparse_attention_paged(
                    q_ptr, k_cache, v_cache, indices, out_ptr, tokens,
                    spec.num_attention_heads, spec.head_dim, sparse_topk, scale,
                    spans, block_shift, max_pages,
                )

    # -- forward -----------------------------------------------------------
    @contextmanager
    def _arithmetic(self, exact: bool, *, decode: bool = False) -> Iterator[None]:
        """The kernels of one pass. ``exact`` rows get the values that single steps give them.

        W8 rowtile8/16 and F32 rowtile8 are decode routes. The rows of a prompt keep the
        BF16-trunk / multirow route, so how it is cut into passes cannot change the arithmetic.
        """

        previous = self._exact_arithmetic, self._w8_max_rows, self._decode_batch_active
        self._exact_arithmetic = bool(exact)
        if exact or decode:
            self._w8_max_rows, self._decode_batch_active = 16, True
        try:
            yield
        finally:
            self._exact_arithmetic, self._w8_max_rows, self._decode_batch_active = previous

    def forward(
        self,
        token_ids: Sequence[int],
        *,
        start_pos: int | None = None,
        update_position: bool = True,
        all_logits: bool = False,
        return_hidden: bool = False,
        compute_logits: bool = True,
        save_snapshots: bool = False,
        exact_arithmetic: bool = False,
        images: ImageRows | None = None,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray] | None:
        spec = self.spec
        with self._arithmetic(exact_arithmetic):
            return self._forward_impl(
                token_ids,
                start_pos=start_pos,
                update_position=update_position,
                all_logits=all_logits,
                return_hidden=return_hidden,
                compute_logits=compute_logits,
                save_snapshots=save_snapshots,
                images=images,
            )

    def forward_device(
        self,
        token_ids: Sequence[int],
        *,
        start_pos: int | None = None,
        update_position: bool = True,
        all_logits: bool = False,
        return_hidden: bool = False,
        compute_logits: bool = True,
        save_snapshots: bool = False,
        exact_arithmetic: bool = False,
        hidden_dst: int = 0,
        images: ImageRows | None = None,
        argmax_only: bool = False,
    ) -> tuple[int, int]:
        """Run a forward pass keeping logits and hidden rows on the device.

        Returns ``(logits_ptr, hidden_ptr)``.  ``logits_ptr`` is the device
        workspace row set (one row for ``all_logits=False``, ``tokens`` rows
        for ``all_logits=True`` with at most eight rows).  ``hidden_ptr`` is
        either ``hidden_dst`` or the device final-hidden workspace.
        """

        with self._arithmetic(exact_arithmetic):
            return self._forward_impl(
                token_ids,
                start_pos=start_pos,
                update_position=update_position,
                all_logits=all_logits,
                return_hidden=return_hidden,
                compute_logits=compute_logits,
                save_snapshots=save_snapshots,
                device_outputs=True,
                hidden_dst=int(hidden_dst),
                images=images,
                argmax_only=bool(argmax_only),
            )

    def _lm_head_screen_argmax(self, hidden_ptr: int, rows: int) -> None:
        self.glue.lm_head_screen_argmax(
            hidden_ptr,
            self.weights.ptr("lm_head"),
            self.ws["screen_codes"],
            self.ws["screen_scales"],
            self.ws["screen_radius"],
            self.ws["screen_coarse"],
            self.ws["screen_seed_scores"],
            self.ws["screen_seed_ids"],
            self.ws["screen_cutoff"],
            self.ws["screen_seed_best"],
            self.ws["screen_survivors"],
            self.ws["argmax_ids"],
            0,
            rows,
            self.spec.hidden_size,
            self.spec.vocab_size,
        )

    def row_scores(self, logits_ptr: int, row: int) -> int:
        """FP32 scores of one row of the last pass: its logits, or the greedy screen's estimate of them."""
        scores = self.ws["screen_coarse"] if logits_ptr == self.ws["argmax_ids"] else logits_ptr
        return int(scores) + int(row) * self.spec.vocab_size * 4

    def argmax_logits(self, logits_ptr: int, rows: int) -> list[int]:
        if rows <= 0:
            return []
        if rows > self.MAX_LOGIT_ROWS:
            raise ValueError(
                f"argmax_logits supports at most {self.MAX_LOGIT_ROWS} rows"
            )
        if not logits_ptr:
            raise ValueError("argmax_logits needs a device logits pointer")
        if logits_ptr == self.ws.get("argmax_ids"):
            host = self._argmax_host[:rows]
            self.runtime.memcpy(
                host.ctypes.data,
                logits_ptr,
                rows * 4,
                HipMemcpyKind.DEVICE_TO_HOST,
            )
            return [int(value) for value in host]
        splits = 16 if self.spec.vocab_size >= 4096 else 4
        self.glue.argmax_f32(
            logits_ptr,
            self.ws["argmax_ids"],
            rows,
            self.spec.vocab_size,
            self.ws["argmax_values"],
            self.ws["argmax_indices"],
            splits,
        )
        host = self._argmax_host[:rows]
        self.runtime.memcpy(
            host.ctypes.data,
            self.ws["argmax_ids"],
            rows * 4,
            HipMemcpyKind.DEVICE_TO_HOST,
        )
        return [int(value) for value in host]

    def _bound_queued_work(self, block_pos: int, tokens: int) -> None:
        """Wait every few blocks of a large prompt batch.

        A 4096-token batch of a 422B model is over six seconds of GPU work. One wait for all of it
        looks like a stalled queue to ``gpu_stall``, which remaps the queue after two seconds.
        """
        if block_pos and block_pos % 8 == 0 and tokens >= 1024:
            self.runtime.stream_synchronize(0)

    def _forward_impl(
        self,
        token_ids: Sequence[int],
        *,
        start_pos: int | None = None,
        update_position: bool = True,
        all_logits: bool = False,
        return_hidden: bool = False,
        compute_logits: bool = True,
        save_snapshots: bool = False,
        device_outputs: bool = False,
        hidden_dst: int = 0,
        images: ImageRows | None = None,
        argmax_only: bool = False,
    ) -> Any:
        spec = self.spec
        w = self.weights
        tokens = len(token_ids)
        if tokens <= 0:
            raise ValueError("forward needs at least one token")
        if tokens > self.max_tokens:
            raise ValueError(
                f"forward accepts at most {self.max_tokens} tokens per call, got {tokens}"
            )
        if start_pos is None:
            start_pos = self.position
        start_pos = int(start_pos)
        if start_pos < 0 or start_pos + tokens > self.context_length:
            raise ValueError(
                f"positions {start_pos}..{start_pos + tokens - 1} exceed context "
                f"{self.context_length}"
            )
        if save_snapshots and tokens > self.max_snapshot_tokens:
            raise ValueError(
                f"save_snapshots supports at most {self.max_snapshot_tokens} tokens"
            )
        ids = _validate_token_ids(token_ids, spec.vocab_size)
        if save_snapshots:
            self._ensure_snapshots(self.state)
        if self.kv_store.layers:
            self.kv_store.prepare_write(0, start_pos, tokens)
            self.kv_store.set_live_count(0, start_pos + tokens)
        _select_batch_arrays(self, tokens)
        _upload_token_ids(self.runtime, self.ws["ids"], self._ids_host, ids)
        if tokens > NEMO_DEDUP_MOE_MAX_TOKENS:
            w.residency.begin_batch(tokens, tokens <= self.GROUPED_MAX_TOKENS, self.glue)
        w.embed_tokens(self.glue, self.ws["ids"], self.ws["embed"], tokens)
        if images is not None:
            _write_image_rows(self, images, start_pos, tokens)
        self.glue.repeat_streams(
            self.ws["embed"],
            self.ws["streams_a"],
            tokens,
            spec.hidden_size,
            spec.num_residual_streams,
        )
        streams = self.ws["streams_a"]
        next_streams = self.ws["streams_b"]
        hidden = spec.hidden_size
        streams_count = spec.num_residual_streams
        blocks = spec.blocks

        def next_read_target(block_pos: int, for_ffn: bool):
            block = blocks[block_pos]
            if not for_ffn and block.has_ffn:
                b = block.index
                return (
                    self.ws["ffn_input"],
                    w.ptr(f"b{b}.ffn_read"),
                    w.ptr(f"b{b}.post_norm"),
                    0,
                    0,
                    0,
                )
            if block_pos + 1 < len(blocks):
                nb = blocks[block_pos + 1]
                nbi = nb.index
                if nb.is_moe:
                    return (
                        self.ws["normed"],
                        w.ptr(f"b{nbi}.attn_read"),
                        w.ptr(f"b{nbi}.input_norm"),
                        w.ptr(f"b{nbi}.shortcut_read"),
                        w.ptr(f"b{nbi}.shortcut_norm"),
                        self.ws["shortcut_normed"],
                    )
                return (
                    self.ws["normed"],
                    w.ptr(f"b{nbi}.attn_read"),
                    w.ptr(f"b{nbi}.input_norm"),
                    0,
                    0,
                    0,
                )
            return (
                self.ws["final_hidden"],
                w.ptr("final_read"),
                w.ptr("final_norm"),
                0,
                0,
                0,
            )

        def wide_write_fused(
            streams_in, update, extra_update, write_logit, retention_logit, out,
            has_extra, target,
        ):
            next_out, next_logit, next_norm, next_slogit, next_snorm, next_sout = target
            self.glue.wide_write(
                streams_in,
                update,
                extra_update,
                write_logit,
                retention_logit,
                spec.wide_residual_max_forget,
                out,
                tokens,
                hidden,
                streams_count,
                has_extra,
                next_logit,
                next_norm,
                next_out,
                next_slogit,
                next_snorm,
                next_sout,
                spec.rms_norm_eps,
            )

        if blocks:
            first = blocks[0]
            fb = first.index
            if first.is_moe:
                # Co-compute the attention read and shortcut read from one pass
                # over the block-input residual streams.
                self.glue.wide_read(
                    streams,
                    w.ptr(f"b{fb}.attn_read"),
                    w.ptr(f"b{fb}.input_norm"),
                    self.ws["normed"],
                    tokens,
                    hidden,
                    streams_count,
                    spec.rms_norm_eps,
                    w.ptr(f"b{fb}.shortcut_read"),
                    w.ptr(f"b{fb}.shortcut_norm"),
                    self.ws["shortcut_normed"],
                )
            else:
                self.glue.wide_read(
                    streams,
                    w.ptr(f"b{fb}.attn_read"),
                    w.ptr(f"b{fb}.input_norm"),
                    self.ws["normed"],
                    tokens,
                    hidden,
                    streams_count,
                    spec.rms_norm_eps,
                )
        else:
            self.glue.wide_read(
                streams,
                w.ptr("final_read"),
                w.ptr("final_norm"),
                self.ws["final_hidden"],
                tokens,
                hidden,
                streams_count,
                spec.rms_norm_eps,
            )

        for block_pos, block in enumerate(blocks):
            self._bound_queued_work(block_pos, tokens)
            b = block.index
            branched = block.is_moe and self._start_routed_branch(b, tokens)
            if block.is_moe and not branched:
                in_order = tokens <= self.GROUPED_MAX_TOKENS
                pool = self._route_experts(b, tokens, in_order)
            mixer_next = next_read_target(block_pos, False)
            if block.is_gdp:
                in_rows = spec.gdp_conv_dim + spec.gdp_output_dim
                self._gemm_bf16(
                    self.ws["normed"], w.ptr(f"b{b}.gdp_in_proj"), self.ws["gdp_in"],
                    tokens, hidden, in_rows,
                )
                conv_history, gdp_state, conv_snap, state_snap = self.state["gdp"][b]
                conv_snap_bytes = (spec.gdp_conv_kernel - 1) * spec.gdp_conv_dim * 2
                state_snap_bytes = (
                    spec.gdp_v_heads
                    * spec.gdp_v_head_dim
                    * spec.gdp_qk_head_dim
                    * 4
                )
                self.glue.gdp_conv(
                    self.ws["gdp_in"],
                    w.ptr(f"b{b}.gdp_conv_w"),
                    conv_history,
                    self.ws["gdp_conv"],
                    tokens,
                    spec.gdp_conv_dim,
                    spec.gdp_conv_kernel,
                    in_rows,
                    conv_snap if save_snapshots else 0,
                    tokens if save_snapshots else 0,
                )
                decay_beta_rows = (
                    spec.gdp_v_heads + spec.gdp_v_heads * spec.gdp_num_householder
                )
                self._gemm_bf16(
                    self.ws["normed"], w.ptr(f"b{b}.gdp_decay_beta"),
                    self.ws["decay_beta"], tokens, hidden, decay_beta_rows,
                )
                recurrence_args = (
                    self.ws["gdp_conv"],
                    self.ws["decay_beta"],
                    self.ws["decay_beta"] + spec.gdp_v_heads * 2,
                    w.ptr(f"b{b}.gdp_a_log"),
                    w.ptr(f"b{b}.gdp_dt_bias"),
                    gdp_state,
                    self.ws["gdp_core"],
                    tokens,
                    spec.gdp_v_heads,
                    spec.gdp_qk_head_dim,
                    spec.gdp_v_head_dim,
                    spec.gdp_num_householder,
                    decay_beta_rows,
                    decay_beta_rows,
                    state_snap if save_snapshots else 0,
                    tokens if save_snapshots else 0,
                    self._decay_min,
                )
                if (
                    tokens >= self.GDP_PREFILL_MIN_TOKENS
                    and spec.gdp_num_householder <= self.GDP_PREFILL_MAX_HOUSEHOLDER
                ):
                    self.glue.gdp_recurrence_prefill(*recurrence_args)
                else:
                    self.glue.gdp_recurrence(*recurrence_args)
                self.glue.group_rms_norm_gated(
                    self.ws["gdp_core"],
                    self.ws["gdp_in"] + spec.gdp_conv_dim * 2,
                    w.ptr(f"b{b}.gdp_o_norm"),
                    self.ws["gdp_gated"],
                    tokens,
                    spec.gdp_v_heads,
                    spec.gdp_v_head_dim,
                    spec.rms_norm_eps,
                    gate_stride=in_rows,
                )
                self._gemm_bf16(
                    self.ws["gdp_gated"], w.ptr(f"b{b}.gdp_o_proj"),
                    self.ws["update"], tokens, spec.gdp_output_dim, hidden,
                )
                wide_write_fused(
                    streams,
                    self.ws["update"],
                    0,
                    w.ptr(f"b{b}.attn_write"),
                    w.ptr(f"b{b}.attn_ret"),
                    next_streams,
                    0,
                    mixer_next,
                )
            else:
                q_width = spec.q_width
                kv_width = spec.kv_width
                qkv_rows = q_width + 2 * kv_width
                self._gemm_bf16(
                    self.ws["normed"], w.ptr(f"b{b}.qkv"), self.ws["qkv"],
                    tokens, hidden, qkv_rows,
                )
                self._copy_rows(
                    self.ws["qkv"], qkv_rows, self.ws["q"], q_width,
                    tokens, q_width, 0,
                )
                self._copy_rows(
                    self.ws["qkv"], qkv_rows, self.ws["k"], kv_width,
                    tokens, kv_width, q_width,
                )
                self._copy_rows(
                    self.ws["qkv"], qkv_rows, self.ws["v"], kv_width,
                    tokens, kv_width, q_width + kv_width,
                )
                layer = self.kv_store.layer(b)
                spans = self.kv_store.spans(0)
                block_shift = self.kv_store.block_shift
                max_pages = self.kv_store.max_pages_per_slot
                k_cache = layer.k_cache
                v_cache = layer.v_cache
                k_scales = layer.k_scales
                v_scales = layer.v_scales
                if self.fp8_kv_cache:
                    self.glue.mqa_kv_append_fp8_paged(
                        self.ws["k"],
                        self.ws["v"],
                        k_cache,
                        v_cache,
                        k_scales,
                        v_scales,
                        spans,
                        start_pos,
                        tokens,
                        kv_width,
                        _fp8_kv_block_count(kv_width),
                        spec.dsa_fp8_kv_cache_scale_floor,
                        block_shift,
                        max_pages,
                    )
                else:
                    self.glue.mqa_kv_append_paged(
                        self.ws["k"], self.ws["v"], k_cache, v_cache,
                        spans, start_pos, tokens, kv_width, block_shift, max_pages,
                    )
                if block.has_indexer:
                    self._prepare_indexer_k(b, self.ws["normed"], start_pos, tokens)
                self._run_mqa_attention(
                    b, self.ws["q"], self.ws["attn_out"], start_pos, tokens,
                    slot=0, normed_ptr=self.ws["normed"],
                )
                self._gemm_bf16(
                    self.ws["attn_out"], w.ptr(f"b{b}.attn_o_proj"),
                    self.ws["update"], tokens, q_width, hidden,
                )
                wide_write_fused(
                    streams,
                    self.ws["update"],
                    0,
                    w.ptr(f"b{b}.attn_write"),
                    w.ptr(f"b{b}.attn_ret"),
                    next_streams,
                    0,
                    mixer_next,
                )
            streams, next_streams = next_streams, streams
            if not block.has_ffn:
                continue
            ffn_next = next_read_target(block_pos, True)
            if block.ffn == "dense":
                inter = spec.intermediate_size
                if not self._lowp_dense_pair(
                    self.ws["ffn_input"], w.ptr(f"b{b}.ffn_w1"),
                    w.ptr(f"b{b}.ffn_w2"), self.ws["ffn_update"],
                    tokens, hidden, inter,
                ):
                    self._gemm_bf16(
                        self.ws["ffn_input"], w.ptr(f"b{b}.ffn_w1"), self.ws["ffn_hidden"],
                        tokens, hidden, inter,
                    )
                    self.glue.clamped_relu2(
                        self.ws["ffn_hidden"], self.ws["ffn_hidden"],
                        tokens * inter, spec.activation_clamp_scale,
                    )
                    self._gemm_bf16(
                        self.ws["ffn_hidden"], w.ptr(f"b{b}.ffn_w2"), self.ws["ffn_update"],
                        tokens, inter, hidden,
                    )
                wide_write_fused(
                    streams,
                    self.ws["ffn_update"],
                    0,
                    w.ptr(f"b{b}.ffn_write"),
                    w.ptr(f"b{b}.ffn_ret"),
                    next_streams,
                    0,
                    ffn_next,
                )
            else:
                latent = spec.expert_latent_dim
                top_k = spec.num_experts_per_tok
                # Runs beside the routed branch, before its join.
                shared_inter = spec.expert_hidden_dim * spec.num_shared_experts
                if not self._lowp_dense_pair(
                    self.ws["ffn_input"], w.ptr(f"b{b}.shared_w1"),
                    w.ptr(f"b{b}.shared_w2"), self.ws["ffn_update"],
                    tokens, hidden, shared_inter,
                ):
                    self._gemm_bf16(
                        self.ws["ffn_input"], w.ptr(f"b{b}.shared_w1"),
                        self.ws["ffn_hidden"], tokens, hidden, shared_inter,
                    )
                    self.glue.clamped_relu2(
                        self.ws["ffn_hidden"], self.ws["ffn_hidden"],
                        tokens * shared_inter, spec.activation_clamp_scale,
                    )
                    self._gemm_bf16(
                        self.ws["ffn_hidden"], w.ptr(f"b{b}.shared_w2"),
                        self.ws["ffn_update"], tokens, shared_inter, hidden,
                    )
                expert_hidden = spec.expert_hidden_dim
                if branched:
                    self._join_routed_branch()
                else:
                    moe_accum_ptr = self.ws["pair_accum"]
                    packed = w.packed_experts(b, self.ws, tokens, self.glue)
                    if in_order and not packed:
                        bank_w1, bank_s1, bank_w2, bank_s2 = pool or w.residency.original(w, b)
                    if packed:
                        pass
                    elif 3 <= tokens <= NEMO_DEDUP_MOE_MAX_TOKENS:
                        _run_mxfp4_dedup_small(
                            self.glue,
                            self.ws,
                            bank_w1,
                            bank_s1,
                            bank_w2,
                            bank_s2,
                            tokens,
                            top_k,
                            latent,
                            expert_hidden,
                            spec.activation_clamp_scale,
                        )
                    elif NEMO_DEDUP_MOE_MAX_TOKENS < tokens <= self.GROUPED_MAX_TOKENS and _stage_grouped_experts(
                        w, b, self.ws, self.glue, tokens, top_k, latent, expert_hidden, spec.activation_clamp_scale
                    ):
                        moe_accum_ptr = self.ws["grouped_accum"]
                    elif tokens <= self.GROUPED_MAX_TOKENS:
                        self.glue.mxfp4_grouped_relu2(
                            self.ws["routed_in"],
                            bank_w1,
                            bank_s1,
                            self.ws["router_ids"],
                            self.ws["grouped_hidden"],
                            tokens,
                            top_k,
                            latent,
                            expert_hidden,
                            spec.activation_clamp_scale,
                        )
                        self.glue.mxfp4_grouped_accum(
                            self.ws["grouped_hidden"],
                            bank_w2,
                            bank_s2,
                            self.ws["router_ids"],
                            self.ws["router_weights"],
                            self.ws["grouped_accum"],
                            tokens,
                            top_k,
                            expert_hidden,
                            latent,
                        )
                        moe_accum_ptr = self.ws["grouped_accum"]
                    else:
                        _run_sorted_experts(self, b, tokens, top_k, latent, expert_hidden)
                    _reduce_moe_output(
                        self.glue,
                        self.ws,
                        moe_accum_ptr,
                        w.ptr(f"b{b}.routed_norm"),
                        tokens,
                        top_k,
                        latent,
                        spec.rms_norm_eps,
                    )
                    self._gemm_bf16(
                        self.ws["routed_latent_norm"], w.ptr(f"b{b}.routed_up"),
                        self.ws["routed_update"], tokens, latent, hidden,
                    )
                wide_write_fused(
                    streams,
                    self.ws["routed_update"],
                    self.ws["ffn_update"],
                    w.ptr(f"b{b}.ffn_write"),
                    w.ptr(f"b{b}.ffn_ret"),
                    next_streams,
                    1,
                    ffn_next,
                )
            streams, next_streams = next_streams, streams
        if update_position:
            self.position = start_pos + tokens
        hidden_ptr = 0
        if hidden_dst:
            if hidden_dst != self.ws["final_hidden"]:
                _memcpy_async_or_sync(
                    self.runtime,
                    int(hidden_dst),
                    self.ws["final_hidden"],
                    tokens * hidden * 2,
                    HipMemcpyKind.DEVICE_TO_DEVICE,
                )
            hidden_ptr = int(hidden_dst)
        elif return_hidden:
            hidden_ptr = self.ws["final_hidden"]
        if device_outputs:
            if not compute_logits:
                return 0, hidden_ptr
            lm_head = w.ptr("lm_head")
            if (
                argmax_only
                and self._lm_head_screen_enabled
                and (tokens if all_logits else 1) <= 8
            ):
                if all_logits:
                    if tokens > self.MAX_LOGIT_ROWS:
                        raise ValueError(
                            "device all_logits supports at most "
                            f"{self.MAX_LOGIT_ROWS} rows"
                        )
                    self._lm_head_screen_argmax(self.ws["final_hidden"], tokens)
                else:
                    self._lm_head_screen_argmax(
                        self.ws["final_hidden"] + (tokens - 1) * hidden * 2, 1
                    )
                return self.ws["argmax_ids"], hidden_ptr
            if all_logits:
                if tokens > self.MAX_LOGIT_ROWS:
                    raise ValueError(
                        "device all_logits supports at most "
                        f"{self.MAX_LOGIT_ROWS} rows"
                    )
                self._gemm_f32(
                    self.ws["final_hidden"],
                    lm_head,
                    self.ws["logits"],
                    tokens,
                    hidden,
                    spec.vocab_size,
                )
            else:
                self._gemm_f32(
                    self.ws["final_hidden"] + (tokens - 1) * hidden * 2,
                    lm_head,
                    self.ws["logits"],
                    1,
                    hidden,
                    spec.vocab_size,
                )
            return self.ws["logits"], hidden_ptr
        if not compute_logits:
            if return_hidden:
                hidden_out = np.empty((tokens, hidden), dtype=np.uint16)
                self._memcpy_d2h(hidden_out, self.ws["final_hidden"])
                hidden_f32 = bf16_bits_to_float32(hidden_out.reshape(-1)).reshape(tokens, hidden)
                return hidden_f32
            return None
        lm_head = w.ptr("lm_head")
        if all_logits:
            output = np.empty((tokens, spec.vocab_size), dtype=np.float32)
            chunk = 8
            for offset in range(0, tokens, chunk):
                rows = min(chunk, tokens - offset)
                self._gemm_f32(
                    self.ws["final_hidden"] + offset * hidden * 2,
                    lm_head,
                    self.ws["logits"],
                    rows,
                    hidden,
                    spec.vocab_size,
                )
                host_rows = self._logits_multi_host[:rows]
                self._memcpy_d2h(host_rows, self.ws["logits"])
                output[offset : offset + rows] = host_rows
            logits = output
        else:
            self._gemm_f32(
                self.ws["final_hidden"] + (tokens - 1) * hidden * 2,
                lm_head,
                self.ws["logits"],
                1,
                hidden,
                spec.vocab_size,
            )
            self._memcpy_d2h(self._logits_host, self.ws["logits"])
            logits = self._logits_host[None, :].copy()
        if return_hidden:
            hidden_out = np.empty((tokens, hidden), dtype=np.uint16)
            self._memcpy_d2h(hidden_out, self.ws["final_hidden"])
            hidden_f32 = bf16_bits_to_float32(hidden_out.reshape(-1)).reshape(tokens, hidden)
            return logits, hidden_f32
        return logits



    def copy_logits_row(self, logits_ptr: int, row_index: int, rows: int) -> np.ndarray:
        if row_index < 0 or row_index >= rows:
            raise ValueError("logits row index out of range")
        if not logits_ptr:
            raise ValueError("copy_logits_row needs a device logits pointer")
        host = np.empty((self.spec.vocab_size,), dtype=np.float32)
        self.runtime.memcpy(
            host.ctypes.data,
            int(logits_ptr) + int(row_index) * self.spec.vocab_size * 4,
            host.nbytes,
            HipMemcpyKind.DEVICE_TO_HOST,
        )
        return host

    def forward_batch(
        self,
        segments: Sequence[NemochonkBatchSegment],
        *,
        all_logits: bool = False,
        compute_logits: bool = True,
        return_hidden: bool = False,
        hidden_dst: int = 0,
        segment_hidden_dsts: Sequence[int] | None = None,
        logit_segment_indices: Sequence[int] | None = None,
        exact_arithmetic: bool = False,
        save_snapshots: bool = False,
        argmax_only: bool = False,
    ) -> tuple[int, int]:
        """Run one batched resident forward over per-slot token segments.

        Each segment carries its own state slot and start position, so decode
        rows for independent requests share every weight read while keeping
        GDP/MQA state isolated.
        """

        with self._arithmetic(exact_arithmetic, decode=all(len(segment.token_ids) == 1 for segment in segments)):
            return self._forward_batch_impl(
                segments,
                all_logits=all_logits,
                compute_logits=compute_logits,
                return_hidden=return_hidden,
                device_outputs=True,
                hidden_dst=int(hidden_dst),
                segment_hidden_dsts=segment_hidden_dsts,
                logit_segment_indices=logit_segment_indices,
                save_snapshots=save_snapshots,
                argmax_only=bool(argmax_only),
            )

    def _forward_batch_impl(
        self,
        segments: Sequence[NemochonkBatchSegment],
        *,
        all_logits: bool = False,
        compute_logits: bool = True,
        return_hidden: bool = False,
        device_outputs: bool = True,
        hidden_dst: int = 0,
        segment_hidden_dsts: Sequence[int] | None = None,
        logit_segment_indices: Sequence[int] | None = None,
        save_snapshots: bool = False,
        argmax_only: bool = False,
    ) -> Any:
        spec = self.spec
        w = self.weights
        if not segments:
            raise ValueError("forward_batch needs at least one segment")
        parsed: list[tuple[int, np.ndarray, int, int, int]] = []
        total_tokens = 0
        for segment in segments:
            slot = int(segment.slot)
            if slot < 0 or slot >= self.state_slots:
                raise ValueError(
                    f"state slot {slot} is outside 0..{self.state_slots - 1}"
                )
            ids = _validate_token_ids(segment.token_ids, spec.vocab_size)
            rows = len(ids)
            if rows <= 0:
                raise ValueError("forward_batch segments need at least one token")
            start_pos = int(segment.start_pos)
            if start_pos < 0 or start_pos + rows > self.context_length:
                raise ValueError(
                    f"positions {start_pos}..{start_pos + rows - 1} exceed context "
                    f"{self.context_length}"
                )
            if save_snapshots and rows > self.max_snapshot_tokens:
                raise ValueError(
                    f"save_snapshots supports at most {self.max_snapshot_tokens} tokens per segment"
                )
            parsed.append((slot, ids, start_pos, rows, total_tokens))
            total_tokens += rows
        if len({item[0] for item in parsed}) != len(parsed):
            raise ValueError("forward_batch requires one segment per state slot")
        if total_tokens > self.max_tokens:
            raise ValueError(
                f"forward_batch accepts at most {self.max_tokens} tokens per call, got {total_tokens}"
            )
        if all_logits and total_tokens > self.MAX_LOGIT_ROWS:
            raise ValueError(
                "device all_logits supports at most "
                f"{self.MAX_LOGIT_ROWS} rows"
            )
        resolved_segment_hidden: tuple[int, ...] | None = None
        if segment_hidden_dsts is not None:
            if hidden_dst:
                raise ValueError(
                    "forward_batch cannot combine hidden_dst and segment_hidden_dsts"
                )
            resolved_segment_hidden = tuple(int(value) for value in segment_hidden_dsts)
            if len(resolved_segment_hidden) != len(parsed):
                raise ValueError(
                    "segment_hidden_dsts must have one entry per segment"
                )
            if any(value < 0 for value in resolved_segment_hidden):
                raise ValueError("segment_hidden_dsts entries must be non-negative")
        resolved_logit_indices: tuple[int, ...] | None = None
        if logit_segment_indices is not None:
            if all_logits:
                raise ValueError(
                    "forward_batch cannot combine all_logits and logit_segment_indices"
                )
            resolved_logit_indices = tuple(int(value) for value in logit_segment_indices)
            if not resolved_logit_indices:
                raise ValueError("logit_segment_indices must not be empty")
            if len(set(resolved_logit_indices)) != len(resolved_logit_indices):
                raise ValueError("logit_segment_indices entries must be unique")
            if any(
                value < 0 or value >= len(parsed)
                for value in resolved_logit_indices
            ):
                raise ValueError(
                    "logit_segment_indices entries must index a segment"
                )
            if len(resolved_logit_indices) > self.MAX_LOGIT_ROWS:
                raise ValueError(
                    "logit_segment_indices supports at most "
                    f"{self.MAX_LOGIT_ROWS} rows"
                )
        if save_snapshots:
            for slot, *_ in parsed:
                self._ensure_snapshots(self._state_slots[slot])
        if self.kv_store.layers:
            for slot, _ids, start_pos, rows, _row_offset in parsed:
                self.kv_store.prepare_write(slot, start_pos, rows)
                self.kv_store.set_live_count(slot, start_pos + rows)
        if len(parsed) == 1:
            all_ids = parsed[0][1]
        else:
            all_ids = np.concatenate([item[1] for item in parsed])
        _select_batch_arrays(self, total_tokens)
        _upload_token_ids(self.runtime, self.ws["ids"], self._ids_host, all_ids)
        # Larger verification batches reuse expert weights better through
        # the sorted path; its per-pair accumulation is bitwise equal.
        use_grouped_moe = total_tokens <= self.GROUPED_MAX_TOKENS and not (
            self._exact_arithmetic and total_tokens >= 8
        )
        if total_tokens > NEMO_DEDUP_MOE_MAX_TOKENS:
            w.residency.begin_batch(total_tokens, use_grouped_moe, self.glue)
        w.embed_tokens(self.glue, self.ws["ids"], self.ws["embed"], total_tokens)
        for segment, (_slot, _ids, start_pos, rows, row_offset) in zip(segments, parsed, strict=True):
            if segment.images is not None:
                _write_image_rows(self, segment.images, start_pos, rows, row=row_offset)
        self.glue.repeat_streams(
            self.ws["embed"],
            self.ws["streams_a"],
            total_tokens,
            spec.hidden_size,
            spec.num_residual_streams,
        )
        streams = self.ws["streams_a"]
        next_streams = self.ws["streams_b"]
        hidden = spec.hidden_size
        streams_count = spec.num_residual_streams
        blocks = spec.blocks

        def next_read_target(block_pos: int, for_ffn: bool):
            block = blocks[block_pos]
            if not for_ffn and block.has_ffn:
                b = block.index
                return (
                    self.ws["ffn_input"],
                    w.ptr(f"b{b}.ffn_read"),
                    w.ptr(f"b{b}.post_norm"),
                    0,
                    0,
                    0,
                )
            if block_pos + 1 < len(blocks):
                nb = blocks[block_pos + 1]
                nbi = nb.index
                if nb.is_moe:
                    return (
                        self.ws["normed"],
                        w.ptr(f"b{nbi}.attn_read"),
                        w.ptr(f"b{nbi}.input_norm"),
                        w.ptr(f"b{nbi}.shortcut_read"),
                        w.ptr(f"b{nbi}.shortcut_norm"),
                        self.ws["shortcut_normed"],
                    )
                return (
                    self.ws["normed"],
                    w.ptr(f"b{nbi}.attn_read"),
                    w.ptr(f"b{nbi}.input_norm"),
                    0,
                    0,
                    0,
                )
            return (
                self.ws["final_hidden"],
                w.ptr("final_read"),
                w.ptr("final_norm"),
                0,
                0,
                0,
            )

        def wide_write_fused(
            streams_in, update, extra_update, write_logit, retention_logit, out,
            has_extra, target,
        ):
            next_out, next_logit, next_norm, next_slogit, next_snorm, next_sout = target
            self.glue.wide_write(
                streams_in,
                update,
                extra_update,
                write_logit,
                retention_logit,
                spec.wide_residual_max_forget,
                out,
                total_tokens,
                hidden,
                streams_count,
                has_extra,
                next_logit,
                next_norm,
                next_out,
                next_slogit,
                next_snorm,
                next_sout,
                spec.rms_norm_eps,
            )

        if blocks:
            first = blocks[0]
            fb = first.index
            if first.is_moe:
                self.glue.wide_read(
                    streams,
                    w.ptr(f"b{fb}.attn_read"),
                    w.ptr(f"b{fb}.input_norm"),
                    self.ws["normed"],
                    total_tokens,
                    hidden,
                    streams_count,
                    spec.rms_norm_eps,
                    w.ptr(f"b{fb}.shortcut_read"),
                    w.ptr(f"b{fb}.shortcut_norm"),
                    self.ws["shortcut_normed"],
                )
            else:
                self.glue.wide_read(
                    streams,
                    w.ptr(f"b{fb}.attn_read"),
                    w.ptr(f"b{fb}.input_norm"),
                    self.ws["normed"],
                    total_tokens,
                    hidden,
                    streams_count,
                    spec.rms_norm_eps,
                )
        else:
            self.glue.wide_read(
                streams,
                w.ptr("final_read"),
                w.ptr("final_norm"),
                self.ws["final_hidden"],
                total_tokens,
                hidden,
                streams_count,
                spec.rms_norm_eps,
            )

        for block_pos, block in enumerate(blocks):
            self._bound_queued_work(block_pos, total_tokens)
            b = block.index
            branched = block.is_moe and self._start_routed_branch(b, total_tokens)
            if block.is_moe and not branched:
                in_order = use_grouped_moe or 3 <= total_tokens <= NEMO_DEDUP_MOE_MAX_TOKENS
                pool = self._route_experts(b, total_tokens, in_order)
            mixer_next = next_read_target(block_pos, False)
            if block.is_gdp:
                in_rows = spec.gdp_conv_dim + spec.gdp_output_dim
                self._gemm_bf16(
                    self.ws["normed"], w.ptr(f"b{b}.gdp_in_proj"), self.ws["gdp_in"],
                    total_tokens, hidden, in_rows,
                )
                decay_beta_rows = (
                    spec.gdp_v_heads + spec.gdp_v_heads * spec.gdp_num_householder
                )
                self._gemm_bf16(
                    self.ws["normed"], w.ptr(f"b{b}.gdp_decay_beta"),
                    self.ws["decay_beta"], total_tokens, hidden, decay_beta_rows,
                )
                for slot, _ids, start_pos, rows, row_offset in parsed:
                    state = self._state_slots[slot]
                    conv_history, gdp_state, conv_snap, state_snap = state["gdp"][b]
                    self.glue.gdp_conv(
                        self.ws["gdp_in"] + row_offset * in_rows * 2,
                        w.ptr(f"b{b}.gdp_conv_w"),
                        conv_history,
                        self.ws["gdp_conv"] + row_offset * spec.gdp_conv_dim * 2,
                        rows,
                        spec.gdp_conv_dim,
                        spec.gdp_conv_kernel,
                        in_rows,
                        conv_snap if save_snapshots else 0,
                        rows if save_snapshots else 0,
                    )
                    decay_ptr = self.ws["decay_beta"] + row_offset * decay_beta_rows * 2
                    recurrence_args = (
                        self.ws["gdp_conv"] + row_offset * spec.gdp_conv_dim * 2,
                        decay_ptr,
                        decay_ptr + spec.gdp_v_heads * 2,
                        w.ptr(f"b{b}.gdp_a_log"),
                        w.ptr(f"b{b}.gdp_dt_bias"),
                        gdp_state,
                        self.ws["gdp_core"] + row_offset * spec.gdp_output_dim * 2,
                        rows,
                        spec.gdp_v_heads,
                        spec.gdp_qk_head_dim,
                        spec.gdp_v_head_dim,
                        spec.gdp_num_householder,
                        decay_beta_rows,
                        decay_beta_rows,
                        state_snap if save_snapshots else 0,
                        rows if save_snapshots else 0,
                        self._decay_min,
                    )
                    if (
                        rows >= self.GDP_PREFILL_MIN_TOKENS
                        and spec.gdp_num_householder <= self.GDP_PREFILL_MAX_HOUSEHOLDER
                    ):
                        self.glue.gdp_recurrence_prefill(*recurrence_args)
                    else:
                        self.glue.gdp_recurrence(*recurrence_args)
                self.glue.group_rms_norm_gated(
                    self.ws["gdp_core"],
                    self.ws["gdp_in"] + spec.gdp_conv_dim * 2,
                    w.ptr(f"b{b}.gdp_o_norm"),
                    self.ws["gdp_gated"],
                    total_tokens,
                    spec.gdp_v_heads,
                    spec.gdp_v_head_dim,
                    spec.rms_norm_eps,
                    gate_stride=in_rows,
                )
                self._gemm_bf16(
                    self.ws["gdp_gated"], w.ptr(f"b{b}.gdp_o_proj"),
                    self.ws["update"], total_tokens, spec.gdp_output_dim, hidden,
                )
                wide_write_fused(
                    streams,
                    self.ws["update"],
                    0,
                    w.ptr(f"b{b}.attn_write"),
                    w.ptr(f"b{b}.attn_ret"),
                    next_streams,
                    0,
                    mixer_next,
                )
            else:
                q_width = spec.q_width
                kv_width = spec.kv_width
                qkv_rows = q_width + 2 * kv_width
                self._gemm_bf16(
                    self.ws["normed"], w.ptr(f"b{b}.qkv"), self.ws["qkv"],
                    total_tokens, hidden, qkv_rows,
                )
                self._copy_rows(
                    self.ws["qkv"], qkv_rows, self.ws["q"], q_width,
                    total_tokens, q_width, 0,
                )
                self._copy_rows(
                    self.ws["qkv"], qkv_rows, self.ws["k"], kv_width,
                    total_tokens, kv_width, q_width,
                )
                self._copy_rows(
                    self.ws["qkv"], qkv_rows, self.ws["v"], kv_width,
                    total_tokens, kv_width, q_width + kv_width,
                )
                spans_cache = {}
                for slot, _ids, start_pos, rows, row_offset in parsed:
                    layer = self.kv_store.layer(b)
                    spans = self.kv_store.spans(slot)
                    spans_cache[slot] = spans
                    block_shift = self.kv_store.block_shift
                    max_pages = self.kv_store.max_pages_per_slot
                    k_cache = layer.k_cache
                    v_cache = layer.v_cache
                    k_scales = layer.k_scales
                    v_scales = layer.v_scales
                    k_ptr = self.ws["k"] + row_offset * kv_width * 2
                    v_ptr = self.ws["v"] + row_offset * kv_width * 2
                    q_ptr = self.ws["q"] + row_offset * q_width * 2
                    out_ptr = self.ws["attn_out"] + row_offset * q_width * 2
                    normed_ptr = self.ws["normed"] + row_offset * hidden * 2
                    if self.fp8_kv_cache:
                        self.glue.mqa_kv_append_fp8_paged(
                            k_ptr,
                            v_ptr,
                            k_cache,
                            v_cache,
                            k_scales,
                            v_scales,
                            spans,
                            start_pos,
                            rows,
                            kv_width,
                            _fp8_kv_block_count(kv_width),
                            spec.dsa_fp8_kv_cache_scale_floor,
                            block_shift,
                            max_pages,
                        )
                    else:
                        self.glue.mqa_kv_append_paged(
                            k_ptr, v_ptr, k_cache, v_cache,
                            spans, start_pos, rows, kv_width, block_shift, max_pages,
                        )
                    if block.has_indexer:
                        self._prepare_indexer_k(
                            b, normed_ptr, start_pos, rows, slot=slot
                        )
                    self._run_mqa_attention(
                        b, q_ptr, out_ptr, start_pos, rows,
                        slot=slot, normed_ptr=normed_ptr,
                    )
                self._gemm_bf16(
                    self.ws["attn_out"], w.ptr(f"b{b}.attn_o_proj"),
                    self.ws["update"], total_tokens, q_width, hidden,
                )
                wide_write_fused(
                    streams,
                    self.ws["update"],
                    0,
                    w.ptr(f"b{b}.attn_write"),
                    w.ptr(f"b{b}.attn_ret"),
                    next_streams,
                    0,
                    mixer_next,
                )
            streams, next_streams = next_streams, streams
            if not block.has_ffn:
                continue
            ffn_next = next_read_target(block_pos, True)
            if block.ffn == "dense":
                inter = spec.intermediate_size
                if not self._lowp_dense_pair(
                    self.ws["ffn_input"], w.ptr(f"b{b}.ffn_w1"),
                    w.ptr(f"b{b}.ffn_w2"), self.ws["ffn_update"],
                    total_tokens, hidden, inter,
                ):
                    self._gemm_bf16(
                        self.ws["ffn_input"], w.ptr(f"b{b}.ffn_w1"), self.ws["ffn_hidden"],
                        total_tokens, hidden, inter,
                    )
                    self.glue.clamped_relu2(
                        self.ws["ffn_hidden"], self.ws["ffn_hidden"],
                        total_tokens * inter, spec.activation_clamp_scale,
                    )
                    self._gemm_bf16(
                        self.ws["ffn_hidden"], w.ptr(f"b{b}.ffn_w2"), self.ws["ffn_update"],
                        total_tokens, inter, hidden,
                    )
                wide_write_fused(
                    streams,
                    self.ws["ffn_update"],
                    0,
                    w.ptr(f"b{b}.ffn_write"),
                    w.ptr(f"b{b}.ffn_ret"),
                    next_streams,
                    0,
                    ffn_next,
                )
            else:
                latent = spec.expert_latent_dim
                top_k = spec.num_experts_per_tok
                # Runs beside the routed branch, before its join.
                shared_inter = spec.expert_hidden_dim * spec.num_shared_experts
                if not self._lowp_dense_pair(
                    self.ws["ffn_input"], w.ptr(f"b{b}.shared_w1"),
                    w.ptr(f"b{b}.shared_w2"), self.ws["ffn_update"],
                    total_tokens, hidden, shared_inter,
                ):
                    self._gemm_bf16(
                        self.ws["ffn_input"], w.ptr(f"b{b}.shared_w1"),
                        self.ws["ffn_hidden"], total_tokens, hidden, shared_inter,
                    )
                    self.glue.clamped_relu2(
                        self.ws["ffn_hidden"], self.ws["ffn_hidden"],
                        total_tokens * shared_inter, spec.activation_clamp_scale,
                    )
                    self._gemm_bf16(
                        self.ws["ffn_hidden"], w.ptr(f"b{b}.shared_w2"),
                        self.ws["ffn_update"], total_tokens, shared_inter, hidden,
                    )
                expert_hidden = spec.expert_hidden_dim
                if branched:
                    self._join_routed_branch()
                else:
                    moe_accum_ptr = self.ws["pair_accum"]
                    packed = w.packed_experts(b, self.ws, total_tokens, self.glue)
                    if in_order and not packed:
                        bank_w1, bank_s1, bank_w2, bank_s2 = pool or w.residency.original(w, b)
                    if packed:
                        pass
                    elif 3 <= total_tokens <= NEMO_DEDUP_MOE_MAX_TOKENS:
                        _run_mxfp4_dedup_small(
                            self.glue,
                            self.ws,
                            bank_w1,
                            bank_s1,
                            bank_w2,
                            bank_s2,
                            total_tokens,
                            top_k,
                            latent,
                            expert_hidden,
                            spec.activation_clamp_scale,
                        )
                    elif use_grouped_moe and total_tokens > NEMO_DEDUP_MOE_MAX_TOKENS and _stage_grouped_experts(
                        w, b, self.ws, self.glue, total_tokens, top_k, latent, expert_hidden, spec.activation_clamp_scale
                    ):
                        moe_accum_ptr = self.ws["grouped_accum"]
                    elif use_grouped_moe:
                        self.glue.mxfp4_grouped_relu2(
                            self.ws["routed_in"],
                            bank_w1,
                            bank_s1,
                            self.ws["router_ids"],
                            self.ws["grouped_hidden"],
                            total_tokens,
                            top_k,
                            latent,
                            expert_hidden,
                            spec.activation_clamp_scale,
                        )
                        self.glue.mxfp4_grouped_accum(
                            self.ws["grouped_hidden"],
                            bank_w2,
                            bank_s2,
                            self.ws["router_ids"],
                            self.ws["router_weights"],
                            self.ws["grouped_accum"],
                            total_tokens,
                            top_k,
                            expert_hidden,
                            latent,
                        )
                        moe_accum_ptr = self.ws["grouped_accum"]
                    else:
                        _run_sorted_experts(self, b, total_tokens, top_k, latent, expert_hidden)
                    _reduce_moe_output(
                        self.glue,
                        self.ws,
                        moe_accum_ptr,
                        w.ptr(f"b{b}.routed_norm"),
                        total_tokens,
                        top_k,
                        latent,
                        spec.rms_norm_eps,
                    )
                    self._gemm_bf16(
                        self.ws["routed_latent_norm"], w.ptr(f"b{b}.routed_up"),
                        self.ws["routed_update"], total_tokens, latent, hidden,
                    )
                wide_write_fused(
                    streams,
                    self.ws["routed_update"],
                    self.ws["ffn_update"],
                    w.ptr(f"b{b}.ffn_write"),
                    w.ptr(f"b{b}.ffn_ret"),
                    next_streams,
                    1,
                    ffn_next,
                )
            streams, next_streams = next_streams, streams
        hidden_ptr = 0
        if resolved_segment_hidden is not None:
            for (_slot, _ids, _start_pos, rows, row_offset), dst in zip(
                parsed, resolved_segment_hidden, strict=True
            ):
                if not dst:
                    continue
                _memcpy_async_or_sync(
                    self.runtime,
                    int(dst),
                    self.ws["final_hidden"] + row_offset * hidden * 2,
                    rows * hidden * 2,
                    HipMemcpyKind.DEVICE_TO_DEVICE,
                )
            if return_hidden:
                hidden_ptr = self.ws["final_hidden"]
        elif hidden_dst:
            if hidden_dst != self.ws["final_hidden"]:
                _memcpy_async_or_sync(
                    self.runtime,
                    int(hidden_dst),
                    self.ws["final_hidden"],
                    total_tokens * hidden * 2,
                    HipMemcpyKind.DEVICE_TO_DEVICE,
                )
            hidden_ptr = int(hidden_dst)
        elif return_hidden:
            hidden_ptr = self.ws["final_hidden"]
        if device_outputs:
            if not compute_logits:
                return 0, hidden_ptr
            lm_head = w.ptr("lm_head")
            if (
                argmax_only
                and self._lm_head_screen_enabled
                and (total_tokens if all_logits else 1) <= 8
            ):
                if resolved_logit_indices is not None:
                    raise ValueError(
                        "argmax_only cannot combine with logit_segment_indices"
                    )
                if all_logits:
                    self._lm_head_screen_argmax(
                        self.ws["final_hidden"], total_tokens
                    )
                else:
                    self._lm_head_screen_argmax(
                        self.ws["final_hidden"]
                        + (total_tokens - 1) * hidden * 2,
                        1,
                    )
                return self.ws["argmax_ids"], hidden_ptr
            if all_logits:
                self._gemm_f32(
                    self.ws["final_hidden"],
                    lm_head,
                    self.ws["logits"],
                    total_tokens,
                    hidden,
                    spec.vocab_size,
                )
            elif resolved_logit_indices is not None:
                lm_rows = self.ws["lm_rows"]
                for out_index, segment_index in enumerate(resolved_logit_indices):
                    _slot, _ids, _start_pos, rows, row_offset = parsed[segment_index]
                    _memcpy_async_or_sync(
                        self.runtime,
                        lm_rows + out_index * hidden * 2,
                        self.ws["final_hidden"]
                        + (row_offset + rows - 1) * hidden * 2,
                        hidden * 2,
                        HipMemcpyKind.DEVICE_TO_DEVICE,
                    )
                self._gemm_f32(
                    lm_rows,
                    lm_head,
                    self.ws["logits"],
                    len(resolved_logit_indices),
                    hidden,
                    spec.vocab_size,
                )
            else:
                self._gemm_f32(
                    self.ws["final_hidden"] + (total_tokens - 1) * hidden * 2,
                    lm_head,
                    self.ws["logits"],
                    1,
                    hidden,
                    spec.vocab_size,
                )
            return self.ws["logits"], hidden_ptr
        raise NotImplementedError("forward_batch host outputs are not supported")



class NemochonkMTPDeviceRunner:
    """Single-layer sequential MTP drafter with its own MQA/indexer cache."""

    MAX_PREFILL_TOKENS = 512
    SCORE_BUFFER_BYTES = 64 * 1024 * 1024
    GROUPED_MAX_TOKENS = 64
    MQA_FLASH_MIN_TOKENS = 16
    MQA_WMMA_MIN_TOKENS = 16

    def __init__(
        self,
        spec: NemochonkSpec,
        weights: NemochonkDeviceWeights,
        *,
        context_length: int | None = None,
        glue: NemochonkGlue | None = None,
        fp8_indexer: bool | None = None,
        fp8_kv_cache: bool | None = None,
        state_slots: int = 1,
        kv_page_size: int = KV_PAGE_SIZE,
        kv_pool_pages: int | None = None,
    ) -> None:
        self.spec = spec
        self.weights = weights
        self.runtime = weights.runtime
        if spec.mtp is None:
            raise NemochonkDeviceError("checkpoint declares no MTP head")
        if spec.mtp.n_layers != 1:
            raise NemochonkCapabilityMiss(
                f"MTP n_layers={spec.mtp.n_layers} is not implemented"
            )
        if spec.mtp.dsa_topk > 2048:
            raise NemochonkCapabilityMiss("MTP index_topk exceeds the 2048-key tile")
        self.fp8_indexer, self.fp8_kv_cache = _resolve_fp8_flags(
            spec.mtp.dsa_fp8_indexer,
            spec.mtp.dsa_fp8_kv_cache,
            fp8_indexer,
            fp8_kv_cache,
        )
        self.context_length = int(
            context_length
            if context_length is not None
            else min(spec.max_position_embeddings, 8192)
        )
        self.max_tokens = min(self.MAX_PREFILL_TOKENS, self.context_length)
        self.glue = glue or NemochonkGlue(weights.target_arch, runtime=self.runtime)
        self.allocator = DeviceAllocator(self.runtime)
        self.state_slots = int(state_slots)
        if self.state_slots < 1 or self.state_slots > 8:
            raise ValueError("MTP state_slots must be in 1..8")
        self.kv_page_size = int(kv_page_size)
        if self.kv_page_size <= 0 or self.kv_page_size & (self.kv_page_size - 1):
            raise ValueError("kv_page_size must be a positive power of two")
        self.kv_pool_pages = None if kv_pool_pages is None else int(kv_pool_pages)
        self.position = 0
        self._positions = [0] * self.state_slots
        self.ws: dict[str, int] = {}
        self.draft_w8_head: tuple[int, int, int] | None = None
        self.draft_lowp_head: tuple[int, int, int] | None = None
        self._draft_priors: int = 0
        self._draft_prior_slots: set[int] = set()
        self._draft_band_prefix: int = 0
        self._draft_band_tail_count: int = 0
        self._draft_band_prefix_logits: int = 0
        self._draft_band_tail_scores: int = 0
        self._draft_band_tail_ids: int = 0
        self._draft_band_probs: int = 0
        self._probs_ready = False  # Whether the last drafts left their probabilities.
        self._batch_draft_active = False
        try:
            self._allocate_workspace()
            self._allocate_state()
        except BaseException:
            self.close()  # For ``PromptReuse.with_room``, which tries again.
            raise

    def _alloc_bf16(self, name: str, count: int) -> int:
        ptr = self.allocator.alloc(max(1, int(count)) * 2)
        self.ws[name] = ptr
        return ptr

    def _alloc_f32(self, name: str, count: int) -> int:
        ptr = self.allocator.alloc(max(1, int(count)) * 4)
        self.ws[name] = ptr
        return ptr

    def _alloc_i32(self, name: str, count: int) -> int:
        ptr = self.allocator.alloc(max(1, int(count)) * 4)
        self.ws[name] = ptr
        return ptr

    def enable_w8_lm_head(
        self, weight_ptr: int, scale_ptr: int, *, threads: int = 256
    ) -> None:
        """Use the fused W8A16 LM-head argmax for draft candidates only."""

        if threads not in {128, 256, 512}:
            raise ValueError("W8A16 draft head threads must be 128, 256, or 512")
        if int(weight_ptr) <= 0 or int(scale_ptr) <= 0:
            raise ValueError("W8A16 draft head pointers must be non-zero")
        blocks = lm_head_argmax_stage1_blocks(
            self.spec.vocab_size, threads=threads
        )
        scratch_rows = max(1, int(self.state_slots))
        self.ws["draft_block_values"] = self.allocator.alloc(
            blocks * scratch_rows * 4
        )
        self.ws["draft_block_indices"] = self.allocator.alloc(
            blocks * scratch_rows * 4
        )
        self.draft_w8_head = (int(weight_ptr), int(scale_ptr), int(threads))

    def enable_lowp_lm_head(
        self, bits: int, weight_ptr: int, scale_ptr: int
    ) -> None:
        """Use the packed G32 GEMV plus argmax for draft candidates only."""

        if int(bits) not in (4, 5, 6):
            raise ValueError("lowp draft head bits must be 4, 5, or 6")
        if int(weight_ptr) <= 0 or int(scale_ptr) <= 0:
            raise ValueError("lowp draft head pointers must be non-zero")
        self.draft_lowp_head = (int(bits), int(weight_ptr), int(scale_ptr))
        self._draft_prior_slots.clear()
        self._draft_band_prefix = 0
        self._draft_band_tail_count = 0
        vocab = int(self.spec.vocab_size)
        hidden = int(self.spec.hidden_size)
        # Every prefix row is scored, and of each later band of 32 IDs the one the
        # target scored highest for the token before. On Flash 422B that holds
        # 98.8% of the right drafts, and 89.6% with a prefix of 4096.
        prefix = 65536
        if (
            int(bits) == 4
            and vocab > prefix
            and vocab % 32 == 0
            and hidden % 128 == 0
        ):
            tail_count = (vocab - prefix) // 32
            self._draft_band_prefix = prefix
            self._draft_band_tail_count = tail_count
            self._draft_band_prefix_logits = self.allocator.alloc(8 * prefix * 4)
            self._draft_band_tail_scores = self.allocator.alloc(
                8 * tail_count * 4
            )
            self._draft_band_tail_ids = self.allocator.alloc(
                8 * tail_count * 4
            )
            self._draft_band_probs = self.allocator.alloc(8 * 4)
            self._draft_priors = self.allocator.alloc(self.state_slots * vocab * 4)

    def set_draft_prior(self, scores_ptr: int, *, slot: int = 0) -> None:
        """Keep the target's scores for the last token of ``slot``. They pick the rows its drafts score."""

        if self._draft_band_prefix:
            size = int(self.spec.vocab_size) * 4
            _memcpy_async_or_sync(
                self.runtime, self._draft_priors + int(slot) * size, int(scores_ptr), size,
                HipMemcpyKind.DEVICE_TO_DEVICE,
            )
            self._draft_prior_slots.add(int(slot))

    def _draft_lowp_argmax(self, hidden_ptr: int, slots: Sequence[int]) -> None:
        """Draft tokens of the rows at ``hidden_ptr``, one for each of ``slots``."""

        assert self.draft_lowp_head is not None
        bits, codes, scales = self.draft_lowp_head
        vocab = int(self.spec.vocab_size)
        hidden = int(self.spec.hidden_size)
        rows = len(slots)
        self._probs_ready = bool(self._draft_band_prefix) and self._draft_prior_slots.issuperset(slots)
        if self._probs_ready:
            for row, slot in enumerate(slots):
                nemochonk_lowp_draft_argmax(
                    hidden_ptr + row * hidden * 2,
                    codes,
                    scales,
                    self._draft_priors + int(slot) * vocab * 4,
                    1,
                    hidden,
                    vocab,
                    prefix=self._draft_band_prefix,
                    tail_count=self._draft_band_tail_count,
                    prefix_logits_ptr=self._draft_band_prefix_logits,
                    tail_ids_ptr=self._draft_band_tail_ids,
                    tail_scores_ptr=self._draft_band_tail_scores,
                    out_ids_ptr=self.ws["argmax_ids"] + row * 4,
                    out_probs_ptr=self._draft_band_probs + row * 4,
                    runtime=self.runtime,
                    library=build_nemochonk_lowp(self.weights.target_arch),
                )
            return
        nemochonk_lowp_gemv(
            hidden_ptr,
            codes,
            scales,
            self.ws["logits"],
            rows,
            hidden,
            vocab,
            bits=bits,
            out_f32=True,
            runtime=self.runtime,
            library=build_nemochonk_lowp(self.weights.target_arch),
        )
        splits = 16 if vocab >= 4096 else 4
        self.glue.argmax_f32(
            self.ws["logits"],
            self.ws["argmax_ids"],
            rows,
            vocab,
            self.ws["argmax_values"],
            self.ws["argmax_indices"],
            splits,
        )

    def _allocate_workspace(self) -> None:
        spec = self.spec
        mtp = spec.mtp
        assert mtp is not None
        t = self.max_tokens
        hidden = spec.hidden_size
        latent = spec.expert_latent_dim
        expert_hidden = spec.expert_hidden_dim
        self._alloc_i32("ids", t)
        self._alloc_i32("expert_offsets", spec.num_experts + 1)
        self._alloc_i32("chunk_count", 1)
        grouped_t = self.GROUPED_MAX_TOKENS
        self._alloc_bf16(
            "grouped_hidden",
            grouped_t * spec.num_experts_per_tok * expert_hidden,
        )
        self._alloc_f32(
            "grouped_accum", grouped_t * spec.num_experts_per_tok * latent
        )
        self._alloc_bf16("final_hidden", t * hidden)
        self._alloc_f32("logits", 8 * spec.vocab_size)
        self._alloc_i32("argmax_ids", 8)
        self._alloc_f32("argmax_values", 8 * 16)
        self._alloc_i32("argmax_indices", 8 * 16)
        max_score_rows = max(
            1,
            min(t, self.SCORE_BUFFER_BYTES // max(1, 4 * self.context_length)),
        )
        self.sparse_score_rows = max_score_rows
        self._alloc_f32("scores", max_score_rows * self.context_length)
        self._alloc_bf16("moe_activation", 65536)
        self.glue.init_moe_activation(
            self.ws["moe_activation"], float(spec.activation_clamp_scale)
        )
        _allocate_batch_arrays(self, _draft_batch_arrays)
        self._ids_host = np.zeros(t, dtype=np.int32)
        self._logits_host = np.zeros((spec.vocab_size,), dtype=np.float32)
        self._logits_multi_host = np.zeros((8, spec.vocab_size), dtype=np.float32)
        self._argmax_host = np.zeros(8, dtype=np.int32)

    def _allocate_state(self) -> None:
        spec = self.spec
        mtp = spec.mtp
        assert mtp is not None
        max_pages = (
            self.context_length + self.kv_page_size - 1
        ) // self.kv_page_size
        pool_pages = (
            # Room for the pages of stored prefixes; the pool reclaims them when it runs out.
            (self.state_slots + 4) * max_pages
            if self.kv_pool_pages is None
            else self.kv_pool_pages
        )
        self.kv_store = _NemochonkPagedKVStore(
            self.allocator,
            self.runtime,
            context_length=self.context_length,
            page_size=self.kv_page_size,
            max_pages_per_slot=max_pages,
            num_slots=self.state_slots,
            pool_pages=pool_pages,
            storage_dtype=DType.INT8 if self.fp8_kv_cache else DType.BF16,
            glue=self.glue,
        )
        self.kv_store.add_layer(
            0,
            kv_width=spec.kv_width,
            fp8_kv=self.fp8_kv_cache,
            has_indexer=True,
            indexer_width=mtp.dsa_head_dim,
            fp8_indexer=self.fp8_indexer,
        )

    def reset_slot(self, slot: int) -> None:
        slot = int(slot)
        if slot < 0 or slot >= self.state_slots:
            raise ValueError(f"MTP state slot {slot} is outside 0..{self.state_slots - 1}")
        self.kv_store.reset_slot(slot)
        self._draft_prior_slots.discard(slot)
        self._positions[slot] = 0
        if slot == 0:
            self.position = 0

    def reset(self) -> None:
        for slot in range(self.state_slots):
            self.reset_slot(slot)

    def position_for(self, slot: int = 0) -> int:
        return int(self._positions[int(slot)])

    def set_position(self, position: int, *, slot: int = 0) -> None:
        slot = int(slot)
        value = max(0, min(int(position), self.context_length))
        self._positions[slot] = value
        if slot == 0:
            self.position = value

    def trim(self, position: int, *, slot: int = 0) -> None:
        self.set_position(position, slot=slot)

    def close(self) -> None:
        self.allocator.free_all()

    def _memcpy_h2d(self, dst: int, array: np.ndarray) -> None:
        array = np.ascontiguousarray(array)
        self.runtime.memcpy(dst, array.ctypes.data, array.nbytes, HipMemcpyKind.HOST_TO_DEVICE)

    def _memcpy_d2h(self, array: np.ndarray, src: int) -> None:
        array = np.ascontiguousarray(array)
        self.runtime.memcpy(array.ctypes.data, src, array.nbytes, HipMemcpyKind.DEVICE_TO_HOST)

    def _gemm_bf16_rowtile(self, x: int, weight: int, out: int, rows: int,
                           in_features: int, out_features: int) -> None:
        _gemm_bf16_rowtile4(
            self.runtime, x, weight, out, rows, in_features, out_features
        )

    def _gemm_bf16(self, x: int, weight: int, out: int, rows: int, in_features: int, out_features: int) -> None:
        lowp = self.weights.lowp_for(weight)
        if (
            lowp is not None
            and rows <= 8
            and in_features % 128 == 0
        ):
            bits, codes, scales = lowp
            nemochonk_lowp_gemv(
                x,
                codes,
                scales,
                out,
                rows,
                in_features,
                out_features,
                bits=bits,
                runtime=self.runtime,
                library=build_nemochonk_lowp(self.weights.target_arch),
            )
            return
        w8 = self.weights.w8_for(weight)
        if w8 is not None and (
            rows <= 4 or (self._batch_draft_active and rows <= 16)
        ):
            _gemm_bf16_w8(
                self.runtime,
                x,
                w8[0],
                w8[1],
                out,
                rows,
                in_features,
                out_features,
            )
            return
        if rows == 1:
            dense_gemv_out_bf16(
                x, weight, out, 1, in_features, out_features, runtime=self.runtime
            )
            return
        if rows <= 24:
            if _small_rows_wmma_uses_m64(rows, in_features, out_features):
                dense_prefill_bf16_wmma_out_bf16_m64(
                    x, weight, out, rows, in_features, out_features, runtime=self.runtime
                )
            else:
                _gemm_bf16_rowtile_small(
                    self.runtime, x, weight, out, rows, in_features, out_features
                )
            return
        if in_features % 32 == 0:
            if _prefill_skinny_rows_use_rowtile(rows, out_features):
                self._gemm_bf16_rowtile(x, weight, out, rows, in_features, out_features)
            elif _prefill_wmma_uses_m64(rows, out_features):
                if out_features < 1024:
                    if _prefill_narrow_uses_w32(rows, out_features):
                        dense_prefill_bf16_wmma_bf16_out(
                            x, weight, out, rows, in_features, out_features,
                            runtime=self.runtime,
                        )
                    else:
                        dense_prefill_bf16_wmma_out_bf16(
                            x, weight, out, rows, in_features, out_features,
                            runtime=self.runtime,
                        )
                else:
                    dense_prefill_bf16_wmma_out_bf16_m64(
                        x, weight, out, rows, in_features, out_features, runtime=self.runtime
                    )
            elif _prefill_bf16_uses_256x64(rows, out_features):
                dense_prefill_bf16_wmma256x64_out_bf16(
                    x, weight, out, rows, in_features, out_features, runtime=self.runtime
                )
            else:
                dense_prefill_bf16_wmma_out_bf16(
                    x, weight, out, rows, in_features, out_features, runtime=self.runtime
                )
            return
        self._gemm_bf16_rowtile(x, weight, out, rows, in_features, out_features)

    def _gemm_f32(self, x: int, weight: int, out: int, rows: int, in_features: int, out_features: int) -> None:
        if self.weights.packed_logits(x, weight, out, rows):
            return
        lowp = self.weights.lowp_for(weight)
        if lowp is not None and rows <= 8 and in_features % 128 == 0:
            bits, codes, scales = lowp
            for offset in range(0, rows, 8):
                part = min(8, rows - offset)
                nemochonk_lowp_gemv(
                    x + offset * in_features * 2,
                    codes,
                    scales,
                    out + offset * out_features * 4,
                    part,
                    in_features,
                    out_features,
                    bits=bits,
                    out_f32=True,
                    runtime=self.runtime,
                    library=build_nemochonk_lowp(self.weights.target_arch),
                )
            return
        if rows == 1:
            dense_gemv_bf16_f32_out(
                x, weight, out, 1, in_features, out_features,
                threads=128, runtime=self.runtime,
            )
            return
        for offset in range(0, rows, 8):
            part = min(8, rows - offset)
            self.glue.gemv_bf16_f32_multirow(
                x + offset * in_features * 2,
                weight,
                out + offset * out_features * 4,
                part,
                in_features,
                out_features,
            )

    def _copy_rows(self, src: int, src_stride: int, dst: int, dst_stride: int, tokens: int,
                   width: int, src_offset: int = 0) -> None:
        self.glue.copy_rows(src, src_stride, dst, dst_stride, tokens, width, src_offset)

    def _prepare_indexer_k(
        self, normed_ptr: int, start_pos: int, tokens: int, *, slot: int = 0
    ) -> None:
        spec = self.spec
        mtp = spec.mtp
        assert mtp is not None
        w = self.weights
        idx_wk_width = mtp.dsa_head_dim + mtp.dsa_n_heads
        self._gemm_bf16(
            normed_ptr,
            w.ptr("mtp.idx_wk_weights"),
            self.ws["idx_wk_weights"],
            tokens,
            spec.hidden_size,
            idx_wk_width,
        )
        self._copy_rows(
            self.ws["idx_wk_weights"],
            idx_wk_width,
            self.ws["idx_k_raw"],
            mtp.dsa_head_dim,
            tokens,
            mtp.dsa_head_dim,
            0,
        )
        layer = self.kv_store.layer(0)
        spans = self.kv_store.spans(int(slot))
        block_shift = self.kv_store.block_shift
        max_pages = self.kv_store.max_pages_per_slot
        if self.fp8_indexer:
            if mtp.dsa_head_dim <= 256:
                self.glue.indexer_k_norm_append_fp8_paged(
                    self.ws["idx_k_raw"],
                    w.ptr("mtp.idx_k_norm_w"),
                    w.ptr("mtp.idx_k_norm_b"),
                    layer.idx_cache,
                    layer.idx_scales,
                    spans,
                    start_pos,
                    tokens,
                    mtp.dsa_head_dim,
                    mtp.dsa_norm_eps,
                    mtp.dsa_k_amax_floor,
                    block_shift,
                    max_pages,
                )
            else:
                self.glue.layer_norm(
                    self.ws["idx_k_raw"],
                    w.ptr("mtp.idx_k_norm_w"),
                    w.ptr("mtp.idx_k_norm_b"),
                    self.ws["idx_k"],
                    tokens,
                    mtp.dsa_head_dim,
                    mtp.dsa_norm_eps,
                )
                self.glue.indexer_k_append_fp8_paged(
                    self.ws["idx_k"],
                    layer.idx_cache,
                    layer.idx_scales,
                    spans,
                    start_pos,
                    tokens,
                    mtp.dsa_head_dim,
                    mtp.dsa_k_amax_floor,
                    block_shift,
                    max_pages,
                )
        else:
            self.glue.layer_norm(
                self.ws["idx_k_raw"],
                w.ptr("mtp.idx_k_norm_w"),
                w.ptr("mtp.idx_k_norm_b"),
                self.ws["idx_k"],
                tokens,
                mtp.dsa_head_dim,
                mtp.dsa_norm_eps,
            )
            self.glue.indexer_k_append_paged(
                self.ws["idx_k"],
                layer.idx_cache,
                spans,
                start_pos,
                tokens,
                mtp.dsa_head_dim,
                block_shift,
                max_pages,
            )

    def _select_indices(
        self, normed_ptr: int, start_pos: int, tokens: int, *, slot: int = 0
    ) -> int:
        spec = self.spec
        mtp = spec.mtp
        assert mtp is not None
        w = self.weights
        indices_ptr = self.ws["indices"]
        layer = self.kv_store.layer(0)
        spans = self.kv_store.spans(int(slot))
        block_shift = self.kv_store.block_shift
        max_pages = self.kv_store.max_pages_per_slot
        idx_width = mtp.dsa_n_heads * mtp.dsa_head_dim
        idx_wk_width = mtp.dsa_head_dim + mtp.dsa_n_heads
        weights_scale = float(
            (mtp.dsa_head_dim ** -0.5) * (mtp.dsa_n_heads ** -0.5)
        )
        self._copy_rows(
            self.ws["idx_wk_weights"], idx_wk_width, self.ws["idx_weights"],
            mtp.dsa_n_heads, tokens, mtp.dsa_n_heads, mtp.dsa_head_dim,
        )
        chunk = self.sparse_score_rows
        for offset in range(0, tokens, chunk):
            rows = min(chunk, tokens - offset)
            row_start = start_pos + offset
            normed_chunk = normed_ptr + offset * spec.hidden_size * 2
            self.glue.layer_norm(
                normed_chunk,
                w.ptr("mtp.idx_q_norm_w"),
                w.ptr("mtp.idx_q_norm_b"),
                self.ws["idx_q_input"],
                rows,
                spec.hidden_size,
                mtp.dsa_norm_eps,
            )
            self._gemm_bf16(
                self.ws["idx_q_input"], w.ptr("mtp.idx_wq_b"), self.ws["idx_q"], rows,
                spec.hidden_size, idx_width,
            )
            if self.fp8_indexer:
                self.glue.indexer_score_fp8_paged(
                    self.ws["idx_q"],
                    layer.idx_cache,
                    layer.idx_scales,
                    self.ws["idx_weights"] + offset * mtp.dsa_n_heads * 2,
                    self.ws["scores"],
                    rows,
                    row_start,
                    mtp.dsa_n_heads,
                    mtp.dsa_head_dim,
                    self.context_length,
                    weights_scale,
                    mtp.dsa_q_amax_floor,
                    spans,
                    block_shift,
                    max_pages,
                )
            else:
                self.glue.indexer_score_paged(
                    self.ws["idx_q"],
                    layer.idx_cache,
                    self.ws["idx_weights"] + offset * mtp.dsa_n_heads * 2,
                    self.ws["scores"],
                    rows,
                    row_start,
                    mtp.dsa_n_heads,
                    mtp.dsa_head_dim,
                    self.context_length,
                    weights_scale,
                    spans,
                    block_shift,
                    max_pages,
                )
            self.glue.indexer_topk(
                self.ws["scores"],
                indices_ptr + offset * mtp.dsa_topk * 4,
                rows,
                row_start,
                self.context_length,
                mtp.dsa_topk,
            )
        return indices_ptr

    def _run_mqa_attention(
        self,
        q_ptr: int,
        out_ptr: int,
        start_pos: int,
        tokens: int,
        *,
        slot: int = 0,
        normed_ptr: int,
    ) -> None:
        spec = self.spec
        mtp = spec.mtp
        assert mtp is not None
        layer = self.kv_store.layer(0)
        spans = self.kv_store.spans(int(slot))
        block_shift = self.kv_store.block_shift
        max_pages = self.kv_store.max_pages_per_slot
        k_cache = layer.k_cache
        v_cache = layer.v_cache
        k_scales = layer.k_scales
        v_scales = layer.v_scales
        scale = float(spec.head_dim ** -0.5)
        use_flash = tokens >= self.MQA_FLASH_MIN_TOKENS and spec.head_dim % 8 == 0
        use_wmma = (
            use_flash
            and self.fp8_kv_cache
            and tokens >= self.MQA_WMMA_MIN_TOKENS
            and spec.num_attention_heads % 16 == 0
            and spec.head_dim == 256
        )
        dense_limit = min(mtp.dsa_topk, 2048)
        sparse_topk = mtp.dsa_topk
        if start_pos + tokens <= dense_limit:
            if use_wmma:
                self.glue.mqa_wmma_attention_fp8_paged(
                    q_ptr, k_cache, v_cache, k_scales, v_scales, 0, out_ptr,
                    tokens, start_pos, spec.num_attention_heads, spec.head_dim,
                    0, scale, 0, spans, block_shift, max_pages,
                )
            elif use_flash:
                if self.fp8_kv_cache:
                    self.glue.mqa_flash_attention_fp8_paged(
                        q_ptr, k_cache, v_cache, k_scales, v_scales, 0, out_ptr,
                        tokens, start_pos, spec.num_attention_heads, spec.head_dim,
                        0, scale, 0, spans, block_shift, max_pages,
                    )
                else:
                    self.glue.mqa_flash_attention_paged(
                        q_ptr, k_cache, v_cache, 0, out_ptr, tokens, start_pos,
                        spec.num_attention_heads, spec.head_dim, 0, scale, 0,
                        spans, block_shift, max_pages,
                    )
            elif self.fp8_kv_cache:
                self.glue.mqa_dense_attention_fp8_paged(
                    q_ptr, k_cache, v_cache, k_scales, v_scales, out_ptr, tokens,
                    start_pos, spec.num_attention_heads, spec.head_dim, scale,
                    spans, block_shift, max_pages,
                )
            else:
                self.glue.mqa_dense_attention_paged(
                    q_ptr, k_cache, v_cache, out_ptr, tokens, start_pos,
                    spec.num_attention_heads, spec.head_dim, scale, spans,
                    block_shift, max_pages,
                )
        else:
            indices = self._select_indices(
                normed_ptr, start_pos, tokens, slot=slot
            )
            if use_wmma:
                self.glue.mqa_wmma_attention_fp8_paged(
                    q_ptr, k_cache, v_cache, k_scales, v_scales, indices, out_ptr,
                    tokens, 0, spec.num_attention_heads, spec.head_dim, sparse_topk,
                    scale, 1, spans, block_shift, max_pages,
                )
            elif use_flash:
                if self.fp8_kv_cache:
                    self.glue.mqa_flash_attention_fp8_paged(
                        q_ptr, k_cache, v_cache, k_scales, v_scales, indices, out_ptr,
                        tokens, 0, spec.num_attention_heads, spec.head_dim,
                        sparse_topk, scale, 1, spans, block_shift, max_pages,
                    )
                else:
                    self.glue.mqa_flash_attention_paged(
                        q_ptr, k_cache, v_cache, indices, out_ptr, tokens, 0,
                        spec.num_attention_heads, spec.head_dim, sparse_topk, scale,
                        1, spans, block_shift, max_pages,
                    )
            elif self.fp8_kv_cache:
                self.glue.mqa_sparse_attention_fp8_paged(
                    q_ptr, k_cache, v_cache, k_scales, v_scales, indices, out_ptr,
                    tokens, spec.num_attention_heads, spec.head_dim, sparse_topk,
                    scale, spans, block_shift, max_pages,
                )
            else:
                self.glue.mqa_sparse_attention_paged(
                    q_ptr, k_cache, v_cache, indices, out_ptr, tokens,
                    spec.num_attention_heads, spec.head_dim, sparse_topk, scale,
                    spans, block_shift, max_pages,
                )

    def forward(
        self,
        token_ids: Sequence[int],
        target_hidden: np.ndarray | None = None,
        *,
        target_hidden_ptr: int = 0,
        start_pos: int | None = None,
        update_position: bool = True,
        all_logits: bool = False,
        compute_logits: bool = True,
        return_hidden: bool = False,
        slot: int = 0,
    ) -> Any:
        return self._forward_impl(
            token_ids,
            target_hidden=target_hidden,
            target_hidden_ptr=int(target_hidden_ptr),
            start_pos=start_pos,
            update_position=update_position,
            all_logits=all_logits,
            compute_logits=compute_logits,
            return_hidden=return_hidden,
            device_outputs=False,
            slot=int(slot),
        )

    def forward_device(
        self,
        token_ids: Sequence[int],
        *,
        target_hidden: np.ndarray | None = None,
        target_hidden_ptr: int = 0,
        start_pos: int | None = None,
        update_position: bool = True,
        compute_logits: bool = True,
        return_hidden: bool = False,
        slot: int = 0,
        force_logits: bool = False,
        images: ImageRows | None = None,
    ) -> tuple[int, int]:
        """Run MTP while keeping hidden rows and logits on the device.

        ``images`` are those of a prompt whose tokens from ``start_pos + 1`` are read.
        """

        return self._forward_impl(
            token_ids,
            target_hidden=target_hidden,
            target_hidden_ptr=int(target_hidden_ptr),
            start_pos=start_pos,
            update_position=update_position,
            all_logits=False,
            compute_logits=compute_logits,
            return_hidden=return_hidden,
            device_outputs=True,
            slot=int(slot),
            force_logits=bool(force_logits),
            images=images,
        )

    def copy_hidden_row(
        self,
        dst_ptr: int,
        src_ptr: int,
        *,
        rows: int = 1,
    ) -> None:
        """Copy ``rows`` BF16 hidden rows between device buffers."""

        if rows <= 0:
            return
        _memcpy_async_or_sync(
            self.runtime,
            int(dst_ptr),
            int(src_ptr),
            int(rows) * self.spec.hidden_size * 2,
            HipMemcpyKind.DEVICE_TO_DEVICE,
        )

    def draft_probabilities(self, rows: int) -> list[float] | None:
        """How likely the head holds its last ``rows`` drafts to be, or None from a head that does not say."""

        if not self._probs_ready:
            return None
        host = np.empty(int(rows), dtype=np.float32)
        self._memcpy_d2h(host, self._draft_band_probs)
        return [float(value) for value in host]

    def argmax_logits(self, logits_ptr: int, rows: int) -> list[int]:
        if rows <= 0:
            return []
        if rows > 8:
            raise ValueError("argmax_logits supports at most eight rows")
        if not logits_ptr:
            raise ValueError("argmax_logits needs a device logits pointer")
        if logits_ptr == self.ws["argmax_ids"]:
            host = self._argmax_host[:rows]
            self.runtime.memcpy(
                host.ctypes.data,
                logits_ptr,
                rows * 4,
                HipMemcpyKind.DEVICE_TO_HOST,
            )
            return [int(value) for value in host]
        splits = 16 if self.spec.vocab_size >= 4096 else 4
        self.glue.argmax_f32(
            logits_ptr,
            self.ws["argmax_ids"],
            rows,
            self.spec.vocab_size,
            self.ws["argmax_values"],
            self.ws["argmax_indices"],
            splits,
        )
        host = self._argmax_host[:rows]
        self.runtime.memcpy(
            host.ctypes.data,
            self.ws["argmax_ids"],
            rows * 4,
            HipMemcpyKind.DEVICE_TO_HOST,
        )
        return [int(value) for value in host]

    def copy_logits_row(self, logits_ptr: int, row_index: int, rows: int) -> np.ndarray:
        if row_index < 0 or row_index >= rows:
            raise ValueError("logits row index out of range")
        if not logits_ptr:
            raise ValueError("copy_logits_row needs a device logits pointer")
        host = np.empty((self.spec.vocab_size,), dtype=np.float32)
        self.runtime.memcpy(
            host.ctypes.data,
            int(logits_ptr) + int(row_index) * self.spec.vocab_size * 4,
            host.nbytes,
            HipMemcpyKind.DEVICE_TO_HOST,
        )
        return host

    def forward_batch_device(
        self,
        segments: Sequence[NemochonkMTPBatchSegment],
        *,
        compute_logits: bool = True,
        return_hidden: bool = False,
        force_logits: bool = False,
    ) -> tuple[int, int]:
        """Run MTP for independent resident slots in one weight pass.

        Each segment owns a contiguous token slice and target-hidden rows in its
        state slot. Only the last hidden row of each segment contributes a draft
        token; ``argmax_ids``/``logits`` holds one row per segment.
        """

        spec = self.spec
        mtp = spec.mtp
        assert mtp is not None
        w = self.weights
        if not segments:
            raise ValueError("MTP batch forward needs at least one segment")
        parsed: list[tuple[int, np.ndarray, int, int, int, int]] = []
        total_tokens = 0
        seen_slots: set[int] = set()
        for segment in segments:
            slot = int(segment.slot)
            if slot < 0 or slot >= self.state_slots:
                raise ValueError(
                    f"MTP state slot {slot} is outside 0..{self.state_slots - 1}"
                )
            if slot in seen_slots:
                raise ValueError("MTP batch forward requires one segment per slot")
            seen_slots.add(slot)
            ids = _validate_token_ids(segment.token_ids, spec.vocab_size)
            rows = len(ids)
            if rows <= 0:
                raise ValueError("MTP batch segments need at least one token")
            start_pos = int(segment.start_pos)
            if start_pos < 0 or start_pos + rows > self.context_length:
                raise ValueError(
                    f"MTP positions {start_pos}..{start_pos + rows - 1} exceed "
                    f"context {self.context_length}"
                )
            target_hidden_ptr = int(segment.target_hidden_ptr)
            if target_hidden_ptr <= 0:
                raise ValueError(
                    "MTP batch segments need a target-hidden device pointer"
                )
            parsed.append(
                (slot, ids, start_pos, rows, total_tokens, target_hidden_ptr)
            )
            total_tokens += rows
        if total_tokens > self.max_tokens:
            raise ValueError(
                f"MTP batch forward accepts at most {self.max_tokens} tokens per call"
            )
        previous_batch = self._batch_draft_active
        self._batch_draft_active = True
        try:
            if self.kv_store.layers:
                for slot, _ids, start_pos, rows, _off, _thp in parsed:
                    self.kv_store.prepare_write(slot, start_pos, rows)
                    self.kv_store.set_live_count(slot, start_pos + rows)
            _select_batch_arrays(self, total_tokens)
            hidden = spec.hidden_size
            for _slot, _ids, _start, rows, row_offset, target_hidden_ptr in parsed:
                _memcpy_async_or_sync(
                    self.runtime,
                    self.ws["target_hidden"] + row_offset * hidden * 2,
                    target_hidden_ptr,
                    rows * hidden * 2,
                    HipMemcpyKind.DEVICE_TO_DEVICE,
                )
            all_ids = np.concatenate([item[1] for item in parsed])
            _upload_token_ids(
                self.runtime, self.ws["ids"], self._ids_host, all_ids
            )
            w.embed_tokens(self.glue, self.ws["ids"], self.ws["embed"], total_tokens)
            if mtp.norm_strategy == "megatron":
                self.glue.rms_norm(
                    self.ws["embed"],
                    w.ptr("mtp.norm_e"),
                    self.ws["norm_e"],
                    total_tokens,
                    hidden,
                    spec.rms_norm_eps,
                )
                self.glue.rms_norm(
                    self.ws["target_hidden"],
                    w.ptr("mtp.norm_h"),
                    self.ws["norm_h"],
                    total_tokens,
                    hidden,
                    spec.rms_norm_eps,
                )
            else:
                self._copy_rows(
                    self.ws["embed"],
                    hidden,
                    self.ws["norm_e"],
                    hidden,
                    total_tokens,
                    hidden,
                )
                self._copy_rows(
                    self.ws["target_hidden"],
                    hidden,
                    self.ws["norm_h"],
                    hidden,
                    total_tokens,
                    hidden,
                )
            self.glue.concat_two(
                self.ws["norm_e"],
                self.ws["norm_h"],
                self.ws["concat"],
                total_tokens,
                hidden,
            )
            self._gemm_bf16(
                self.ws["concat"],
                w.ptr("mtp.linear"),
                self.ws["x"],
                total_tokens,
                2 * hidden,
                hidden,
            )
            self.glue.rms_norm(
                self.ws["x"],
                w.ptr("mtp.attn_norm"),
                self.ws["normed"],
                total_tokens,
                hidden,
                spec.rms_norm_eps,
            )
            q_width = spec.q_width
            kv_width = spec.kv_width
            qkv_rows = q_width + 2 * kv_width
            self._gemm_bf16(
                self.ws["normed"],
                w.ptr("mtp.qkv"),
                self.ws["qkv"],
                total_tokens,
                hidden,
                qkv_rows,
            )
            self._copy_rows(
                self.ws["qkv"],
                qkv_rows,
                self.ws["q"],
                q_width,
                total_tokens,
                q_width,
                0,
            )
            self._copy_rows(
                self.ws["qkv"],
                qkv_rows,
                self.ws["k"],
                kv_width,
                total_tokens,
                kv_width,
                q_width,
            )
            self._copy_rows(
                self.ws["qkv"],
                qkv_rows,
                self.ws["v"],
                kv_width,
                total_tokens,
                kv_width,
                q_width + kv_width,
            )
            layer = self.kv_store.layer(0)
            block_shift = self.kv_store.block_shift
            max_pages = self.kv_store.max_pages_per_slot
            for slot, _ids, start_pos, rows, row_offset, _thp in parsed:
                spans = self.kv_store.spans(slot)
                k_ptr = self.ws["k"] + row_offset * kv_width * 2
                v_ptr = self.ws["v"] + row_offset * kv_width * 2
                q_ptr = self.ws["q"] + row_offset * q_width * 2
                out_ptr = self.ws["attn_out"] + row_offset * q_width * 2
                normed_ptr = self.ws["normed"] + row_offset * hidden * 2
                if self.fp8_kv_cache:
                    self.glue.mqa_kv_append_fp8_paged(
                        k_ptr,
                        v_ptr,
                        layer.k_cache,
                        layer.v_cache,
                        layer.k_scales,
                        layer.v_scales,
                        spans,
                        start_pos,
                        rows,
                        kv_width,
                        _fp8_kv_block_count(kv_width),
                        mtp.dsa_fp8_kv_cache_scale_floor,
                        block_shift,
                        max_pages,
                    )
                else:
                    self.glue.mqa_kv_append_paged(
                        k_ptr,
                        v_ptr,
                        layer.k_cache,
                        layer.v_cache,
                        spans,
                        start_pos,
                        rows,
                        kv_width,
                        block_shift,
                        max_pages,
                    )
                self._prepare_indexer_k(
                    normed_ptr, start_pos, rows, slot=slot
                )
                self._run_mqa_attention(
                    q_ptr, out_ptr, start_pos, rows,
                    slot=slot, normed_ptr=normed_ptr,
                )
            self._gemm_bf16(
                self.ws["attn_out"],
                w.ptr("mtp.o_proj"),
                self.ws["attn_update"],
                total_tokens,
                q_width,
                hidden,
            )
            self.glue.add_bf16(
                self.ws["x"],
                self.ws["attn_update"],
                self.ws["residual"],
                total_tokens * hidden,
            )
            self.glue.rms_norm(
                self.ws["residual"],
                w.ptr("mtp.ffn_norm"),
                self.ws["normed_ffn"],
                total_tokens,
                hidden,
                spec.rms_norm_eps,
            )
            if mtp.is_moe:
                if mtp.shortcut_moe:
                    self.glue.rms_norm(
                        self.ws["x"],
                        w.ptr("mtp.shortcut_norm"),
                        self.ws["shortcut_normed"],
                        total_tokens,
                        hidden,
                        spec.rms_norm_eps,
                    )
                else:
                    self._copy_rows(
                        self.ws["normed_ffn"],
                        hidden,
                        self.ws["shortcut_normed"],
                        hidden,
                        total_tokens,
                        hidden,
                    )
                latent = spec.expert_latent_dim
                self._gemm_bf16(
                    self.ws["shortcut_normed"],
                    w.ptr("mtp.routed_down"),
                    self.ws["routed_in"],
                    total_tokens,
                    hidden,
                    latent,
                )
                self._gemm_f32(
                    self.ws["shortcut_normed"],
                    w.ptr("mtp.gate_w"),
                    self.ws["router_logits"],
                    total_tokens,
                    hidden,
                    spec.num_experts,
                )
                top_k = spec.num_experts_per_tok
                expert_hidden = spec.expert_hidden_dim
                bank_w1 = w.ptr("mtp.expert_w1")
                bank_s1 = w.ptr("mtp.expert_w1_scale")
                bank_w2 = w.ptr("mtp.expert_w2")
                bank_s2 = w.ptr("mtp.expert_w2_scale")
                bias_ptr = (
                    w.ptr("mtp.router_bias")
                    if spec.use_load_balancing_bias
                    else 0
                )
                self.glue.router_topk(
                    self.ws["router_logits"],
                    bias_ptr,
                    self.ws["router_ids"],
                    self.ws["router_weights"],
                    total_tokens,
                    spec.num_experts,
                    top_k,
                    1 if spec.scoring_func == "softmax" else 0,
                    1 if spec.use_load_balancing_bias else 0,
                    1 if spec.router_bias_space == "logit" else 0,
                    spec.routed_scale,
                )
                moe_accum_ptr = self.ws["pair_accum"]
                if 3 <= total_tokens <= NEMO_DEDUP_MOE_MAX_TOKENS:
                    _run_mxfp4_dedup_small(
                        self.glue,
                        self.ws,
                        bank_w1,
                        bank_s1,
                        bank_w2,
                        bank_s2,
                        total_tokens,
                        top_k,
                        latent,
                        expert_hidden,
                        spec.activation_clamp_scale,
                    )
                elif total_tokens <= self.GROUPED_MAX_TOKENS:
                    self.glue.mxfp4_grouped_relu2(
                        self.ws["routed_in"],
                        bank_w1,
                        bank_s1,
                        self.ws["router_ids"],
                        self.ws["grouped_hidden"],
                        total_tokens,
                        top_k,
                        latent,
                        expert_hidden,
                        spec.activation_clamp_scale,
                    )
                    self.glue.mxfp4_grouped_accum(
                        self.ws["grouped_hidden"],
                        bank_w2,
                        bank_s2,
                        self.ws["router_ids"],
                        self.ws["router_weights"],
                        self.ws["grouped_accum"],
                        total_tokens,
                        top_k,
                        expert_hidden,
                        latent,
                    )
                    moe_accum_ptr = self.ws["grouped_accum"]
                else:
                    pairs = total_tokens * top_k
                    self.glue.sort_pairs_by_expert(
                        self.ws["router_ids"],
                        self.ws["router_weights"],
                        pairs,
                        spec.num_experts,
                        top_k,
                        self.ws["expert_offsets"],
                        self.ws["sorted_tokens"],
                        self.ws["sorted_weights"],
                        self.ws["sorted_orig"],
                        self.ws["chunk_expert"],
                        self.ws["chunk_start"],
                        self.ws["chunk_rows"],
                        self.ws["chunk_count"],
    NEMO_SORTED_MOE_PANEL_CHUNK_ROWS,
                    )
                    max_chunks = max(
                        1,
                        spec.num_experts
                        + (
                            total_tokens * top_k
                            + NEMO_SORTED_MOE_PANEL_CHUNK_ROWS
                            - 1
                        )
                        // NEMO_SORTED_MOE_PANEL_CHUNK_ROWS,
                    )
                    self.glue.sorted_mxfp4_panel_relu2(
                        self.ws["routed_in"],
                        bank_w1,
                        bank_s1,
                        self.ws["sorted_tokens"],
                        self.ws["chunk_expert"],
                        self.ws["chunk_start"],
                        self.ws["chunk_rows"],
                        self.ws["chunk_count"],
                        self.ws["moe_activation"],
                        self.ws["pair_hidden"],
                        latent,
                        expert_hidden,
                        pairs,
                        max_chunks,
                    )
                    self.glue.sorted_mxfp4_panel_accum(
                        self.ws["pair_hidden"],
                        bank_w2,
                        bank_s2,
                        self.ws["sorted_orig"],
                        self.ws["sorted_weights"],
                        self.ws["chunk_expert"],
                        self.ws["chunk_start"],
                        self.ws["chunk_rows"],
                        self.ws["chunk_count"],
                        self.ws["pair_accum"],
                        expert_hidden,
                        latent,
                        pairs,
                        max_chunks,
                    )
                _reduce_moe_output(
                    self.glue,
                    self.ws,
                    moe_accum_ptr,
                    w.ptr("mtp.routed_norm"),
                    total_tokens,
                    top_k,
                    latent,
                    spec.rms_norm_eps,
                )
                self._gemm_bf16(
                    self.ws["routed_latent_norm"],
                    w.ptr("mtp.routed_up"),
                    self.ws["routed_update"],
                    total_tokens,
                    latent,
                    hidden,
                )
                shared_inter = spec.expert_hidden_dim * spec.num_shared_experts
                self._gemm_bf16(
                    self.ws["normed_ffn"],
                    w.ptr("mtp.shared_w1"),
                    self.ws["ffn_hidden"],
                    total_tokens,
                    hidden,
                    shared_inter,
                )
                self.glue.clamped_relu2(
                    self.ws["ffn_hidden"],
                    self.ws["ffn_hidden"],
                    total_tokens * shared_inter,
                    spec.activation_clamp_scale,
                )
                self._gemm_bf16(
                    self.ws["ffn_hidden"],
                    w.ptr("mtp.shared_w2"),
                    self.ws["shared_update"],
                    total_tokens,
                    shared_inter,
                    hidden,
                )
                self.glue.add_bf16(
                    self.ws["routed_update"],
                    self.ws["shared_update"],
                    self.ws["ffn_out"],
                    total_tokens * hidden,
                )
            else:
                inter = spec.intermediate_size
                self._gemm_bf16(
                    self.ws["normed_ffn"],
                    w.ptr("mtp.ffn_w1"),
                    self.ws["ffn_hidden"],
                    total_tokens,
                    hidden,
                    inter,
                )
                self.glue.clamped_relu2(
                    self.ws["ffn_hidden"],
                    self.ws["ffn_hidden"],
                    total_tokens * inter,
                    spec.activation_clamp_scale,
                )
                self._gemm_bf16(
                    self.ws["ffn_hidden"],
                    w.ptr("mtp.ffn_w2"),
                    self.ws["ffn_out"],
                    total_tokens,
                    inter,
                    hidden,
                )
            self.glue.add_bf16(
                self.ws["ffn_out"],
                self.ws["residual"],
                self.ws["residual"],
                total_tokens * hidden,
            )
            self.glue.rms_norm(
                self.ws["residual"],
                w.ptr("mtp.norm"),
                self.ws["final_hidden"],
                total_tokens,
                hidden,
                spec.rms_norm_eps,
            )
            for slot, _ids, start_pos, rows, _off, _thp in parsed:
                self._positions[slot] = start_pos + rows
                if slot == 0:
                    self.position = start_pos + rows
            hidden_ptr = self.ws["final_hidden"] if return_hidden else 0
            if not compute_logits:
                return 0, hidden_ptr
            for index, (_slot, _ids, _start, rows, row_offset, _thp) in enumerate(
                parsed
            ):
                _memcpy_async_or_sync(
                    self.runtime,
                    self.ws["target_hidden"] + index * hidden * 2,
                    self.ws["final_hidden"]
                    + (row_offset + rows - 1) * hidden * 2,
                    hidden * 2,
                    HipMemcpyKind.DEVICE_TO_DEVICE,
                )
            if self.draft_lowp_head is not None and not force_logits:
                self._draft_lowp_argmax(self.ws["target_hidden"], [item[0] for item in parsed])
                return self.ws["argmax_ids"], hidden_ptr
            if self.draft_w8_head is not None and not force_logits:
                weight_ptr, scale_ptr, threads = self.draft_w8_head
                w8a16_lm_head_argmax_rows_bf16(
                    self.ws["target_hidden"],
                    weight_ptr,
                    scale_ptr,
                    self.ws["draft_block_values"],
                    self.ws["draft_block_indices"],
                    self.ws["argmax_ids"],
                    None,
                    len(parsed),
                    hidden,
                    spec.vocab_size,
                    threads=threads,
                    runtime=self.runtime,
                )
                return self.ws["argmax_ids"], hidden_ptr
            lm_head = w.ptr("lm_head")
            self._gemm_f32(
                self.ws["target_hidden"],
                lm_head,
                self.ws["logits"],
                len(parsed),
                hidden,
                spec.vocab_size,
            )
            return self.ws["logits"], hidden_ptr
        finally:
            self._batch_draft_active = previous_batch

    def _forward_impl(
        self,
        token_ids: Sequence[int],
        *,
        target_hidden: np.ndarray | None = None,
        target_hidden_ptr: int = 0,
        start_pos: int | None = None,
        update_position: bool = True,
        all_logits: bool = False,
        compute_logits: bool = True,
        return_hidden: bool = False,
        device_outputs: bool = False,
        slot: int = 0,
        force_logits: bool = False,
        images: ImageRows | None = None,
    ) -> Any:
        spec = self.spec
        mtp = spec.mtp
        assert mtp is not None
        w = self.weights
        tokens = len(token_ids)
        if tokens <= 0:
            raise ValueError("MTP forward needs at least one token")
        if tokens > self.max_tokens:
            raise ValueError(
                f"MTP forward accepts at most {self.max_tokens} tokens per call"
            )
        _select_batch_arrays(self, tokens)
        if target_hidden is not None:
            hidden = np.asarray(target_hidden, dtype=np.float32)
            if hidden.shape != (tokens, spec.hidden_size):
                raise ValueError(
                    f"target_hidden must have shape {(tokens, spec.hidden_size)}, got {hidden.shape}"
                )
            hidden_bits = float32_to_bf16_bits(hidden.reshape(-1))
            self._memcpy_h2d(self.ws["target_hidden"], hidden_bits)
            hidden_src = self.ws["target_hidden"]
        else:
            if not target_hidden_ptr:
                raise ValueError("MTP forward needs target_hidden or target_hidden_ptr")
            hidden_src = int(target_hidden_ptr)
        slot = int(slot)
        if slot < 0 or slot >= self.state_slots:
            raise ValueError(
                f"MTP state slot {slot} is outside 0..{self.state_slots - 1}"
            )
        if start_pos is None:
            start_pos = self._positions[slot]
        start_pos = int(start_pos)
        if start_pos < 0 or start_pos + tokens > self.context_length:
            raise ValueError(
                f"MTP positions {start_pos}..{start_pos + tokens - 1} exceed context "
                f"{self.context_length}"
            )
        if self.kv_store.layers:
            self.kv_store.prepare_write(slot, start_pos, tokens)
            self.kv_store.set_live_count(slot, start_pos + tokens)
        ids = _validate_token_ids(token_ids, spec.vocab_size)
        _upload_token_ids(self.runtime, self.ws["ids"], self._ids_host, ids)
        w.embed_tokens(self.glue, self.ws["ids"], self.ws["embed"], tokens)
        if images is not None:
            _write_image_rows(self, images, start_pos + 1, tokens)
        if mtp.norm_strategy == "megatron":
            self.glue.rms_norm(
                self.ws["embed"], w.ptr("mtp.norm_e"), self.ws["norm_e"],
                tokens, spec.hidden_size, spec.rms_norm_eps,
            )
            self.glue.rms_norm(
                hidden_src, w.ptr("mtp.norm_h"), self.ws["norm_h"],
                tokens, spec.hidden_size, spec.rms_norm_eps,
            )
        else:
            self._copy_rows(
                self.ws["embed"], spec.hidden_size, self.ws["norm_e"],
                spec.hidden_size, tokens, spec.hidden_size,
            )
            self._copy_rows(
                hidden_src, spec.hidden_size, self.ws["norm_h"],
                spec.hidden_size, tokens, spec.hidden_size,
            )
        self.glue.concat_two(
            self.ws["norm_e"], self.ws["norm_h"], self.ws["concat"],
            tokens, spec.hidden_size,
        )
        self._gemm_bf16(
            self.ws["concat"], w.ptr("mtp.linear"), self.ws["x"], tokens,
            2 * spec.hidden_size, spec.hidden_size,
        )
        self.glue.rms_norm(
            self.ws["x"], w.ptr("mtp.attn_norm"), self.ws["normed"], tokens,
            spec.hidden_size, spec.rms_norm_eps,
        )
        q_width = spec.q_width
        kv_width = spec.kv_width
        qkv_rows = q_width + 2 * kv_width
        self._gemm_bf16(
            self.ws["normed"], w.ptr("mtp.qkv"), self.ws["qkv"], tokens,
            spec.hidden_size, qkv_rows,
        )
        self._copy_rows(self.ws["qkv"], qkv_rows, self.ws["q"], q_width, tokens, q_width, 0)
        self._copy_rows(
            self.ws["qkv"], qkv_rows, self.ws["k"], kv_width, tokens, kv_width, q_width
        )
        self._copy_rows(
            self.ws["qkv"], qkv_rows, self.ws["v"], kv_width, tokens, kv_width,
            q_width + kv_width,
        )
        layer = self.kv_store.layer(0)
        spans = self.kv_store.spans(slot)
        block_shift = self.kv_store.block_shift
        max_pages = self.kv_store.max_pages_per_slot
        if self.fp8_kv_cache:
            self.glue.mqa_kv_append_fp8_paged(
                self.ws["k"],
                self.ws["v"],
                layer.k_cache,
                layer.v_cache,
                layer.k_scales,
                layer.v_scales,
                spans,
                start_pos,
                tokens,
                kv_width,
                _fp8_kv_block_count(kv_width),
                mtp.dsa_fp8_kv_cache_scale_floor,
                block_shift,
                max_pages,
            )
        else:
            self.glue.mqa_kv_append_paged(
                self.ws["k"], self.ws["v"], layer.k_cache, layer.v_cache,
                spans, start_pos, tokens, kv_width, block_shift, max_pages,
            )
        self._prepare_indexer_k(self.ws["normed"], start_pos, tokens, slot=slot)
        self._run_mqa_attention(
            self.ws["q"], self.ws["attn_out"], start_pos, tokens,
            slot=slot, normed_ptr=self.ws["normed"],
        )
        self._gemm_bf16(
            self.ws["attn_out"], w.ptr("mtp.o_proj"), self.ws["attn_update"], tokens,
            q_width, spec.hidden_size,
        )
        self.glue.add_bf16(
            self.ws["x"], self.ws["attn_update"], self.ws["residual"],
            tokens * spec.hidden_size,
        )
        self.glue.rms_norm(
            self.ws["residual"], w.ptr("mtp.ffn_norm"), self.ws["normed_ffn"],
            tokens, spec.hidden_size, spec.rms_norm_eps,
        )
        if mtp.is_moe:
            if mtp.shortcut_moe:
                self.glue.rms_norm(
                    self.ws["x"], w.ptr("mtp.shortcut_norm"),
                    self.ws["shortcut_normed"], tokens, spec.hidden_size,
                    spec.rms_norm_eps,
                )
            else:
                self._copy_rows(
                    self.ws["normed_ffn"], spec.hidden_size, self.ws["shortcut_normed"],
                    spec.hidden_size, tokens, spec.hidden_size,
                )
            latent = spec.expert_latent_dim
            self._gemm_bf16(
                self.ws["shortcut_normed"], w.ptr("mtp.routed_down"),
                self.ws["routed_in"], tokens, spec.hidden_size, latent,
            )
            self._gemm_f32(
                self.ws["shortcut_normed"], w.ptr("mtp.gate_w"),
                self.ws["router_logits"], tokens, spec.hidden_size, spec.num_experts,
            )
            top_k = spec.num_experts_per_tok
            expert_hidden = spec.expert_hidden_dim
            bank_w1 = w.ptr("mtp.expert_w1")
            bank_s1 = w.ptr("mtp.expert_w1_scale")
            bank_w2 = w.ptr("mtp.expert_w2")
            bank_s2 = w.ptr("mtp.expert_w2_scale")
            bias_ptr = (
                w.ptr("mtp.router_bias")
                if spec.use_load_balancing_bias
                else 0
            )
            self.glue.router_topk(
                self.ws["router_logits"],
                bias_ptr,
                self.ws["router_ids"],
                self.ws["router_weights"],
                tokens,
                spec.num_experts,
                top_k,
                1 if spec.scoring_func == "softmax" else 0,
                1 if spec.use_load_balancing_bias else 0,
                1 if spec.router_bias_space == "logit" else 0,
                spec.routed_scale,
            )
            moe_accum_ptr = self.ws["pair_accum"]
            if 3 <= tokens <= NEMO_DEDUP_MOE_MAX_TOKENS:
                _run_mxfp4_dedup_small(
                    self.glue,
                    self.ws,
                    bank_w1,
                    bank_s1,
                    bank_w2,
                    bank_s2,
                    tokens,
                    top_k,
                    latent,
                    expert_hidden,
                    spec.activation_clamp_scale,
                )
            elif tokens <= self.GROUPED_MAX_TOKENS:
                self.glue.mxfp4_grouped_relu2(
                    self.ws["routed_in"],
                    bank_w1,
                    bank_s1,
                    self.ws["router_ids"],
                    self.ws["grouped_hidden"],
                    tokens,
                    top_k,
                    latent,
                    expert_hidden,
                    spec.activation_clamp_scale,
                )
                self.glue.mxfp4_grouped_accum(
                    self.ws["grouped_hidden"],
                    bank_w2,
                    bank_s2,
                    self.ws["router_ids"],
                    self.ws["router_weights"],
                    self.ws["grouped_accum"],
                    tokens,
                    top_k,
                    expert_hidden,
                    latent,
                )
                moe_accum_ptr = self.ws["grouped_accum"]
            else:
                pairs = tokens * top_k
                self.glue.sort_pairs_by_expert(
                    self.ws["router_ids"],
                    self.ws["router_weights"],
                    pairs,
                    spec.num_experts,
                    top_k,
                    self.ws["expert_offsets"],
                    self.ws["sorted_tokens"],
                    self.ws["sorted_weights"],
                    self.ws["sorted_orig"],
                    self.ws["chunk_expert"],
                    self.ws["chunk_start"],
                    self.ws["chunk_rows"],
                    self.ws["chunk_count"],
    NEMO_SORTED_MOE_PANEL_CHUNK_ROWS,
                )
                max_chunks = max(
                    1,
                    spec.num_experts
                    + (
                        tokens * top_k
                        + NEMO_SORTED_MOE_PANEL_CHUNK_ROWS
                        - 1
                    )
                    // NEMO_SORTED_MOE_PANEL_CHUNK_ROWS,
                )
                self.glue.sorted_mxfp4_panel_relu2(
                    self.ws["routed_in"],
                    bank_w1,
                    bank_s1,
                    self.ws["sorted_tokens"],
                    self.ws["chunk_expert"],
                    self.ws["chunk_start"],
                    self.ws["chunk_rows"],
                    self.ws["chunk_count"],
                    self.ws["moe_activation"],
                    self.ws["pair_hidden"],
                    latent,
                    expert_hidden,
                    pairs,
                    max_chunks,
                )
                self.glue.sorted_mxfp4_panel_accum(
                    self.ws["pair_hidden"],
                    bank_w2,
                    bank_s2,
                    self.ws["sorted_orig"],
                    self.ws["sorted_weights"],
                    self.ws["chunk_expert"],
                    self.ws["chunk_start"],
                    self.ws["chunk_rows"],
                    self.ws["chunk_count"],
                    self.ws["pair_accum"],
                    expert_hidden,
                    latent,
                    pairs,
                    max_chunks,
                )
            _reduce_moe_output(
                self.glue,
                self.ws,
                moe_accum_ptr,
                w.ptr("mtp.routed_norm"),
                tokens,
                top_k,
                latent,
                spec.rms_norm_eps,
            )
            self._gemm_bf16(
                self.ws["routed_latent_norm"], w.ptr("mtp.routed_up"),
                self.ws["routed_update"], tokens, latent, spec.hidden_size,
            )
            shared_inter = spec.expert_hidden_dim * spec.num_shared_experts
            self._gemm_bf16(
                self.ws["normed_ffn"], w.ptr("mtp.shared_w1"),
                self.ws["ffn_hidden"], tokens, spec.hidden_size, shared_inter,
            )
            self.glue.clamped_relu2(
                self.ws["ffn_hidden"], self.ws["ffn_hidden"],
                tokens * shared_inter, spec.activation_clamp_scale,
            )
            self._gemm_bf16(
                self.ws["ffn_hidden"], w.ptr("mtp.shared_w2"),
                self.ws["shared_update"], tokens, shared_inter, spec.hidden_size,
            )
            self.glue.add_bf16(
                self.ws["routed_update"], self.ws["shared_update"],
                self.ws["ffn_out"], tokens * spec.hidden_size,
            )
        else:
            inter = spec.intermediate_size
            self._gemm_bf16(
                self.ws["normed_ffn"], w.ptr("mtp.ffn_w1"), self.ws["ffn_hidden"],
                tokens, spec.hidden_size, inter,
            )
            self.glue.clamped_relu2(
                self.ws["ffn_hidden"], self.ws["ffn_hidden"],
                tokens * inter, spec.activation_clamp_scale,
            )
            self._gemm_bf16(
                self.ws["ffn_hidden"], w.ptr("mtp.ffn_w2"), self.ws["ffn_out"],
                tokens, inter, spec.hidden_size,
            )
        self.glue.add_bf16(
            self.ws["ffn_out"], self.ws["residual"], self.ws["residual"],
            tokens * spec.hidden_size,
        )
        self.glue.rms_norm(
            self.ws["residual"], w.ptr("mtp.norm"), self.ws["final_hidden"],
            tokens, spec.hidden_size, spec.rms_norm_eps,
        )
        if update_position:
            self._positions[slot] = start_pos + tokens
            if slot == 0:
                self.position = start_pos + tokens
        hidden_ptr = self.ws["final_hidden"] if return_hidden else 0
        if device_outputs:
            if not compute_logits:
                return 0, hidden_ptr
            if self.draft_lowp_head is not None and not force_logits:
                self._draft_lowp_argmax(
                    self.ws["final_hidden"]
                    + (tokens - 1) * spec.hidden_size * 2,
                    (slot,),
                )
                return self.ws["argmax_ids"], hidden_ptr
            if self.draft_w8_head is not None and not force_logits:
                weight_ptr, scale_ptr, threads = self.draft_w8_head
                w8a16_lm_head_argmax_rows_bf16(
                    self.ws["final_hidden"] + (tokens - 1) * spec.hidden_size * 2,
                    weight_ptr,
                    scale_ptr,
                    self.ws["draft_block_values"],
                    self.ws["draft_block_indices"],
                    self.ws["argmax_ids"],
                    None,
                    1,
                    spec.hidden_size,
                    spec.vocab_size,
                    threads=threads,
                    runtime=self.runtime,
                )
                return self.ws["argmax_ids"], hidden_ptr
            lm_head = w.ptr("lm_head")
            self._gemm_f32(
                self.ws["final_hidden"] + (tokens - 1) * spec.hidden_size * 2,
                lm_head,
                self.ws["logits"],
                1,
                spec.hidden_size,
                spec.vocab_size,
            )
            return self.ws["logits"], hidden_ptr
        hidden_out = None
        if return_hidden:
            hidden_bits = np.empty((tokens, spec.hidden_size), dtype=np.uint16)
            self._memcpy_d2h(hidden_bits, self.ws["final_hidden"])
            hidden_out = bf16_bits_to_float32(hidden_bits.reshape(-1)).reshape(
                tokens, spec.hidden_size
            )
        if not compute_logits:
            return hidden_out if return_hidden else None
        lm_head = w.ptr("lm_head")
        if all_logits:
            output = np.empty((tokens, spec.vocab_size), dtype=np.float32)
            for offset in range(0, tokens, 8):
                rows = min(8, tokens - offset)
                x = self.ws["final_hidden"] + offset * spec.hidden_size * 2
                if not w.packed_logits(x, lm_head, self.ws["logits"], rows):
                    self.glue.gemv_bf16_f32_multirow(
                        x, lm_head, self.ws["logits"], rows, spec.hidden_size, spec.vocab_size
                    )
                host_rows = self._logits_multi_host[:rows]
                self._memcpy_d2h(host_rows, self.ws["logits"])
                output[offset : offset + rows] = host_rows
            logits = output
        else:
            self._gemm_f32(
                self.ws["final_hidden"] + (tokens - 1) * spec.hidden_size * 2,
                lm_head,
                self.ws["logits"],
                1,
                spec.hidden_size,
                spec.vocab_size,
            )
            self._memcpy_d2h(self._logits_host, self.ws["logits"])
            logits = self._logits_host[None, :].copy()
        if return_hidden:
            return logits, hidden_out
        return logits


class PromptHiddenRows:
    """The target's hidden rows of a prompt: those of the latest pass and the one before them.

    A draft head one token behind the target has only these left to read, and a stored prompt keeps the last.
    ``ptr`` holds ``rows`` rows: one more than the largest pass.
    """

    def __init__(self, runtime: Any, ptr: int, row_bytes: int, rows: int) -> None:
        self.runtime, self.ptr, self.row_bytes, self.rows = runtime, int(ptr), int(row_bytes), int(rows)
        self._first: int | None = None

    def row(self, index: int) -> int:
        """Address of the row of token ``index``. The first one asked for is that of a restored prompt."""

        if self._first is None:
            self._first = int(index)
        at = int(index) - self._first
        if not 0 <= at < self.rows:
            raise IndexError(f"hidden row {index} is not among the {self.rows} from {self._first}")
        return self.ptr + at * self.row_bytes

    def write(self, start: int, tokens: int) -> int:
        """Where the next pass, over ``tokens`` from ``start``, puts its rows."""

        before = max(0, int(start) - 1)
        if start and self._first is not None and self._first != before:
            _memcpy_async_or_sync(
                self.runtime, self.ptr, self.row(before), self.row_bytes, HipMemcpyKind.DEVICE_TO_DEVICE
            )
        self._first = before
        self.row(start + tokens - 1)
        return self.row(start)


class _LastHiddenRow(CopiedArrays):
    """The row a draft head reads next, which exists only at the end of a pass."""

    def __init__(self, rows: PromptHiddenRows) -> None:
        self.runtime, self.late, self.kind = rows.runtime, True, ("hidden", (rows.row_bytes,))
        self.arrays = lambda end: [(rows.row(end - 1), rows.row_bytes)]

    def size(self, start: int, end: int) -> int:
        return self.kind[1][0]


class NemochonkSlot:
    """One state slot, as prompt reuse sees it. See ``PromptSession`` in ``kvcache/prompt_reuse.py``.

    ``step`` is the number of prompt tokens between two positions where the state can be stored.
    A drafting request passes the draft head and the target's hidden rows it reads.
    """

    stays = False  # The next request clears the slot.
    held_tokens = (np.empty(0, np.int64), None)

    def __init__(
        self,
        device: NemochonkDeviceRunner,
        slot: int = 0,
        *,
        step: int,
        draft: NemochonkMTPDeviceRunner | None = None,
        hidden: PromptHiddenRows | None = None,
    ) -> None:
        self.runtime, self.device, self.slot = device.runtime, device, int(slot)
        self.kv_pages, self.prefill_rows = (device.kv_store, self.slot), int(step)
        self.draft, self.hidden = draft, hidden

    def other_state(self) -> list[StatePart]:
        parts: list[StatePart] = [
            CopiedArrays(self.runtime, "recurrent", lambda end: self.device.recurrent_arrays(self.slot)),
        ]
        if self.draft is not None:
            # It reads token n together with the hidden row of token n - 1. So it is one token behind,
            # and of the target's rows it still needs only the last.
            parts += [
                SharedPages(self.draft.kv_store, self.slot, behind=1, late=True),
                _LastHiddenRow(self.hidden),
            ]
        return parts

    def resume(self, tokens: Sequence[int], tags: Any = None) -> None:
        """Continue after ``tokens``, whose state is in place."""

        end = len(tokens)
        if not end:
            self.device.reset_slot(self.slot)
        self.device.set_position(end, slot=self.slot)
        if self.draft is not None:
            if not end:
                self.draft.reset_slot(self.slot)
            self.draft.kv_store.set_live_count(self.slot, max(0, end - 1))
            self.draft.set_position(end - 1, slot=self.slot)


__all__ = [
    "DeviceAllocator",
    "NemochonkDeviceError",
    "NemochonkDeviceRunner",
    "NemochonkDeviceWeights",
    "NemochonkMTPDeviceRunner",
    "NemochonkSlot",
    "PromptHiddenRows",
]
