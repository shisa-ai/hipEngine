"""Mandatory Qwen4Exp device scratch, excluding weights/KV/index/recurrent state.

These equations mirror the base runner allocation recipes and full-capacity
prefill repair queues. CPU census tests check them against the actual allocators.
Optional MMQ, graph, verification and transaction resources are not included.
"""

from hipengine.kernels.hip_gfx1100.fused import qwen4_exp_mixer
from hipengine.kernels.hip_gfx1100.linear.f16_mirror import ROW_PAD
from hipengine.kernels.hip_gfx1100.moe import qwen4_exp_router

GR_SMALL_M_MAX_ROWS = 16  # One WMMA tile.
GR_SMALL_M_SPLIT_K = 8


def wide_q8_pack_nbytes(config, *, context_tokens: int, prefill_chunk_size: int):
    """One transient 128-column tiled weight, shared by all prefill layers."""
    if min(context_tokens, prefill_chunk_size) < 2048 or config.hidden_size != 2048:
        return 0
    return 8192 * 2048 // 32 * 34


def dense_unpack_nbytes(config):
    """One transient FP16 copy of the largest attention or GDN projection."""

    return 2 * config.hidden_size * max(
        config.gdn_inner_size + 2 * config.gdn_group_count * config.gdn_state_size,
        config.attention_head_count * config.attention_key_length,
        config.residual_branch_count * config.hidden_size,
    )


def wide_q8_streamk_nbytes(config, *, context_tokens: int, prefill_chunk_size: int):
    """Caller-owned slot storage for the two-kernel 128x128 stream-K sibling.

    Two slots per CTA cover the partial segments of the 40-CTA persistent grid.
    The reservation is geometry-only and applies to any prefill capacity that
    can reach the route's row window (rows >= 128); the route itself further
    requires K >= 4096, rows <= 1024 and total_tiles <= 32.
    """
    rows = min(int(context_tokens), int(prefill_chunk_size))
    if rows < 128:
        return 0
    return 2 * 40 * 128 * 128 * 4


WIDE_BLOCK_PARTS_BYTES = 2 * 40 * 128 * 128 * 4


def wide_block_nbytes(config, rows: int) -> int:
    """What ``wide_block_kernels`` needs for shared passes of up to ``rows`` rows."""

    return 2 * int(rows) * config.residual_branch_count * config.hidden_size + WIDE_BLOCK_PARTS_BYTES


def qwen4_exp_wide_f16_activation_nbytes(config, *, context_tokens: int, prefill_chunk_size: int):
    """Bound the cast owner and its disjoint weight/stream-K storage."""
    rows = min(int(context_tokens), int(prefill_chunk_size))
    if rows <= 0:
        raise ValueError("wide F16 activation capacity must be positive")
    width = max(
        config.residual_branch_count * config.hidden_size,
        config.hidden_size,
        config.residual_low_rank,
        config.gdn_inner_size,
        config.attention_head_count * config.attention_key_length,
        config.expert_feed_forward_length,
    )
    return (2 * rows * width
            + wide_q8_pack_nbytes(
                config, context_tokens=context_tokens, prefill_chunk_size=prefill_chunk_size)
            + wide_q8_streamk_nbytes(
                config, context_tokens=context_tokens, prefill_chunk_size=prefill_chunk_size))


def qwen4_exp_qsa_wmma_nbytes(config, *, context_tokens: int, prefill_chunk_size: int):
    """Reserve the shared lazy F16 K/V pair and four-token-block mask.

    QSA layers reuse one prefill scratch owner, not one pair per layer.
    Reserve independently of profile selection, as for activation staging.
    """
    context, chunk = int(context_tokens), int(prefill_chunk_size)
    if context <= 0 or chunk <= 0:
        raise ValueError("QSA WMMA scratch capacity must be positive")
    rows = min(context, chunk)
    kv_width = config.attention_kv_head_count * config.attention_key_length
    mask_words = (context + 127) // 128
    return 4 * context * kv_width + 4 * rows * mask_words


def qwen4_exp_scratch_breakdown(config, *, context_tokens: int, prefill_chunk_size: int):
    context, chunk = int(context_tokens), int(prefill_chunk_size)
    if not config.qsa_compression_ratio <= context <= config.context_length or chunk <= 0:
        raise ValueError("invalid Qwen4Exp scratch context/chunk")
    rows = min(context, chunk)
    h, branches, low = config.hidden_size, config.residual_branch_count, config.residual_low_rank
    ffn, experts, top_k = config.expert_feed_forward_length, config.expert_count, config.expert_used_count
    q_width = config.attention_head_count * config.attention_key_length
    kv_width = config.attention_kv_head_count * config.attention_key_length
    qkv_width = 2 * config.gdn_group_count * config.gdn_state_size + config.gdn_inner_size
    selected = config.qsa_dense_equivalent_max_tokens
    pages = (context + 255) // 256
    score_blocks = (context + config.qsa_compression_ratio - 1) // config.qsa_compression_ratio

    def gr(n):
        # The FP32 split-K partials have fixed capacity.
        partial = GR_SMALL_M_MAX_ROWS * GR_SMALL_M_SPLIT_K * low * 4
        state = qwen4_exp_mixer.STATE_BYTES if qwen4_exp_mixer.supports(1, branches, h, low) else 0
        return 4 * n * (2 * branches * h + low + branches + h) + partial + state

    def moe(n):
        compact = n * top_k
        tiles = (compact + 15 * experts + 15) // 16
        return (
            n * (4 * experts + 10 * h + 12 * ffn + 4)
            + compact * (40 + 2 * (h + ROW_PAD) + 10 * ffn + 2 * ROW_PAD)
            + 12 * experts + 16 * (experts + 1) + 8 * tiles + 8 + qwen4_exp_router.COUNTER_BYTES
        )

    def gdn_layer(n):
        mixer = 4 * n * (2 * qkv_width + 2 * config.gdn_inner_size
                         + 2 * config.gdn_time_step_rank + h)
        return 2 * gr(n) + mixer + moe(n) + n * (4 * branches * h)

    def qsa_layer(n):
        mixer = 4 * n * (6 * q_width + 3 * kv_width
                         + 2 * config.indexer_head_count * config.indexer_key_length
                         + config.indexer_key_length + h)
        return 2 * gr(n) + mixer + moe(n) + n * (4 * branches * h)

    def ple(n):
        return n * (22 * branches * h + 4 * h + 4 * branches)

    repair_indices = rows * top_k * max(h, 2 * ffn)
    if repair_indices > 2**31 - 1:
        raise ValueError("Qwen4Exp repair queue exceeds its int32 counter capacity")
    repair = 4 + 4 * repair_indices
    argmax_blocks = (config.vocab_size + 1023) // 1024
    return {
        "gdn_scratch": gdn_layer(1),
        "qsa_scratch": qsa_layer(1) + 12 * config.attention_head_count * selected,
        "ple_scratch": ple(1),
        "head_scratch": gr(1),
        "_buffers": 36 + 6 * h + 2 * branches * h + 4 * config.vocab_size + 12 * argmax_blocks,
        "attention_metadata": config.qsa_layer_count * (4 * pages + 16),
        "gdn_prefill_scratch": gdn_layer(rows) + repair,
        "qsa_prefill_scratch": qsa_layer(rows) + repair,
        "ple_prefill_scratch": ple(rows),
        "qsa_prefill_metadata": rows * (4 * pages + 20 + 8 * selected + 4 * score_blocks),
        "_prefill_buffers": rows * (32 + 6 * h + 2 * branches * h),
    }
