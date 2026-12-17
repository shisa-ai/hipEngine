"""Native RDNA3 registrations for the shared Qwen4Exp launchers."""

from hipengine.kernels.registry import KernelKey, is_registered, register
from .attention import qwen4_exp_qsa as qsa
from .attention import qwen4_exp_qsa_wmma  # noqa: F401 - import-time registrations
from .linear import dense_gemv as dense
from .linear_attn import qwen4_exp_gdn as gdn
from .moe import router
from .quant import (
    gguf_k_gemv as k,
    gguf_q4_k_gemv as q4,
    gguf_q4_k_selected_prefill as p4,
    gguf_q5_k_q8_1_selected_prefill as p5,
    qwen4_exp_q5_1 as q51,
    qwen4_exp_routed_f16,  # noqa: F401 - import-time registrations
)


def register_qwen4_exp_kernels(*, replace: bool = False) -> None:
    for layer, quant, variant, launch in (
        ('gdn_inputs', 'gguf_q8_0', k.GDN_VERIFY_INPUTS_VARIANT,
         k.qwen4_exp_gdn_verify_inputs),
        ('linear_pair', 'gguf_q8_0', k.SHARED_VERIFY_GATE_VARIANT,
         k.qwen4_exp_shared_verify_gate),
        ('gr_decode', 'gguf_q8_0', k.GR_DOWN_K256_COL2_DPP_VARIANT,
         k.qwen4_exp_gr_down_k256_col2_dpp_decode),
        ('gr_decode', 'gguf_q8_0', k.GR_UP_K256_DPP_VARIANT,
         k.qwen4_exp_gr_up_mean_k256_dpp_decode),
        ('router_logits', 'f32', router.QWEN4_ROUTER_FIXED_VARIANT,
         router.qwen4_router_logits_f32_k2048_e256_vector_dpp_exact),
        ('dense_gemv', 'bf16', dense.DENSE_BF16_K2048_ROWTILE8_VARIANT,
         dense.dense_gemv_bf16w_k2048_rowtile8),
        ('dense_gemv', 'bf16', dense.DENSE_BF16_K2048_ROWTILE8_COL2_VARIANT,
         dense.dense_gemv_bf16w_k2048_rowtile8_col2),
        ('gdn_recurrence_norm_gate', 'f32_state', 'qwen4exp_gdn_rowsplit_prefill',
         gdn.qwen4_exp_gdn_prefill_rowsplit_f32),
        ('gdn_recurrence_norm_gate', 'f32_state', 'qwen4exp_gdn_rowsplit_decode',
         gdn.qwen4_exp_gdn_decode_rowsplit_f32),
        ('gdn_recurrence_norm_gate', 'f32_state', 'qwen4exp_sigmoid_prescale_prefill',
         gdn.qwen4_exp_gdn_prescale_prefill_f32),
        ('qsa_sparse_attention', 'bf16_kv', qsa.QSA_ORDERED_ROWS_VARIANT,
         qsa.qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_rows_f32),
        ('qsa_sparse_attention', 'bf16_kv', qsa.QSA_ORDERED_C1_VARIANT,
         qsa.qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_c1_f32),
        ('qsa_sparse_attention', 'bf16_kv', qsa.QSA_ORDERED_DENSE_C1_VARIANT,
         qsa.qwen4_exp_qsa_attention_paged_bf16_ordered_dense_c1_f32),
        ('qsa_sparse_attention', 'bf16_kv', qsa.QSA_HEAD_QUAD_SINGLE_EXP_VARIANT,
         qsa.qwen4_exp_qsa_sparse_attention_paged_bf16_h256_head_quad_single_exp_rows_f32),
        ('moe_linear', 'gguf_q4_k', p4.Q4K_RISK_TOKEN_PACKED_VARIANT,
         p4.gguf_q4_k_selected_dual_wmma_iu8_risk_token_packed_bf16),
        ('moe_linear', 'gguf_q4_k', p4.Q4K_REPAIR_WAVE32_VARIANT,
         p4.gguf_q4_k_selected_dual_sparse_exact_repair_k2048_wave32_bf16),
        ('moe_linear', 'gguf_q5_k', p5.Q5K_RISK_TOKEN_PACKED_VARIANT,
         p5.gguf_q5_k_selected_dual_wmma_iu8_risk_token_packed_bf16),
        ('moe_linear', 'gguf_q5_k', p5.Q5K_REPAIR_NATIVE_VARIANT,
         p5.gguf_q5_k_selected_dual_sparse_exact_repair_k2048_dpp_bf16),
        ('linear', 'gguf_q4_k', 'selected_dual_q8_1_dp4a_silu_warp256_gemv_bf16_bf16_out',
         q4.gguf_q4_k_selected_dual_q8_1_dp4a_silu_warp256_gemv_bf16_bf16_out),
        ('linear', 'gguf_q4_k', q4.Q4_GATE_DECODE_NATIVE_VARIANT,
         q4.gguf_q4_k_selected_dual_silu_logical128_k2048_t32_gemv_bf16_bf16_out),
        ('linear', 'gguf_q5_1', 'selected_weighted_sum_warp256_fast_bf16_bf16_out',
         q51.qwen4_exp_q5_1_selected_weighted_sum_warp256_fast_bf16_bf16_out),
        ('linear', 'gguf_q5_k', 'selected_grouped_k512_col4_gemv_bf16_bf16_out',
         k.gguf_q5_k_selected_grouped_k512_col4_gemv_bf16_bf16_out),
        ('linear', 'gguf_q5_k', 'selected_grouped_k512_col4_dpp_gemv_bf16_bf16_out',
         k.gguf_q5_k_selected_grouped_k512_col4_dpp_gemv_bf16_bf16_out),
        ('linear', 'gguf_q5_k', k.Q5_GROUPED_K512_PINGPONG_VARIANT,
         k.gguf_q5_k_selected_grouped_k512_col4_dpp_pingpong_gemv_bf16_bf16_out),
        ('linear', 'gguf_q5_k', k.Q5_GATE_DECODE_BLOCK_VARIANT,
         k.gguf_q5_k_selected_k2048_block_t32_decode_bf16_bf16_out),
        ('linear', 'gguf_q5_k', 'selected_k2048_dpp_decode_bf16_bf16_out',
         k.gguf_q5_k_selected_k2048_dpp_decode_bf16_bf16_out),
        ('linear', 'gguf_q5_k', k.DOWN_K512_DECODE_BLOCK_VARIANT,
         k.gguf_q5_k_selected_k512_block_t32_decode_bf16_bf16_out),
        ('linear', 'gguf_q6_k', k.DOWN_K512_DECODE_BLOCK_VARIANT,
         k.gguf_q6_k_selected_k512_block_t32_decode_bf16_bf16_out),
        ('linear', 'gguf_q6_k', k.Q6_GROUPED_K512_COL8_DPP_VARIANT,
         k.gguf_q6_k_selected_grouped_k512_col8_dpp_gemv_bf16_bf16_out),
        ('linear', 'gguf_q6_k', k.Q6_GROUPED_K512_COL8_COALESCED_VARIANT,
         k.gguf_q6_k_selected_grouped_k512_col8_dpp_coalesced_gemv_bf16_bf16_out),
        ('linear', 'gguf_q6_k', k.Q6_VOCAB_VERIFY_VARIANT,
         k.gguf_q6_k_vocab_verify_pair_dpp_f32_f32_out),
        ('linear', 'gguf_q6_k', k.Q6_VOCAB_FIXED_DECODE_VARIANT,
         k.gguf_q6_k_vocab_pack8_k2048_pair_dpp_f32_f32_out),
        ('linear', 'gguf_q8_0', k.Q8_BLOCK_STAGE_PREFILL_VARIANT,
         k.gguf_q8_0_gemv_coltile8_rowbatch8_dpp_block_stage4_f32_f32_out),
        ('linear', 'gguf_q8_0', k.Q8_FIXED_PREFILL_VARIANT,
         k.gguf_q8_0_gemv_coltile8_rowbatch8_wave_scale_pipelined_dpp_fixed_f32_f32_out),
        ('linear', 'gguf_q8_0', k.Q8_GROUP4_PREFILL_VARIANT,
         k.gguf_q8_0_gemv_coltile8_rowbatch8_wave_scale_pipelined_dpp_group4_f32_f32_out),
        ('linear', 'gguf_q8_0', 'coltile8_rowbatch8_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out',
         k.gguf_q8_0_gemv_coltile8_rowbatch8_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out),
        ('linear+gr_gated_mean', 'gguf_q8_0', k.GR_UP_K256_PARALLEL_PREFILL_VARIANT,
         k.gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_wave_scale_dpp_k256_full_rows_parallel_f32),
    ):
        key = KernelKey('hip_gfx1100', layer, quant, variant)
        if replace or not is_registered(key):
            register(key, launch, replace=replace)
