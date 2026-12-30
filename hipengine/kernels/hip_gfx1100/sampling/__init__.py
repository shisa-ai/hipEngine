"""gfx1100 native sampler kernel wrappers."""

from hipengine.kernels.hip_gfx1100.sampling.sampler import (
    apply_grammar_mask_f32_rows,
    apply_processors_f32_rows,
    apply_processors_inplace_f32_rows,
    restore_processors_inplace_f32_rows,
    build_sampler,
    plan_sampler_build,
    register_sampler_kernels,
    sample_temperature_f32_rows_i32,
    sample_temperature_top_logprobs_f32_rows_i32,
    sample_top_p_temperature_f32_rows_i32,
    sample_topk_temperature_f32_rows_i32,
    topk_partition_blocks_per_row,
    topk_sampler_scratch_bytes,
)
from hipengine.kernels.hip_gfx1100.sampling.shortlist import ShortlistKernel, register_shortlist_kernels

__all__ = [
    "ShortlistKernel",
    "register_shortlist_kernels",
    "apply_grammar_mask_f32_rows",
    "apply_processors_f32_rows",
    "apply_processors_inplace_f32_rows",
    "restore_processors_inplace_f32_rows",
    "build_sampler",
    "plan_sampler_build",
    "register_sampler_kernels",
    "sample_temperature_f32_rows_i32",
    "sample_temperature_top_logprobs_f32_rows_i32",
    "sample_top_p_temperature_f32_rows_i32",
    "sample_topk_temperature_f32_rows_i32",
    "topk_partition_blocks_per_row",
    "topk_sampler_scratch_bytes",
]
