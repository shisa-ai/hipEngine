"""The kernels for few rows get by without scratch memory.

One that runs out of registers is several times slower, and a pass that uses it cannot be recorded: PM4 replay does not
launch kernels with scratch memory. The mixer of Qwen3.8-Flash-Next's shape did so at first from two rows on.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from hipengine.core.pm4 import extract_elf_section, parse_amdgpu_kernels, select_amdgpu_code_object
from hipengine.kernels.hip_gfx1100.fused import qwen4_exp_mixer
from hipengine.kernels.hip_gfx1100.moe import qwen4_exp_router
from hipengine.kernels.hip_gfx1100.quant import gguf_q8_0_wave_rows, qwen4_exp_shared_experts
from tests.test_gpu_dflash2_native_forward import _has_gpu

LIBRARIES = {
    "mixer": qwen4_exp_mixer._library, "products": gguf_q8_0_wave_rows._library, "router": qwen4_exp_router._library,
    "experts": lambda: qwen4_exp_shared_experts.build_qwen4_exp_shared_experts(load=True)}


@pytest.mark.skipif(not _has_gpu(), reason="HIP runtime not available")
@pytest.mark.parametrize("name", LIBRARIES)
def test_no_kernel_uses_scratch_memory(name, hip_test_target_arch):
    binary = Path(LIBRARIES[name]()._name).read_bytes()
    image = select_amdgpu_code_object(extract_elf_section(binary, ".hip_fatbin"), hip_test_target_arch).image
    kernels = parse_amdgpu_kernels(image)
    assert kernels
    assert {kernel: found.private_segment_size for kernel, found in kernels.items() if found.private_segment_size} == {}
