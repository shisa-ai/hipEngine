"""Device uploads of Qwen4 merged row ranges: raw Q8_0 slices and F32 presentations.

Needs the HIP runtime; the host side of both paths is covered on CPU by
``test_unit_qwen4_exp_qwen4_materialize.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from hipengine.core.dtype import DType
from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import copy_device_to_host, host_array_ptr
from hipengine.loading.qwen4_exp_gguf import build_qwen4_exp_gguf_tensor_map
from hipengine.loading.qwen4_exp_materialize import (
    materialize_qwen4_exp_raw_weight,
    plan_qwen4_exp_residency,
)
from tests._qwen4_exp_gguf_fixtures import _FakeGGUFReader, _q8_0_rows, _qwen4_infos
from tests._rocm_guard import hip_runtime_available

pytestmark = pytest.mark.skipif(not hip_runtime_available(), reason="HIP runtime unavailable")

_MERGED_HC = "blk.0.hc_attn_down_inject.weight"
_ROWS, _WIDTH = 260, 8192


def _back(allocation, array: np.ndarray) -> np.ndarray:
    copy_device_to_host(
        host_array_ptr(array), allocation.buffer, array.nbytes, runtime=get_hip_runtime()
    )
    return array


def test_f32_presented_inject_range_lands_as_f32_rows() -> None:
    runtime = get_hip_runtime()
    plan = plan_qwen4_exp_residency(build_qwen4_exp_gguf_tensor_map(_qwen4_infos()))
    spec = plan.layer_specs[0]["hc_attn_inject"]
    assert spec.dequantize_to_f32

    allocation = materialize_qwen4_exp_raw_weight(
        spec, _FakeGGUFReader({_MERGED_HC: _q8_0_rows(_ROWS, _WIDTH)}), runtime=runtime
    )
    try:
        assert allocation.tensor.dtype == DType.FP32
        assert allocation.tensor.shape == (4, _WIDTH)
        assert (allocation.source.dtype, tuple(allocation.source.shape)) == ("F32", (4, _WIDTH))
        host = np.empty((4, _WIDTH), dtype=np.float32)
        _back(allocation, host)
        assert np.array_equal(host[:, 0], np.array([257, 258, 259, 260], dtype=np.float32))
        assert np.array_equal(host[:, -1], host[:, 0])
    finally:
        allocation.free(runtime=runtime)


def test_raw_down_range_lands_as_its_own_q8_0_rows() -> None:
    runtime = get_hip_runtime()
    plan = plan_qwen4_exp_residency(build_qwen4_exp_gguf_tensor_map(_qwen4_infos()))
    spec = plan.layer_specs[0]["hc_attn_down"]
    raw = np.asarray(_q8_0_rows(_ROWS, _WIDTH))

    allocation = materialize_qwen4_exp_raw_weight(
        spec, _FakeGGUFReader({_MERGED_HC: raw}), runtime=runtime
    )
    try:
        assert allocation.tensor.dtype == DType.INT8
        # Raw GGUF owners are shaped [rows, bytes per row], like every raw weight.
        assert allocation.tensor.shape == (256, _WIDTH // 32 * 34)
        assert allocation.buffer.nbytes == 256 * (_WIDTH // 32 * 34)
        host = np.empty((256, _WIDTH // 32 * 34), dtype=np.uint8)
        _back(allocation, host)
        assert np.array_equal(host, raw[:256])
    finally:
        allocation.free(runtime=runtime)
