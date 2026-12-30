"""Regression: gfx1151 aliases must survive collection-time baseline restore.

``hipengine.kernels.hip_gfx1151`` registers aliases for the gfx1100 kernels
that exist when the package is imported. A test module that imports the
backend before a late gfx1100 source module can leave its keys without
aliases. The shared collection baseline used to snapshot
the incomplete alias set and restore it after every test, which made the
backend-before-``test_unit_gguf_linear_dispatch`` collection order fail.

Keep the backend import first. The MoE profiles now require the Q8T16 GEMV
module at startup, so use the small-batch module for the late import.
"""

from __future__ import annotations

import hipengine.kernels.hip_gfx1151  # noqa: F401
import hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_t16_small_batch  # noqa: F401

from hipengine.kernels.registry import (
    KernelKey,
    is_registered,
    restore_registry_for_tests,
)
from tests import conftest as tests_conftest


_GFX1151_Q8_T16_DUAL = KernelKey(
    "hip_gfx1151",
    "linear",
    "gguf_q8_0_t16_v1",
    "t16_dual_gemv_decode_bf16_bf16_out",
)


_GFX1151_Q8_T16_SMALL_BATCH = KernelKey(
    "hip_gfx1151",
    "linear",
    "gguf_q8_0_t16_v1",
    "small_batch_iu8_wmma_w8_bf16_bf16_out",
)


def test_collection_baseline_keeps_aliases_for_late_gfx1100_imports() -> None:
    baseline = tests_conftest._BASELINE_KERNELS
    assert baseline is not None
    assert _GFX1151_Q8_T16_DUAL in baseline
    assert _GFX1151_Q8_T16_SMALL_BATCH in baseline

    restore_registry_for_tests(baseline)
    assert is_registered(_GFX1151_Q8_T16_DUAL)
    assert is_registered(_GFX1151_Q8_T16_SMALL_BATCH)
