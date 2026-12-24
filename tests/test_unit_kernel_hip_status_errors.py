"""HIP launch-status failures in kernel wrappers raise HipError with the status.

These are CPU-only contract checks: each representative wrapper is driven with a
fake library whose symbol returns a non-zero HIP status, so the exception type
and diagnostic text are checked without building or launching a kernel.
"""

from __future__ import annotations

import pytest

from hipengine.core.hip import HipError


class _FakeFunction:
    def __init__(self, status: int = 719) -> None:
        self.status = status
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        return self.status


class _FakeLibrary:
    def __init__(self, status: int = 719) -> None:
        self.status = status
        self.functions: dict[str, _FakeFunction] = {}

    def __getattr__(self, name: str) -> _FakeFunction:
        return self.functions.setdefault(name, _FakeFunction(self.status))


class _FakeRuntime:
    def __init__(self, detail: str = "unspecified launch failure") -> None:
        self.detail = detail
        self.codes: list[int] = []

    def error_string(self, code: int) -> str:
        self.codes.append(int(code))
        return self.detail


def _assert_hip_error(status: int, fragment: str, action) -> HipError:
    with pytest.raises(HipError) as caught:
        action()
    assert caught.value.code == status
    assert fragment in str(caught.value)
    assert isinstance(caught.value, RuntimeError)
    return caught.value


def test_aotriton_hip_check_raises_hip_error():
    from hipengine.kernels.hip_gfx1100.attention import aotriton_wrap

    runtime = _FakeRuntime()
    _assert_hip_error(
        719,
        "AOTriton HIP call failed: unspecified launch failure",
        lambda: aotriton_wrap._check_hip(runtime, 719),
    )


def test_dms_compact_wrapper_raises_hip_error():
    from hipengine.kernels.hip_gfx1100.attention import dms_compact

    _assert_hip_error(
        719,
        "dms_extract_decision_bf16 failed",
        lambda: dms_compact.dms_extract_decision_bf16(
            1, 2, 100.0, 0.0, 4, 8, 2, 16,
            library=_FakeLibrary(719),
            runtime=_FakeRuntime(),
        ),
    )


def test_dms_compact_int8_launch_raises_hip_error():
    from hipengine.kernels.hip_gfx1100.attention import dms_compact_int8

    _assert_hip_error(
        719,
        "hipengine_dms_streaming_pack_int8 failed",
        lambda: dms_compact_int8._call(
            "hipengine_dms_streaming_pack_int8",
            [1],
            [],
            stream=0,
            library=_FakeLibrary(719),
        ),
    )


def test_qwen4_exp_qsa_wmma_call_raises_hip_error():
    from hipengine.kernels.hip_gfx1100.attention import qwen4_exp_qsa_wmma

    _assert_hip_error(
        719,
        "hipengine_qwen4_exp_qsa_wmma_gather_kv_f16 failed: unspecified launch failure",
        lambda: qwen4_exp_qsa_wmma._call(
            "hipengine_qwen4_exp_qsa_wmma_gather_kv_f16",
            [],
            [],
            _FakeLibrary(719),
            _FakeRuntime(),
        ),
    )


def test_evie_launch_check_raises_hip_error():
    from hipengine.kernels.hip_gfx1100.evie import evie_ops

    _assert_hip_error(
        719,
        "evie_ops kernel launch failed",
        lambda: evie_ops._check_launch(_FakeRuntime(), 719),
    )


def test_dense_f16_gemm_wrapper_raises_hip_error():
    from hipengine.kernels.hip_gfx1100.linear import dense_f16_gemm

    _assert_hip_error(
        719,
        "hipengine_dense_f16_gemm_f32_bf16w_f32_out failed: unspecified launch failure",
        lambda: dense_f16_gemm.dense_f16_gemm_f32_bf16w_f32_out(
            1, 2, 3, 1, 32, 1,
            library=_FakeLibrary(719),
            runtime=_FakeRuntime(),
        ),
    )


def test_narrow_f32_gemm_wrapper_raises_hip_error(monkeypatch):
    from hipengine.kernels.hip_gfx1100.linear import narrow_f32_gemm

    monkeypatch.setattr(narrow_f32_gemm, "_symbol", lambda out_features: _FakeFunction(719))
    _assert_hip_error(
        719,
        "narrow FP32 GEMM failed",
        lambda: narrow_f32_gemm.narrow_f32_gemm(1, 2, 3, 2, 128, 24, stream=0),
    )


def test_gguf_iq_dense_wrapper_raises_hip_error(monkeypatch):
    from hipengine.kernels.hip_gfx1100.quant import gguf_iq_dense

    monkeypatch.setattr(gguf_iq_dense, "_LOCAL32_HANDLES", {})
    _assert_hip_error(
        719,
        "local32 dense IQ decode failed: unspecified launch failure",
        lambda: gguf_iq_dense.launch_local32(
            1, 2, 3, 1, 256, 8,
            library=_FakeLibrary(719),
            runtime=_FakeRuntime(),
        ),
    )


def test_gguf_t16_selected_gemv_wrapper_raises_hip_error():
    from hipengine.kernels.hip_gfx1100.quant import gguf_t16_selected_gemv

    _assert_hip_error(
        719,
        "hipengine_gguf_q4_k_t16_dense_dual_local32_silu_gemv_bf16_bf16_out failed: unspecified launch failure",
        lambda: gguf_t16_selected_gemv.gguf_q4_k_t16_dense_dual_local32_silu_bf16_bf16_out(
            1, 2, 3, 4, 1, 256, 16,
            library=_FakeLibrary(719),
            runtime=_FakeRuntime(),
        ),
    )


def test_gguf_iq4_q4_pair_wrapper_raises_hip_error():
    from hipengine.kernels.hip_gfx1100.fused import gguf_iq4_q4_pair

    _assert_hip_error(
        719,
        "IQ4_XS/Q4_K pair + SiLU decode failed: unspecified launch failure",
        lambda: gguf_iq4_q4_pair.gguf_iq4_q4_pair_silu_bf16_bf16_out(
            1, 2, 3, 4, 1, 256, 8,
            library=_FakeLibrary(719),
            runtime=_FakeRuntime(),
        ),
    )


def test_gguf_q4_dp4a_vdr_wrapper_raises_hip_error():
    from hipengine.kernels.hip_gfx1100.quant import gguf_q4_k_q8_1_dp4a_vdr_gemv

    _assert_hip_error(
        719,
        "q4 k q8_1 dp4a vdr screen launch failed",
        lambda: gguf_q4_k_q8_1_dp4a_vdr_gemv.gguf_q4_k_q8_1_dp4a_vdr_bf16_bf16_out(
            1, 2, 3, 1, 256, 8,
            library=_FakeLibrary(719),
        ),
    )


def test_gguf_k_mmq_prefill_wrapper_raises_hip_error():
    from hipengine.kernels.hip_gfx1100.quant import gguf_k_mmq_prefill

    symbol = "hipengine_gguf_q5_k_mmq32_direct_dp4a_q8_1_d4s4_f32_bf16_bf16_out"
    _assert_hip_error(
        719,
        f"{symbol} launch failed",
        lambda: gguf_k_mmq_prefill._launch_mmq_symbol(
            symbol, 1, 2, 3, 1, 256, 16,
            library=_FakeLibrary(719),
            runtime=_FakeRuntime(),
        ),
    )


def test_gguf_q8_0_small_batch_wrapper_raises_hip_error():
    from hipengine.kernels.hip_gfx1100.quant import gguf_q8_0_t16_small_batch

    _assert_hip_error(
        719,
        "q8_0 T16 small-batch iu8 WMMA launch failed",
        lambda: gguf_q8_0_t16_small_batch.gguf_q8_0_t16_small_batch_iu8_wmma_w8_bf16_bf16_out(
            1, 2, 3, 1, 32, 16,
            library=_FakeLibrary(719),
            runtime=_FakeRuntime(),
        ),
    )


def test_paro_marlin_k_wrapper_uses_error_string_and_raises_hip_error():
    from hipengine.kernels.hip_gfx1100.quant import paro_marlin_k

    runtime = _FakeRuntime()
    _assert_hip_error(
        719,
        "hipengine_gemv_paro_marlin_k_fma_fp16 failed: unspecified launch failure",
        lambda: paro_marlin_k.gemv_paro_marlin_k_fma_fp16(
            1, 2, 3, 4, 5, 1, 128, 1,
            group_size=128,
            library=_FakeLibrary(719),
            runtime=runtime,
        ),
    )
    assert runtime.codes == [719]


def test_qwen4_exp_routed_f16_check_raises_hip_error():
    from hipengine.kernels.hip_gfx1100.quant import qwen4_exp_routed_f16

    _assert_hip_error(
        719,
        "routed F16 gate/up failed: unspecified launch failure",
        lambda: qwen4_exp_routed_f16._check(
            719, _FakeRuntime(), "routed F16 gate/up"
        ),
    )


def test_surya_check_raises_hip_error():
    from hipengine.kernels.hip_gfx1100.surya import surya_ops

    _assert_hip_error(
        719,
        "surya rmsnorm failed: unspecified launch failure",
        lambda: surya_ops._check(719, _FakeRuntime(), "surya rmsnorm"),
    )


def test_mtp_launch_helper_raises_hip_error():
    from hipengine.kernels.hip_gfx1100.speculative import mtp

    _assert_hip_error(
        719,
        "hipengine_mtp_finalize_f32_to_bf16 failed",
        lambda: mtp._launch(
            mtp._SYMBOL_FINALIZE_F32_TO_BF16,
            [1, 2, 0],
            _FakeLibrary(719),
            _FakeRuntime(),
        ),
    )


def test_nemochonk_index_wrapper_raises_hip_error(monkeypatch):
    from hipengine.kernels.hip_gfx1151 import nemochonk_index

    monkeypatch.setattr(nemochonk_index, "_FUNCTIONS", {})
    _assert_hip_error(
        719,
        "nemochonk_index_topk failed",
        lambda: nemochonk_index.nemochonk_index_topk(
            1, 2, 4, 0, 16, 2,
            library=_FakeLibrary(719),
        ),
    )


def test_non_hip_runtime_errors_are_not_converted():
    from hipengine.kernels.hip_gfx1100.surya import surya_ops

    with pytest.raises(RuntimeError) as caught:
        surya_ops._fn(object(), "missing_symbol", [])
    assert type(caught.value) is RuntimeError


@pytest.mark.parametrize(
    ("error", "code", "device_fault"),
    [("KERNEL_LAUNCH", 719, True), ("INVALID_CONTROL", 0, False), ("INTERNAL", 3, False)],
)
def test_native_spec_cycle_error_types_only_hip_launch_statuses(error, code, device_fault):
    from hipengine.speculative.native_cycle import (
        NativeSpecCycleError,
        NativeSpecCycleResult,
        NativeSpecCycleStage,
        NativeSpecCycleStatus,
    )
    from hipengine.speculative.native_cycle_graph import native_spec_cycle_error

    failure = native_spec_cycle_error(
        NativeSpecCycleResult(
            cycle_id=1, transaction_id=1, status=NativeSpecCycleStatus.FAILED,
            error=NativeSpecCycleError[error], completed_stages=NativeSpecCycleStage(0),
            backend_error_code=code,
        ),
        "native target graph",
    )
    assert isinstance(failure, HipError) is device_fault
    assert not device_fault or failure.code == code
    assert f"native target graph failed: status=FAILED error={error} backend_error={code}" in str(failure)
