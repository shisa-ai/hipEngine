from __future__ import annotations

import pytest

from hipengine.core.hipblaslt import HipblasLt, HipblasLtError


def test_check_raises_hipblaslt_error_with_status_code_and_message() -> None:
    with pytest.raises(HipblasLtError) as excinfo:
        HipblasLt._check(11, "hipblasLtMatmul")

    error = excinfo.value
    assert error.code == 11
    assert str(error) == "hipblasLtMatmul failed with hipBLASLt status 11"


def test_hipblaslt_error_is_a_runtime_error() -> None:
    with pytest.raises(RuntimeError):
        HipblasLt._check(7, "hipblasLtCreate")


def test_check_accepts_success_status() -> None:
    assert HipblasLt._check(0, "hipblasLtCreate") is None
