"""One rule says whether a failure leaves the device healthy."""
import pytest

from hipengine.core.failure import DeviceWorkFailed, error_chain, is_device_fault, is_out_of_memory
from hipengine.core.hip import HipError
from hipengine.core.hipblaslt import HipblasLtError
from tests.support.failures import FAULTS, _wrap, shortage


@pytest.mark.parametrize("shape", FAULTS)
def test_a_fault_is_found_wherever_it_is_and_is_never_a_shortage(shape) -> None:
    error = FAULTS[shape]()
    assert is_device_fault(error) and not is_out_of_memory(error)


def test_a_shortage_has_to_be_what_failed() -> None:
    host = lambda: MemoryError("pool")
    for error in (shortage(), host(), _wrap(shortage, lambda: RuntimeError("no session"), explicit=True)):
        assert is_out_of_memory(error) and not is_device_fault(error)
    # Something else went wrong while a shortage was handled: neither rule excuses it.
    other = _wrap(shortage, lambda: KeyError("bookkeeping"), explicit=False)
    assert not is_out_of_memory(other) and not is_device_fault(other)


def test_other_errors() -> None:
    assert is_device_fault(HipblasLtError(1, "matmul")) and is_device_fault(DeviceWorkFailed("waited in vain"))
    refused = HipError(801, "not supported")  # Nothing ran.
    for error in (refused, ValueError("layout"), None):
        assert not is_device_fault(error) and not is_out_of_memory(error)


def test_a_loop_of_causes_ends() -> None:
    first, second = RuntimeError("a"), RuntimeError("b")
    first.__cause__, second.__cause__ = second, first
    assert set(error_chain(first)) == {first, second}
    assert not is_out_of_memory(first) and not is_device_fault(first)
