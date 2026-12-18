from types import SimpleNamespace

import pytest

from hipengine.kernels.hip_gfx1100.quant import loom_verify
from hipengine.kernels.registry import KernelKey, is_registered


def test_loom_verify_registers_only_its_exact_variants():
    backend = 'hip_gfx1100'
    for quant, variant in (
        ('gguf_q4_k', loom_verify.GATE_VARIANT),
        ('gguf_q5_k', loom_verify.GATE_ROUNDED_VARIANT),
        ('gguf_q5_k', loom_verify.LINEAR_VARIANT),
        ('gguf_q6_k', loom_verify.LINEAR_VARIANT),
    ):
        assert is_registered(KernelKey(backend, 'moe_linear', quant, variant))
    assert not is_registered(
        KernelKey(backend, 'moe_linear', 'gguf_q4_k', loom_verify.GATE_ROUNDED_VARIANT)
    )
    assert not is_registered(
        KernelKey(backend, 'moe_linear', 'gguf_q4_k', loom_verify.LINEAR_VARIANT)
    )


@pytest.mark.parametrize('rows', (0, 1, 5))
def test_loom_verify_wrappers_reject_out_of_range_rows(rows):
    library = SimpleNamespace(gates={}, downs={})
    args = (1,) * 8
    with pytest.raises(ValueError, match='rows'):
        loom_verify._run_gate('gguf_q4_k', False, *args[:6], rows, library=library)
    with pytest.raises(ValueError, match='rows'):
        loom_verify._run_down('gguf_q5_k', *args[:5], rows, library=library)


@pytest.mark.parametrize('bad_index', (0, 1, 2, 3, 4, 5))
def test_loom_verify_gate_rejects_null_buffers(bad_index):
    buffers = [1] * 6
    buffers[bad_index] = 0
    with pytest.raises(ValueError, match='buffers'):
        loom_verify._run_gate(
            'gguf_q4_k', False, *buffers, 2, library=SimpleNamespace(gates={})
        )


@pytest.mark.parametrize('bad_index', (0, 1, 2, 3, 4))
def test_loom_verify_down_rejects_null_buffers(bad_index):
    buffers = [1] * 5
    buffers[bad_index] = 0
    with pytest.raises(ValueError, match='buffers'):
        loom_verify._run_down(
            'gguf_q5_k', *buffers, 2, library=SimpleNamespace(downs={})
        )
