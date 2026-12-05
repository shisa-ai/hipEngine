"""Manifest-owned small dense GEMM selection and scope restoration."""
import pytest
from hipengine.runtime import gguf_linear as linear
from hipengine.kernels.registry import KernelKey

PARENT = "f32_hidden_f32_out"
WMMA = "f16_wmma_f32_hidden_f32_out"

@pytest.mark.parametrize("quant", ["bf16", "f32"])
@pytest.mark.parametrize("rows,cols,k,selected", [(63,48,64,False), (64,16,64,True), (65,15,64,False), (513,48,2560,True), (257,4,64,False), (100,512,33,False)])
def test_projection_scope_and_shape(monkeypatch, quant, rows, cols, k, selected):
    monkeypatch.setenv("HIPENGINE_QWEN4_EXP_DENSE_F16_GEMM", "1")
    monkeypatch.setattr(linear, "is_registered", lambda key: True)
    dispatch = linear.GGUFLinearDispatch(KernelKey("hip_gfx1151", "dense_gemv", quant, PARENT), "dense_bf16")
    def resolve():
        return linear._dense_f16_gemm_dispatch(dispatch, rows=rows, in_features=k, out_features=cols)
    assert resolve() == dispatch
    with linear.dense_f16_gemm_session(((quant, WMMA),)):
        assert resolve().key.variant == (WMMA if selected else PARENT)
        with linear.dense_f16_gemm_session(((quant, PARENT),)):
            assert resolve() == dispatch
        assert resolve().key.variant == (WMMA if selected else PARENT)
    assert resolve() == dispatch


@pytest.mark.parametrize("rows,cols,k,selected", [
    (511, 128, 2048, False), (512, 128, 2048, True), (1033, 512, 2048, True),
    (4096, 8192, 2048, True), (4097, 2048, 2048, False),
    (512, 256, 2048, False), (512, 512, 1024, False),
])
def test_exact_bf16_prefill_scope(monkeypatch, rows, cols, k, selected):
    variant = "k2048_rowtile8_f32_hidden_f32_out"
    parent = linear.GGUFLinearDispatch(KernelKey("hip_gfx1151", "dense_gemv", "bf16", PARENT), "dense_bf16")
    def select():
        return linear._dense_f16_gemm_dispatch(parent, rows=rows, in_features=k, out_features=cols)
    monkeypatch.setattr(linear, "is_registered", lambda key: key.variant == variant)
    assert select() == parent
    with linear.dense_f16_gemm_session((("bf16", variant),)):
        assert select().key.variant == (variant if selected else PARENT)
        assert linear._dense_f16_gemm_dispatch(parent, rows=rows, in_features=k, out_features=cols, threads=128) == parent
        monkeypatch.setattr(linear, "is_registered", lambda key: False)
        assert select() == parent


@pytest.mark.parametrize('available,expected', [
    ({'col2', 'rowtile8'}, 'col2'), ({'rowtile8'}, 'rowtile8'), (set(), 'parent'),
])
def test_exact_bf16_coltile_fallback(monkeypatch, available, expected):
    variants = {
        'col2': 'k2048_rowtile8_col2_f32_hidden_f32_out',
        'rowtile8': 'k2048_rowtile8_f32_hidden_f32_out',
        'parent': PARENT,
    }
    base = linear.GGUFLinearDispatch(KernelKey('hip_gfx1151', 'dense_gemv', 'bf16', PARENT), 'dense_bf16')
    monkeypatch.setattr(linear, 'is_registered', lambda key: key.variant in {variants[v] for v in available})
    with linear.dense_f16_gemm_session((('bf16', variants['col2']),)):
        for rows, threads, want in ((1033, 0, expected), (511, 0, 'parent'), (1033, 128, 'parent')):
            chosen = linear._dense_f16_gemm_dispatch(base, rows=rows, in_features=2048, out_features=512, threads=threads)
            assert chosen.key.variant == variants[want]


def test_scope_restores_after_exception():
    with pytest.raises(RuntimeError), linear.dense_f16_gemm_session((("bf16", WMMA),)):
        raise RuntimeError("test")
    assert linear._dense_f16_gemm_variants.get() == ()
