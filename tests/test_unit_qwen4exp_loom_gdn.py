from hipengine.kernels.hip_gfx1100.linear_attn.loom_gdn import supports


def test_chunked_prefill_admission():
    for n in (1, 7, 31, 32, 33, 511, 4097):
        assert not supports(n, 16, 32, 128)
    for n in (512, 513, 777, 4095, 4096):
        assert supports(n, 16, 32, 128)
    assert not supports(512, 16, 48, 128)
    assert not supports(512, 8, 32, 128)
    assert not supports(512, 16, 32, 64)
