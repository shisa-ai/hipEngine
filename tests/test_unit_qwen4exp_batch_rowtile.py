import pytest

from hipengine.runtime import gguf_linear as linear


@pytest.mark.parametrize('rows', [1, 8, 9, 13, 16, 17, 64])
def test_batch_rowtile_groups_are_owner_local(rows):
    assert linear._batch_rowtile_groups(rows) is None
    with linear.batch_rowtile_session(rows):
        groups = linear._batch_rowtile_groups(rows)
        if 9 <= rows <= 16:
            assert all(2 <= count <= 8 for count, _ in groups)
            assert [base + i for count, base in groups for i in range(count)] == list(range(rows))
            assert linear._batch_rowtile_groups(rows - 1) is None
        else:
            assert groups is None
        with linear.batch_rowtile_session(1):
            assert linear._batch_rowtile_groups(rows) is None
        assert linear._batch_rowtile_groups(rows) == groups
    assert linear._batch_rowtile_groups(rows) is None


@pytest.mark.parametrize('features,wide,expected', [
    ((2048, 8192), True, True), ((4096, 2048), True, True), ((2048, 8192), False, False),
    ((2048, 512), True, False), ((256, 8192), True, False), ((2176, 4096), True, False),
])
def test_large_projections_of_9_to_16_rows_read_their_weights_once(features, wide, expected):
    parent = linear.KernelKey('hip_gfx1151', 'linear', 'gguf_q8_0', 'prefill_f32_f32_out')
    assert linear._batch_wide_kernel(parent, *features) is None
    with linear.batch_rowtile_session(16, wide=wide):
        key = linear._batch_wide_kernel(parent, *features)
        assert (key is not None) is expected
        if key is not None:
            assert key == linear.KernelKey('hip_gfx1151', 'linear', 'gguf_q8_0', linear.BATCH_WIDE_VARIANT)
        # Formats without such a kernel keep their two parts.
        q5 = linear.KernelKey('hip_gfx1151', 'linear', 'gguf_q5_k', 'prefill_f32_f32_out')
        assert linear._batch_wide_kernel(q5, *features) is None
    assert not linear._batch_wide_rows.get()
