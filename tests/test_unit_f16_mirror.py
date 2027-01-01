import pytest

from hipengine.kernels.hip_gfx1100.linear.f16_mirror import (
    declare_f16_mirror,
    invalidate_f16_mirror,
    lookup_f16_mirror,
    lookup_f16_rows,
)


def test_lookup_requires_the_exact_buffer_and_extent():
    invalidate_f16_mirror()
    assert lookup_f16_mirror(4096, 10) == 0
    declare_f16_mirror(4096, 10, 8192)
    assert lookup_f16_mirror(4096, 10) == 8192
    assert lookup_f16_mirror(4096, 9) == 0
    assert lookup_f16_mirror(4100, 10) == 0
    declare_f16_mirror(1 << 20, 4, 1 << 21)
    assert lookup_f16_mirror(4096, 10) == 0
    assert lookup_f16_mirror(1 << 20, 4) == 1 << 21
    invalidate_f16_mirror()
    assert lookup_f16_mirror(1 << 20, 4) == 0


def test_padded_rows_are_found_only_by_who_asks_for_their_stride():
    declare_f16_mirror(4096, 30, 8192, width=10, stride=16)
    assert lookup_f16_mirror(4096, 30) == 0
    assert lookup_f16_rows(4096, 3, 10) == (8192, 16)
    assert lookup_f16_rows(4096, 5, 6) == (0, 0), "the same extent in rows of another width"
    assert lookup_f16_rows(4096, 2, 10) == (0, 0)
    for stride in (0, 10):
        declare_f16_mirror(4096, 30, 8192, width=10, stride=stride)
        assert lookup_f16_mirror(4096, 30) == 8192
        assert lookup_f16_rows(4096, 3, 10) == (8192, 10)
    invalidate_f16_mirror()
    assert lookup_f16_rows(4096, 3, 10) == (0, 0)
    for width, stride in ((0, 16), (7, 16), (10, 9)):
        with pytest.raises(ValueError, match="padded rows"):
            declare_f16_mirror(4096, 30, 8192, width=width, stride=stride)


@pytest.mark.parametrize("args", [(0, 4, 8), (8, 0, 16), (8, 4, 0)])
def test_declare_rejects_null_or_empty(args):
    with pytest.raises(ValueError):
        declare_f16_mirror(*args)
