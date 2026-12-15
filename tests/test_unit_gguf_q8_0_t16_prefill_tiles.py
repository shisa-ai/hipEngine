"""Default Q8_0 T16 WMMA prefill tiles for narrow output projections."""
import pytest

from hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_t16_prefill import _default_tiles


@pytest.mark.parametrize("rows", (17, 32, 64, 129, 256, 257, 512, 768, 1024))
@pytest.mark.parametrize("out_features", (16, 48, 80))
def test_narrow_outputs_use_sixteen_wide_column_tiles(rows: int, out_features: int) -> None:
    """A 32-wide column tile idles half of every second tile on narrow outputs.

    Qwen3.5/3.8 gated-delta-net alpha and beta project to 48 outputs; 16-wide
    column tiles expose three times as many blocks with identical results.
    """

    tile_m, tile_n = _default_tiles(rows, 5120, out_features)
    assert tile_n == 16
    assert tile_m in (16, 32, 64)


@pytest.mark.parametrize(
    "rows,in_features,out_features,expected",
    (
        (512, 2048, 4096, (64, 32)),
        (1024, 2048, 8192, (32, 32)),
        (512, 2048, 512, (16, 32)),
        (512, 2048, 64, (16, 32)),
        (256, 5120, 1024, (32, 32)),
    ),
)
def test_wide_outputs_keep_their_tiles(rows, in_features, out_features, expected) -> None:
    assert _default_tiles(rows, in_features, out_features) == expected
