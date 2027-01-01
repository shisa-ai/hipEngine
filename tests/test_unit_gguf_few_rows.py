"""Which products of few rows share a launch, and in what precision they read the rows."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from hipengine.kernels.hip_gfx1100.linear.f16_mirror import declare_f16_mirror, invalidate_f16_mirror
from hipengine.runtime import gguf_few_rows as few


def _weight(kind="gguf_q8_0", ptr=0x1000, backend="hip_gfx1151", form="raw"):
    allocation = SimpleNamespace(tensor=SimpleNamespace(ptr=ptr))
    spec = SimpleNamespace(quant_key=kind, layout="dense_f32" if kind == "f32" else "raw_gguf")
    return SimpleNamespace(backend=backend, spec=spec, allocations={form: allocation}, allocation=lambda name=None: allocation)


@pytest.fixture
def launches(monkeypatch):
    seen = []
    monkeypatch.setattr(few, "resolve", lambda **key: lambda x, parts, **kwargs: seen.append((x, parts, kwargs)))
    monkeypatch.setattr(few, "f32_to_f16", lambda x, to, count, **kwargs: seen.append(("halve", x, to, count)))
    invalidate_f16_mirror()
    yield seen
    invalidate_f16_mirror()


def _launch(products, rows, **kwargs):
    with few.few_rows(True):
        return few.launch_few_rows(products, 0x100, rows=rows, width=2048, **kwargs)


def test_dense_matrices_go_first_and_four_rows_are_read_as_they_are(launches):
    assert _launch([(_weight(), 1, 8192), (_weight("f32", 0x2000), 2, 32)], 4)
    ((x, parts, kwargs),) = launches
    assert x == 0x100 and parts == [(0x2000, 2, 32, True), (0x1000, 1, 8192, False)]
    assert kwargs["f16"] is False and kwargs["rows"] == 4 and kwargs["in_features"] == 2048


def test_more_rows_need_a_copy_in_half_precision(launches):
    assert not _launch([(_weight(), 1, 8192)], 5)
    assert not launches
    assert _launch([(_weight(), 1, 8192)], 5, spare_ptr=0x500)
    assert launches[0] == ("halve", 0x100, 0x500, 5 * 2048)
    assert launches[1][0] == 0x500 and launches[1][2]["f16"] is True


@pytest.mark.parametrize("rows", (1, 8))
def test_a_copy_that_is_there_already_is_used(launches, rows):
    declare_f16_mirror(0x100, rows * 2048, 0x900)
    assert _launch([(_weight(), 1, 8192)], rows, spare_ptr=0x500)
    ((x, _, kwargs),) = launches
    assert x == 0x900 and kwargs["f16"] is True


def test_small_matrices_take_more_rows_eight_at_a_time(launches):
    assert not _launch([(_weight(), 1, 8192)], 20, spare_ptr=0x500)  # Too large to stay in a cache.
    assert not launches
    assert _launch([(_weight(), 0x4000, 512)], 20, spare_ptr=0x500)
    halve, *parts = launches
    assert halve == ("halve", 0x100, 0x500, 20 * 2048)
    assert [(x, at[0][1], kwargs["rows"]) for x, at, kwargs in parts] == [
        (0x500 + first * 4096, 0x4000 + first * 2048, count) for first, count in ((0, 8), (8, 8), (16, 4))]
    assert not _launch([(_weight(), 1, 512)], few.MOST_ROWS + 1, spare_ptr=0x500)


def test_what_has_no_such_kernel_takes_the_ordinary_way(launches):
    q8 = (_weight(), 1, 8192)
    assert not few.launch_few_rows([q8], 0x100, rows=4, width=2048)  # The plan has not chosen them.
    assert not _launch([(_weight(backend="hip_gfx1100"), 1, 8192)], 4)
    assert not _launch([q8, (_weight("gguf_q6_k"), 1, 8192)], 4)
    assert not _launch([(_weight(form="tiles"), 1, 8192)], 4)
    assert not _launch([(_weight("f32"), 1, 32)], 4)
    assert not launches
    assert not few.few_rows_enabled()


@pytest.mark.parametrize("production", [True, False])
def test_short_pieces_of_a_prompt_take_the_plans_kernels_for_few_rows(production) -> None:
    from hipengine.runtime.qwen4_exp_runner import _small_piece

    # Without wide products, so that no size takes the way of a small block.
    owner = SimpleNamespace(verify_gr_decode_rows=production)
    for rows in (17, 24, few.MOST_ROWS, few.MOST_ROWS + 1, 777):
        with _small_piece(owner, rows):
            assert few.few_rows_enabled() is (production and rows <= few.MOST_ROWS)
        assert not few.few_rows_enabled()
