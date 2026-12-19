"""CPU-only routing contracts for the gfx1100 F16-staged Q4 T16 prefill owner."""

from __future__ import annotations

import pytest

from hipengine.kernels.hip_gfx1100 import GGUF_Q4_T16_F16_MEASURED_OWNERS
from hipengine.kernels.hip_gfx1100.quant import gguf_k_t16_selected_prefill as kernels
from hipengine.kernels.registry import KernelKey, is_registered, resolve


@pytest.mark.parametrize(
    ("rows", "shape", "expected"),
    [
        # Muse Glimmer gate/up band boundaries.
        (17, (6_656, 19_968), "b5w8r1s"),
        (128, (6_656, 19_968), "b5w8r1s"),
        (129, (6_656, 19_968), "b5w8r2s"),
        (256, (6_656, 19_968), "b5w8r2s"),
        (257, (6_656, 19_968), "b3w8r3s"),
        (384, (6_656, 19_968), "b3w8r3s"),
        (385, (6_656, 19_968), "b4w8r2s"),
        (512, (6_656, 19_968), "b4w8r2s"),
        (1024, (6_656, 19_968), "b4w8r2s"),
        # Muse Glimmer q/gate projection bands.
        (128, (6_656, 4_096), "b3w8r1s"),
        (129, (6_656, 4_096), "b3w8r2s"),
        (256, (6_656, 4_096), "b3w8r2s"),
        (257, (6_656, 4_096), "b3w8r3s"),
        (385, (6_656, 4_096), "b6w8r2s"),
        (512, (6_656, 4_096), "b6w8r2s"),
        (513, (6_656, 4_096), "b4w8r2s"),
        (1024, (6_656, 4_096), "b4w8r2s"),
        # Narrow K/V output uses one row tile at every prefill row count.
        (17, (6_656, 256), "b3w8r1s"),
        (512, (6_656, 256), "b3w8r1s"),
        (1024, (6_656, 256), "b3w8r1s"),
        # Output and down projections.
        (128, (4_096, 6_656), "b5w8r1s"),
        (129, (4_096, 6_656), "b5w8r2s"),
        (512, (4_096, 6_656), "b5w8r2s"),
        (513, (4_096, 6_656), "b6w8r2s"),
        (1024, (4_096, 6_656), "b6w8r2s"),
        (128, (19_968, 6_656), "b5w8r1s"),
        (129, (19_968, 6_656), "b5w8r2s"),
        (512, (19_968, 6_656), "b5w8r2s"),
        (513, (19_968, 6_656), "b6w8r2s"),
        (1024, (19_968, 6_656), "b6w8r2s"),
        # Qwen standard Q4 shapes.
        (72, (5_120, 17_408), "b4w8r1s"),
        (128, (5_120, 17_408), "b4w8r1s"),
        (129, (5_120, 17_408), "b4w8r2s"),
        (1024, (5_120, 17_408), "b4w8r2s"),
        (512, (5_120, 1_024), "b3w8r1s"),
        (513, (5_120, 1_024), "b3w8r2s"),
        (1024, (17_408, 5_120), "b5w8r2s"),
        # Unlisted shapes take the row ladder.
        (17, (9_999, 512), "b3w8r1s"),
        (72, (9_999, 4_096), "b4w8r1s"),
        (129, (9_999, 4_096), "b4w8r2s"),
        (1024, (9_999, 4_096), "b4w8r2s"),
    ],
)
def test_gfx1100_f16_prefill_router_selects_owner(monkeypatch, rows, shape, expected):
    calls = []

    def recorder(key):
        def selected(*args, **kwargs):
            calls.append((key, args, kwargs))

        return selected

    owners = {key: recorder(key) for key in kernels._Q4_F16_OWNERS}
    monkeypatch.setattr(kernels, "_Q4_F16_OWNERS", owners)
    args = (1, 2, 3, rows, *shape)
    kernels.gguf_q4_k_t16_wmma_prefill_gfx1100_fp16_in_bf16_out(*args, stream=7)
    assert calls == [(expected, args, {"stream": 7})]


def test_gfx1100_f16_measured_owner_table_is_disjoint_and_resolvable():
    bands: dict[tuple[int, int], list[tuple[int, int, str]]] = {}
    for in_features, out_features, min_rows, max_rows, key in GGUF_Q4_T16_F16_MEASURED_OWNERS:
        assert min_rows <= max_rows
        assert key in kernels._Q4_F16_OWNERS
        bands.setdefault((in_features, out_features), []).append(
            (min_rows, max_rows, key)
        )
    for shape, entries in bands.items():
        entries.sort()
        for (min_a, max_a, _), (min_b, max_b, _) in zip(entries, entries[1:]):
            assert max_a < min_b, f"overlapping row bands for {shape}"
        assert entries[0][0] == 17
        assert entries[-1][1] == 1024


def test_gfx1100_f16_variant_resolves_to_router():
    key = KernelKey(
        "hip_gfx1100",
        "linear",
        "gguf_q4_k_t16_v1",
        "t16_wmma_prefill_fp16_in_bf16_out",
    )
    assert is_registered(key)
    assert resolve(
        backend=key.backend,
        layer=key.layer,
        quant=key.quant,
        variant=key.variant,
    ) is kernels.gguf_q4_k_t16_wmma_prefill_gfx1100_fp16_in_bf16_out
