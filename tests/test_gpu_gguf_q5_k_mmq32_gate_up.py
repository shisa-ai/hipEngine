"""Q5_K gate_up: check both MMQ32 registration and the fifth-bit decode.

Before the port, the MMQ32 variant resolved for Q4_K but not for layer 29's
Q5_K gate_up. See P3 Step 2 in docs/campaigns/GEMMA4-26B-A4B-PUNCHLIST.md.

Q5_K carries an extra ``qh[32]`` plane over Q4_K -- each weight's fifth bit sits
in the block's ``qh`` slab and the superblock is 176 bytes against Q4_K's 144 --
which is why widening the guard alone would misdecode rather than merely run
slow. This is a source port from ``gguf_q5_k_q8_1_selected_prefill.hip``, not a
guard change. Scope and pre-flight are in worklog entry
``20260929T195035.482780Z-lhl-gemma4-q5k-gateup-mmq32-preflight-1447a7.md``.

The numerical test below checks the DS4 product and its BF16 store against
an independent CPU reference. Registration alone cannot prove the decode.

Scope note: an interim revision of this test retargeted it to
``selected_dual_grouped_rowbatch8_out4_expertgrid64_bf16_bf16_out``. That was a
false negative -- the grouped variant family was checked without importing
``gguf_q4_k_q8_1_selected_prefill``, and registration here is import-time and
lazy, so a pre-import ``resolve`` returns nothing whether or not the key exists.
Gate_up also does not need a grouped owner: P3's own evidence says it already
runs one. The target below is restored to the MMQ32 leaf.
"""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

from tests._quantized_operator import assert_integer_projection, selected_ds4_reference

_MMQ32_VARIANT = "selected_dual_q8_1_ds4_mmq32_prefill_compact32_bf16_bf16_out"
_BACKEND = "hip_gfx1100"
_LAYER = "moe_linear"
_QUANT = "gguf_q5_k"


def _hip_available() -> bool:
    """Explicit HIP guard so no-ROCm CI and publish runners skip, not fail."""
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
def test_q5_k_gate_up_reaches_the_mmq32_leaf() -> None:
    """RED: the MMQ32 gate_up leaf must resolve for ``gguf_q5_k``.

    The registry keys kernels on ``(backend, layer, quant, variant)``, so the
    same lookup that succeeds for ``gguf_q4_k`` must succeed for
    ``gguf_q5_k``.

    Importing the owning module is **not** sufficient, and the earlier version
    of this docstring said it was. Registration happens once, at first import;
    ``tests/conftest.py`` snapshots the registry at collection time and
    restores that baseline after *every* test, so a registration made during a
    previous test is wiped -- and a repeat ``import`` is a no-op because the
    module is already in ``sys.modules``, so nothing re-registers it. The
    failure surfaced as soon as another test file ran first. Probing
    ``is_registered`` and registering on demand is what actually makes this
    order-independent, and it is the same mechanism ``_mmq32_leaf_owner`` uses
    in production.
    """
    import hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_q8_1_selected_prefill  # noqa: F401
    from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_q8_1_selected_prefill import (
        register_gguf_q4_k_q8_1_selected_prefill_kernels,
    )
    from hipengine.kernels.registry import KernelKey, is_registered, resolve

    key = KernelKey(_BACKEND, _LAYER, _QUANT, _MMQ32_VARIANT)
    if not is_registered(key):
        register_gguf_q4_k_q8_1_selected_prefill_kernels()

    leaf = resolve(
        backend=_BACKEND,
        layer=_LAYER,
        quant=_QUANT,
        variant=_MMQ32_VARIANT,
        missing="none",
    )

    assert leaf is not None, f"no MMQ32 gate_up owner for {key}"


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
@pytest.mark.parametrize(
    ("counts", "in_features", "out_features_a", "out_features_b"),
    [
        pytest.param([4, 0, 5], 256, 32, 32, id="empty-middle-tail"),
        pytest.param([0, 17, 31], 512, 32, 64, id="empty-first-multi-block"),
    ],
)
def test_q5_k_mmq32_prefill_matches_cpu_reference(
    counts, in_features, out_features_a, out_features_b
) -> None:
    """GREEN: the Q5_K leaf must agree with the CPU oracle.

    This is the assertion that actually proves the ``qh`` decode. The routing
    test above only shows the key resolves; a mis-addressed ``qh`` plane or a
    wrong fifth-bit scale would still resolve and still launch, then silently
    return wrong numbers.
    """
    from tests.test_gpu_gguf_q4_k_selected_wmma_prefill import _build_compact_fixture

    from tests.test_gpu_gguf_q4_k_q8_1_selected_prefill import (
        _run_q8_1_ds4_mmq32_selected_dual_gpu,
    )
    from tests.test_gpu_gguf_q4_k_selected_wmma_prefill import _TOLERANCE_BF16

    fixture = _build_compact_fixture(
        quant=_QUANT,
        counts=counts,
        in_features=in_features,
        out_features_a=out_features_a,
        out_features_b=out_features_b,
        dtype="bf16",
        seed=23,
    )
    actual = _run_q8_1_ds4_mmq32_selected_dual_gpu(fixture, quant=_QUANT)
    expected = selected_ds4_reference(fixture, quant="q5")
    np.testing.assert_allclose(actual, expected, **_TOLERANCE_BF16)
    assert_integer_projection(actual, expected, bf16=True)
