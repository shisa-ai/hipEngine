"""Dense raw-IQ owner-policy parity between the gfx1100 and gfx1151 packages.

``register_gfx1151_kernels`` aliases the whole gfx1100 kernel key space into
``hip_gfx1151``, so both backends resolve the *same* dense-IQ owner objects -
the local32 decode GEMV, its verifier sibling, and the W4A16 prefill owner.
The routing tables are not aliased: each backend declares its own policy
constants, and gfx1151 declared only ``GGUF_IQ_DENSE_PREFILL_POLICY``.

That left the decode and verifier row regimes undeclared, so every dense raw-IQ
projection on gfx1151 kept the strict per-row GEMV, and it left both per-slot
quality pin tables absent, so the one slot gfx1100 pins back to strict prefill
for UD-Q4_K_M ran the route that breached the calibrated ceiling there.

Because the owner objects are literally the same kernels, the pins are a
property of that arithmetic and transfer by construction. These tests hold the
two packages together: the value tables must agree, every variant the policy
names must be registered on gfx1151, and the pins must actually keep the strict
owner at dispatch time.
"""

from __future__ import annotations

import pathlib

import pytest

from hipengine.kernels.backends import backend_package_capability
from hipengine.kernels.registry import KernelKey, is_registered
from hipengine.runtime import gguf_linear as gl

# Both packages must be imported at module scope, not inside a test.
# ``tests/conftest.py`` snapshots the kernel registry in
# ``pytest_collection_finish`` and restores it at every test teardown, so a
# backend first imported *during* a test has its aliases discarded before the
# next test runs. Importing here puts the gfx1151 aliases in the baseline.
import hipengine.kernels.hip_gfx1100  # noqa: F401,E402
import hipengine.kernels.hip_gfx1151  # noqa: F401,E402

SOURCE = "hip_gfx1100"
TARGET = "hip_gfx1151"
PINNED_ARTIFACT = ("MOSTLY_Q4_K_M", "gguf_ud_q4_k_m")
UD_Q4_K_M = pathlib.Path("/models/gguf/Qwen3.8-27B-UD-Q4_K_M.gguf")

_DENSE_IQ_QUANTS = (
    "gguf_iq4_xs", "gguf_iq4_nl", "gguf_iq3_s", "gguf_iq3_xxs",
    "gguf_iq2_s", "gguf_iq2_xs", "gguf_iq2_xxs", "gguf_iq1_m",
)


def _cap(backend: str, name: str):
    return backend_package_capability(backend, name, None)


# --------------------------------------------------------------------------
# Value parity
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "policy_name",
    ["GGUF_IQ_DENSE_DECODE_POLICY", "GGUF_IQ_DENSE_VERIFY_POLICY"],
)
def test_gfx1151_declares_the_same_dense_iq_row_regime_policy(policy_name):
    """Both row regimes must route the same quants to the same owner.

    The owner kernels are aliases of one another, so a backend-specific
    difference here cannot be justified by a kernel difference - only a
    deliberate measurement would justify it, and none is recorded.
    """

    source = _cap(SOURCE, policy_name)
    target = _cap(TARGET, policy_name)
    assert source, f"{SOURCE} declares no {policy_name}"
    assert target == source, (
        f"{TARGET}.{policy_name} must match {SOURCE}'s: "
        f"missing={sorted(set(source) - set(target or {}))} "
        f"extra={sorted(set(target or {}) - set(source))}"
    )
    assert set(target) == set(_DENSE_IQ_QUANTS)


@pytest.mark.parametrize(
    "table_name",
    ["GGUF_IQ_DENSE_DECODE_STRICT_SLOTS"],
)
def test_gfx1151_declares_the_same_dense_iq_strict_slot_pins(table_name):
    """The per-artifact decode strict pins are a property of the shared arithmetic.

    gfx1100 pins UD-Q4_K_M's IQ3_S decode slots out of the local32 route because
    the unpinned routes compounded past the calibrated max-row ceiling. A
    backend that resolves the same kernels and omits the pin runs the
    configuration the pin exists to prevent.
    """

    source = _cap(SOURCE, table_name)
    target = _cap(TARGET, table_name)
    assert source, f"{SOURCE} declares no {table_name}"
    assert target == source, f"{TARGET}.{table_name} must match {SOURCE}'s"
    assert PINNED_ARTIFACT in target


def test_gfx1151_prefill_declares_no_strict_slot_pins():
    """UD-Q4_K_M's ``layers.0.ffn_up`` takes the Q3_K W4A16 prefill route here.

    gfx1100 pinned that slot after its tokenized category gate breached the
    max-row ceiling. On gfx1151 the 18-prompt, 512-token teacher-forced gate
    measures the unpinned route inside every calibrated bound (pooled
    mean/p95/p99/max KL 1.88e-4 / 6.15e-4 / 2.37e-3 / 2.36e-2, 1169/1170
    top-1), at the same distance from strict as the rest of the shipped IQ
    routing and at the one-ULP round-off floor's mean.
    """

    assert _cap(TARGET, "GGUF_IQ_DENSE_PREFILL_STRICT_SLOTS") == {}


def test_gfx1151_prefill_keeps_the_incumbent_variants_outside_cooperative_scope():
    source = _cap(SOURCE, "GGUF_IQ_DENSE_PREFILL_POLICY")
    target = _cap(TARGET, "GGUF_IQ_DENSE_PREFILL_POLICY")
    assert set(source) == set(target)
    for quant, entry in target.items():
        assert entry["variant"] == (
            "dense_wmma_w4a16_prefill_coop64_bf16_bf16_out"
            if quant == "gguf_iq4_xs"
            else "dense_wmma_w4a16_prefill_bf16_bf16_out"
        )


# --------------------------------------------------------------------------
# Reachability: a declared route must name a kernel the backend owns
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "policy_name",
    ["GGUF_IQ_DENSE_DECODE_POLICY", "GGUF_IQ_DENSE_VERIFY_POLICY",
     "GGUF_IQ_DENSE_PREFILL_POLICY"],
)
def test_gfx1151_declared_dense_iq_variants_are_registered(policy_name):
    """A policy entry naming an unregistered variant is silently inert.

    ``_iq_dense_decode_dispatch`` falls back to the strict owner when
    ``is_registered`` fails, so a typo or a missing alias would read as
    "routed" in the table and behave as "not routed" at runtime. This is the
    check that keeps the win on the path production actually selects.
    """

    policy = _cap(TARGET, policy_name)
    assert policy
    for quant, entry in policy.items():
        variant = str(entry["variant"])
        key = KernelKey(TARGET, "linear", quant, variant)
        assert is_registered(key), f"{TARGET} declares but does not register {key}"


# --------------------------------------------------------------------------
# Behaviour: the pins must actually reach the dispatch
# --------------------------------------------------------------------------


def _strict_decode(variant: str = "gemv_bf16_bf16_out"):
    return gl.GGUFLinearDispatch(
        KernelKey(TARGET, "linear", "gguf_iq4_xs", variant), "raw"
    )


def _strict_prefill():
    return gl.GGUFLinearDispatch(
        KernelKey(TARGET, "linear", "gguf_q3_k", "prefill_bf16_bf16_out"), "raw"
    )


def test_gfx1151_decode_takes_the_local32_owner_for_an_unpinned_slot():
    """The decode policy must reach dispatch, not just sit in the package."""

    from hipengine.kernels.hip_gfx1100.quant.gguf_iq_source_mmq_prefill import (
        iq_dense_mmq_session,
    )

    with iq_dense_mmq_session(True):
        routed = gl._iq_dense_decode_dispatch(
            _strict_decode(), rows=1, out_features=5120, slot_path="layers.3.ffn_up"
        )
    assert routed.key.variant == "local32_gemv_bf16_bf16_out"
    assert routed.key.backend == TARGET


def test_gfx1151_decode_keeps_the_strict_owner_for_a_pinned_slot():
    """The pin must survive into the decode dispatch for the pinned artifact."""

    from hipengine.kernels.hip_gfx1100.quant.gguf_iq_source_mmq_prefill import (
        iq_dense_mmq_session,
    )

    pinned = tuple(_cap(TARGET, "GGUF_IQ_DENSE_DECODE_STRICT_SLOTS")[PINNED_ARTIFACT])
    assert pinned
    for slot in pinned:
        with iq_dense_mmq_session(True, decode_strict_slots=pinned):
            held = gl._iq_dense_decode_dispatch(
                _strict_decode(), rows=1, out_features=17408, slot_path=slot
            )
        assert held.key.variant == "gemv_bf16_bf16_out", slot


def test_gfx1151_decode_keeps_the_strict_owner_without_a_session():
    """No execution owner means no approximate route, pinned or not."""

    held = gl._iq_dense_decode_dispatch(
        _strict_decode(), rows=1, out_features=5120, slot_path="layers.3.ffn_up"
    )
    assert held.key.variant == "gemv_bf16_bf16_out"


def test_gfx1151_cooperative_iq4_xs_is_scoped_to_prefill():
    from hipengine.kernels.hip_gfx1100.quant.gguf_iq_source_mmq_prefill import (
        iq_dense_mmq_session,
    )

    strict = _strict_decode("prefill_bf16_bf16_out")
    shape = dict(in_features=5120, out_features=17408)
    assert gl._iq_dense_prefill_dispatch(strict, rows=256, **shape) == strict
    with iq_dense_mmq_session(True):
        assert gl._iq_dense_prefill_dispatch(strict, rows=7, **shape) == strict
        assert gl._iq_dense_prefill_dispatch(strict, rows=256, **shape).key.variant == (
            "dense_wmma_w4a16_prefill_coop64_bf16_bf16_out"
        )
        assert gl._iq_dense_decode_dispatch(_strict_decode(), rows=1, out_features=17408).key.variant == (
            "local32_gemv_bf16_bf16_out"
        )
    assert gl._iq4_xs_admitted_prefill_variant(TARGET) is None


@pytest.mark.parametrize("quant,n,k,variant", [
    ("gguf_iq3_s", 5120, 17408, "coop64"),
    ("gguf_iq3_s", 17408, 5120, "coop64"),
    ("gguf_iq4_nl", 5120, 17408, "coop64"),
    ("gguf_iq4_nl", 10240, 5120, "coop64"),
    ("gguf_iq4_nl", 17408, 5120, "coop64"),
    ("gguf_q3_k", 5120, 17408, "coop"),
    ("gguf_q3_k", 17408, 5120, "coop"),
])
def test_gfx1151_prefill_selects_the_cooperative_shape_only(quant, n, k, variant):
    from hipengine.kernels.hip_gfx1100.quant.gguf_iq_source_mmq_prefill import (
        iq_dense_mmq_session,
    )

    base = gl.GGUFLinearDispatch(KernelKey(TARGET, "linear", quant, "prefill_bf16_bf16_out"), "raw")
    shape = dict(in_features=k, out_features=n)
    assert gl._iq_dense_prefill_dispatch(base, rows=256, **shape) == base
    with iq_dense_mmq_session(True, strict_slots=("layers.0.ffn_up",)):
        cooperative = f"dense_wmma_w4a16_prefill_{variant}_bf16_bf16_out"
        for rows in (128, 256, 512):
            assert gl._iq_dense_prefill_dispatch(base, rows=rows, **shape).key.variant == cooperative
        incumbent = "dense_wmma_w4a16_prefill_bf16_bf16_out"
        for rows in (127, 513):
            assert gl._iq_dense_prefill_dispatch(base, rows=rows, **shape).key.variant == incumbent
        assert gl._iq_dense_prefill_dispatch(base, rows=256, in_features=k, out_features=8192).key.variant == incumbent
        assert gl._iq_dense_prefill_dispatch(base, rows=256, slot_path="layers.0.ffn_up", **shape) == base


def test_iq4_xs_staged_owner_requires_qualified_shape_and_bounded_scratch():
    from hipengine.kernels.hip_gfx1100.quant.gguf_iq_source_mmq_prefill import (
        iq_dense_mmq_session,
    )

    quant = "gguf_iq4_xs"
    parent = _cap(TARGET, "GGUF_IQ_DENSE_PREFILL_POLICY")[quant]["variant"]
    sibling = "dense_wmma_w4a16_prefill_coop64_fp16_in_bf16_out"
    args = (TARGET, "linear", quant, parent)
    pick = gl._iq_prefill_f16_staged_variant
    nbytes = 256 * 5120 * 2
    assert is_registered(KernelKey(TARGET, "linear", quant, sibling))
    with iq_dense_mmq_session(True):
        assert pick(*args, 256, 5120, 17408) is None
        with gl.prefill_f16_staging_session(True, workspace_ptr=101, workspace_nbytes=nbytes - 1):
            assert pick(*args, 256, 5120, 17408) is None
        with gl.prefill_f16_staging_session(False, workspace_ptr=101, workspace_nbytes=nbytes):
            assert pick(*args, 256, 5120, 17408) is None
        with gl.prefill_f16_staging_session(True, workspace_ptr=101, workspace_nbytes=nbytes):
            assert pick(*args, 256, 5120, 12288) == sibling
            assert pick(*args, 256, 5120, 17408) == "dense_tile256_prefill_fp16_in_bf16_out"
            assert pick(*args, 127, 5120, 17408) is None
            assert pick(*args, 129, 5120, 17408) == sibling
            assert pick(*args, 256, 5120, 8192) is None
            assert pick(SOURCE, *args[1:], 256, 5120, 17408) is None
            assert pick(TARGET, "linear", quant, "prefill_bf16_bf16_out", 256, 5120, 17408) is None
    assert pick(*args, 256, 5120, 17408) is None


def test_gfx1151_prefill_routes_the_formerly_pinned_slot_to_w4a16():
    """``layers.0.ffn_up`` takes the cooperative W4A16 owner like its siblings.

    The pin mechanism itself stays available: an owning session that names
    the slot still holds the strict per-row GEMV.
    """

    from hipengine.kernels.hip_gfx1100.quant.gguf_iq_source_mmq_prefill import (
        iq_dense_mmq_session,
    )

    with iq_dense_mmq_session(True, strict_slots=()):
        routed = gl._iq_dense_prefill_dispatch(
            _strict_prefill(), rows=512, in_features=5120, out_features=17408,
            slot_path="layers.0.ffn_up",
        )
    with iq_dense_mmq_session(True, strict_slots=("layers.0.ffn_up",)):
        held = gl._iq_dense_prefill_dispatch(
            _strict_prefill(), rows=512, in_features=5120, out_features=17408,
            slot_path="layers.0.ffn_up",
        )
    assert routed.key.variant == "dense_wmma_w4a16_prefill_coop_bf16_bf16_out"
    assert held.key.variant == "prefill_bf16_bf16_out"


# --------------------------------------------------------------------------
# The pins must name slots the pinned artifact actually has
# --------------------------------------------------------------------------


@pytest.mark.skipif(not UD_Q4_K_M.exists(), reason="UD-Q4_K_M artifact not present")
def test_pins_name_real_ud_q4_k_m_slots():
    """A pin naming a slot the artifact does not have is inert.

    Slot paths are ``layers.<block>.<role>`` against ``blk.<block>.<role>``
    tensor names. This is the check that catches a transposed block index or a
    role rename, either of which would silently un-pin the artifact.
    """

    from hipengine.loading.gguf import GGUFReader

    reader = GGUFReader(UD_Q4_K_M)
    present = set()
    for tensor in reader.info.tensors:
        parts = tensor.name.split(".")
        if len(parts) >= 3 and parts[0] == "blk":
            present.add(f"layers.{parts[1]}.{parts[2]}")

    for table_name in ("GGUF_IQ_DENSE_PREFILL_STRICT_SLOTS",
                       "GGUF_IQ_DENSE_DECODE_STRICT_SLOTS"):
        for slot in _cap(TARGET, table_name).get(PINNED_ARTIFACT, ()):
            assert slot in present, f"{table_name} pins absent slot {slot}"


@pytest.mark.parametrize("n,k", [
    (17408, 5120), (5120, 17408), (10240, 5120),
    (6144, 5120), (12288, 5120), (5120, 6144),
])
def test_gfx1151_iq4_xs_low_rows_take_the_one_row_tile_owner(n, k):
    """Below 65 rows the 4x2 cooperative owner leaves most of its row tiles idle.

    The one-row-tile owner is bit-identical and 0.67-0.93x its time from 8 to
    64 rows on the six measured shapes; from 65 rows and on other shapes the
    two-row-tile owner keeps the launch.
    """

    from hipengine.kernels.hip_gfx1100.quant.gguf_iq_source_mmq_prefill import (
        iq_dense_mmq_session,
    )

    quant = "gguf_iq4_xs"
    parent = "dense_wmma_w4a16_prefill_coop64_bf16_bf16_out"
    low = "dense_wmma_w4a16_prefill_coop64_r1_bf16_bf16_out"
    base = gl.GGUFLinearDispatch(KernelKey(TARGET, "linear", quant, "prefill_bf16_bf16_out"), "raw")
    assert is_registered(KernelKey(TARGET, "linear", quant, low))
    shape = dict(in_features=k, out_features=n)
    assert gl._iq_dense_prefill_dispatch(base, rows=40, **shape) == base
    with iq_dense_mmq_session(True):
        for rows in (8, 24, 40, 64):
            assert gl._iq_dense_prefill_dispatch(base, rows=rows, **shape).key.variant == low
        for rows in (65, 72, 128, 256):
            assert gl._iq_dense_prefill_dispatch(base, rows=rows, **shape).key.variant == parent
        other = gl._iq_dense_prefill_dispatch(base, rows=40, in_features=k, out_features=8192)
        assert other.key.variant == parent
        assert gl._iq_dense_prefill_dispatch(base, rows=7, **shape) == base
    with iq_dense_mmq_session(True, strict_slots=("layers.0.ffn_up",)):
        pinned = gl._iq_dense_prefill_dispatch(base, rows=40, slot_path="layers.0.ffn_up", **shape)
        assert pinned == base


def test_gfx1151_other_dense_iq_quants_have_no_low_row_owner():
    from hipengine.kernels.hip_gfx1100.quant.gguf_iq_source_mmq_prefill import (
        iq_dense_mmq_session,
    )

    policy = _cap(TARGET, "GGUF_IQ_DENSE_PREFILL_POLICY")
    for quant, entry in policy.items():
        if quant == "gguf_iq4_xs":
            assert entry["low_rows"]["max_rows"] == 64
            continue
        assert "low_rows" not in entry, quant
        base = gl.GGUFLinearDispatch(KernelKey(TARGET, "linear", quant, "prefill_bf16_bf16_out"), "raw")
        with iq_dense_mmq_session(True):
            pick = gl._iq_dense_prefill_dispatch(base, rows=40, in_features=5120, out_features=17408)
            assert pick.key.variant == entry["variant"], quant
