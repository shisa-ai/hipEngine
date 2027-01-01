import math

import pytest

from hipengine.benchmark import aa_calibration as aa


def test_speed_gain_and_floor_minimum():
    assert aa.speed_gain(10.0, 8.0) == 1.25
    result = aa.aa_floor([1.001, 0.999], min_floor=0.003)
    assert result["worst_abs_deviation"] == pytest.approx(0.001)
    assert result["floor"] == 0.003
    result = aa.aa_floor([1.01, 0.99], min_floor=0.003)
    assert result["floor"] == pytest.approx(0.02)


def test_floor_rejects_bad_gains():
    with pytest.raises(ValueError):
        aa.speed_gain(0.0, 1.0)
    with pytest.raises(ValueError):
        aa.speed_gain(1.0, math.nan)
    with pytest.raises(ValueError):
        aa.aa_floor([])
    with pytest.raises(ValueError):
        aa.aa_floor([1.0], min_floor=-0.1)


def test_floor_from_placement_medians_normalizes_to_reference():
    result = aa.aa_floor_from_medians([10.0, 10.2, 9.8], min_floor=0.003)
    assert result["reference_ms"] == 10.0
    assert result["aa_gains"] == pytest.approx([1.0, 10.0 / 10.2, 10.0 / 9.8])
    assert result["floor"] == pytest.approx(2.0 * (10.0 / 9.8 - 1.0))
    with pytest.raises(ValueError):
        aa.aa_floor_from_medians([10.0])


def test_paired_aa_gains_checks_lengths():
    assert aa.paired_aa_gains([10.0, 20.0], [9.0, 20.0]) == pytest.approx(
        [10.0 / 9.0, 1.0]
    )
    with pytest.raises(ValueError):
        aa.paired_aa_gains([10.0], [10.0, 11.0])


def test_placement_pad_bytes_deterministic_and_bounded():
    first = aa.placement_pad_bytes(3, seed=7, max_bytes=1 << 20, min_bytes=4096)
    assert first == aa.placement_pad_bytes(3, seed=7, max_bytes=1 << 20, min_bytes=4096)
    assert 4096 <= first <= (1 << 20)
    assert first % aa.PAD_ALIGNMENT == 0
    assert aa.placement_pad_bytes(0, max_bytes=0) == 0
    assert aa.placement_pad_bytes(0, max_bytes=1000) == 1000
    with pytest.raises(ValueError):
        aa.placement_pad_bytes(0, max_bytes=100, min_bytes=200)
    with pytest.raises(ValueError):
        aa.placement_pad_bytes(-1)


def test_random_placement_pad_allocates_and_frees(monkeypatch):
    import hipengine.core.memory as memory

    calls = []
    buffer = memory.DeviceBuffer(ptr=0x1000, nbytes=0)

    def fake_malloc(nbytes, *, runtime=None):
        calls.append(("malloc", nbytes, runtime))
        return memory.DeviceBuffer(ptr=0x1000, nbytes=nbytes)

    def fake_free(buf, *, runtime=None):
        calls.append(("free", buf.ptr, buf.nbytes, runtime))

    monkeypatch.setattr(memory, "malloc", fake_malloc)
    monkeypatch.setattr(memory, "free", fake_free)
    runtime = object()
    with aa.random_placement_pad(
        runtime, index=2, seed=11, max_bytes=1 << 16, min_bytes=4096
    ) as pad:
        assert pad.index == 2
        assert pad.ptr == 0x1000
        assert pad.nbytes == aa.placement_pad_bytes(
            2, seed=11, max_bytes=1 << 16, min_bytes=4096
        )
    assert calls[0][0] == "malloc"
    assert calls[0][2] is runtime
    assert calls[1] == ("free", 0x1000, pad.nbytes, runtime)


def test_random_placement_pad_frees_after_exception(monkeypatch):
    import hipengine.core.memory as memory

    freed = []
    monkeypatch.setattr(
        memory,
        "malloc",
        lambda nbytes, *, runtime=None: memory.DeviceBuffer(ptr=0x2000, nbytes=nbytes),
    )
    monkeypatch.setattr(
        memory,
        "free",
        lambda buf, *, runtime=None: freed.append(buf.ptr),
    )
    with pytest.raises(RuntimeError, match="boom"):
        with aa.random_placement_pad(index=0, max_bytes=8192):
            raise RuntimeError("boom")
    assert freed == [0x2000]


def test_random_placement_pad_disabled_yields_zero():
    with aa.random_placement_pad(max_bytes=0) as pad:
        assert pad.nbytes == 0
        assert pad.ptr is None


def test_speed_gate_three_run_rule():
    floor = 0.003
    passed = aa.speed_gate([1.01, 1.02, 1.03], floor=floor)
    assert passed["status"] == "pass"
    rejected = aa.speed_gate([1.01, 0.99, 1.02], floor=floor)
    assert rejected["status"] == "needs_extra_runs"
    rejected = aa.speed_gate([1.001, 1.002, 1.004], floor=floor)
    assert rejected["status"] == "reject"
    with pytest.raises(ValueError):
        aa.speed_gate([1.01, 1.02], floor=floor)


def test_speed_gate_four_placements_need_extra_runs_on_disagreement():
    floor = 0.003
    result = aa.speed_gate([1.02, 1.01, 0.99, 1.03], floor=floor)
    assert result["status"] == "needs_extra_runs"
    assert result["required_above_one"] == 4


def test_speed_gate_six_run_lower_median_and_agreement():
    floor = 0.003
    passed = aa.speed_gate(
        [0.999, 1.01, 1.01, 1.02, 1.03, 1.04], floor=floor
    )
    assert passed["status"] == "pass"
    assert passed["required_above_one"] == 5
    # Upper median is above threshold but the lower median is not.
    lower_median_reject = aa.speed_gate(
        [1.0, 1.0, 1.0, 1.02, 1.02, 1.02], floor=floor
    )
    assert lower_median_reject["status"] == "reject"
    too_many_bad = aa.speed_gate(
        [0.99, 0.995, 1.01, 1.02, 1.03, 1.04], floor=floor
    )
    assert too_many_bad["status"] == "reject"


def test_confirmation_gate_threshold_and_agreement():
    floor = 0.003
    assert aa.confirmation_gate(
        [1.002, 1.002, 1.002], floor=floor, speed_gains=[1.01, 1.01, 1.01]
    )["status"] == "pass"
    assert aa.confirmation_gate(
        [1.001, 1.001, 1.002], floor=floor, speed_gains=[1.01, 1.01, 1.01]
    )["status"] == "reject"
    assert aa.confirmation_gate(
        [1.01, 1.01, 1.01], floor=floor, speed_gains=[0.99, 1.01, 1.01]
    )["status"] == "pass"
    assert aa.confirmation_gate(
        [1.01, 1.01, 1.01], floor=floor, speed_gains=[0.99, 0.99, 1.01]
    )["status"] == "reject"
    with pytest.raises(ValueError):
        aa.confirmation_gate([1.01, 1.02], floor=floor)


def test_measured_noise_and_stacking_do_not_impose_a_universal_minimum():
    gains = [1.00296] * 6
    quiet = aa.aa_floor([1.0005, 0.9995])['floor']
    assert quiet == pytest.approx(0.001)
    assert aa.calibrated_keep_rule(gains, floor=quiet, confirmation_gains=gains)['decision'] == 'keep'
    noisy = aa.aa_floor([1.002, 0.998])['floor']
    assert aa.calibrated_keep_rule(gains, floor=noisy)['decision'] == 'stack'
    assert aa.calibrated_keep_rule([1., 1., 1.], floor=noisy)['decision'] == 'reject'
    assert aa.calibrated_keep_rule([1.01] * 3, floor=noisy, confirmation_gains=[.99] * 3)['decision'] == 'reject'


def test_calibrated_keep_rule_stages():
    floor = 0.003
    needs_extra = aa.calibrated_keep_rule([1.01, 0.99, 1.02], floor=floor)
    assert needs_extra["decision"] == "needs_extra_runs"
    needs_confirmation = aa.calibrated_keep_rule([1.01, 1.02, 1.03], floor=floor)
    assert needs_confirmation["decision"] == "needs_confirmation"
    kept = aa.calibrated_keep_rule(
        [1.01, 1.02, 1.03], floor=floor, confirmation_gains=[1.01, 1.01, 1.01]
    )
    assert kept["decision"] == "keep"
    rejected = aa.calibrated_keep_rule(
        [1.01, 1.02, 1.03], floor=floor, confirmation_gains=[1.001, 1.001, 1.001]
    )
    assert rejected["decision"] == "stack"
    rejected_speed = aa.calibrated_keep_rule(
        [0.99, 1.0, 1.01], floor=floor, confirmation_gains=[1.01, 1.01, 1.01]
    )
    assert rejected_speed["decision"] == "reject"
