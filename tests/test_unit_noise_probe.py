import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from hipengine.benchmark import noise_probe as probe


def test_sigma_for_energy_fraction_and_validation():
    assert probe.sigma_for_energy_fraction(0.0) == 0.0
    assert probe.sigma_for_energy_fraction(0.03) == pytest.approx(math.sqrt(0.03))
    with pytest.raises(ValueError):
        probe.sigma_for_energy_fraction(-0.1)
    with pytest.raises(ValueError):
        probe.sigma_for_energy_fraction(float("nan"))


def test_inject_row_noise_energy_determinism_mask_and_zero_rows():
    rng = np.random.default_rng(7)
    values = rng.standard_normal((512, 128)).astype(np.float32)
    sigma = 0.2
    first = probe.inject_row_noise(values, sigma, seed=11)
    second = probe.inject_row_noise(values, sigma, seed=11)
    np.testing.assert_array_equal(first, second)
    assert first.dtype == np.float32
    noise = first.astype(np.float64) - values.astype(np.float64)
    signal_energy = float(np.sum(values.astype(np.float64) ** 2))
    noise_energy = float(np.sum(noise * noise))
    assert noise_energy / signal_energy == pytest.approx(sigma * sigma, rel=0.08)
    assert abs(float(np.mean(noise))) < 0.002

    zero = np.zeros((2, 8), dtype=np.float32)
    np.testing.assert_array_equal(
        probe.inject_row_noise(zero, 0.5, seed=3), zero
    )
    mask = np.array([True, False, True, False])
    masked = probe.inject_row_noise(
        values[:4], sigma, seed=5, row_mask=mask
    )
    np.testing.assert_array_equal(masked[1], values[1])
    np.testing.assert_array_equal(masked[3], values[3])
    assert not np.array_equal(masked[0], values[0])
    assert not np.array_equal(masked[2], values[2])

    one_dim = probe.inject_row_noise(np.array([1.0, 2.0, 3.0]), 0.0, seed=1)
    np.testing.assert_array_equal(one_dim, np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError):
        probe.inject_row_noise(values[:2], 0.1, row_mask=np.array([True]))
    with pytest.raises(ValueError):
        probe.inject_row_noise(values, -1.0)
    with pytest.raises(ValueError):
        probe.inject_row_noise(np.array([1.0, float("inf")]), 0.1)


def test_inject_weight_noise_scales():
    weights = np.array([[1.0, -2.0], [3.0, -4.0]], dtype=np.float64)
    noisy = probe.inject_weight_noise(weights, 0.01, seed=4, scale="mean_abs")
    assert np.array_equal(
        noisy, probe.inject_weight_noise(weights, 0.01, seed=4, scale="mean_abs")
    )
    delta = noisy - weights
    assert np.all(np.abs(delta) < 0.1)
    rms_noisy = probe.inject_weight_noise(weights, 0.01, seed=4, scale="rms")
    assert not np.array_equal(noisy, rms_noisy)
    np.testing.assert_array_equal(
        probe.inject_weight_noise(np.zeros((2, 2)), 0.5, seed=1), np.zeros((2, 2))
    )
    with pytest.raises(ValueError):
        probe.inject_weight_noise(weights, 0.1, scale="bad")
    with pytest.raises(ValueError):
        probe.inject_weight_noise(weights, -0.1)


def test_relative_l2_and_amplification_trace():
    reference = np.array([[3.0, 4.0], [1.0, 0.0]])
    candidate = np.array([[3.0, 5.0], [1.0, 1.0]])
    values = probe.relative_l2(reference, candidate)
    assert values[0] == pytest.approx(1.0 / 5.0)
    assert values[1] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        probe.relative_l2(reference, candidate[:1])

    baseline = [np.ones((2, 4)), np.ones((2, 4)), np.ones((2, 4))]
    perturbed = [
        np.ones((2, 4)) + 1e-4,
        np.ones((2, 4)) + 3.5e-3,
        np.ones((2, 4)) + 2.4e-1,
    ]
    trace = probe.amplification_trace(baseline, perturbed)
    assert trace["layer_count"] == 3
    assert trace["relative_l2"][0] == pytest.approx(1e-4, rel=1e-5)
    assert trace["relative_l2"][1] == pytest.approx(3.5e-3, rel=1e-5)
    assert trace["gains"][0] is None
    assert trace["gains"][1] == pytest.approx(35.0, rel=1e-4)
    assert trace["gains"][2] == pytest.approx(0.24 / 3.5e-3, rel=1e-4)
    assert trace["max_gain"] == pytest.approx(0.24 / 3.5e-3, rel=1e-4)
    assert trace["max_gain_layer"] == 2
    assert trace["final_relative_l2"] == pytest.approx(0.24, rel=1e-5)
    with pytest.raises(ValueError):
        probe.amplification_trace([], [])
    with pytest.raises(ValueError):
        probe.amplification_trace([np.ones(2)], [np.ones(2), np.ones(2)])


def test_kl_summary_identical_perturbed_and_validation():
    rng = np.random.default_rng(13)
    baseline = rng.standard_normal((4, 32))
    same = probe.kl_summary(baseline, baseline)
    assert same["mean_kl"] == pytest.approx(0.0, abs=1e-12)
    assert same["top1_agreement_pct"] == 100.0
    noisy = baseline.copy()
    noisy[:, 0] += 2.0
    shifted = probe.kl_summary(baseline, noisy)
    assert shifted["mean_kl"] > 0.0
    assert len(shifted["per_row_kl"]) == 4
    assert shifted["max_kl"] >= shifted["mean_kl"] >= 0.0
    with pytest.raises(ValueError):
        probe.kl_summary(baseline, baseline[:, :16])
    bad = baseline.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        probe.kl_summary(baseline, bad)


def test_resolution_probe_and_matched_energy_error_character():
    rng = np.random.default_rng(21)
    baseline = rng.standard_normal((8, 64))
    calls = []

    def run_noisy(*, sigma, seed):
        calls.append((sigma, seed))
        rng_local = np.random.default_rng(seed)
        return baseline + sigma * rng_local.standard_normal(baseline.shape)

    result = probe.resolution_probe(
        run_noisy, baseline, sigmas=(0.001, 0.01), seeds=(1, 2, 3)
    )
    assert len(result["arms"]) == 6
    assert len(calls) == 6
    assert result["by_sigma"]["0.001"]["mean_kl_spread"] >= 0.0
    assert result["by_sigma"]["0.01"]["mean_kl_max"] > result["by_sigma"]["0.001"]["mean_kl_min"]
    with pytest.raises(ValueError):
        probe.resolution_probe(run_noisy, baseline, sigmas=(), seeds=(1,))

    quantized = baseline.copy()
    quantized[:, 0] += 2.0
    noisy_logits = [
        baseline + 0.05 * np.random.default_rng(seed).standard_normal(baseline.shape)
        for seed in range(5)
    ]
    character = probe.matched_energy_error_character(
        baseline, quantized, noisy_logits
    )
    assert character["quantized"]["mean_kl"] > character["noise"]["mean_kl"]
    assert character["quantized_to_noise_ratio"] > 1.5
    assert character["interpretation"] == "systematic"
    with pytest.raises(ValueError):
        probe.matched_energy_error_character(baseline, quantized, [])


def test_cli_inject_amplification_and_kl(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "noise_injection_probe.py"
    spec = importlib.util.spec_from_file_location("noise_injection_probe_cli", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    input_path = tmp_path / "input.npy"
    output_path = tmp_path / "output.npy"
    values = np.ones((4, 8), dtype=np.float32)
    np.save(input_path, values)
    assert module.main(
        [
            "inject-row",
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--rel-sigma",
            "0.1",
            "--seed",
            "2",
        ]
    ) == 0
    loaded = np.load(output_path)
    assert loaded.shape == values.shape
    assert not np.array_equal(loaded, values)

    base_layers = [tmp_path / f"base{i}.npy" for i in range(2)]
    pert_layers = [tmp_path / f"pert{i}.npy" for i in range(2)]
    np.save(base_layers[0], np.ones((2, 4)))
    np.save(pert_layers[0], np.ones((2, 4)) + 1e-4)
    np.save(base_layers[1], np.ones((2, 4)))
    np.save(pert_layers[1], np.ones((2, 4)) + 1e-3)
    assert module.main(
        [
            "amplification",
            "--baseline",
            str(base_layers[0]),
            "--baseline",
            str(base_layers[1]),
            "--perturbed",
            str(pert_layers[0]),
            "--perturbed",
            str(pert_layers[1]),
        ]
    ) == 0

    logits = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
    np.save(tmp_path / "logits.npy", logits)
    np.save(tmp_path / "logits_noisy.npy", logits + 0.1)
    assert module.main(
        [
            "kl",
            "--baseline",
            str(tmp_path / "logits.npy"),
            "--noisy",
            str(tmp_path / "logits_noisy.npy"),
        ]
    ) == 0
