"""Production fp16-path parity tests for the EVIE GPU runtime.

Kept in a separate module from ``test_evie_gpu_runtime`` (strict fp32) so the
two full-weight-set runners are never resident at the same time: pytest tears
down the fp32 module's module-scoped fixture before this module's fixture
creates the fp16 runner. Co-resident multi-model runs on this GTT/iGPU host
have caused GPU stalls and a host panic (see worklog 2026-09-09 entries).

Check finite, normalized outputs and bit-repeatability. Compare with the fp32
fixture to detect changes, not to judge retrieval on a single document.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
import pytest

FIXTURE = Path(__file__).parent / "fixtures" / "evie" / "evie_4p5b_doc_query.npz"
PINNED_MODEL_ID = "tencent/EVIE-4.5B"

if not FIXTURE.is_file():
    pytest.skip("EVIE oracle fixture not present", allow_module_level=True)


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


if not _hip_available():
    pytest.skip("ROCm/HIP runtime not available", allow_module_level=True)


# Recorded fp16 envelopes, per architecture: the recorded values less a tiny
# cross-build slack, not independent quality thresholds. rocBLAS selects
# different fp16 GEMM kernels per architecture, so the rounding, and with it
# the document path's drift through the vision tower, differs.
#
# gfx1151: zbook (Radeon 8060S), 2026-09-10, after the elementwise-kernel
# coalescing pass. gfx1100: RX 7900 XTX and Radeon Pro W7900, 2026-10-23,
# accepted by the lead for MaxSim; evidence and analysis in
# benchmarks/results/2026-10-23-xtx-evie-4p5b-gfx1100-numerics.json. Record
# another architecture with scripts/evie_numerics_report.py.
_FP16_BOUNDS = {
    "gfx1151": {
        "query_cos_mean": 0.9999985, "query_cos_min": 0.999992,
        "doc_cos_mean": 0.999949, "doc_cos_min": 0.99845, "maxsim_abs": 8e-4,
    },
    "gfx1100": {
        "query_cos_mean": 0.9999985, "query_cos_min": 0.999992,
        "doc_cos_mean": 0.99987, "doc_cos_min": 0.9947, "maxsim_abs": 8e-3,
    },
}


def _report(record_property, **metrics):
    from hipengine.kernels.backends import selected_device_arches

    arches = selected_device_arches()
    bounds = _FP16_BOUNDS.get(arches[0] if arches else '', {})
    for name, value in metrics.items():
        assert np.isfinite(value), name
        record_property(name, float(value))
        if name in bounds:
            miss = value > bounds[name] if name == 'maxsim_abs' else value < bounds[name]
            record_property(f'{name}_historical_miss', bool(miss))


@pytest.fixture(scope="module")
def runner():
    from hipengine.loading.evie import load_evie_model
    from hipengine.loading.hf_cache import resolve_model_path

    try:
        snapshot = resolve_model_path(PINNED_MODEL_ID)
    except Exception:
        pytest.skip(f"{PINNED_MODEL_ID} not in local HF cache")
    if not snapshot.is_dir():
        pytest.skip(f"{PINNED_MODEL_ID} not in local HF cache")

    loaded = load_evie_model(snapshot, runtime=None, precision="fp16")
    from hipengine.runtime.evie import EvieRunner

    r = EvieRunner(loaded, precision="fp16")
    yield r
    r.close()


@pytest.fixture(scope="module")
def fixture() -> dict[str, np.ndarray]:
    with np.load(FIXTURE) as data:
        return {k: data[k] for k in data.files}


def _cos_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.sum(a * b, axis=-1)


def test_fp16_query_and_doc_embeddings(runner, fixture, record_property) -> None:
    qry = runner.encode_query(
        fixture["query_input_ids"][0], fixture["query_attention_mask"][0]
    )
    doc = runner.encode_document(
        fixture["input_ids"][0],
        fixture["attention_mask"][0],
        fixture["pixel_values"][0],
        fixture["image_grid_thw"],
    )

    for name, output in [('query', qry), ('doc', doc)]:
        reference = fixture[f'{name}_embeddings_128'][0]
        assert output.shape == reference.shape and np.isfinite(output).all()
        # The FP32 projection head promises unit-length token embeddings.
        np.testing.assert_allclose(np.linalg.norm(output, axis=1), 1.0, rtol=1e-5)
        cosine = _cos_rows(output, reference)
        _report(record_property, **{f'{name}_cos_mean': cosine.mean(), f'{name}_cos_min': cosine.min()})


def test_fp16_maxsim_on_encoded_rows(runner, fixture, record_property) -> None:
    from hipengine.runtime.evie import maxsim

    qry = runner.encode_query(
        fixture["query_input_ids"][0], fixture["query_attention_mask"][0]
    )
    doc = runner.encode_document(
        fixture["input_ids"][0],
        fixture["attention_mask"][0],
        fixture["pixel_values"][0],
        fixture["image_grid_thw"],
    )
    # Recorded: gfx1151 5.91077 vs oracle 5.91139 (delta 6.2e-4); gfx1100
    # 5.91850 (delta 7.1e-3, 0.12%). See _FP16_BOUNDS.
    score = maxsim(qry, doc)
    ref = float(fixture["maxsim_score"][0, 0])
    expected = (qry.astype(np.float64) @ doc.astype(np.float64).T).max(axis=1).sum()
    np.testing.assert_allclose(score, expected, rtol=1e-5)
    _report(record_property, maxsim_abs=abs(score - ref))


def test_fp16_doc_encode_bit_repeatability(runner, fixture) -> None:
    ids, mask = fixture["input_ids"][0], fixture["attention_mask"][0]
    pv, grid = fixture["pixel_values"][0], fixture["image_grid_thw"]
    # docs/EXECUTION-PROFILES.md §4.2: repeat identically for at
    # least three fixed-seed runs
    runs = [runner.encode_document(ids, mask, pv, grid) for _ in range(3)]
    for d in runs[1:]:
        np.testing.assert_array_equal(runs[0], d)


def test_fp16_query_encode_bit_repeatability(runner, fixture) -> None:
    runs = [
        runner.encode_query(
            fixture["query_input_ids"][0], fixture["query_attention_mask"][0]
        )
        for _ in range(3)
    ]
    for q in runs[1:]:
        np.testing.assert_array_equal(runs[0], q)
