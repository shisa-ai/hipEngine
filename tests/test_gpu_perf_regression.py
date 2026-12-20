from __future__ import annotations

import ctypes
import json
from pathlib import Path

import pytest


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


HIP_AVAILABLE = _hip_available()


@pytest.mark.skipif(not HIP_AVAILABLE, reason="HIP runtime is not available")
def test_perf_regression_check_saves_compares_and_confirms_slowdown(
    tmp_path: Path,
) -> None:
    from scripts.perf_regression_check import main

    baseline = tmp_path / "baseline.json"
    report = tmp_path / "report.json"
    common = ["--only", "linear.q4_k.decode", "--skip-idle-check", "--baseline", str(baseline)]

    assert main([*common, "--save"]) == 0
    payload = json.loads(baseline.read_text(encoding="utf-8"))
    assert payload["schema"] == "hipengine.perf_regression_baseline.v1"
    assert len(payload["metrics"]) == 3

    assert main(common) == 0

    # Make the stored baseline ~2x faster than the measured kernel so the
    # first pass fails; the script must re-measure the group and still fail.
    key = "linear.q4_k.decode.rows1.2048x2048.us"
    payload["metrics"][key]["value"] *= 0.5
    baseline.write_text(json.dumps(payload), encoding="utf-8")
    assert main([*common, "--json", str(report)]) == 1
    result = json.loads(report.read_text(encoding="utf-8"))
    assert result["passed"] is False
    assert result["remeasured_groups"] == ["linear.q4_k.decode"]
    row = result["rows"][key]
    assert row["confirmed"] is True
    assert row["status"] == "regressed"
    assert row["remeasured"] is True
    assert row["first_current"] > row["baseline"] * (1.0 + row["tolerance"])
