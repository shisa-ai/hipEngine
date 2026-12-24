"""Unit checks for the benchmark host/environment manifest collector."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

from tests._torch_absence import run_in_clean_interpreter

REPO = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "bench_host_env.py"


def _load():
    spec = importlib.util.spec_from_file_location("bench_host_env_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_collect_returns_expected_manifest_without_importing_torch(request) -> None:
    if not run_in_clean_interpreter(request.node.nodeid):
        return
    module = _load()
    payload = module.collect()
    assert payload["schema"] == "bench_host_env.v1"
    assert payload["hostname"]
    assert payload["kernel"]
    assert payload["python"]["python_version"]
    assert payload["python"]["executable"] == sys.executable
    assert set(payload["packages"]) >= {"numpy", "rocm", "hipengine"}
    assert set(payload["rocm"]) >= {"rocm_package_version", "rocm_sdk_version"}
    assert set(payload["hipcc"]) >= {"version"}
    assert set(payload["driver"]) >= {"kernel_release", "rocm_smi_driver_version"}
    assert "gpu" in payload and "power" in payload
    assert isinstance(payload["environment"], dict)
    assert "repo" in payload and "argv" in payload
    assert "torch" not in sys.modules


def test_main_writes_json_to_output(tmp_path: pathlib.Path) -> None:
    module = _load()
    output = tmp_path / "environment.json"
    assert module.main(["--output", str(output), "--compact"]) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["schema"] == "bench_host_env.v1"
