#!/usr/bin/env python3
"""Capture the host, driver, ROCm/HIP and Python environment for a benchmark run.

The output is a JSON manifest. It is intentionally stdlib-only and torch-free so
it can run under the hermetic benchmark environment before importing hipEngine.
Missing optional tools are recorded as null with the probe error, not raised.
"""

from __future__ import annotations

import argparse
import glob
import importlib.metadata
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def _probe(command: list[str], timeout: float = 15.0) -> dict[str, Any]:
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, check=False, timeout=timeout
        )
        return {
            "command": command,
            "returncode": result.returncode,
            "stdout": result.stdout.strip(),
            "stderr": result.stderr.strip(),
        }
    except (OSError, subprocess.SubprocessError) as exc:
        return {"command": command, "error": f"{type(exc).__name__}: {exc}"}


def _read_text(path: str | Path) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _module_origin(name: str) -> str | None:
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        return None
    if spec is None:
        return None
    if spec.origin and spec.origin not in {"built-in", "frozen"}:
        return str(Path(spec.origin).resolve())
    locations = list(spec.submodule_search_locations or ())
    return str(Path(locations[0]).resolve()) if locations else None


def _first_match(lines: list[str], needle: str) -> str | None:
    for line in lines:
        if needle in line:
            return line.strip()
    return None


def _gpu_info() -> dict[str, Any]:
    rocminfo = shutil.which("rocminfo")
    if rocminfo is None:
        root = _probe([sys.executable, "-m", "rocm_sdk", "path", "--root"])
        candidate = root.get("stdout") or ""
        if candidate:
            rocminfo = str(Path(candidate) / "bin" / "rocminfo")
    info: dict[str, Any] = {}
    if rocminfo and Path(rocminfo).is_file():
        result = _probe([rocminfo])
        lines = result.get("stdout", "").splitlines()
        info = {
            "rocminfo_command": rocminfo,
            "names": [line.strip() for line in lines if "Name:" in line][:8],
            "gfx_targets": [
                line.strip() for line in lines if "gfx" in line and "amdgcn" in line
            ][:8],
        }
    sysfs = Path("/sys/class/drm")
    for card in sorted(sysfs.glob("card*/device")):
        if (card / "mem_info_gtt_total").is_file():
            info["sysfs_card"] = card.parent.name
            info["sysfs_device"] = str(card)
            info["gpu_busy_percent"] = _read_text(card / "gpu_busy_percent")
            info["mem_info_vram_total"] = _read_text(card / "mem_info_vram_total")
            info["mem_info_vram_used"] = _read_text(card / "mem_info_vram_used")
            info["mem_info_gtt_total"] = _read_text(card / "mem_info_gtt_total")
            info["mem_info_gtt_used"] = _read_text(card / "mem_info_gtt_used")
            info["power_dpm_force_performance_level"] = _read_text(
                card / "power_dpm_force_performance_level"
            )
            break
    return info


def _power_info() -> dict[str, Any]:
    governors: dict[str, int] = {}
    for path in glob.glob("/sys/devices/system/cpu/cpu*/cpufreq/scaling_governor"):
        value = _read_text(path)
        if value is not None:
            governors[value] = governors.get(value, 0) + 1
    policies: dict[str, str] = {}
    for path in glob.glob("/sys/class/drm/card*/device/power_dpm_force_performance_level"):
        value = _read_text(path)
        if value is not None:
            policies[path] = value
    tuned = _probe(["tuned-adm", "active"])
    return {
        "ac_online": _read_text("/sys/class/power_supply/ACAD/online"),
        "platform_profile": _read_text("/sys/firmware/acpi/platform_profile"),
        "platform_profile_choices": _read_text(
            "/sys/firmware/acpi/platform_profile_choices"
        ),
        "cpu_governors": governors,
        "gpu_clock_policies": policies,
        "tuned_active": tuned.get("stdout") or tuned.get("stderr") or tuned.get("error"),
    }


def _driver_info() -> dict[str, Any]:
    rocm_smi = shutil.which("rocm-smi")
    if rocm_smi is None:
        root = _probe([sys.executable, "-m", "rocm_sdk", "path", "--root"])
        candidate = root.get("stdout") or ""
        if candidate:
            rocm_smi = str(Path(candidate) / "bin" / "rocm-smi")
    smi = _probe([rocm_smi, "--showdriverversion"]) if rocm_smi and Path(rocm_smi).is_file() else {}
    driver_lines = smi.get("stdout", "").splitlines()
    return {
        "kernel_release": platform.release(),
        "kernel_version": platform.version(),
        "rocm_smi_driver_version": _first_match(driver_lines, "Driver version"),
        "amdgpu_sysfs_version": _read_text("/sys/module/amdgpu/version"),
        "amdgpu_modinfo": (
            lambda result: result.get("stdout") or result.get("stderr")
        )(_probe(["modinfo", "-F", "version", "amdgpu"])),
    }


def _rocm_info() -> dict[str, Any]:
    root = _probe([sys.executable, "-m", "rocm_sdk", "path", "--root"])
    version = _probe([sys.executable, "-m", "rocm_sdk", "version"])
    targets = _probe([sys.executable, "-m", "rocm_sdk", "targets"])
    return {
        "rocm_package_version": _package_version("rocm"),
        "rocm_sdk_version": version.get("stdout") or version.get("stderr"),
        "rocm_sdk_targets": targets.get("stdout") or targets.get("stderr"),
        "rocm_sdk_root": root.get("stdout") or root.get("stderr"),
    }


def _hipcc_info() -> dict[str, Any]:
    compiler_file = os.environ.get("HIPENGINE_COMPILER_VERSION_FILE")
    if compiler_file and Path(compiler_file).is_file():
        return {
            "source": compiler_file,
            "version": Path(compiler_file).read_text(encoding="utf-8").strip(),
        }
    hipcc = shutil.which("hipcc")
    if hipcc is None:
        root = _probe([sys.executable, "-m", "rocm_sdk", "path", "--root"])
        candidate = root.get("stdout") or ""
        if candidate:
            hipcc = str(Path(candidate) / "bin" / "hipcc")
    if hipcc and Path(hipcc).is_file():
        return {
            "path": hipcc,
            "version": _probe([hipcc, "--version"]).get("stdout"),
        }
    return {"path": hipcc, "version": None}


def _repo_info() -> dict[str, Any]:
    def git(*args: str) -> str | None:
        result = _probe(["git", *args])
        return result.get("stdout") if result.get("returncode") == 0 else None

    status = git("status", "--porcelain")
    return {
        "cwd": str(Path.cwd()),
        "commit": git("rev-parse", "HEAD"),
        "branch": git("branch", "--show-current"),
        "dirty": bool(status) if status is not None else None,
        "status": status,
    }


def _selected_environment() -> dict[str, str]:
    names = {
        "GPU_MAX_HW_QUEUES",
        "HSA_SCRATCH_SINGLE_LIMIT",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "HIPENGINE_HIP_ARCH",
        "HIPENGINE_COMPILER_VERSION_FILE",
        "HIPENGINE_HIPCC_VERSION_FILE",
        "HIPENGINE_REQUIRE_CACHED_BUILD",
        "HIP_PATH",
        "ROCM_PATH",
        "HIP_LIB_PATH",
        "HIP_INCLUDE_PATH",
        "LD_LIBRARY_PATH",
        "PYTHONPATH",
        "OPENBLAS_NUM_THREADS",
    }
    selected = {key: os.environ[key] for key in sorted(names) if key in os.environ}
    selected.update(
        {key: value for key, value in sorted(os.environ.items()) if key.startswith("HIPENGINE_")}
    )
    return selected


def collect() -> dict[str, Any]:
    packages = {
        name: _package_version(name)
        for name in (
            "numpy",
            "rocm",
            "hipengine",
            "scipy",
            "pyyaml",
            "jinja2",
            "packaging",
        )
    }
    return {
        "schema": "bench_host_env.v1",
        "hostname": platform.node(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "kernel": platform.release(),
        "python": {
            "version": sys.version,
            "python_version": platform.python_version(),
            "executable": sys.executable,
            "prefix": sys.prefix,
        },
        "packages": packages,
        "module_origins": {
            "hipengine": _module_origin("hipengine"),
            "numpy": _module_origin("numpy"),
        },
        "rocm": _rocm_info(),
        "hipcc": _hipcc_info(),
        "driver": _driver_info(),
        "gpu": _gpu_info(),
        "power": _power_info(),
        "environment": _selected_environment(),
        "repo": _repo_info(),
        "argv": sys.argv,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write the JSON manifest here")
    parser.add_argument("--compact", action="store_true", help="emit compact JSON")
    args = parser.parse_args(argv)
    payload = collect()
    text = json.dumps(
        payload, indent=None if args.compact else 2, sort_keys=True, allow_nan=False
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
