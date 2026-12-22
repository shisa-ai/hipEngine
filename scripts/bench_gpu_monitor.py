#!/usr/bin/env python3
"""Run one benchmark command while enforcing host state and recording peak GPU use.

Usage: bench_gpu_monitor.py <run-id> <script.py> [args...]

Writes one JSON record to $BENCH_LEDGER (default /tmp/hipengine-gfx1151-ledger.jsonl)
with command, commit, patch hash, start/end, peak GTT+VRAM+RSS, max GPU busy,
clock samples and whether the power state changed. Exits non-zero if the child
fails, the power state changes, or (by default) the GPU never became busy.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

LEDGER = Path(os.environ.get("BENCH_LEDGER", "/tmp/hipengine-gfx1151-ledger.jsonl"))
CARD = os.environ.get("AMDGPU_CARD", "card1")
GPU = Path("/sys/class/drm") / CARD / "device"
SETTLE_SECONDS = float(os.environ.get("BENCH_SETTLE_SECONDS", "4"))
MAX_GIB = float(os.environ.get("BENCH_MAX_GIB", "116"))
SKIP_POWER_CHECK = os.environ.get("BENCH_SKIP_POWER_CHECK", "0") == "1"
REQUIRE_BUSY = os.environ.get("BENCH_REQUIRE_BUSY", "1") == "1"


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _gpu_int(name: str) -> int:
    value = _read(GPU / name)
    return int(value) if value is not None else 0


def _power_state() -> list[str | None]:
    return [
        _read(Path("/sys/class/power_supply/ACAD/online")),
        _read(Path("/sys/firmware/acpi/platform_profile")),
    ]


def _git(*args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__, file=sys.stderr)
        return 2
    run_id = sys.argv[1]
    command = [sys.executable, "-u", *sys.argv[2:]]
    if not SKIP_POWER_CHECK:
        time.sleep(SETTLE_SECONDS)
        state = _power_state()
        if state != ["1", "performance"]:
            print(
                f"power state is {state}; require AC online and platform_profile=performance",
                file=sys.stderr,
            )
            return 2
        busy_before = _gpu_int("gpu_busy_percent")
        if busy_before >= 10:
            print(f"GPU busy before start: {busy_before}%", file=sys.stderr)
            return 2
    record = {
        "run": run_id,
        "cmd": command,
        "repo": os.getcwd(),
        "commit": _git("rev-parse", "HEAD"),
        "patch": hashlib.sha256(_git("diff", "HEAD").encode()).hexdigest(),
        "start": time.time(),
    }
    child = subprocess.Popen(command)
    peak = 0
    busy = 0
    changed = False
    clocks: set[str] = set()
    while child.poll() is None:
        used = _gpu_int("mem_info_gtt_used") + _gpu_int("mem_info_vram_used")
        busy = max(busy, _gpu_int("gpu_busy_percent"))
        if not SKIP_POWER_CHECK:
            changed |= _power_state() != ["1", "performance"]
        try:
            status = Path(f"/proc/{child.pid}/status").read_text(encoding="utf-8")
            for line in status.splitlines():
                if line.startswith("RssAnon:"):
                    used += int(line.split()[1]) * 1024
                    break
        except (OSError, ValueError, IndexError):
            pass
        peak = max(peak, used)
        if used > MAX_GIB * 2**30:
            child.terminate()
            print(f"residency cap exceeded: {used / 2**30:.1f} GiB", file=sys.stderr)
            return 3
        sclk = _read(GPU / "pp_dpm_sclk")
        if sclk:
            clocks.update(
                line.strip() for line in sclk.splitlines() if "*" in line
            )
        time.sleep(0.3)
    record.update(
        status=child.returncode,
        peak_GiB=peak / 2**30,
        busy=busy,
        changed=changed,
        clocks=sorted(clocks),
        end=time.time(),
    )
    print(
        {key: record[key] for key in ("run", "status", "peak_GiB", "busy", "changed")}
    )
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    return child.returncode or int(changed or (REQUIRE_BUSY and not busy))


if __name__ == "__main__":
    raise SystemExit(main())
