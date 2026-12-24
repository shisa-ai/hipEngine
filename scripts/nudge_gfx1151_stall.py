#!/usr/bin/env python3
"""Test whether GPU register reads restart a stalled gfx1151 queue.

usage: sudo python3 scripts/nudge_gfx1151_stall.py PID [--quiet 15] [--rounds 20]

Progress is read from the queue's read-pointer copy in process memory, located through the
software MQD, so watching it touches no GPU register. Phases: watch only (control), then one
kind of read at a time, each followed by a watch. Run it before capture_gfx1151_stall.py,
which reads registers itself. Prints packets retired in each phase.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capture_gfx1151_stall as capture  # noqa: E402


def queues(pid: int) -> list[dict]:
    """Compute queues of PID from kfd/mqds: memory only, no register access."""
    out, mem = [], capture.Mem(pid)
    for block in re.split(r"\n(?=\s+Compute queue)", Path("/sys/kernel/debug/kfd/mqds").read_text()):
        words = [int(x, 16) for line in re.findall(r"^\s+[0-9a-f]+: (.*)$", block, re.M) for x in line.split()]
        if "Compute queue" not in block or len(words) < 184:
            continue
        hqd = words[128:184]  # the MQD keeps the HQD registers in dump order from dword 128
        address = hqd[12] << 32 | hqd[11]
        raw = mem.read(address, 8)
        if len(raw) == 8:
            out.append({"rptr": address, "base": (hqd[9] << 32 | hqd[8]) << 8, "slots": (2 << (hqd[17] & 63)) // 16, "mem": mem})
    return out


def position(queue: dict) -> int:
    return struct.unpack("<Q", queue["mem"].read(queue["rptr"], 8))[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pid", type=int)
    parser.add_argument("--quiet", type=float, default=15)
    parser.add_argument("--rounds", type=int, default=20)
    args = parser.parse_args()
    found = queues(args.pid)
    if not found:
        raise SystemExit(f"no compute queue found for pid {args.pid}")

    def phase(name: str, action, rounds: int, wait: float) -> None:
        before = [position(q) for q in found]
        moves = 0
        for _ in range(rounds):
            last = [position(q) for q in found]
            if action:
                action()
            time.sleep(wait)
            moves += [position(q) for q in found] != last
        after = [position(q) for q in found]
        print(json.dumps({"phase": name, "rounds": rounds, "rounds_with_progress": moves,
                          "retired": [b - a for a, b in zip(before, after)], "position": after}), flush=True)

    regs = os.open(capture.DBG / "amdgpu_regs", os.O_RDONLY)
    grbm_status = 0xDA4 + 0x1260  # regGRBM_STATUS, GC segment 0, in dwords
    phase("watch only", None, 1, args.quiet)
    phase("one GRBM_STATUS read", lambda: os.pread(regs, 4, grbm_status * 4), args.rounds, 0.25)
    phase("HQD dump", capture.hqds, args.rounds, 0.25)
    phase("wave scan", capture.waves, args.rounds, 0.25)
    phase("watch only again", None, 1, args.quiet / 3)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
