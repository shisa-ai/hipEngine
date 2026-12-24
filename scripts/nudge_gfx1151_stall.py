#!/usr/bin/env python3
"""Test whether GPU register reads restart a stalled gfx1151 queue.

usage: sudo python3 scripts/nudge_gfx1151_stall.py PID [--quiet 15] [--rounds 20]

Progress is read from the queue's read-pointer copy in process memory, located through the
software MQD, so watching it touches no GPU register. Phases: watch only (control), then one
kind of read at a time, each followed by a watch. Run it before capture_gfx1151_stall.py,
which reads registers itself. Prints packets retired in each phase and
how many are still waiting; 0 waiting means the queue drained.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capture_gfx1151_stall as capture  # noqa: E402


def queues(pid: int) -> list[dict]:
    """Compute queues of PID, from its software MQDs: memory only, no register access."""
    out, mem = [], capture.Mem(pid)
    for base, hqd in capture.queue_bases(pid).items():
        address = hqd[12] << 32 | hqd[11]
        if len(mem.read(address, 8)) == 8:
            out.append({"rptr": address, "wptr": hqd[14] << 32 | hqd[13], "base": base, "slots": (2 << (hqd[17] & 63)) // 16, "mem": mem})
    return out


def position(queue: dict) -> int:
    return struct.unpack("<Q", queue["mem"].read(queue["rptr"], 8))[0]


def waiting(queue: dict) -> int:
    """Packets submitted but not retired: 0 means the queue drained."""
    return struct.unpack("<Q", queue["mem"].read(queue["wptr"], 8))[0] - position(queue)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pid", type=int)
    parser.add_argument("--quiet", type=float, default=15)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--pci", help="GPU to nudge; default: the only gfx1151")
    args = parser.parse_args()
    capture.select(args.pci)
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
                          "retired": [b - a for a, b in zip(before, after)], "position": after, "waiting": [waiting(q) for q in found]}), flush=True)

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
