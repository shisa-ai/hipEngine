#!/usr/bin/env python3
"""Compare gfx1151 stall mitigations with the model-free reproducer, one fresh process per trial.

By default every stall is freed by remapping the queue and counted, so one trial measures a rate
(stalls per 100 bursts). --until-stall instead ends a trial at its first stall and captures it.

usage: python3 scripts/run_gfx1151_kernel_trials.py --out DIR --bin DIR --passes 6 \\
         --arm stock --arm 'pref0 --pref 0' --arm 'gating-off @perf=profile_peak'

--bin holds stall_kernels and its three .hsaco files; build them with the commands at the top
of repro_gfx1151_stall_kernels.cpp. An arm is NAME followed by reproducer flags and knobs:
  @perf=LEVEL   power_dpm_force_performance_level for the trial. profile_peak and
                profile_standard turn graphics clock gating off; high only pins clocks
  @gfxoff0      GFXOFF disabled for the trial
  KEY=VALUE     environment variable, for example GPU_MAX_HW_QUEUES=1
Arm order rotates every pass. Each trial starts from an idle GPU, which is reset if a killed
stall left it busy, and records the clock-gating flags in force. With --until-stall, an arm's
first stall gets nudge_gfx1151_stall.py and then capture_gfx1151_stall.py. Needs passwordless sudo and a host
with no other GPU user. Results append to DIR/trials.jsonl; a tally prints at the end.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_gfx1151_stall_arms as host  # noqa: E402

TRIGGER = "--mode prefill --copies 32 --burst 4 --gap 100000"
RATE, UNTIL_STALL = " --seconds 20 --limit 0.5 --rescue 1", " --seconds 10 --limit 4"


def gating() -> str:
    """Graphics clock-gating features that are on, by initials (GFGCG = fine grain)."""
    text = host.sudo("cat", f"{host.DEBUGFS}/amdgpu_pm_info").decode()
    names = [line.split(":")[0].split() for line in text.splitlines()
             if line.strip().startswith(("Graphics ", "Repeater", "Perfmon")) and line.endswith(": On")]
    return ",".join("".join(word[0] for word in name) for name in names)


def trial(args: argparse.Namespace, arm: str, seed: int, first_stall: bool) -> dict:
    name, *words = shlex.split(arm)
    knobs = [w for w in words if w.startswith("@")]
    level = next((w.split("=", 1)[1] for w in knobs if w.startswith("@perf=")), None)
    gfxoff = "@gfxoff0" in knobs
    env = [w for w in words if "=" in w and w[0] not in "@-"]
    was_reset = host.ensure_clean()
    level_file = host.DEVICE / "power_dpm_force_performance_level"
    child = None
    try:
        if gfxoff:
            host.set_gfxoff(0)
        if level:
            host.sudo("tee", str(level_file), data=level.encode())
        row = {"arm": name, "seed": seed, "level": host.read(level_file), "gating": gating(), "reset_before": was_reset}
        child = subprocess.Popen(
            [str(args.bin / "stall_kernels"), *shlex.split(args.trigger + (UNTIL_STALL if args.until_stall else RATE)), *(w for w in words if w not in knobs + env), "--seed", str(seed)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=os.environ | {"STALL_HSACO_DIR": str(args.bin)} | dict(w.split("=", 1) for w in env))
        last = ""
        for line in child.stdout:
            last = line.strip()
            if counted := re.match(r"(\d+) rescues, (\d+) replays differed", last):
                row |= {"rescues": int(counted[1]), "replays_differed": int(counted[2])}
            if last.startswith("STALL"):
                break
        row["last"] = last
        if bursts := re.search(r"(\d+) bursts", last):
            row["bursts"] = int(bursts[1])
        row["result"] = last.split()[0] if last.startswith(("STALL", "CLEAN")) else "ERROR"
        if row["result"] == "STALL" and first_stall and args.until_stall:
            out = args.out / f"{name}-s{seed}"
            out.mkdir()
            row["nudge"] = [[x["phase"], sum(x["retired"]), sum(x["waiting"])] for x in host.nudge(child.pid, out, "--quiet", "6", "--rounds", "8")]
            subprocess.run(["sudo", "-n", sys.executable, str(host.REPO / "scripts/capture_gfx1151_stall.py"), str(child.pid),
                            str(out / "capture"), "--pci", host.capture.GPU["pci"]], capture_output=True)
            host.sudo("chown", "-R", f"{os.getuid()}:{os.getgid()}", str(out))
    finally:
        if child:
            if child.poll() is None and row.get("result") != "CLEAN":
                child.send_signal(signal.SIGKILL)
            child.wait()
        if level:
            host.sudo("tee", str(level_file), data=b"auto")
        if gfxoff:
            host.set_gfxoff(1)
    with (args.out / "trials.jsonl").open("a") as results:
        results.write(json.dumps(row) + "\n")
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bin", type=Path, required=True)
    parser.add_argument("--arm", action="append", required=True)
    parser.add_argument("--passes", type=int, default=6)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--trigger", default=TRIGGER, help="reproducer flags shared by every arm")
    parser.add_argument("--pci", help="GPU to use; default: the only gfx1151")
    parser.add_argument("--until-stall", action="store_true", help="end a trial at its first stall, and capture each arm's first")
    args = parser.parse_args()
    args.out, args.bin = args.out.resolve(), args.bin.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    host.use_gpu(args.pci)
    tally: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for number in range(args.passes):
        shift = number % len(args.arm)
        for arm in args.arm[shift:] + args.arm[:shift]:
            name = arm.split()[0]
            row = trial(args, arm, args.seed + number, not tally[name]["STALL"])
            tally[name] += collections.Counter({row["result"]: 1, "rescues": row.get("rescues", 0), "bursts": row.get("bursts", 0),
                                                "differed": row.get("replays_differed", 0)})
            print(json.dumps(row), flush=True)
    for name, counts in tally.items():
        rate = 100 * counts["rescues"] / max(1, counts["bursts"])
        print(f"{name}: {counts['rescues']} stalls freed in {counts['bursts']} bursts ({rate:.1f} per 100), "
              f"{counts['differed']} replays differed; trials: {counts['CLEAN']} completed, {counts['STALL']} left stalled, {counts['ERROR']} errors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
