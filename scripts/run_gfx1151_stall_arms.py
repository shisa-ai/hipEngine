#!/usr/bin/env python3
"""Compare gfx1151 stall mitigations: one fresh server per round, from a clean GPU.

usage: python3 scripts/run_gfx1151_stall_arms.py --out DIR --arm default --arm cap2000,sclk=2000

An arm is NAME[,KEY=VALUE...]. ``sclk`` (MHz cap) and ``gfxoff=0`` are sysfs knobs that
need passwordless sudo and are restored on exit. ``probe=SECONDS`` reads the HQDs and waves
that often during traffic, to test whether observing triggers the stall. Any other key is a
server environment variable. A killed stall can leave its waves on the GPU, which then reads 100% busy with no
client and spoils the next round, so each round first requires an idle GPU and otherwise
resets it. On a stall it runs capture_gfx1151_stall.py. Results append to DIR/results.jsonl.
Use it on a host with no other GPU user: a reset hits every client.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import capture_gfx1151_stall as capture  # noqa: E402

DEVICE = HWMON = DEBUGFS = None  # set by use_gpu()


def use_gpu(pci: str | None) -> None:
    """Select the GPU by PCI address, or the only gfx1151."""
    global DEVICE, HWMON, DEBUGFS
    DEVICE = Path("/sys/bus/pci/devices") / capture.select(pci)["pci"]
    HWMON = next((DEVICE / "hwmon").glob("hwmon*"))
    DEBUGFS = str(capture.DBG)


def sudo(*cmd: str, data: bytes | None = None) -> bytes:
    return subprocess.run(["sudo", "-n", *cmd], input=data, check=True, capture_output=True).stdout


def read(path: Path) -> str:
    return path.read_text().strip()


def set_sclk(mhz: int | None) -> None:
    level, table = str(DEVICE / "power_dpm_force_performance_level"), str(DEVICE / "pp_od_clk_voltage")
    sudo("tee", level, data=b"manual")
    for command in ("r", "c") if mhz is None else (f"s 1 {mhz}", "c"):
        sudo("tee", table, data=command.encode())
    if mhz is None:
        sudo("tee", level, data=b"auto")


def set_gfxoff(allowed: int) -> None:
    sudo("dd", f"of={DEBUGFS}/amdgpu_gfxoff", "bs=4", "count=1", data=allowed.to_bytes(4, "little"))


def clients() -> list[str]:
    """Processes using this GPU. With several GPUs, those that hold no queue on it do not count."""
    here, only = str(capture.GPU["gpu_id"]), len(capture.gpus()) == 1
    return [p.name for p in Path("/sys/class/kfd/kfd/proc").iterdir()
            if only or here in [read(q) for q in p.glob("queues/*/gpuid")]]


def max_sclk() -> int:
    """Highest MHz the clock table currently allows."""
    table = read(DEVICE / "pp_od_clk_voltage").split("OD_SCLK:")[1].split("OD_")[0]
    return max(int(x) for x in re.findall(r"(\d+)\s*Mhz", table, re.I))


def idle(seconds: float = 8) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if int(read(DEVICE / "gpu_busy_percent")) < 10:
            return True
        time.sleep(0.5)
    return False


def ensure_clean() -> bool:
    """Return True if a GPU reset was needed. Raise if the GPU cannot be made idle."""
    end = time.monotonic() + 30  # a killed stall takes seconds to leave KFD
    while clients() and time.monotonic() < end:
        time.sleep(0.5)
    if clients():
        raise SystemExit(f"other GPU clients are running, refusing to continue: {clients()}")
    if idle():
        return False
    print("GPU busy with no client: leftover waves, resetting", flush=True)
    sudo("cat", f"{DEBUGFS}/amdgpu_gpu_recover")
    if not idle(20):
        raise SystemExit("GPU still busy after a reset; reboot before trusting another round")
    return True


def dmesg() -> list[str]:
    return [x for x in sudo("dmesg").decode(errors="replace").splitlines() if re.search("amdgpu|kfd", x)]


def telemetry(path: Path, stop: threading.Event) -> None:
    power = next(p for p in (HWMON / "power1_input", HWMON / "power1_average") if p.exists())
    with path.open("w") as out:
        out.write("epoch,busy_pct,sclk_mhz,power_w,temp_c\n")
        while not stop.wait(1):
            row = [int(time.time()), int(read(DEVICE / "gpu_busy_percent")), int(read(HWMON / "freq1_input")) // 10**6,
                   int(read(power)) / 1e6, int(read(HWMON / "temp1_input")) // 1000]
            out.write(",".join(map(str, row)) + "\n")
            out.flush()


def probe(every: float, path: Path, stop: threading.Event) -> None:
    code = ("import sys, time; sys.path.insert(0, sys.argv[1]); import capture_gfx1151_stall as c; c.select(sys.argv[3])\n"
            "while True:\n    c.hqds(); print(time.time(), len(c.waves()), flush=True); time.sleep(float(sys.argv[2]))")
    with path.open("wb") as log:
        child = subprocess.Popen(["sudo", "-n", sys.executable, "-c", code, str(REPO / "scripts"), str(every), capture.GPU["pci"]],
                                 stdout=log, stderr=subprocess.STDOUT)
        stop.wait()
        sudo("kill", str(child.pid))
        child.wait(10)


def wait_ready(server: subprocess.Popen, port: int, limit: float) -> float:
    started = time.monotonic()
    while time.monotonic() - started < limit:
        if server.poll() is not None:
            raise SystemExit(f"server exited {server.returncode} while loading")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/ready", timeout=2) as response:
                if json.load(response).get("ready"):
                    return time.monotonic() - started
        except (urllib.error.URLError, OSError, ValueError):
            pass
        time.sleep(0.5)
    raise SystemExit(f"server not ready after {limit:.0f} s")


def nudge(pid: int, out: Path, *options: str) -> list[dict]:
    """Run the nudge test and keep its output. Never raises: the capture after it matters more."""
    command = ["sudo", "-n", "timeout", "120", sys.executable, str(REPO / "scripts/nudge_gfx1151_stall.py"), str(pid),
               "--pci", capture.GPU["pci"], *options]
    done = subprocess.run(command, capture_output=True, text=True)
    (out / "nudge.jsonl").write_text(done.stdout + done.stderr)
    return [json.loads(line) for line in done.stdout.splitlines() if line.startswith("{") and line.endswith("}")]


def run_round(args: argparse.Namespace, spec: str, seed: int) -> dict:
    name, *pairs = spec.split(",")
    settings = dict(p.split("=", 1) for p in pairs)
    out = args.out / f"{name}-s{seed}"
    out.mkdir(parents=True)
    was_reset = ensure_clean()
    sclk, gfxoff = settings.pop("sclk", None), settings.pop("gfxoff", None)
    every = settings.pop("probe", None)
    if gfxoff not in (None, "0"):  # the driver refcounts this knob; only a matched off/on pair is safe
        raise SystemExit(f"gfxoff only accepts 0, got {gfxoff}")
    before, stop = len(dmesg()), threading.Event()
    server = None
    try:
        if sclk:
            set_sclk(int(sclk))
        if gfxoff is not None:
            set_gfxoff(int(gfxoff))
        env = {"HIPENGINE_HIP_ARCH": capture.GPU["arch"]} | os.environ | settings
        with (out / "server.log").open("wb") as log:
            server = subprocess.Popen(
                [sys.executable, "-c", "import sys; from hipengine.cli import main; sys.exit(main())", "worker",
                 "--model", args.model, "--served-model-name", "pilot", "--host", "127.0.0.1", "--port", str(args.port),
                 "--max-context-tokens", "2048", "--speculative-mtp-serving", "enabled", "--max-active-requests", "4"],
                cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        ready = wait_ready(server, args.port, 240)
        threading.Thread(target=telemetry, args=(out / "telemetry.csv", stop), daemon=True).start()
        if every:
            threading.Thread(target=probe, args=(float(every), out / "probe.log", stop), daemon=True).start()
        traffic = subprocess.run(
            [sys.executable, str(REPO / "scripts/repro_gfx1151_serving_stall.py"), "--model", "pilot", "--url",
             f"http://127.0.0.1:{args.port}", "--seconds", str(args.seconds), "--timeout", str(args.timeout), "--seed", str(seed)],
            capture_output=True, text=True)
        match = re.search(r"(STALL|CLEAN)\D+(\d+) requests, (\d+) s", traffic.stdout)
        if not match:
            raise SystemExit(f"traffic failed, round is void:\n{traffic.stdout}{traffic.stderr}")
        row = {"arm": name, "spec": spec, "seed": seed, "result": match[1], "requests": int(match[2]),
               "seconds": int(match[3]), "ready_s": round(ready), "gpu_reset_before": was_reset,
               "kernel": os.uname().release, "max_sclk_mhz": max_sclk(), "timeout_s": args.timeout, "epoch": int(time.time())}
        stop.set()
        with (args.out / "results.jsonl").open("a") as results:  # keep the outcome even if capture fails
            results.write(json.dumps(row) + "\n")
        if match[1] == "STALL" and args.nudge:  # before the capture, whose own reads may restart the queue
            row["nudge"] = nudge(server.pid, out)
        if match[1] == "STALL" and not args.no_capture:
            umr = ["--umr", str(args.umr)] if args.umr else []
            command = ["sudo", "-n", sys.executable, str(REPO / "scripts/capture_gfx1151_stall.py"), str(server.pid),
                       str(out / "capture"), "--pci", capture.GPU["pci"], *umr]
            captured = subprocess.run(command, capture_output=True, text=True)
            if captured.returncode:
                pid, server = server.pid, None  # leave the stall alive: it is the evidence
                raise SystemExit(f"STALL recorded but capture failed; server {pid} left stalled\n{captured.stderr}")
            sudo("chown", "-R", f"{os.getuid()}:{os.getgid()}", str(out / "capture"))
            got = json.loads((out / "capture/summary.json").read_text())
            row |= {"frozen": got["hqds_identical"] and got["wave_pcs_identical"], "waves": got["snaps"][1]["waves"],
                    "wave_pcs": got["snaps"][1]["pcs"][:4]}
    finally:
        stop.set()
        if server and server.poll() is None:
            os.killpg(server.pid, signal.SIGKILL)
            server.wait(60)
        if sclk:
            set_sclk(None)
        if gfxoff is not None:
            set_gfxoff(1)
    time.sleep(1)
    row["dmesg"] = [re.sub(r"^\[[^]]*\]\s*", "", x)[:160] for x in dmesg()[before:]][:12]
    log = subprocess.run(["sudo", "-n", "cat", f"{DEBUGFS}/amdgpu_mes_event_log"], capture_output=True)
    if log.returncode == 0:  # present only with amdgpu.mes_log_enable=1; teardown is what changes it
        (out / "mes-after-kill.txt").write_bytes(log.stdout)
    row["busy_after_kill"] = not idle(6)  # True: the kill left waves on the GPU
    (out / "result.json").write_text(json.dumps(row, indent=1))
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", action="append", required=True)
    parser.add_argument("--seconds", type=float, default=270)
    parser.add_argument("--rounds", type=int, default=1, help="passes over all arms, interleaved")
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--model", default="/models/gguf/Qwen3.8-27B-Q4_K_M.gguf")
    parser.add_argument("--port", type=int, default=18741)
    parser.add_argument("--timeout", type=float, default=12, help="seconds without an answer that count as a stall")
    parser.add_argument("--pci", help="GPU to use; default: the only gfx1151")
    parser.add_argument("--umr", type=Path)
    parser.add_argument("--no-capture", action="store_true")
    parser.add_argument("--nudge", action="store_true", help="on a stall, first test whether register reads restart the queue")
    args = parser.parse_args()
    args.out = args.out.resolve()
    use_gpu(args.pci)
    for number in range(args.rounds):
        for index, spec in enumerate(args.arm):
            row = run_round(args, spec, args.seed + number * len(args.arm) + index)
            print(json.dumps({k: v for k, v in row.items() if k != "dmesg"}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
