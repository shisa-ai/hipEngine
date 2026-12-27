#!/usr/bin/env python3
"""Capture a stalled gfx1151 process: HQDs, AQL ring, live waves, status registers.

usage: sudo python3 scripts/capture_gfx1151_stall.py PID OUTDIR [--gap 5] [--pci 0000:c3:00.0] [--umr PATH/TO/umr/checkout]

Everything is sampled twice so "frozen" is measured. It never halts waves, resets the
GPU or signals the process, but it does read SQ and CP registers: run it only after a
stall, never on a round you want to count, because the reads may perturb launching waves.
Fields that read zero (EXEC, MODE, GPR_ALLOC) mean the wave was busy, not uninitialised.
The *_identical fields in summary.json cover only this PID's queues. The waves are those
of every process; waves_by_queue says whose they are, by the names under "queues".
See docs/reference/DEBUG-GFX1151-SERVING-STALL.md.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

REGS = """GRBM_STATUS GRBM_STATUS2 GRBM_STATUS3 GRBM_STATUS_SE0 GRBM_STATUS_SE1 CP_STAT CP_BUSY_STAT
CP_CPC_STATUS CP_CPC_BUSY_STAT CP_CPC_BUSY_STAT2 CP_CPC_STALLED_STAT1 CP_CPF_STATUS CP_CPF_BUSY_STAT
CP_CPF_BUSY_STAT2 CP_CPF_STALLED_STAT1 CP_MEC_CNTL CP_MES_CNTL SPI_CSQ_WF_ACTIVE_STATUS
SPI_CSQ_WF_ACTIVE_COUNT_0 SPI_CSQ_WF_ACTIVE_COUNT_1 SPI_CSQ_WF_ACTIVE_COUNT_2 SPI_CSQ_WF_ACTIVE_COUNT_3
GCVM_L2_PROTECTION_FAULT_STATUS GCVM_L2_PROTECTION_FAULT_CNTL GCUTCL2_STATUS RLC_STAT RLC_GPM_STAT""".split()
HQD = """MQD_BASE MQD_BASE_HI ACTIVE VMID PERSISTENT_STATE PIPE_PRIORITY QUEUE_PRIORITY QUANTUM PQ_BASE PQ_BASE_HI
PQ_RPTR RPTR_REPORT RPTR_REPORT_HI WPTR_POLL WPTR_POLL_HI DOORBELL RSVD PQ_CONTROL IB_BASE IB_BASE_HI IB_RPTR
IB_CONTROL IQ_TIMER IQ_RPTR DEQUEUE_REQUEST OFFLOAD SEMA_CMD MSG_TYPE A0LO A0HI A1LO A1HI HQ_STATUS0 HQ_CONTROL0
MQD_CONTROL HQ_STATUS1 HQ_CONTROL1 EOP_BASE EOP_BASE_HI EOP_CONTROL EOP_RPTR EOP_WPTR EOP_EVENTS CTX_SAVE_BASE
CTX_SAVE_BASE_HI CTX_SAVE_CONTROL CNTL_STACK_OFFSET CNTL_STACK_SIZE WG_STATE_OFFSET CTX_SAVE_SIZE GDS ERROR
EOP_WPTR_MEM AQL_CONTROL PQ_WPTR_LO PQ_WPTR_HI""".split()
WAVE = "TYPE STATUS PC_LO PC_HI EXEC_LO EXEC_HI HW_ID1 HW_ID2 GPR_ALLOC LDS_ALLOC TRAPSTS IB_STS IB_STS2 IB_DBG1 M0 MODE".split()
KFD = Path("/sys/class/kfd/kfd")
DBG = GPU = None  # set by select()


def gpus():
    """{pci address: {arch, gpu_id, engines, arrays, wgps}} for every GPU KFD knows."""
    found = {}
    for node in (KFD / "topology/nodes").iterdir():
        props = {k: int(v) for k, v in (line.split() for line in (node / "properties").read_text().splitlines())}
        version, where = props["gfx_target_version"], props["location_id"]
        if version:
            arrays = max(1, props["simd_arrays_per_engine"])
            found[f"{props['domain']:04x}:{where >> 8 & 255:02x}:{where >> 3 & 31:02x}.{where & 7}"] = {
                "arch": f"gfx{version // 10000}{version // 100 % 100:x}{version % 100:x}", "gpu_id": int((node / "gpu_id").read_text()),
                "engines": props["array_count"] // arrays, "arrays": arrays, "wgps": props["cu_per_simd_array"] // 2}
    return found


def select(pci=None):
    """Point this module at one GPU: the given PCI address, or the only gfx1151."""
    global DBG, GPU
    found = gpus()
    names = [pci] if pci else [name for name, gpu in found.items() if gpu["arch"] == "gfx1151"]
    if len(names) != 1 or names[0] not in found:
        raise SystemExit("pass --pci with one of: " + ", ".join(f"{name} ({gpu['arch']})" for name, gpu in found.items()))
    GPU = found[names[0]] | {"pci": names[0]}
    if not GPU["arch"].startswith("gfx11"):
        raise SystemExit(f"{names[0]} is {GPU['arch']}: only the gfx11 wave and HQD layouts are decoded here")
    DBG = Path("/sys/kernel/debug/dri") / names[0]
    return GPU


def queue_bases(pid):
    """Ring base addresses of PID's compute queues, with each queue's saved HQD registers."""
    out, owner = {}, None
    for block in re.split(r"\n(?=Process |\s+Compute queue)", Path("/sys/kernel/debug/kfd/mqds").read_text()):
        head = re.match(r"Process (\d+)", block)
        owner = int(head[1]) if head else owner
        words = [int(x, 16) for line in re.findall(r"^\s+[0-9a-f]+: (.*)$", block, re.M) for x in line.split()]
        if owner == pid and "Compute queue" in block and len(words) >= 184:
            hqd = words[128:184]  # the MQD keeps the HQD registers in dump order from dword 128
            out[(hqd[9] << 32 | hqd[8]) << 8] = hqd
    return out


def hqds():
    text = Path("/sys/kernel/debug/kfd/hqds").read_text()
    parts = re.split(r"(?m)^(?=Node \d+, gpu_id )", text)
    text = next((p for p in parts if re.match(rf"Node \d+, gpu_id {GPU['gpu_id']:x}:", p)), text)
    out, name, vals = [], None, []
    for line in text.splitlines() + [" Inst 9, CP Pipe 9, Queue 9"]:
        m = re.search(r"CP Pipe (\d+), Queue (\d+)", line)
        if m or "SDMA" in line or "HIQ" in line:
            if name and len(vals) == 56:
                out.append((name, dict(zip(HQD, vals))))
            name, vals = (f"p{m[1]}q{m[2]}" if m else None), []
        elif name and ":" in line:
            vals += [int(x, 16) for x in line.split(":")[1].split()]
    return text, out


def waves():
    found, fd = [], os.open(DBG / "amdgpu_wave", os.O_RDONLY)
    for se in range(GPU["engines"]):
        for sh in range(GPU["arrays"]):
            for wgp in range(GPU["wgps"]):
                for simd in range(4):
                    for wave in range(16):
                        pos = se << 7 | sh << 15 | (wgp << 2 | simd) << 23 | wave << 31
                        w = dict(zip(WAVE, struct.unpack("<16I", os.pread(fd, 64, pos))))
                        if w["STATUS"] >> 16 & 1:  # VALID
                            w["loc"] = f"se{se}.sa{sh}.wgp{wgp}.simd{simd}.w{wave}"
                            w["PC"] = w["PC_HI"] << 32 | w["PC_LO"]
                            found.append(w)
    os.close(fd)
    return found


def queue_of(wave):
    """The hardware queue a wave belongs to, named as in hqds()."""
    return f"p{wave['HW_ID2'] >> 4 & 3}q{wave['HW_ID2'] & 15}"


class Mem:
    def __init__(self, pid):
        self.fd = os.open(f"/proc/{pid}/mem", os.O_RDONLY)
        self.elfs = {}

    def read(self, addr, size):
        try:
            return os.pread(self.fd, size, addr)
        except (OSError, OverflowError):
            return b""

    def symbols(self, addr):
        """(base, [(value, size, name)]) for the loaded code object holding addr, or None."""
        try:
            return self.parse(addr)
        except (KeyError, ValueError, struct.error):  # unusual ELF: callers fall back to the raw address
            return None

    def parse(self, addr):
        page = addr & ~0xFFF
        for _ in range(16384):
            if page in self.elfs:
                return self.elfs[page]
            if self.read(page, 4) == b"\x7fELF":
                break
            page -= 4096
        else:
            return None
        phoff, = struct.unpack("<Q", self.read(page + 32, 8))
        phnum, = struct.unpack("<H", self.read(page + 56, 2))
        dyn = {}
        for i in range(phnum):
            t, _, _, va, _, fsz, _, _ = struct.unpack("<IIQQQQQQ", self.read(page + phoff + i * 56, 56))
            if t == 2:
                raw = self.read(page + va, fsz)
                dyn = {k: v for k, v in struct.iter_unpack("<QQ", raw[: len(raw) // 16 * 16])}
        rel = lambda v: v if v < page else v - page
        sym, strs = rel(dyn[6]), rel(dyn[5])
        raw = self.read(page + sym, max(0, strs - sym) if strs > sym else 1 << 20)
        names, table = self.read(page + strs, dyn[10]), []
        for n, _, _, _, val, size in struct.iter_unpack("<IBBHQQ", raw[: len(raw) // 24 * 24]):
            if n < len(names) and val:
                table.append((val, size, names[n : names.index(b"\0", n)].decode(errors="replace")))
        self.elfs[page] = (page, table)
        return self.elfs[page]

    def name(self, addr, code=False):
        got = self.symbols(addr)
        if not got:
            return hex(addr)
        for val, size, name in got[1]:
            if not code and val == addr - got[0]:
                return name.removesuffix(".kd")
            if code and not name.endswith(".kd") and val <= addr - got[0] < val + size:
                return f"{name}+{addr - got[0] - val:#x}"
        return hex(addr)


def packet(mem, raw):
    if len(raw) < 64:
        return {"type": "UNREADABLE"}
    head = struct.unpack_from("<H", raw)[0]
    kind = head & 0xFF
    out = {"header": hex(head), "type": {1: "INVALID", 2: "DISPATCH", 3: "BARRIER_AND", 5: "BARRIER_OR", 0: "VENDOR"}.get(kind, kind)}
    if kind == 2:
        _, setup, wx, wy, wz, _, gx, gy, gz, priv, grp, obj, karg, _, sig = struct.unpack("<HHHHHHIIIIIQQQQ", raw)
        out |= {"wg": [wx, wy, wz], "grid": [gx, gy, gz], "private": priv, "group": grp, "kernel": mem.name(obj),
                "object": hex(obj), "kernarg": hex(karg), "signal": hex(sig)}
        out["kernarg_bytes"] = mem.read(karg, 64).hex()
    elif kind in (3, 5):
        deps = struct.unpack_from("<5Q", raw, 8)
        out["deps"] = {hex(d): struct.unpack("<q", mem.read(d + 8, 8))[0] for d in deps if d and mem.read(d + 8, 8)}
        out["signal"] = hex(struct.unpack_from("<Q", raw, 56)[0])
    if kind in (2, 3, 5) and out["signal"] != "0x0":
        v = mem.read(int(out["signal"], 16) + 8, 8)
        out["signal_value"] = struct.unpack("<q", v)[0] if v else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pid", type=int)
    ap.add_argument("out", type=Path)
    ap.add_argument("--gap", type=float, default=5)
    ap.add_argument("--pci", help="GPU to capture; default: the only gfx1151")
    ap.add_argument("--umr", type=Path, help="built umr checkout; adds GRBM/CP/SPI status registers")
    beside = Path(sys.executable).with_name("py-spy")  # sudo's PATH usually lacks the env's bin
    ap.add_argument("--py-spy", default=shutil.which("py-spy") or (str(beside) if beside.exists() else None))
    a = ap.parse_args()
    gpu = select(a.pci)
    a.out.mkdir(parents=True, exist_ok=True)
    others = [p.name for p in (KFD / "proc").iterdir() if p.name != str(a.pid)]
    mem, summary = Mem(a.pid), {"pid": a.pid, "gpu": gpu, "other_gpu_processes": others, "snaps": []}
    owned = queue_bases(a.pid)
    side = {"maps.txt": ["cat", f"/proc/{a.pid}/maps"], "dmesg.txt": ["dmesg", "-T"],
            "mqds.txt": ["cat", "/sys/kernel/debug/kfd/mqds"], "rls.txt": ["cat", "/sys/kernel/debug/kfd/rls"],
            "kfd-proc.txt": ["grep", "-r", "", str(KFD / f"proc/{a.pid}")]}
    # the MES log needs amdgpu.mes_log_enable=1; its file then holds the error text instead
    side |= {f"{name}.txt": ["cat", str(DBG / f"amdgpu_{name}")] for name in ("mes_event_log", "fence_info", "vm_info")}
    if a.py_spy:
        side["pyspy.txt"] = [a.py_spy, "dump", "--pid", str(a.pid)]
    procs = [subprocess.Popen(cmd, stdout=open(a.out / name, "wb"), stderr=subprocess.STDOUT) for name, cmd in side.items()]
    for n in (1, 2):
        text, qs = hqds()
        (a.out / f"hqds-{n}.txt").write_text(text)
        live = waves()
        (a.out / f"waves-{n}.json").write_text(json.dumps(live))
        if a.umr:
            umr = [str(a.umr / "build/src/app/umr"), "--database-path", str(a.umr / "database"), "-O", "bits"]
            regs = subprocess.run(umr + [x for r in REGS for x in ("-r", f"*.gfx*.reg{r}")],
                                  capture_output=True, text=True, timeout=30)
            (a.out / f"regs-{n}.txt").write_text(regs.stdout + regs.stderr)
        pcs = collections.Counter(mem.name(w["PC"], code=True) for w in live)
        snap = {"t": time.time(), "waves": len(live), "waves_by_queue": collections.Counter(map(queue_of, live)),
                "pcs": pcs.most_common(12), "queues": {}}
        for name, q in qs:
            if q["ACTIVE"] & 1 and q["VMID"]:
                size = 2 << (q["PQ_CONTROL"] & 63)
                pend = ((q["PQ_WPTR_LO"] - q["PQ_RPTR"]) % size) // 16
                base = (q["PQ_BASE_HI"] << 32 | q["PQ_BASE"]) << 8
                snap["queues"][name] = {"owned": base in owned} | {k: hex(q[k]) for k in ("PQ_RPTR", "PQ_WPTR_LO", "PERSISTENT_STATE", "HQ_STATUS0",
                    "IQ_TIMER", "EOP_RPTR", "EOP_WPTR", "ERROR", "DEQUEUE_REQUEST", "CNTL_STACK_OFFSET", "DOORBELL")} | {"pending": pend}
                if n == 1 and pend and base in owned:  # another process's ring is not in this one's memory
                    slots = size // 16
                    ring = mem.read(base, size * 4)
                    (a.out / f"ring-{name}.bin").write_bytes(ring)
                    head = q["PQ_RPTR"] // 16 % slots
                    snap["queues"][name]["head_slot"] = head
                    snap["queues"][name]["packets"] = {i: packet(mem, ring[(head + i) % slots * 64:][:64]) for i in range(-6, min(pend, 6))}
        summary["snaps"].append(snap)
        if n == 1:
            time.sleep(a.gap)
    for page, (base, table) in mem.elfs.items():
        end = max((v + s for v, s, _ in table), default=0)
        blob = bytearray()
        while len(blob) < min(end + 4096, 64 << 20):
            chunk = mem.read(base + len(blob), 4096)
            if not chunk:
                break
            blob += chunk
        (a.out / f"code-{base:x}.elf").write_bytes(blob)
    for p in procs:
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:  # one blocked log must not lose the rest
            p.kill()
            summary.setdefault("timed_out", []).append(p.args)
    s1, s2 = summary["snaps"]
    w1, w2 = (json.loads((a.out / f"waves-{n}.json").read_text()) for n in (1, 2))
    ours = [{name: {k: v for k, v in q.items() if k not in ("packets", "head_slot")} for name, q in s["queues"].items() if q["owned"]}
            for s in (s1, s2)]
    summary["hqds_identical"] = bool(ours[0]) and ours[0] == ours[1]
    same = lambda *keys: bool(w1) and {w["loc"]: [w[k] for k in keys] for w in w1} == {w["loc"]: [w[k] for k in keys] for w in w2}
    summary["wave_pcs_identical"], summary["waves_identical"] = same("PC"), same("PC", "STATUS", "IB_STS", "TRAPSTS")
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
