"""Read-only built-code inspection; no compilation, library load or GPU access.

Reuse the defensive ELF/MessagePack readers and the existing gfx11 register
model. Raw metadata is necessary here: the launch ABI parser defaults absent
resource fields to zero, which would erase analysis coverage gaps.
"""
from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

from hipengine.core.pm4.elf import extract_elf_section, parse_elf_sections, select_amdgpu_code_object
from hipengine.core.pm4.errors import Pm4InspectionError
from hipengine.core.pm4.metadata import _metadata_notes, _parse_msgpack
from scripts.gguf_prefill_kernel_resources import derived_occupancy
from .rules import finding

FIELDS = ("vgpr_count", "sgpr_count", "vgpr_spill_count", "sgpr_spill_count",
          "group_segment_fixed_size", "private_segment_fixed_size", "wavefront_size",
          "max_flat_workgroup_size", "workgroup_processor_mode")
MAX_BINARY = 256 << 20
MAX_DISASSEMBLY = 64 << 20


def parse_isa(text):
    """LLVM AMDGPU objdump mnemonic census, not dynamic instruction counts."""
    kernels, current = {}, None
    for line in text.splitlines():
        label = re.match(r"^[0-9a-fA-F]+ <([^>]+)>:$", line.strip())
        if label:
            current = kernels.setdefault(label.group(1), Counter())
            continue
        instruction = re.match(r"^\s+([a-z][a-z0-9_]+)(?:\s|$)", line)
        if current is None or not instruction or "//" not in line:
            continue
        op = instruction.group(1)
        current["instruction_count"] += 1
        for category, match in {
            "barrier": "barrier" in op, "wait": "wait" in op,
            "scalar_load": op.startswith("s_load"),
            "vector_load": op.startswith(("global_load", "buffer_load", "flat_load")),
            "wmma": "wmma" in op, "dot": "dot" in op,
            "branch": "branch" in op, "scratch": op.startswith("scratch_"),
        }.items():
            current[category] += int(match)
    return {k: dict(v) for k, v in kernels.items() if v.get("instruction_count")}


def _disassemble(image, tool):
    with tempfile.TemporaryDirectory(prefix="perflint-isa-") as temp:
        code = Path(temp) / "kernel.hsaco"; code.write_bytes(image)
        output = Path(temp) / "isa.txt"
        with output.open("wb") as stream:
            completed = subprocess.run([str(tool), "-d", "--no-show-raw-insn", str(code)],
                                       stdout=stream, stderr=subprocess.PIPE, timeout=30)
        if completed.returncode:
            raise ValueError(completed.stderr.decode(errors="replace")[:2000] or "disassembler failed")
        if output.stat().st_size > MAX_DISASSEMBLY:
            raise ValueError("disassembly exceeds bounded output size")
        text = output.read_text()
        version = subprocess.run([str(tool), "--version"], capture_output=True, text=True, timeout=5)
        return parse_isa(text), {"tool": str(tool), "version": version.stdout.splitlines()[:2],
                                "output_sha256": hashlib.sha256(text.encode()).hexdigest()}


def inspect_binary(path, arch, *, objdump=None, name_filter=None):
    path = Path(path)
    if path.stat().st_size > MAX_BINARY:
        raise ValueError("binary exceeds bounded input size")
    data = path.read_bytes()
    identity = hashlib.sha256(data).hexdigest()
    target = None
    try:
        if data.startswith(b"__CLANG_OFFLOAD_BUNDLE__"):
            selected = select_amdgpu_code_object(data, arch)
            image, target = selected.image, selected.target_id
        elif any(s.name == ".hip_fatbin" for s in parse_elf_sections(data)):
            selected = select_amdgpu_code_object(extract_elf_section(data, ".hip_fatbin"), arch)
            image, target = selected.image, selected.target_id
        else:
            image = data
        roots = [_parse_msgpack(n) for n in _metadata_notes(image)]
    except Pm4InspectionError as exc:
        raise ValueError(str(exc)) from exc
    entries, versions = [], []
    for root in roots:
        if not isinstance(root, dict) or not isinstance(root.get("amdhsa.kernels"), list):
            raise ValueError("unsupported AMDGPU metadata root")
        actual = root.get("amdhsa.target")
        if actual is not None and (not isinstance(actual, str) or actual.rsplit("--", 1)[-1].split(":")[0] != arch):
            raise ValueError(f"metadata architecture {actual!r} does not match {arch!r}")
        target = actual or target
        entries.extend(root["amdhsa.kernels"])
        versions.append(root.get("amdhsa.version"))
    if target is None:
        raise ValueError("code-object architecture is unavailable; refusing to assume requested architecture")
    isa, tools, unavailable = {}, None, []
    if objdump is not None:
        try:
            isa, tools = _disassemble(image, objdump)
            if not isa: unavailable.append("disassembler returned no supported instruction rows")
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            unavailable.append(f"ISA unavailable: {exc}")
    rows, names = [], set()
    for entry in entries:
        if not isinstance(entry, dict): raise ValueError("kernel metadata must be a map")
        name = entry.get(".name")
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("missing or duplicate kernel name")
        names.add(name)
        if name_filter and name_filter not in name: continue
        row = {"kernel": name, "symbol": entry.get(".symbol")}
        for field in FIELDS:
            value = entry.get("." + field)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"invalid resource {field} for {name}")
            row[field] = value
        row.update(register_limit=None, measured_occupancy=None, useful_lanes=None, isa=isa.get(name))
        if arch in {"gfx1100", "gfx1151"} and row["wavefront_size"] == 32 and row["vgpr_count"] is not None and row["group_segment_fixed_size"] is not None:
            row["register_limit"] = derived_occupancy(row["vgpr_count"], row["group_segment_fixed_size"], 1, arch=arch)
        rows.append(row)
    if not rows: raise ValueError("no matching kernel metadata")
    return {"schema_version": 1, "kind": "perflint_resources", "status": "partial" if unavailable else "observed",
            "input": str(path), "input_sha256": identity, "code_object_sha256": hashlib.sha256(image).hexdigest(),
            "arch": arch, "target": target, "metadata_versions": versions, "tool": tools,
            "kernels": sorted(rows, key=lambda r: r["kernel"]), "unavailable": unavailable,
            "route_evidence": None, "findings": [],
            "notes": ["Static resources and ISA do not establish cost, useful lanes or observed occupancy.",
                      "Register model is an upper bound only; CU/WGP mode and LDS residency are not inferred.",
                      "No actual route is implied by a binary or symbol name."]}


def bind_route(report, capture, run):
    """Join retained build hashes and phase symbols; not a kernel-address proof."""
    if capture.get("kind") != "perflint_owner_capture" or run.get("run_id") != f"{capture.get('run_id')}:{run.get('scenario', {}).get('phase')}":
        raise ValueError("capture and phase report identities do not match")
    if run.get("builds") != capture.get("builds"):
        raise ValueError("phase report build manifest differs from capture")
    matches = [b for b in capture["builds"] if report["input_sha256"] in b.get("output_sha256", {}).values()]
    if not matches:
        raise ValueError("binary hash is absent from capture's loaded builds")
    if any(b.get("target_arch") != report["arch"] for b in matches):
        raise ValueError("capture build architecture mismatch")
    if not run["scenario"].get("route_observed"):
        raise ValueError("phase has no observed route")
    demangler = shutil.which("c++filt")
    names = [k["kernel"] for k in report["kernels"]]
    if demangler:
        result = subprocess.run([demangler], input="\n".join(names) + "\n", text=True,
                                capture_output=True, check=True, timeout=5)
        demangled = result.stdout.splitlines()
    else:
        demangled = names
    observed = {k["name"]: k for k in run["trace"]["kernels"]}
    for kernel, name in zip(report["kernels"], demangled):
        kernel["trace_symbol"] = name
        record = observed.get(name, {})
        kernel["observed_dispatches"] = record.get("dispatches")
        kernel["launch_geometries"] = record.get("launch_geometries")
    report["route_evidence"] = {"capture_run_id": capture["run_id"], "phase_run_id": run["run_id"],
        "route": run["scenario"]["route"], "phase": run["scenario"]["phase"],
        "loaded_binary_sha256": report["input_sha256"], "method": "loaded_binary_hash+phase_symbol_match",
        "limitation": "Trace has no code-object address; symbol collisions cannot be excluded.",
        "correctness": run["correctness"]}
    return report


def resource_delta(base, candidate):
    reasons = []
    for key in ("arch", "target", "metadata_versions"):
        if base.get(key) != candidate.get(key): reasons.append(f"different {key}")
    before = {k["kernel"]: k for k in base["kernels"]}
    after = {k["kernel"]: k for k in candidate["kernels"]}
    deltas, findings = [], []
    for name in sorted(before.keys() & after.keys()):
        if any(before[name][f] != after[name][f] for f in ("wavefront_size", "workgroup_processor_mode")):
            reasons.append(f"different wave/workgroup mode: {name}")
    for name in sorted(before.keys() & after.keys()):
        a, b = before[name], after[name]
        for field in FIELDS:
            x, y = a[field], b[field]
            reason = "incompatible metadata" if reasons else "field unavailable" if x is None or y is None else None
            delta = y - x if reason is None else None
            deltas.append({"metric": f"{name}.{field}", "base": x, "candidate": y, "delta": delta, "reason": reason})
            if delta is not None and delta > 0 and field in {"private_segment_fixed_size", "vgpr_spill_count", "sgpr_spill_count"}:
                findings.append(finding("PERF013", f"{name}: {field} increased by {delta}; inspect spills, not proof of a slowdown.", [deltas[-1]], confidence="strong"))
    return {"schema_version": 1, "kind": "perflint_resource_comparison", "status": "observed",
            "base": base, "candidate": candidate, "comparable": not reasons,
            "reasons": reasons, "deltas": deltas, "findings": findings,
            "added_kernels": sorted(after.keys() - before.keys()), "removed_kernels": sorted(before.keys() - after.keys())}
