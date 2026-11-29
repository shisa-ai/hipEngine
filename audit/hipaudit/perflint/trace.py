"""Bounded ROCprofiler CSV census joined by host ranges and correlation IDs.

Host launch calls and device dispatches are distinct. No timing window guesses,
no summation of overlapping GPU durations as critical-path wall time.
"""
from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path

from .records import observation

METRICS = {
    "hip.kernel_launch_api_calls": "count", "hip.graph_launches": "count",
    "hip.graph_captures": "count", "hip.graph_instantiations": "count",
    "hip.device_sync": "count", "hip.stream_sync": "count", "hip.event_sync": "count",
    "hip.blocking_copies": "count", "hip.allocations": "count", "hip.frees": "count",
    "hip.stream_create": "count", "hip.stream_destroy": "count",
    "hip.event_create": "count", "hip.event_destroy": "count",
    "gpu.actual_dispatches": "count", "memory.allocated_bytes": "bytes",
    **{f"copy.{direction}.{kind}": unit for direction in ("h2d", "d2h", "d2d", "other")
       for kind, unit in (("bytes", "bytes"), ("count", "count"))},
    "native.compute_entries": "count", "build.compilations": "count",
    "build.library_loads": "count", "build.symbol_bindings": "count",
    "memory.dram_bytes": "bytes", "copy.intermediate_roundtrip_bytes": "bytes",
}
API_METRICS = {
    "hipLaunchKernel": "hip.kernel_launch_api_calls", "hipExtLaunchKernel": "hip.kernel_launch_api_calls",
    "hipModuleLaunchKernel": "hip.kernel_launch_api_calls", "hipExtModuleLaunchKernel": "hip.kernel_launch_api_calls",
    "hipLaunchCooperativeKernel": "hip.kernel_launch_api_calls",
    "hipGraphLaunch": "hip.graph_launches", "hipStreamBeginCapture": "hip.graph_captures",
    "hipGraphInstantiate": "hip.graph_instantiations", "hipGraphInstantiateWithFlags": "hip.graph_instantiations",
    "hipDeviceSynchronize": "hip.device_sync", "hipStreamSynchronize": "hip.stream_sync",
    "hipEventSynchronize": "hip.event_sync", "hipMemcpy": "hip.blocking_copies",
    "hipMemcpyDtoH": "hip.blocking_copies", "hipMemcpyHtoD": "hip.blocking_copies",
    "hipMalloc": "hip.allocations", "hipMallocAsync": "hip.allocations",
    "hipFree": "hip.frees", "hipFreeAsync": "hip.frees",
    "hipStreamCreate": "hip.stream_create", "hipStreamCreateWithFlags": "hip.stream_create",
    "hipStreamCreateWithPriority": "hip.stream_create", "hipStreamDestroy": "hip.stream_destroy",
    "hipEventCreate": "hip.event_create", "hipEventCreateWithFlags": "hip.event_create",
    "hipEventDestroy": "hip.event_destroy",
}


def _get(row, *names):
    for name in names:
        if row.get(name) not in (None, ""):
            return row[name]
    return None


def _interval(row):
    start = _get(row, "Start_Timestamp", "start_timestamp")
    end = _get(row, "End_Timestamp", "end_timestamp")
    try:
        a, b = int(start), int(end)
    except (TypeError, ValueError) as exc:
        raise ValueError("trace row missing valid integer timestamps") from exc
    if a < 0 or b < a:
        raise ValueError("trace interval is reversed or negative")
    return a, b


def _identity(row):
    return row.get("Process_Id"), _get(row, "Correlation_Id", "Correlation_ID")


def _inside(row, window):
    a, b = _interval(row); lo, hi = _interval(window)
    for key in ("Process_Id", "Thread_Id"):
        if row.get(key) is not None and window.get(key) is not None and row[key] != window[key]:
            return False
    return lo <= a and b <= hi


def collect_trace(directory: Path, marker: str, *, max_rows=2_000_000):
    """Read existing CSVs; absent collector files remain unknown, even if enabled.

    ROCprofiler omits empty domains on some versions. An absent file cannot prove
    zero. Correlation IDs own async dispatch/copy attribution, never wall overlap.
    """
    domains = {name: [] for name in ("marker", "api", "kernel", "copy", "allocation")}
    files = []
    row_count = 0
    for path in sorted(Path(directory).rglob("*.csv")):
        name = path.name
        domain = ("marker" if "marker" in name else "api" if "hip_api" in name else
                  "kernel" if "kernel_trace" in name else "copy" if "memory_copy" in name else
                  "allocation" if "memory_allocation" in name else None)
        if domain is None:
            continue
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                row_count += 1
                if row_count > max_rows:
                    raise ValueError(f"trace exceeds bounded row limit {max_rows}")
                _interval(row)
                # ROCprofiler 1.3.5 omits PID from device CSVs; the output filename
                # is process-scoped. Never join IDs from different processes.
                pid = re.match(r"^(\d+)_", name)
                if pid is not None:
                    row.setdefault("Process_Id", pid.group(1))
                domains[domain].append(row)
        files.append({"path": str(path), "domain": domain})
    present = {x["domain"] for x in files}
    copy_has_sizes = any(_get(r, "Size", "Bytes", "Size_Bytes") is not None for r in domains["copy"])
    windows = [row for row in domains["marker"] if row.get("Function") == marker]
    for i, win in enumerate(windows):
        a, b = _interval(win)
        for other in windows[:i]:
            c, d = _interval(other)
            if max(a, c) < min(b, d) and win.get("Process_Id") == other.get("Process_Id") and win.get("Thread_Id") == other.get("Thread_Id"):
                raise ValueError("overlapping measured windows would double-count work")
    if not windows:
        return {"status": "unavailable", "reason": f"no exact marker {marker!r}", "files": files,
                "windows": [], "kernels": [], "observations": [
                    observation(k, None, u, coverage="unavailable", region=marker) for k, u in METRICS.items()]}
    apis = [r for r in domains["api"] if any(_inside(r, w) for w in windows)]
    correlations = {_identity(r) for r in apis if _identity(r)[1] is not None}
    def attributed(row):
        key = _identity(row)
        return key[1] is not None and key in correlations
    kernels = [r for r in domains["kernel"] if attributed(r)]
    copies = [r for r in domains["copy"] if attributed(r)]
    allocations = [r for r in domains["allocation"] if attributed(r)]
    values = {k: None for k in METRICS}
    if "api" in present:
        for metric in set(API_METRICS.values()): values[metric] = 0
        for row in apis:
            metric = API_METRICS.get(row.get("Function"))
            if metric: values[metric] += 1
    if "api" in present and "kernel" in present:
        values["gpu.actual_dispatches"] = len(kernels)
    if "api" in present and "copy" in present:
        for direction in ("h2d", "d2h", "d2d", "other"):
            values[f"copy.{direction}.count"] = 0
            values[f"copy.{direction}.bytes"] = 0 if copy_has_sizes else None
        # Small HIP copies may execute as kernels rather than COPY activities.
        # With unmatched copy APIs we cannot assign direction or prove zero bytes.
        unmatched_copy_api = any("Memcpy" in r.get("Function", "") and
                                 not any(_identity(c) == _identity(r) for c in copies) for r in apis)
        if unmatched_copy_api:
            for direction in ("h2d", "d2h", "d2d", "other"):
                values[f"copy.{direction}.bytes"] = None
        for row in copies:
            name = str(_get(row, "Direction", "Kind", "Function") or "").lower()
            direction = next((short for long, short in (("host_to_device", "h2d"), ("device_to_host", "d2h"), ("device_to_device", "d2d")) if long in name), "other")
            values[f"copy.{direction}.count"] += 1
            size = _get(row, "Size", "Bytes", "Size_Bytes")
            key = f"copy.{direction}.bytes"
            if size is None:
                values[key] = None
            elif values[key] is not None:
                parsed = int(size)
                if parsed < 0: raise ValueError("negative copy size")
                values[key] += parsed
    if "api" in present and "allocation" in present:
        sizes = [_get(r, "Allocation_Size", "Size", "Size_Bytes") for r in allocations
                 if "FREE" not in str(_get(r, "Operation", "Function", "Kind")).upper()]
        if all(s is not None for s in sizes):
            values["memory.allocated_bytes"] = sum(int(s) for s in sizes)
    # Optional buffer-role ranges are supplied only by explicit diagnostic
    # workloads. A label alone proves nothing: require actual HIP copy calls in
    # its process/thread range, then report declared bytes, not DRAM traffic.
    tagged = []
    for tag in domains["marker"]:
        match = re.fullmatch(r"perflint\.copy:(intermediate|required_output):(\d+)", tag.get("Function", ""))
        if not match or not any(_inside(tag, w) for w in windows):
            continue
        calls = [r for r in apis if _inside(r, tag) and r.get("Function") == "hipMemcpy"]
        role, size = match.group(1), int(match.group(2))
        directions = [str(_get(c, "Direction", "Kind", "Function") or "").lower()
                      for c in copies if any(_identity(c) == _identity(call) for call in calls)]
        have_d2h = any("device_to_host" in d for d in directions)
        have_h2d = any("host_to_device" in d for d in directions)
        if len(calls) == (2 if role == "intermediate" else 1) and have_d2h and (role != "intermediate" or have_h2d):
            tagged.append({"role": role, "bytes": size, "process_id": tag.get("Process_Id"),
                           "correlations": [r.get("Correlation_Id") for r in calls]})
    intermediate = [t for t in tagged if t["role"] == "intermediate"]
    if intermediate:
        values["copy.intermediate_roundtrip_bytes"] = sum(t["bytes"] * 2 for t in intermediate)
    counts = Counter(r["Kernel_Name"] for r in kernels)
    geometry_fields = tuple(f"{kind}_Size_{axis}" for kind in ("Grid", "Workgroup") for axis in "XYZ")
    geometries, durations = {}, Counter()
    for row in kernels:
        start, end = _interval(row)
        durations[row['Kernel_Name']] += end - start
        geometry = tuple(int(row[key]) if row.get(key) not in (None, "") else None for key in geometry_fields)
        if any(v is not None and v <= 0 for v in geometry):
            raise ValueError("nonpositive traced launch geometry")
        geometries.setdefault(row["Kernel_Name"], set()).add(geometry)
    observations = [observation(k, v, METRICS[k], coverage="partial" if v is not None else "unavailable", region=marker)
                    for k, v in values.items()]
    if intermediate:
        item = next(o for o in observations if o["metric"] == "copy.intermediate_roundtrip_bytes")
        item.update(method="declared_buffer_bytes+traced_copy_calls", role="intermediate", correlation=intermediate)
    return {"status": "partial", "reason": "HIP API correlation coverage; uncorrelated activity excluded; buffer roles only from explicit diagnostic tags",
            "files": files, "windows": windows, "tagged_copies": tagged, "host_api_calls": len(apis),
            "uncorrelated_dispatches": sum(_identity(r)[1] is None for r in domains["kernel"]),
            "kernel_timing_scope": "Summed correlated device activity; overlaps count repeatedly, not wall time or critical-path attribution.",
            "kernels": [{"name": k, "dispatches": v, "summed_duration_ns": durations[k],
                         "launch_geometries": [dict(zip(geometry_fields, g)) for g in sorted(geometries[k], key=repr)]}
                        for k, v in sorted(counts.items())],
            "observations": observations}
