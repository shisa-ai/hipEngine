"""Read repeated public create/use/close snapshots without claiming native coverage."""
from __future__ import annotations

from .rules import finding


def lifecycle_report(packet):
    if packet.get("kind") != "perflint_owner_lifecycle" or packet.get("schema_version") != 1:
        raise ValueError("unsupported owner lifecycle capture")
    cycles = packet["cycles"]
    if len(cycles) < 2:
        raise ValueError("lifecycle analysis needs at least two create/use/close cycles")
    keys = ("source", "environment", "model", "quant", "profile", "shape", "entry_point",
            "collector_mode", "decode_tokens", "diagnostic_mutation", "process_id",
            "prompt_token_ids", "prefix_cache", "builds")
    reasons, points = [], []
    for cycle in cycles:
        if any(key not in cycle or cycle[key] != cycles[0].get(key) for key in keys):
            reasons.append("cycle source, environment, workload or collector differs")
        if cycle.get("source_changed_during_capture") is not False or cycle.get("work_valid") is not True:
            reasons.append("cycle lacks stable source or completed work")
        point = {"run_id": cycle["run_id"]}
        for stage in ("memory_before_create", "memory_after_close"):
            memory = cycle.get(stage, {})
            point[stage] = {key: memory.get(key) for key in ("current_allocated_bytes", "active_allocations")}
            if any(type(value) is not int or value < 0 for value in point[stage].values()):
                reasons.append("missing or invalid tracked-memory snapshot")
        points.append(point)
    for previous, current in zip(points, points[1:]):
        if previous["memory_after_close"] != current["memory_before_create"]:
            reasons.append("tracked memory changed between lifecycle cycles")
    growth, allocation_growth, returned, findings = None, None, None, []
    if not reasons:
        before = points[0]["memory_before_create"]
        after = [point["memory_after_close"] for point in points]
        growth = [b["current_allocated_bytes"] - a["current_allocated_bytes"] for a, b in zip(after, after[1:])]
        allocation_growth = [b['active_allocations'] - a['active_allocations'] for a, b in zip(after, after[1:])]
        returned = all(value == before for value in after)
        # One-time process cache growth is not the same as growth every cycle.
        # This advisory needs repeated increases, not a capacity threshold.
        if len(growth) >= 2 and (all(value > 0 for value in growth)
                                 or all(value > 0 for value in allocation_growth)):
            findings.append(finding("PERF021", "Tracked live bytes or allocation count grow after every repeated public-owner close; inspect ownership and intended cache lifetime.", points))
    native = {}
    for kind in ('stream', 'event'):
        snapshots = [cycle.get(stage, {}).get(kind) for cycle in cycles
                     for stage in ('native_handles_before_create', 'native_handles_after_close')]
        valid = not reasons and all(isinstance(s, dict) and all(
            type(s.get(k)) is int and s[k] >= 0
            for k in ('live', 'created', 'destroyed', 'unmatched_destroy')) for s in snapshots)
        valid = valid and all(s['unmatched_destroy'] == 0
                              and s['created'] - s['destroyed'] == s['live'] for s in snapshots)
        valid = valid and all(b[k] >= a[k] for a, b in zip(snapshots, snapshots[1:])
                              for k in ('created', 'destroyed'))
        valid = valid and all(a == b for a, b in zip(snapshots[1:-1:2], snapshots[2::2]))
        after = [s['live'] for s in snapshots[1::2]] if valid else []
        deltas = [b - a for a, b in zip(after, after[1:])] if valid else None
        native[kind] = {'status': 'observed' if valid else 'unknown',
                        'post_close_growth': deltas,
                        'returned': all(value == snapshots[0]['live'] for value in after) if valid else None}
        if valid and len(deltas) >= 2 and all(value > 0 for value in deltas):
            findings.append(finding('PERF021', f'Observed HIP {kind} handles grow after every public-owner close; inspect intended lifetime.', snapshots))
    return {"schema_version": 1, "kind": "perflint_lifecycle_report", "status": "partial" if reasons else "observed",
            "reasons": sorted(set(reasons)), "cycles": points, "post_close_growth_bytes": growth,
            "post_close_growth_allocations": allocation_growth,
            "tracked_memory_returned": returned, "findings": findings,
            "coverage": "hipengine.core.memory malloc and committed VMM accounting only; cumulative peaks are not leaks",
            "native_handles": native,
            "native_scope": "Successful HipRuntime create/destroy calls during explicit capture; not driver-wide ownership",
            "unavailable": [*[kind + 's' for kind, row in native.items() if row['status'] == 'unknown'],
                            "HIP/library-internal allocations", "driver cache", "child processes"],
            "eligible_for_performance_claim": False}
