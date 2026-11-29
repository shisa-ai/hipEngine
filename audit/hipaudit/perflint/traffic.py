"""Operation-local traffic estimates, separate from explicit copies and DRAM.

GGUF storage math belongs to hipengine.quant.gguf; no duplicate quant-size table.
Descriptors are analysis inputs, not a kernel registry or execution admission.
"""
from __future__ import annotations

from .records import validate_run
from .rules import finding

COMMON = {"family", "phase", "operation", "tradeoff", "evidence"}
DENSE = {"rows", "input_features", "output_features", "ggml_type", "activation_bytes", "output_bytes",
         "row_tile", "padded_rows", "intermediate_bytes", "intermediate_consumers", "expert_rows"}
KV = {"appended_positions", "existing_positions", "bytes_per_position", "relocated_positions", "attention_read_bytes"}


def _integer(spec, key, *, minimum=0, default=None):
    value = spec.get(key, default)
    if type(value) is not int or value < minimum:
        raise ValueError(f"{key} must be an integer >= {minimum}")
    return value


def _dense(spec):
    from hipengine.quant.gguf import nbytes_for_shape, quant_layout
    rows = _integer(spec, "rows", minimum=1)
    k, n = (_integer(spec, key, minimum=1) for key in ("input_features", "output_features"))
    a, o = (_integer(spec, key, minimum=1) for key in ("activation_bytes", "output_bytes"))
    qtype = _integer(spec, "ggml_type")
    layout = quant_layout(qtype)
    if k % layout.block_size: raise ValueError("input_features must cover complete GGUF blocks")
    weight = nbytes_for_shape((n, k), qtype)
    groups = [rows]
    if spec["family"] == "selected_experts":
        groups = spec.get("expert_rows")
        if not isinstance(groups, list) or not groups or any(type(v) is not int or v < 0 for v in groups) or not sum(groups):
            raise ValueError("expert_rows requires actual nonnegative per-expert row assignments")
        if any(v > rows for v in groups) or sum(groups) < rows:
            raise ValueError("expert histogram must cover rows without duplicate assignments to one expert")
    elif "expert_rows" in spec:
        raise ValueError("expert_rows only applies to selected_experts")
    selected, assignments = sum(v > 0 for v in groups), sum(groups)
    ideal = {"weight_bytes": selected * weight, "activation_read_bytes": rows * k * a,
             "output_write_bytes": assignments * n * o}
    ideal["total_bytes"] = sum(ideal.values())
    estimate, amplification = None, None
    if spec.get("row_tile") is not None:
        tile = _integer(spec, "row_tile", minimum=1)
        padded = _integer(spec, "padded_rows", minimum=assignments, default=assignments)
        if spec["family"] == "selected_experts" and padded != assignments:
            raise ValueError("selected-expert padding must be represented per group; aggregate padding is ambiguous")
        reads = sum((g + tile - 1) // tile for g in groups) if spec["family"] == "selected_experts" else (padded + tile - 1) // tile
        intermediate = _integer(spec, "intermediate_bytes", default=0)
        consumers = _integer(spec, "intermediate_consumers", minimum=1, default=1)
        estimate = {"weight_bytes": reads * weight, "activation_read_bytes": padded * k * a,
                    "output_write_bytes": padded * n * o,
                    "materialization_bytes": intermediate * (1 + consumers)}
        estimate["total_bytes"] = sum(estimate.values())
        amplification = estimate["weight_bytes"] / ideal["weight_bytes"]
    semantic = {"rows": rows, "input_features": k, "output_features": n, "quant": layout.name,
                "selected_experts": selected if spec["family"] == "selected_experts" else None,
                "expert_row_assignments": assignments if spec["family"] == "selected_experts" else None}
    return semantic, ideal, estimate, amplification


def traffic_report(spec, run=None):
    if not isinstance(spec, dict): raise ValueError("traffic descriptor must be an object")
    family = spec.get("family")
    if family not in {"dense_matmul", "selected_experts", "kv_append", "scratch_clear", "residency"}:
        raise ValueError("unsupported traffic family")
    allowed = COMMON | ({"owner", "required_bytes", "resident_bytes", "role"} if family == "residency" else
                        {"required_clear_bytes", "cleared_bytes", "updates", "role"}
                        if family == "scratch_clear" else KV if family == "kv_append" else DENSE)
    unknown = spec.keys() - allowed
    if unknown: raise ValueError(f"unknown fields: {sorted(unknown)}")
    if spec.get("phase") not in {"decode", "prefill", "verify"}: raise ValueError("explicit phase required")
    tradeoff = spec.get("tradeoff")
    if tradeoff is not None and (not isinstance(tradeoff, dict) or not all(isinstance(tradeoff.get(k), str) and tradeoff[k].strip() for k in ("reason", "evidence"))):
        raise ValueError("tradeoff requires scoped reason and evidence reference")
    findings, excluded, capacity = [], None, None
    if family == "residency":
        owner, role = spec.get("owner"), spec.get("role")
        if not isinstance(owner, str) or not owner.strip():
            raise ValueError("residency requires an owner generation identity")
        if role not in {"shared_immutable", "staging", "sharding", "request_state", "unknown"}:
            raise ValueError("explicit residency role required")
        required = _integer(spec, "required_bytes", minimum=1)
        resident = _integer(spec, "resident_bytes") if spec.get("resident_bytes") is not None else None
        capacity = {"required_bytes": required, "resident_bytes": resident}
        semantic = {"owner": owner, "role": role}
        ideal, estimate, amplification = None, None, None
        if resident is not None and resident > required and role == "shared_immutable" and not tradeoff:
            findings.append(finding("PERF017", "Declared shared immutable residency exceeds one owner's required storage; inspect overlapping lifetimes and replicas.",
                                    [semantic, capacity], confidence="heuristic"))
    elif family == "scratch_clear":
        required = _integer(spec, "required_clear_bytes")
        updates = _integer(spec, "updates", minimum=1)
        role = spec.get("role")
        if role not in {"discardable_scratch", "required_initialization", "security_clear", "unknown"}:
            raise ValueError("explicit scratch lifetime role required")
        semantic = {"required_clear_bytes": required, "updates": updates, "role": role}
        ideal = {"total_bytes": required * updates}
        estimate, amplification = None, None
        if spec.get("cleared_bytes") is not None:
            cleared = _integer(spec, "cleared_bytes", minimum=required)
            estimate = {"total_bytes": cleared * updates}
            if cleared > required and role == "discardable_scratch" and not tradeoff:
                findings.append(finding("PERF019", "Declared scratch clears exceed the required extent; verify lifetime before narrowing writes.",
                                        [semantic, estimate], confidence="heuristic"))
    elif family == "kv_append":
        new = _integer(spec, "appended_positions", minimum=1)
        old = _integer(spec, "existing_positions")
        width = _integer(spec, "bytes_per_position", minimum=1)
        semantic = {"appended_positions": new, "existing_positions": old, "bytes_per_position": width}
        ideal = {"append_bytes": new * width, "total_bytes": new * width}
        estimate = None
        if spec.get("relocated_positions") is not None:
            moved = _integer(spec, "relocated_positions")
            estimate = {"append_bytes": new * width, "relocation_bytes": 2 * moved * width,
                        "total_bytes": (new + 2 * moved) * width}
            if moved and not tradeoff:
                findings.append(finding("PERF016", "KV append estimate includes existing-position read/write relocation; inspect append-only ownership.", [estimate], confidence="heuristic"))
        amplification = None
        excluded = spec.get("attention_read_bytes")
        if excluded is not None: _integer(spec, "attention_read_bytes")
    else:
        semantic, ideal, estimate, amplification = _dense(spec)
        if amplification is not None and amplification > 1 and not tradeoff:
            findings.append(finding("PERF008", "Declared row tiling rereads shared weights; compare native grouping under matching capacity constraints.", [estimate, ideal], confidence="heuristic"))
        if estimate and estimate["materialization_bytes"] and spec.get("intermediate_consumers", 1) == 1 and not tradeoff:
            findings.append(finding("PERF009", "Single-consumer intermediate adds logical write/read traffic; assess fusion and resource tradeoffs.", [estimate], confidence="heuristic"))
    observed = {"explicit_copy_bytes": None, "dram_bytes": None, "scope": "unavailable", "run_id": None}
    if run is not None:
        validate_run(run)
        if run["scenario"]["phase"] != spec["phase"]: raise ValueError("traffic and observed phase differ")
        # A phase-wide observation is not an operation-local measurement. Keep it
        # alongside the estimate, never divide unrelated windows into a ratio.
        metrics = {}
        for obs in run["observations"]:
            if obs["metric"] in metrics:
                raise ValueError("phase traffic requires one observation scope per metric")
            metrics[obs["metric"]] = obs
        copies = [metrics.get(f"copy.{d}.bytes") for d in ("h2d", "d2h", "d2d", "other")]
        observed.update(run_id=run["run_id"], scope="whole_phase_not_operation", phase=spec["phase"],
                        explicit_copy_bytes=sum(o["value"] for o in copies) if all(o and o["value"] is not None for o in copies) else None,
                        dram_bytes=metrics.get("memory.dram_bytes", {}).get("value"))
        observed["evidence"] = [o for o in copies if o] + ([metrics["memory.dram_bytes"]] if "memory.dram_bytes" in metrics else [])
    return {"schema_version": 1, "kind": "perflint_traffic", "status": "partial", "method": "estimated_from_descriptor", "descriptor": spec,
            "residency_capacity": capacity,
            "semantic_work": semantic, "ideal_logical": ideal, "implementation_estimate": estimate,
            "weight_amplification": amplification, "excluded_attention_read_bytes": excluded,
            "observed": observed, "findings": findings,
            "assumptions": ["Logical bytes, not measured DRAM; no cache residency or hit rate inferred.",
                "Ideal reads each selected weight once at operation scope; GGUF bytes include block metadata.",
                "Implementation weight reads follow declared row tiles; activation reuse across output tiles is optimistic.",
                "KV relocation counts read plus write; required attention reads are outside append scope."]}
