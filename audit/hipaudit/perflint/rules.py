"""Versioned advisory rules. Observed cost is not proof of avoidability."""
from __future__ import annotations

CATALOG = {
    "PERF001": {"name": "independent-axis-parallelism", "requires": ["native_source", "loop_extent", "index_use"],
                "next_action": "Inspect actual launch geometry and dependencies before distributing independent work; confirm with the affected route.",
                "exceptions": ["tiny control work", "true dependencies", "small-shape crossover"]},
    "PERF002": {"name": "single-lane-reduction", "requires": ["native_source", "lane_guard", "loop_extent"],
                "next_action": "Check cooperative reduction against the existing numerical contract; source alone does not permit reassociation.",
                "exceptions": ["tiny serial finalization", "ordered arithmetic contract", "measured resource tradeoff"]},
    "PERF003": {"name": "serial-row-submission", "requires": ["native.compute_entries", "batch_width"],
                "next_action": "Compare native batch submission at the same grouping; check ragged groups and chunk limits.",
                "exceptions": ["ragged groups", "memory-limited chunks", "measured small-shape crossover"]},
    "PERF004": {"name": "intermediate-host-roundtrip", "requires": ["copy.intermediate_roundtrip_bytes"],
                "next_action": "Keep the tagged intermediate on device using the existing operation owner.",
                "exceptions": ["required output", "explicit CPU reference", "diagnostics", "control metadata"]},
    "PERF005": {"name": "fine-grained-native-boundary", "requires": ["native.compute_entries"],
                "next_action": "Measure coarse native submission versus repeated Python compute calls.",
                "exceptions": ["cheap control plane", "publication"]},
    "PERF006": {"name": "warm-resource-setup", "requires": ["hip.allocations", "build.compilations", "build.library_loads"],
                "next_action": "Check whether same-shape warm work can reuse existing workspace or loaded handles.",
                "exceptions": ["first shape use", "pool growth", "recovery", "resource limits"]},
    "PERF007": {"name": "host-synchronization", "requires": ["hip.device_sync", "hip.stream_sync", "hip.event_sync"],
                "next_action": "Attribute waits to readiness/ownership dependencies before removing synchronization.",
                "exceptions": ["required output readiness", "ownership", "error recovery", "profiling"]},
    "PERF008": {"name": "shared-operand-reuse", "requires": ["logical_weight_bytes", "row_tile"],
                "next_action": "Compare logical shared-weight reads at matching shape and reuse scope; do not equate these with DRAM bytes.",
                "exceptions": ["cache reuse", "memory-limited groups", "measured small-shape crossover"]},
    "PERF009": {"name": "intermediate-materialization", "requires": ["intermediate_bytes", "intermediate_consumers"],
                "next_action": "Compare single-consumer fusion against its resource and numerical contracts.",
                "exceptions": ["multiple consumers", "profitable resource tradeoff", "reusable cache"]},
    "PERF010": {"name": "repeated-invariant-packing", "requires": ["packing.executions", "invariant_generation_identity"],
                "next_action": "Inspect repeated packing of the same tagged invariant generation; compare caching against memory and invalidation costs.",
                "exceptions": ["new input or shape", "invalidation", "deliberate memory tradeoff", "diagnostics"]},
    "PERF016": {"name": "kv-append-relocation", "requires": ["appended_positions", "relocated_positions"],
                "next_action": "Separate append writes from cache relocation; keep necessary attention reads outside this scope.",
                "exceptions": ["compaction", "page growth", "required relocation"]},
    "PERF018": {"name": "prefill-submission-scaling", "requires": ["input_positions", "dispatches", "prefill_length"],
                "next_action": "Inspect per-token versus bulk prefill submission at matching tiling and routing; proportional dispatches alone do not prove a defect.",
                "exceptions": ["shape-specific tiling", "chunked prefill", "expert grouping"]},
    "PERF011": {"name": "duplicate-compute-body", "requires": ["same_module_signature_and_body"],
                "next_action": "Check whether the identical compute bodies can share the existing owner; verify contracts and callers before consolidation.",
                "exceptions": ["distinct semantic contracts", "decorated specialization", "reference implementation"]},
    "PERF012": {"name": "target-cost-engagement", "requires": ["correlated_kernel_activity", "target_symbol"],
                "next_action": "Verify the target symbol and actual route, then profile dependencies before estimating end-to-end benefit.",
                "exceptions": ["future scaling objective", "host-side target", "uncorrelated activity"]},
    "PERF013": {"name": "compiled-resource-change", "requires": ["code_object_sha256", "arch", "kernel_resources"],
                "next_action": "Inspect the same kernel binary and launch shape; measure resource tradeoffs before tuning ISA.",
                "exceptions": ["profitable resource tradeoff", "different algorithm or shape", "unsupported resource model"]},
    "PERF017": {"name": "duplicate-residency", "requires": ["owner_generation", "required_bytes", "resident_bytes", "residency_role"],
                "next_action": "Inspect allocation identities and overlapping lifetimes for the same immutable owner; account for intentional replicas before sharing storage.",
                "exceptions": ["staging", "sharding", "request-local state", "unknown ownership"]},
    "PERF019": {"name": "scratch-clear-amplification", "requires": ["memory.cleared_bytes", "required_clear_bytes", "buffer_update_identity"],
                "next_action": "Verify the tagged scratch lifetime and required clear extent before narrowing writes; do not remove security or initialization clears.",
                "exceptions": ["security clear", "required initialization", "unknown scratch lifetime"]},
    "PERF020": {"name": "host-selection-readback", "requires": ["host_selection", "named_array_device_readback"],
                "next_action": "Trace tensor size/role and verify sampling or routing semantics before comparing an existing device implementation.",
                "exceptions": ["CPU reference", "required host result", "small control metadata", "diagnostics"]},
    "PERF021": {"name": "resource-lifetime-growth", "requires": ["repeated_create_use_close", "tracked_live_bytes"],
                "next_action": "Inspect resource ownership after close; distinguish per-cycle leaks from intentional process-lifetime caches.",
                "exceptions": ["one-time cache growth", "explicit longer resource lifetime", "untracked native resources"]},
    "PERF022": {"name": "warm-graph-setup", "requires": ["hip.graph_captures", "hip.graph_instantiations"],
                "next_action": "Check whether warmed graph setup repeats an existing bucket; distinguish new shapes and recovery before reusing graphs.",
                "exceptions": ["new graph bucket", "pool growth", "recovery", "explicit diagnostics"]},
    "PERF023": {"name": "architecture-literal-branch", "requires": ["source_architecture_comparison"],
                "next_action": "Check whether this architecture branch belongs in the existing backend capability or registry owner; inspect semantics before changing it.",
                "exceptions": ["backend implementation", "architecture diagnostics", "explicit unsupported capability"]},
    "PERF024": {"name": "superlinear-relocation", "requires": ["kv.relocation_bytes", "context_length", "fixed_append_work"],
                "next_action": "Inspect attributed KV relocation at fixed appended work; distinguish necessary compaction and changed storage policy before proposing a repair.",
                "exceptions": ["required compaction", "changed storage policy", "attention reads"]},
    "PERF025": {"name": "requested-route-not-exercised", "requires": ["enabled_sampler_arm", "matching_route_counter"],
                "next_action": "Inspect public request options and resolved sampler using the existing service proof; a missing counter is not an unreachable kernel.",
                "exceptions": ["disabled arm", "missing telemetry", "different measurement window"]},
    "PERF026": {"name": "invalid-performance-evidence", "requires": ["independent_profile_evaluation", "work_accounting"],
                "next_action": "Inspect raw numerical and ownership failures with the existing evaluator; do not retain invalid results as measured wins.",
                "exceptions": ["explicit non-equivalent diagnostic", "unbound evidence describes a different run"]},
    "PERF027": {"name": "test-impact-omitted", "requires": ["changed_paths", "test_dependencies", "selected_tests"],
                "next_action": "Include the owning test modules and affected phase, or resolve the documented dependency gap before claiming a win.",
                "exceptions": ["separately validated targeted node coverage"]},
    "PERF028": {"name": "scoring-change-review", "requires": ["changed_test_or_evaluator_paths"],
                "next_action": "Review evaluator/test changes separately; use the compatible baseline scorer for candidate comparisons.",
                "exceptions": ["separately reviewed evaluator improvement", "added coverage without weakened checks"]},
    "PERF029": {"name": "ordered-unused-recomputation", "requires": ["operation_dependencies", "value_generations", "side_effect_contract"],
                "next_action": "Verify unused outputs, pure-operation equivalence and ordering evidence before removing duplicate work; measure the actual critical path separately.",
                "exceptions": ["required consumer", "side effects", "different input generation", "unknown dependency"]},
    "PERF030": {"name": "repeated-failed-experiment", "requires": ["experiment_identity", "distinct_failed_runs"],
                "next_action": "Inspect prior failure evidence or change the hypothesis; reruns remain allowed, especially after material changes.",
                "exceptions": ["changed experiment identity", "missing identity", "intentional replication"]},
    "PERF015": {"name": "comparable-baseline-missing", "requires": ["compatible_parent"],
                "next_action": "Supply the strongest applicable parent/current-best run with matching workload and profile; label research-only comparisons separately.",
                "exceptions": ["explicit research comparison", "no improvement claim"]},
    "PERF014": {"name": "actual-route-evidence", "requires": ["route_observed"],
                "next_action": "Capture the affected phase through the public entry point and inspect native execution.",
                "exceptions": ["explicitly labeled microbenchmark"]},
}


def finding(rule, message, evidence, *, confidence="strong", kind="opportunity", location=None):
    return {"rule_id": rule, "version": 1, "kind": kind, "confidence": confidence,
            "severity": "warning", "message": message, "evidence": evidence,
            "location": location, "next_action": CATALOG[rule]["next_action"], "disposition": "investigate"}


def evaluate(run):
    from .records import measurement_validity, validate_run
    validate_run(run)
    findings = []
    if measurement_validity(run) == "invalid":
        findings.append(finding("PERF026", "Capture records invalid work, failed correctness or changing source; not a measured win.",
                                {key: run.get(key) for key in ("work_valid", "correctness", "source_changed_during_capture")},
                                kind="measurement_issue"))
    if not run["scenario"].get("route_observed"):
        findings.append(finding("PERF014", "Requested route has no observed execution evidence.", [], kind="measurement_issue"))
    for obs in run["observations"]:
        value, name = obs["value"], obs["metric"]
        if value is None or value <= 0 or obs["region"].startswith("warmup"):
            continue
        if obs.get("role") in {"required_output", "diagnostics", "cpu_reference", "control_metadata", "pool_growth", "recovery"}:
            continue
        if name == "copy.intermediate_roundtrip_bytes" and obs.get("role") == "intermediate" and obs.get("correlation"):
            confidence = "strong" if obs["method"] == "declared_buffer_bytes+traced_copy_calls" else "proven"
            findings.append(finding("PERF004", f"Tagged intermediate round trip: {value} bytes.", [obs], confidence=confidence))
        elif name == "owner.serial_row_submissions" and run["scenario"]["shape"].get("batch_width", 1) > 1:
            findings.append(finding("PERF003", "Owner records separate one-row executions within each logical batch step.", [obs]))
        elif name in {"hip.allocations", "build.compilations", "build.library_loads", "build.symbol_bindings",
                       "build.compiler_process_attempts", "build.library_load_attempts"}:
            findings.append(finding("PERF006", f"Measured-region {name}: {value}; verify invariant setup versus necessary growth.", [obs]))
        elif (name == "packing.executions" and value > 1
              and obs.get("role") == "invariant" and obs.get("correlation")):
            findings.append(finding("PERF010", "Repeated packing of a tagged invariant generation; verify reuse is worthwhile.", [obs]))
        elif (name == "memory.cleared_bytes" and obs["unit"] == "bytes"
              and obs.get("role") == "discardable_scratch" and obs.get("correlation")
              and type(obs.get("required_clear_bytes")) is int
              and 0 <= obs["required_clear_bytes"] < value):
            findings.append(finding("PERF019", "Tagged scratch clear exceeds its declared required extent; verify lifetime and touched range.", [obs], confidence="heuristic"))
        elif name in {"hip.graph_captures", "hip.graph_instantiations"}:
            findings.append(finding("PERF022", f"Measured-region {name}: {value}; bucket reuse is not established.", [obs], confidence="heuristic"))
        elif name in {"hip.device_sync", "hip.stream_sync", "hip.event_sync"}:
            findings.append(finding("PERF007", f"Measured-region {name}: {value}; dependency reason not established.", [obs]))
    return findings


def scaling(runs, axis="batch_width", metric="native.compute_entries"):
    from .records import compare_runs, measurement_validity, validate_run
    import copy
    if len(runs) < 2: raise ValueError("scaling needs at least two independently recorded points")
    points, reasons, signatures = [], [], []
    for run in runs:
        validate_run(run)
        width = run["scenario"]["shape"].get(axis)
        if type(width) is not int or width <= 0: raise ValueError(f"positive integer {axis} required")
        obs = [x for x in run["observations"] if x["metric"] == metric]
        count = obs[0]["value"] if len(obs) == 1 else None
        if len(obs) != 1 or count is None:
            reasons.append(f"{run['run_id']}: missing or ambiguous metric")
        else:
            signatures.append(tuple(obs[0][key] for key in ("scope", "region", "unit", "method", "coverage", "collector", "aggregation")))
        if run["source"] != runs[0]["source"]:
            reasons.append("source differs; separate parent/candidate scaling series required")
        if run.get("source_changed_during_capture") is True:
            reasons.append(f"{run['run_id']}: source changed during capture")
        if measurement_validity(run) == "invalid":
            reasons.append(f"{run['run_id']}: invalid work or correctness")
        steps = run["work"].get("logical_steps")
        if not steps: reasons.append(f"{run['run_id']}: logical steps unavailable or zero")
        per_step = count / steps if count is not None and steps else None
        active_rows = run["work"].get("active_rows")
        points.append({"run_id": run["run_id"], "axis": width, "absolute": count, "per_step": per_step,
                       "per_active_row": count / active_rows if count is not None and active_rows else None,
                       "per_useful_token": count / run["work"]["useful_tokens"] if count is not None and run["work"].get("useful_tokens") else None,
                       "per_input_position": count / run["work"]["input_positions"] if count is not None and run["work"].get("input_positions") else None})
        normalized = copy.deepcopy(run)
        normalized["scenario"]["shape"][axis] = runs[0]["scenario"]["shape"][axis]
        normalized["work"] = runs[0]["work"]
        reasons.extend(compare_runs(runs[0], normalized)["reasons"])
    if len(set(signatures)) > 1: reasons.append("observation scope/unit/coverage/method differs")
    points.sort(key=lambda p: p["axis"])
    if len({p["axis"] for p in points}) != len(points): raise ValueError("duplicate scale points")
    baseline = points[0]["per_step"]
    for p in points: p["ratio_to_first"] = p["per_step"] / baseline if not reasons and p["per_step"] is not None and baseline else None
    findings = []
    last = points[-1]
    width_ratio = last["axis"] / points[0]["axis"]
    if not reasons and axis == "batch_width" and metric in {"native.compute_entries", "hip.kernel_launch_api_calls", "gpu.actual_dispatches"} and last["ratio_to_first"] is not None and last["ratio_to_first"] >= width_ratio * .75:
        findings.append(finding("PERF003", "Submissions/dispatches grow with independent rows; this is a scaling lead, not a proven serial defect.", points, confidence="heuristic"))
    if (not reasons and runs[0]["scenario"]["phase"] == "prefill" and axis in {"context_length", "prefill_length"}
            and metric in {"native.compute_entries", "hip.kernel_launch_api_calls", "gpu.actual_dispatches"}
            and last["ratio_to_first"] is not None and last["ratio_to_first"] >= width_ratio * .75):
        findings.append(finding("PERF018", "Prefill submissions/dispatches grow with input length; inspect token loops versus necessary tiles and groups.", points, confidence="heuristic"))
    if (not reasons and axis == 'context_length' and metric == 'kv.relocation_bytes'
            and len(points) >= 3 and all(s[2] == 'bytes' for s in signatures)
            and not any(o.get('role') in {'required_compaction', 'required_relocation', 'storage_policy_change'}
                        for r in runs for o in r['observations'] if o['metric'] == metric)
            and all(r['work'].get('input_positions') and r['work'].get('logical_steps')
                    and r['work']['input_positions'] / r['work']['logical_steps'] ==
                    runs[0]['work']['input_positions'] / runs[0]['work']['logical_steps'] for r in runs)
            and all(p['ratio_to_first'] is not None and
                    p['ratio_to_first'] > (p['axis'] / points[0]['axis']) ** 1.5 for p in points[1:])):
        findings.append(finding('PERF024', 'Attributed KV relocation grows faster than context^1.5 at fixed appended work; inspect avoidable copying versus required compaction. This finite sweep is not an asymptotic proof.',
                                points, confidence='heuristic'))
    return {"schema_version": 1, "axis": axis, "metric": metric, "points": points,
            "comparable": not reasons, "reasons": sorted(set(reasons)), "findings": findings,
            "eligible_for_performance_claim": False,
            "advisory_scale_fraction": .75, "note": "Structural ratios do not certify numerical validity, asymptotic complexity or actual DRAM traffic."}
