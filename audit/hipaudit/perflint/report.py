"""Join retained public-owner captures with independently collected traces."""
from __future__ import annotations

import copy
import hashlib
import json

from .records import observation, validate_run
from .rules import evaluate
from .trace import collect_trace


def workload_identity(capture):
    """Exact workload digest, not a correctness verdict or runtime admission key."""
    prompt = capture.get('prompt_token_ids')
    outputs = [s.get('generated_token_ids') for s in capture.get('samples', [])]
    if (not prompt or not outputs or any(o is None for o in outputs)
            or capture.get('decode_tokens') is None or capture.get('prefix_cache') is None):
        return None
    def digest(value):
        return hashlib.sha256(json.dumps(value, separators=(',', ':'), sort_keys=True).encode()).hexdigest()
    return {'prompt_sha256': digest(prompt), 'outputs_sha256': digest(outputs),
            'decode_tokens': capture['decode_tokens'], 'repetitions': len(outputs),
            'prefix_cache': capture['prefix_cache']}


def bind_quality_capture(run, capture):
    """Compare provenance only; matching diagnostics do not certify a full gate."""
    expected = {
        'source': capture.get('source'), 'builds': capture.get('builds'),
        'environment': capture.get('environment'),
        'variant_manifest': capture.get('variant_manifest'),
        'workload_identity': workload_identity(capture),
    }
    reasons = []
    for key, value in expected.items():
        if not value or run.get(key) != value:
            reasons.append(f'{key} differs or is unavailable')
    scenario = run.get('scenario', {})
    for key, value in {
        'model': capture.get('model', {}).get('fingerprint'), 'quant': capture.get('quant'),
        'profile': capture.get('profile'), 'shape': capture.get('shape'),
        'entry_point': capture.get('entry_point'),
        'diagnostic_mutation': capture.get('diagnostic_mutation'),
    }.items():
        if value is None or scenario.get(key) != value:
            reasons.append(f'{key} differs or is unavailable')
    if capture.get('collector_mode') != 'quality':
        reasons.append('not a diagnostic quality capture')
    if capture.get('source_changed_during_capture') is not False or run.get('source_changed_during_capture') is not False:
        reasons.append('stable source not established')
    return {'status': 'unknown' if reasons else 'observed', 'reasons': reasons,
            'full_profile_contract': 'unknown', 'eligible_for_performance_claim': False,
            'scope': 'matching diagnostic workload and provenance, not complete profile validation'}


def assemble(capture, trace_dir, phase):
    if capture.get("kind") != "perflint_owner_capture":
        raise ValueError("expected perflint_owner_capture")
    if capture.get("collector_mode") == "quality":
        raise ValueError("quality readbacks cannot be used as a timing census")
    if capture.get("collector_mode") == "disabled":
        raise ValueError("disabled collector capture has no phase work; use an owner/trace capture")
    if phase not in {"prefill", "decode"}: raise ValueError("phase must be prefill or decode")
    marker = f"perflint.{phase}"
    trace = collect_trace(trace_dir, marker)
    samples = capture["samples"]
    expected_windows = sum(s["work"].get(phase, {}).get("logical_steps", 0) for s in samples)
    if trace["windows"] and len(trace["windows"]) != expected_windows:
        raise ValueError("trace window count does not match capture work")
    process_id = capture.get("process_id")
    if process_id is not None and any(w.get("Process_Id") != str(process_id) for w in trace["windows"]):
        raise ValueError("trace process does not match capture process")
    work = {key: sum(s["work"].get(phase, {}).get(key, 0) for s in samples)
            for key in ("logical_steps", "active_rows", "input_positions")}
    # Prefill publishes the first generated token; subsequent owner transitions
    # produce the remaining tokens. Do not count all output tokens in both phases.
    work["useful_tokens"] = work["active_rows"] if phase == "decode" else work["input_positions"]
    modes = sorted({f"{m['kind']}:{m['mode']}" if m.get("kind") else m["mode"]
                    for s in samples for m in s["manifests"] if m and m.get("mode")})
    route = "+".join(modes) if phase == "decode" else "prefill_batch"
    graph = "graph" if any("graph" in mode for mode in modes) else "eager"
    observations = copy.deepcopy(trace["observations"])
    # Coarse model-owner submissions are NOT compute FFI entries. Keep that
    # collector unknown instead of relabeling a convenient Python call count.
    owner = observation("owner.submissions", work["logical_steps"], "count", coverage="observed",
                        method="public_owner_boundary", region=marker)
    owner["collector"] = "gguf_continuous_owner_profile_child"
    observations.append(owner)
    for metric in ('build.compiler_process_attempts', 'build.library_load_attempts'):
        counts = [s.get('build_activity', {}).get(phase, {}).get(metric) for s in samples]
        known = bool(counts) and all(type(value) is int and value >= 0 for value in counts)
        item = observation(metric, sum(counts) if known else None, 'count',
                           coverage='partial' if known else 'unavailable',
                           method='build_owner_side_effect_attempts', region=marker)
        item['collector'] = 'perflint_build_activity'
        observations.append(item)
    if phase == "decode":
        serial_rows = sum(len(m["children"]) if m.get("mode") == "diagnostic_serial_rows"
                          else m.get("model_step", {}).get("host_model_row_iterations", 0)
                          for s in samples for m in s["manifests"] if m)
        if serial_rows:
            item = observation("owner.serial_row_submissions", serial_rows,
                               "count", coverage="observed", method="owner_child_manifests", region=marker)
            item["collector"] = "gguf_continuous_owner_profile_child"
            observations.append(item)
    run = {
        "schema_version": 1, "run_id": f"{capture['run_id']}:{phase}",
        "source": capture["source"], "builds": capture["builds"],
        "capture_run_id": capture["run_id"], "workload_identity": workload_identity(capture),
        "environment": capture["environment"],
        "scenario": {"model": capture["model"]["fingerprint"], "quant": capture["quant"],
                     "profile": capture["profile"], "phase": phase, "shape": capture["shape"],
                     "graph_mode": graph, "sampling": "greedy", "entry_point": capture["entry_point"],
                     "route": route, "route_observed": bool(work["logical_steps"] and trace["kernels"] and process_id is not None),
                     "diagnostic_mutation": capture.get("diagnostic_mutation", "none"),
                     "fallback_reasons": capture["route_snapshot"]["runner"]["routes"]["fallback_reasons"]},
        "work": work, "work_valid": capture["work_valid"],
        "collector": {"name": "rocprofv3+owner", "version": 1, "mode": "trace"},
        "correctness": capture["correctness"], "observations": observations,
        "variant_manifest": capture["variant_manifest"],
        "same_schedule_repeat_equal": capture["same_schedule_repeat_equal"],
        "source_changed_during_capture": capture.get("source_changed_during_capture", True),
        "trace": {key: value for key, value in trace.items() if key != "observations"},
    }
    validate_run(run)
    run["findings"] = evaluate(run)
    return run
