"""Small observation envelope; numerical policy stays with the profile evaluator."""
from __future__ import annotations

import math

COVERAGE = {"observed", "partial", "unavailable", "not_applicable", "error"}
SCENARIO_KEYS = ("model", "quant", "profile", "phase", "shape", "graph_mode", "sampling", "entry_point", "route")


def observation(metric, value, unit, *, coverage="partial", method="activity_trace", scope="batch", region="measured"):
    return {"metric": metric, "value": value, "unit": unit, "scope": scope,
            "region": region, "coverage": coverage, "method": method,
            "aggregation": "sum", "collector": "rocprofv3"}


def metric_key(item):
    return tuple(item[k] for k in ("metric", "scope", "region", "unit"))


def validate_run(run):
    required = {"schema_version", "run_id", "source", "environment", "scenario", "work", "collector", "correctness", "observations"}
    if not isinstance(run, dict) or required - run.keys():
        raise ValueError(f"run missing fields: {sorted(required - run.keys()) if isinstance(run, dict) else 'object required'}")
    if run["schema_version"] != 1 or not run["run_id"]:
        raise ValueError("unsupported schema or empty run ID")
    for name in ("source", "environment", "scenario", "work", "collector", "correctness"):
        if not isinstance(run[name], dict):
            raise ValueError(f"{name} must be an object")
    if set(SCENARIO_KEYS) - run["scenario"].keys():
        raise ValueError("scenario missing comparison fields")
    if run["correctness"].get("status") not in {"passed", "failed", "unknown", "requires_review"}:
        raise ValueError("unknown correctness status")
    seen = set()
    for item in run["observations"]:
        if not isinstance(item, dict) or set(observation("", None, "")) - item.keys():
            raise ValueError("incomplete observation")
        key = metric_key(item)
        if key in seen:
            raise ValueError(f"duplicate metric owner: {key}")
        seen.add(key)
        value = item["value"]
        if item["coverage"] not in COVERAGE:
            raise ValueError("invalid coverage")
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
            raise ValueError("observations must be finite nonnegative numbers or null")
        if item["coverage"] in {"unavailable", "not_applicable", "error"} and value is not None:
            raise ValueError("unavailable observations must remain null")
    for value in run["work"].values():
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
            raise ValueError("work accounting must be finite and nonnegative")
    return run


def measurement_validity(run):
    """Do not upgrade an agent-written PASS to an independently verified verdict."""
    if (run["correctness"]["status"] == "failed" or run.get("work_valid") is False
            or run.get("source_changed_during_capture") is True):
        return "invalid"
    # The evidence adapter must validate the original evaluator artifact and bind
    # its manifest/capture identity, not merely carry a boolean in a census file.
    return "unknown"


def compare_runs(base, candidate):
    validate_run(base); validate_run(candidate)
    reasons = []
    if any(measurement_validity(run) == "invalid" for run in (base, candidate)):
        reasons.append("invalid work or correctness")
    for run in (base, candidate):
        for key in ('commit', 'dirty_fingerprint'):
            if not isinstance(run['source'].get(key), str) or not run['source'][key]:
                reasons.append(f"{run['run_id']}: source.{key} unavailable")
        if run.get("source_changed_during_capture") is True:
            reasons.append(f"{run['run_id']}: source changed during capture")
    for name in SCENARIO_KEYS:
        if base["scenario"][name] != candidate["scenario"][name]:
            reasons.append(f"scenario.{name} differs")
        elif base["scenario"][name] is None:
            reasons.append(f"scenario.{name} unknown")
    # Generated tokens may legitimately differ under the production profile;
    # compare requested inputs here, not output-token equality as an oracle.
    if 'workload_identity' in base or 'workload_identity' in candidate:
        for key in ('prompt_sha256', 'decode_tokens', 'repetitions', 'prefix_cache'):
            before = (base.get('workload_identity') or {}).get(key)
            after = (candidate.get('workload_identity') or {}).get(key)
            if before is None or after is None or before != after:
                reasons.append(f'workload_identity.{key} differs or is unknown')
    for name in ("environment", "collector", "work"):
        if base[name] != candidate[name]:
            reasons.append(f"{name} differs")
    for run in (base, candidate):
        if run["scenario"].get("route_observed") is not True:
            reasons.append(f"{run['run_id']}: route not observed")
    b = {metric_key(x): x for x in base["observations"]}
    c = {metric_key(x): x for x in candidate["observations"]}
    deltas = []
    for key in sorted(b.keys() | c.keys()):
        before, after = b.get(key), c.get(key)
        reason = None
        if reasons:
            reason = "incompatible runs"
        elif before is None or after is None or before["value"] is None or after["value"] is None:
            reason = "missing observation"
        elif any(before[k] != after[k] for k in ("method", "coverage", "collector", "aggregation")):
            reason = "observation coverage/method differs"
        bv = before["value"] if before else None
        cv = after["value"] if after else None
        deltas.append({"metric": key[0], "scope": key[1], "region": key[2], "unit": key[3],
                       "base": bv, "candidate": cv, "delta": cv - bv if reason is None else None,
                       "ratio": cv / bv if reason is None and bv else None, "reason": reason})
    validity = "invalid" if "invalid" in (measurement_validity(base), measurement_validity(candidate)) else "unknown"
    return {"schema_version": 1, "base": base["run_id"], "candidate": candidate["run_id"],
            "comparable": not reasons, "reasons": reasons, "measurement_validity": validity,
            "eligible_for_performance_claim": False, "deltas": deltas}
