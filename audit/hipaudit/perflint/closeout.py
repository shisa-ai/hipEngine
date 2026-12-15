"""Generated engineering closeout; evidence gaps are not product failures."""
from __future__ import annotations

from .records import compare_runs, measurement_validity, validate_run
from .rules import finding


def closeout_report(run, *, replay=None, baseline=None, impact=None, test_execution=None, quality=None, phase_execution=None):
    validate_run(run)
    checks, findings = [], list(run.get("findings", []))
    def check(name, status, evidence):
        checks.append({"name": name, "status": status, "evidence": evidence})
    check('affected_phase_execution', (phase_execution or {}).get('status', 'unknown'), phase_execution)
    route = run["scenario"].get("route_observed") is True
    check("actual_route", "observed" if route else "unknown", {
        "entry_point": run["scenario"]["entry_point"], "route": run["scenario"]["route"],
        "phase": run["scenario"]["phase"], "fallback_reasons": run["scenario"].get("fallback_reasons")})
    check("completed_work", "observed" if run.get("work_valid") is True else
          "failed" if run.get("work_valid") is False else "unknown", run["work"])
    stable = run.get("source_changed_during_capture")
    check("stable_source", "observed" if stable is False else "failed" if stable is True else "unknown", run["source"])
    check("loaded_builds", "observed" if run.get("builds") else "unknown", run.get("builds", []))
    evaluation = replay.get("evaluation") if replay and replay.get("status") == "observed" else None
    verdict = evaluation["decision"]["status"] if evaluation else "unknown"
    check("independent_profile_evaluation", verdict, replay)
    receipt = replay.get("producer_provenance", {}) if replay else {}
    check("producer_capture_association", receipt.get("status", "unknown")
          if replay and replay.get("status") == "observed" else "unknown", receipt)
    matches = False
    schedule_match = False
    logits_match = False
    controls = {'status': 'unknown'}
    if evaluation:
        from hipengine.execution_profiles import manifest_sha256
        manifest = run.get("variant_manifest")
        matches = bool(manifest and manifest_sha256(manifest) == evaluation["variant_manifest_sha256"]
                       and run["scenario"]["profile"] == evaluation["execution_profile"])
        check("profile_manifest_match", "observed" if matches else "failed", {
            "evaluated": evaluation["variant_manifest_sha256"],
            "measured": manifest_sha256(manifest) if manifest else None})
        # Preserve a failed evaluator check above, but do not attribute it to
        # this census without capture-to-measurement binding.
    # A matching variant manifest alone is not enough: it carries no actual model
    # data, shape, source/build or row ownership binding to this timing capture.
    identity = receipt.get('identity', {})
    binding_gaps = ['Producer receipt has no measured workload/row schedule association.']
    for key, expected in (('source', run.get('source')), ('builds', run.get('builds')),
                          ('entry_point', run['scenario'].get('entry_point'))):
        actual = identity.get(key)
        if not actual or actual != expected:
            binding_gaps.append(f'{key} differs or is unavailable')
    model = identity.get('model') or {}
    if not isinstance(model, dict) or not model.get('fingerprint') or model['fingerprint'] != run['scenario'].get('model'):
        binding_gaps.append('model fingerprint differs or is unavailable')
    producer_identity_matches = receipt.get('status') == 'observed' and len(binding_gaps) == 1
    if receipt.get('coverage', {}).get('controls') != 'observed':
        binding_gaps.append('producer controls are not recorded as observed')
    binding_gaps.append('Complete observed profile-control and task coverage is not established.')
    check("evaluation_to_measurement_binding", "unknown", {'reasons': binding_gaps,
          'scope': 'Provenance diagnostics only; full-profile association remains unimplemented.'})
    if quality is not None:
        binding = quality.get("census_binding", {})
        check("public_diagnostic_binding", binding.get("status", "unknown"), binding)
        bound = binding.get("status") == "observed"
        schedules = quality.get('observed_schedules', [])
        refs = (replay or {}).get('capture_inputs', {}).get('candidate_capture', [])
        keys = ('request_id', 'input_token_id', 'position', 'context_length')
        def signature(rows):
            if not rows or any(any(row.get(key) is None for key in keys) for row in rows):
                return None
            return [tuple(row[key] for key in keys) for row in rows]
        repeats = (replay or {}).get('capture_inputs', {}).get('repeat_capture', [])
        from .control_association import associate_controls
        controls = associate_controls(quality.get('observed_controls'),
                                      [ref.get('controls') for ref in [*refs, *repeats]],
                                      observed_logits=quality.get('observed_logits_sha256', []),
                                      scored_logits=[ref.get('logits', {}).get('sha256')
                                                     for ref in [*refs, *repeats]])
        scored = [signature(ref.get('control_schedule', [])) for ref in [*refs, *repeats]]
        observed = [signature(rows) for rows in schedules]
        remaining = list(scored)
        for rows in observed:
            if rows is not None and rows in remaining:
                remaining.remove(rows)
            else:
                break
        schedule_match = (bound and producer_identity_matches and (replay or {}).get('status') == 'observed'
                          and len(refs) == 1 and bool(observed) and len(observed) == len(scored)
                          and all(rows is not None for rows in observed + scored) and not remaining)
        scored_pairs = [(signature(ref.get('control_schedule', [])), ref.get('logits', {}).get('sha256'))
                        for ref in [*refs, *repeats]]
        observed_hashes = quality.get('observed_logits_sha256', [])
        remaining_pairs = list(scored_pairs)
        if len(observed_hashes) == len(observed):
            for rows, digest in zip(observed, observed_hashes):
                if digest and (rows, digest) in remaining_pairs:
                    remaining_pairs.remove((rows, digest))
                else:
                    break
            logits_match = schedule_match and not remaining_pairs
        check('profile_public_controls_match',
              controls['status'] if logits_match and matches else 'unknown', controls)
        check('profile_public_logits_match', 'observed' if logits_match else 'unknown', {
            'scope': 'Exact logits file bytes paired with each recorded schedule.'})
        if schedule_match:
            binding_gaps.remove('Producer receipt has no measured workload/row schedule association.')
        check('profile_public_schedule_match', 'observed' if schedule_match else 'unknown', {
            'scope': 'Exact recorded request/input/position/context association only; not device controls or full-profile coverage.',
            'candidate_capture': refs[0].get('path') if len(refs) == 1 else None})
        numerical = quality.get("numerical")
        check("public_numerical_smoke", ("passed" if numerical["hard_gates_passed"] else "failed")
              if bound and numerical else "unknown", numerical)
        repeat = quality.get("repeat_logits_exact")
        check("public_repeat_determinism", ("passed" if repeat else "failed")
              if bound and repeat is not None else "unknown", repeat)
        check("state_finiteness", quality.get("state_finiteness", "unknown")
              if bound else "unknown", quality.get("state_finiteness"))
        for field in ("kv_transfer_consistency", "cache_view_consistency", "allocation_coordinate_consistency", "repeat_state_consistency", "sampling_consistency", "kv_write_consistency", "decode_argument_consistency", "host_ownership", "device_span_consistency", "prefill_argument_consistency", "publication_consistency", "scheduler_event_consistency", "scheduler_append_consistency", "containment_consistency", "commit_event_consistency", "submitted_work_consistency", "resolved_group_consistency"):
            result = quality.get(field, {})
            check(field, result.get("status", "unknown") if bound else "unknown", result)
        phase_spans = quality.get("device_span_consistency_by_phase", {}).get(run["scenario"]["phase"], {})
        check("measured_phase_device_spans", phase_spans.get("status", "unknown")
              if bound else "unknown", phase_spans)
    check('evaluation_provenance_association',
          'observed' if matches and schedule_match else 'unknown', {
              'manifest_matches': matches, 'producer_identity_matches': producer_identity_matches,
              'public_schedule_matches': schedule_match,
              'scope': 'Capture provenance and recorded schedule only; numerical, control, isolation and task coverage remain separate.'})
    if test_execution is not None:
        check("owning_tests", test_execution["verdict"], test_execution)
        findings.extend(test_execution["impact"].get("findings", []))
    elif impact is None:
        check("owning_tests", "unknown", "Supply recorded test results; recommendations are not test execution.")
    else:
        check("owning_tests", "unknown", {"selected": impact.get("tests", []),
              "unresolved": impact.get("unresolved", []), "missing_selected_tests": impact.get("missing_selected_tests", []),
              "reason": "Preflight selects tests but contains no independent execution result."})
        findings.extend(impact.get("findings", []))
    comparison = compare_runs(baseline, run) if baseline is not None else None
    check("compatible_parent", "observed" if comparison and comparison["comparable"] else "unknown", comparison)
    if not comparison or not comparison["comparable"]:
        findings.append(finding("PERF015", "No compatible baseline supplied; comparative improvement is not established.",
                                comparison, kind="measurement_issue", confidence="proven"))
    bound_profile_failure = matches and schedule_match and logits_match and verdict == 'failed'
    if bound_profile_failure:
        findings.append(finding('PERF026', 'The independent evaluator rejected captures associated with this measured workload; inspect the failed contract.',
                                evaluation['decision'], kind='measurement_issue', confidence='proven'))
    known_invalid = (measurement_validity(run) == "invalid" or stable is True
                     or bound_profile_failure
                     or (matches and logits_match and controls['status'] == 'mismatch')
                     or (phase_execution or {}).get('status') == 'failed')
    if test_execution and test_execution.get("verdict") == "failed":
        test_source = test_execution.get("source", {})
        source_matches = all(run["source"].get(key) and
                             run["source"][key] == test_source.get(key)
                             for key in ("commit", "dirty_fingerprint"))
        known_invalid = known_invalid or source_matches
    # Bound smoke can disprove correctness even though it cannot establish the
    # entire profile contract. Unbound failures say nothing about this census.
    if quality and quality.get("census_binding", {}).get("status") == "observed":
        smoke_failed = (quality.get("numerical") or {}).get("hard_gates_passed") is False
        ownership_failed = any(quality.get(k, {}).get("status") == "failed"
                               for k in ("kv_transfer_consistency", "cache_view_consistency", "allocation_coordinate_consistency", "repeat_state_consistency", "sampling_consistency", "kv_write_consistency", "decode_argument_consistency", "host_ownership", "device_span_consistency", "prefill_argument_consistency", "publication_consistency", "scheduler_event_consistency", "scheduler_append_consistency", "containment_consistency", "commit_event_consistency", "submitted_work_consistency", "resolved_group_consistency"))
        state_failed = quality.get("state_finiteness") == "failed"
        repeat_failed = quality.get("repeat_logits_exact") is False
        known_invalid = known_invalid or smoke_failed or ownership_failed or state_failed or repeat_failed
    validity = "invalid" if known_invalid else "unknown"
    return {"schema_version": 1, "kind": "perflint_closeout", "run_id": run["run_id"],
            "status": "partial", "measurement_validity": validity,
            "eligible_for_performance_claim": False, "eligible_for_measured_best": False,
            "checks": checks, "findings": findings, "comparison": comparison,
            "next_actions": ["Bind actual numerical/ownership capture identity and provenance to the measured route.",
                             *(["Run the selected owning tests and retain their execution result; resolve impact gaps."]
                               if not test_execution or test_execution["verdict"] != "passed" else [])]}
