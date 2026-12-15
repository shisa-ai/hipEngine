"""Planning feedback from supplied experiment history; never a retest gate."""
import hashlib
import json

from .records import SCENARIO_KEYS, measurement_validity, validate_run
from .rules import finding


def experiment_history(attempts):
    if not isinstance(attempts, list):
        raise ValueError('experiment history must be a list of hypothesis/run objects')
    groups, unknown, seen = {}, [], {}
    for attempt in attempts:
        run = validate_run(attempt['run'])
        hypothesis = attempt.get('hypothesis')
        if not isinstance(hypothesis, str) or not hypothesis.strip():
            raise ValueError('each attempt needs a nonempty hypothesis')
        identity = {key: run.get(key) for key in (
            'source', 'builds', 'environment', 'collector', 'scenario', 'work', 'workload_identity', 'variant_manifest')}
        identity['hypothesis'] = hypothesis
        missing = [key for key, value in identity.items() if not value]
        if (run.get('source_changed_during_capture') is not False
                or not all(run['source'].get(k) for k in ('commit', 'dirty_fingerprint'))
                or any(run['scenario'].get(k) is None for k in SCENARIO_KEYS)
                or not all((run.get('workload_identity') or {}).get(k) is not None
                           for k in ('prompt_sha256', 'decode_tokens', 'repetitions', 'prefix_cache'))):
            missing.append('stable complete experiment identity')
        builds = run.get('builds')
        if (not isinstance(builds, list) or not builds
                or any(not isinstance(b, dict) or not isinstance(b.get('output_sha256'), dict)
                       or not b['output_sha256']
                       or not all(isinstance(v, str) and v for v in b['output_sha256'].values())
                       for b in builds)):
            missing.append('loaded build output hashes')
        if missing:
            unknown.append({'run_id': run['run_id'], 'missing': missing})
            continue
        fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
        signature = (fingerprint, measurement_validity(run))
        if run['run_id'] in seen:
            if seen[run['run_id']] != signature:
                raise ValueError('conflicting duplicate run identity')
            continue
        seen[run['run_id']] = signature
        group = groups.setdefault(fingerprint, {'fingerprint': fingerprint, 'hypothesis': hypothesis,
                                               'run_ids': [], 'failed_run_ids': []})
        group['run_ids'].append(run['run_id'])
        if signature[1] == 'invalid':
            group['failed_run_ids'].append(run['run_id'])
    findings = [finding('PERF030', 'Repeated invalid attempts have the same recorded experiment identity; inspect prior failures or change the hypothesis before spending another run.',
                        group, confidence='heuristic')
                for group in groups.values() if len(group['failed_run_ids']) >= 2]
    return {'schema_version': 1, 'kind': 'perflint_experiment_history',
            'groups': list(groups.values()), 'unknown': unknown, 'findings': findings,
            'eligible_for_performance_claim': False,
            'limitations': ['Supplied history only; recorded failures are not independently replayed.',
                            'Only invalid-work/correctness attempts are classified; slower valid experiments remain unclassified.',
                            'Fingerprint equality is planning feedback, never a prohibition on retesting.']}
