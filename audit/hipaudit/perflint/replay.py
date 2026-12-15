"""Known typed-fixture evaluation; never execute corpus source."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .source import analyze_source


def replay_corpus(path):
    raw = Path(path).read_bytes()
    corpus = json.loads(raw)
    if not isinstance(corpus, dict) or corpus.get('schema_version') != 1 or not isinstance(corpus.get('cases'), list) or not corpus['cases']:
        raise ValueError('replay requires schema 1 and nonempty cases')
    seen, results = set(), []
    by_rule, unresolved = {}, []
    counts = dict(true_positives=0, false_positives=0, false_negatives=0)
    for case in corpus['cases']:
        if not isinstance(case, dict):
            raise ValueError('replay cases must be objects')
        name = case.get('id')
        expected = case.get('expected')
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError('replay case IDs must be nonempty and unique')
        if not isinstance(expected, list) or not all(isinstance(v, str) for v in expected):
            raise ValueError('expected rules must be a list of strings')
        seen.add(name)
        source_path = case.get('path', 'hipengine/runtime/replay.py')
        if not isinstance(source_path, str) or not source_path:
            raise ValueError('case path must be nonempty text')
        kind = case.get('kind', 'source')
        if kind == 'source':
            if not isinstance(case.get('source'), str):
                raise ValueError('source must be text')
            analysis = analyze_source(case['source'], source_path)
        elif kind == 'dataflow':
            from .dataflow import dataflow_report
            analysis = dataflow_report(case.get('input'))
        elif kind == 'route':
            from .route import sampling_route
            analysis = sampling_route(case.get('input'), label=case.get('label'))
        elif kind == 'experiments':
            from .experiments import experiment_history
            analysis = experiment_history(case.get('input'))
            analysis['status'] = 'unknown' if analysis['unknown'] else 'observed'
        else:
            raise ValueError(f'unsupported replay kind: {kind}')
        actual, expected = {f['rule_id'] for f in analysis['findings']}, set(expected)
        extra, missed = sorted(actual - expected), sorted(expected - actual)
        if analysis['status'] not in {'observed', 'partial'}:
            unresolved.append(name)
        for rule in sorted(actual | expected):
            tally = by_rule.setdefault(rule, dict(true_positives=0, false_positives=0, false_negatives=0))
            key = ('true_positives' if rule in actual & expected else
                   'false_positives' if rule in actual else 'false_negatives')
            tally[key] += 1
        counts['true_positives'] += len(actual & expected)
        counts['false_positives'] += len(extra)
        counts['false_negatives'] += len(missed)
        results.append({'id': name, 'analysis_status': analysis['status'],
                        'adapter_kind': kind, 'adapter_scope': analysis.get('scope'),
                        'limitations': analysis.get('limitations', []),
                        'coverage_reason': analysis.get('reason'),
                        'false_positives': extra, 'false_negatives': missed,
                        'matched': analysis['status'] in {'observed', 'partial'} and not extra and not missed})
    return {'schema_version': 1, 'kind': 'perflint_fixture_replay',
            'status': 'passed' if all(r['matched'] for r in results) else 'failed',
            'scope': 'Known synthetic fixtures, not unseen or matched-agent tasks',
            'corpus_sha256': hashlib.sha256(raw).hexdigest(),
            'by_rule': dict(sorted(by_rule.items())), 'unresolved_cases': unresolved,
            'summary': {'cases': len(results), **counts}, 'cases': results}
