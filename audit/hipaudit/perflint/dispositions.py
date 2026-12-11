"""Exact-scope advisory dispositions; never suppress validity checks."""
from __future__ import annotations

import copy
import hashlib
import json


def finding_scope(run, finding):
    payload = {key: run.get(key) for key in
               ('source', 'builds', 'environment', 'scenario', 'workload_identity')}
    payload['finding'] = {key: finding.get(key) for key in
                          ('rule_id', 'version', 'kind', 'location', 'evidence')}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def apply_dispositions(run, packet):
    if not isinstance(packet, dict) or packet.get('schema_version') != 1:
        raise ValueError('dispositions require schema_version 1')
    entries = packet.get('entries')
    if not isinstance(entries, list):
        raise ValueError('dispositions require entries')
    indexed = {}
    for entry in entries:
        if (not isinstance(entry, dict) or not isinstance(entry.get('scope'), str)
                or not isinstance(entry.get('reason'), str) or not entry['reason'].strip()
                or entry.get('disposition') != 'reviewed_tradeoff'):
            raise ValueError('disposition needs scope, reviewed_tradeoff and nonempty reason')
        if entry['scope'] in indexed:
            raise ValueError('duplicate disposition scope')
        indexed[entry['scope']] = entry
    result = copy.deepcopy(run)
    used = set()
    for finding in result.get('findings', []):
        scope = finding_scope(run, finding)
        finding['scope'] = scope
        entry = indexed.get(scope)
        if entry and finding.get('kind') == 'opportunity':
            finding['disposition'] = 'reviewed_tradeoff'
            finding['disposition_reason'] = entry['reason']
            used.add(scope)
    result['unmatched_dispositions'] = sorted(set(indexed) - used)
    return result
