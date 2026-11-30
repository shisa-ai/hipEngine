"""Independent numerical smoke for public captures; incomplete contracts stay unknown."""
from __future__ import annotations

import json
import hashlib
import os
from pathlib import Path
import subprocess
import sys

from .evidence import file_digest, frozen_scorer


def _load(path, expected=None):
    path = Path(path).resolve()
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected and digest != expected:
        raise ValueError(f"quality input hash mismatch: {path}")
    return json.loads(raw), {"path": str(path), "sha256": digest}


def bind_scored_capture(run, candidate_path, quality):
    """Bind only the candidate bytes included in the completed scorer replay."""
    from .report import bind_quality_capture
    path = str(Path(candidate_path).resolve())
    references = [item for item in quality.get('inputs', []) if item.get('path') == path]
    if len(references) != 1:
        raise ValueError('scored candidate identity missing or ambiguous')
    candidate, _ = _load(path, references[0]['sha256'])
    return bind_quality_capture(run, candidate)


def _samples(capture, inputs):
    import numpy as np
    samples = []
    for sample in capture["samples"]:
        ref = sample.get("quality")
        if not ref: raise ValueError("capture has no public quality references")
        quality, identity = _load(ref["path"], ref["sha256"])
        inputs.append(identity)
        if quality.get("kind") != "perflint_public_quality" or quality.get("schema_version") != 1:
            raise ValueError("unsupported public quality schema")
        ref = quality.get("logits")
        if not ref: raise ValueError("quality sample has no logits")
        if file_digest(ref["path"]) != ref["sha256"]: raise ValueError("quality logits hash mismatch")
        inputs.append(ref)
        logits = np.load(ref["path"], allow_pickle=False)
        if logits.ndim != 2 or logits.shape[0] != len(quality["rows"]):
            raise ValueError("quality rows do not align with logits")
        counts = {}
        for row in quality['rows']:
            identity = row.get('request_id')
            if identity is None:
                raise ValueError('quality row request identity unavailable')
            counts[identity] = counts.get(identity, 0) + 1
        if (len(counts) != capture.get('shape', {}).get('batch_width', 1)
                or any(count != capture['decode_tokens'] for count in counts.values())):
            raise ValueError("quality readbacks do not cover requested outputs")
        samples.append((quality, logits))
    if not samples: raise ValueError("quality capture needs samples")
    return samples


def _scorer_rows(rows):
    identities, steps, result = {}, {}, []
    for index, row in enumerate(rows):
        identity = row['request_id']
        ordinal = identities.setdefault(identity, len(identities))
        step = steps.get(identity, 0)
        steps[identity] = step + 1
        result.append(dict(scenario_id='public-capture', scenario_step=index,
                           request_id=f'request-{ordinal}', teacher_step=step,
                           category='public_smoke', shape=row['phase'],
                           transition='prefill_to_decode' if step == 0 else 'steady',
                           teacher_token_id=row['selected_token_id']))
    return result


def _schedule(sample):
    request_ordinals = {}
    schedule = []
    for row in sample[0]['rows']:
        identity = row.get('request_id')
        ordinal = request_ordinals.setdefault(identity, len(request_ordinals))
        schedule.append((ordinal, row['phase'], row['input_token_id'],
                         row['position'], row['context_length']))
    return schedule


def _repeat_exact(samples):
    import numpy as np
    if len(samples) < 2:
        return None
    if any(_schedule(samples[0]) != _schedule(s) for s in samples[1:]):
        return None
    return all(np.array_equal(samples[0][1], s[1]) for s in samples[1:])


def _state_finiteness(samples):
    finite = [r["state"].get(k) for q, _ in samples for r in q["rows"] for k in ("state_finite", "kv_finite")]
    return "failed" if False in finite else "unknown" if not finite or any(v is not True for v in finite) else "passed"


def _ownership(samples, capture):
    failures, unknown = [], []
    for index, ((quality, logits), sample) in enumerate(zip(samples, capture['samples'], strict=True)):
        groups = {}
        for row_index, row in enumerate(quality['rows']):
            groups.setdefault(row.get('request_id'), []).append(row_index)
        generated = sample['generated_token_ids']
        if len(groups) != len(generated):
            failures.append(f'sample {index}: captured request count differs from final outputs')
        for ordinal, indices in enumerate(groups.values()):
            if ordinal >= len(generated):
                break
            request_quality = dict(quality, rows=[quality['rows'][i] for i in indices])
            request_sample = dict(sample, generated_token_ids=[generated[ordinal]])
            result = _single_request_ownership(
                [(request_quality, logits[indices])], dict(capture, samples=[request_sample]))
            failures.extend(f'sample {index} request {ordinal}: {message}' for message in result['failures'])
            unknown.extend(f'sample {index} request {ordinal}: {message}' for message in result['unknown'])
        if not groups:
            unknown.append(f'sample {index}: no request rows observed')
    return {'status': 'failed' if failures else 'unknown' if unknown else 'passed',
            'failures': failures, 'unknown': unknown}


def _single_request_ownership(samples, capture):
    failures, unknown = [], []
    for index, ((quality, logits), sample) in enumerate(zip(samples, capture["samples"], strict=True)):
        rows = quality["rows"]
        ids = [r["selected_token_id"] for r in rows]
        if sample["generated_token_ids"] != [ids]: failures.append(f"sample {index}: published outputs differ from captured outputs")
        slots = {r.get("physical_slot") for r in rows}
        if None in slots:
            unknown.append(f"sample {index}: physical slot unavailable")
        if len({r.get("request_id") for r in rows}) != 1 or len(slots - {None}) > 1:
            failures.append(f"sample {index}: c1 request or slot changed during generation")
        for step, row in enumerate(rows):
            if row["phase"] != ("prefill" if step == 0 else "decode"):
                failures.append(f"sample {index} row {step}: phase does not match public schedule")
            owners = [row.get(k) for k in ("request_id", "slot_request_id", "kv_request_id")]
            if None in owners or row.get("lease_matches_slot") is None:
                unknown.append(f"sample {index} row {step}: missing owner")
            if len({owner for owner in owners if owner is not None}) > 1 or row.get("lease_matches_slot") is False:
                failures.append(f"sample {index} row {step}: request/slot/KV owner mismatch")
            sampler = row.get('sampling_state', {})
            if sampler.get('request_id') is not None and sampler['request_id'] != row['request_id']:
                failures.append(f"sample {index} row {step}: sampler request owner mismatch")
            position = len(capture["prompt_token_ids"]) - 1 + step
            expected_input = capture["prompt_token_ids"][-1] if step == 0 else ids[step-1]
            if (row["position"] != position or row["context_length"] != position+1
                    or row["slot_position"] != position+1 or row["input_token_id"] != expected_input
                    or row["generated_ids"] != ids[:step+1]):
                failures.append(f"sample {index} row {step}: public schedule mismatch")
            # This adapter is greedy only; this is output-buffer verification,
            # not a cross-profile generated-token equality gate.
            if int(logits[step].argmax()) != row["selected_token_id"]:
                failures.append(f"sample {index} row {step}: logits buffer does not explain sampled token")
        unknown.extend(quality.get("unavailable", []))
    return {"status": "failed" if failures else "unknown" if unknown else "passed", "failures": failures, "unknown": unknown}


def _commit_events(samples):
    failures, unknown = [], [] if samples else ['no samples observed']
    for index, (quality, _) in enumerate(samples):
        events = quality.get('commit_events')
        owners = {row.get('request_id') for row in quality.get('rows', [])}
        if not events or not owners or None in owners:
            unknown.append(f'sample {index}: commit calls or request owners unavailable')
            continue
        for ordinal, event in enumerate(events):
            if event.get('observation_point') != 'note_execution_commit':
                unknown.append(f'sample {index}: unknown commit observation point')
            elif (event.get('request_id') not in owners or event.get('ordinal') != ordinal
                  or event.get('status') != 'returned'):
                failures.append(f'sample {index} event {ordinal}: foreign owner, invalid order or incomplete commit call')
    return {'status': 'failed' if failures else 'unknown' if unknown else 'passed',
            'failures': failures, 'unknown': unknown, 'complete_transaction_contract': False}


def _request_token_sequences(pairs):
    """Group observed tokens in first-seen request order, preserving each sequence."""
    sequences = {}
    for request_id, token in pairs:
        sequences.setdefault(request_id, []).append(token)
    return list(sequences.values())


def _publications(samples, capture):
    failures, unknown = [], [] if samples else ['no samples observed']
    for index, ((quality, _), sample) in enumerate(zip(samples, capture['samples'], strict=True)):
        publications = quality.get('publications')
        if not publications:
            unknown.append(f'sample {index}: publication records unavailable')
            continue
        expected = [(r['request_id'], r['selected_token_id']) for r in quality['rows']]
        actual = []
        for publication in publications:
            tokens = publication['tokens']
            if [t['request_id'] for t in tokens] != publication['requested_ids']:
                failures.append(f'sample {index}: publication request mapping differs')
            actual.extend((t['request_id'], t['token_id']) for t in tokens)
        if actual != expected or _request_token_sequences(actual) != sample['generated_token_ids']:
            failures.append(f'sample {index}: publications differ from captured/final outputs')
    return {'status': 'failed' if failures else 'unknown' if unknown else 'passed',
            'failures': failures, 'unknown': unknown, 'complete_transaction_contract': False}


def _submitted_work(samples):
    failures, unknown = [], [] if samples else ['no samples observed']
    for index, (quality, _) in enumerate(samples):
        publications = quality.get('publications') or []
        if not publications:
            unknown.append(f'sample {index}: no submitted work')
        for publication in publications:
            work = publication.get('submitted_work') or {}
            ids, slots, mask = (work.get(k) for k in ('request_ids', 'slot_ids', 'active_mask'))
            if not ids or not slots or not mask:
                unknown.append(f'sample {index}: slot/mask observations unavailable')
                continue
            if (ids != publication['requested_ids'] or len(ids) != len(slots)
                    or any(type(s) is not int or s < 0 or s >= len(mask) for s in slots)
                    or any(type(v) is not bool for v in mask)):
                failures.append(f'sample {index}: invalid submitted request/slot/mask mapping')
            elif len(set(slots)) != len(slots) or [i for i, active in enumerate(mask) if active] != slots:
                failures.append(f'sample {index}: active mask lanes differ from submitted slots')
    return {'status': 'failed' if failures else 'unknown' if unknown else 'passed',
            'failures': failures, 'unknown': unknown, 'scope': 'host submission only, not device ownership'}


def _resolved_groups(samples):
    failures, unknown = [], [] if samples else ['no samples observed']
    for index, (quality, _) in enumerate(samples):
        rows, publications = quality.get('rows', []), quality.get('publications', [])
        widths = [len((p.get('submitted_work') or {}).get('request_ids') or []) for p in publications]
        if not rows or not all(widths) or sum(widths) != len(rows):
            unknown.append(f'sample {index}: row/publication alignment unavailable')
            continue
        aligned = []
        offset = 0
        for publication, width in zip(publications, widths, strict=True):
            chunk = rows[offset:offset + width]
            if any(row.get('phase') == 'decode' for row in chunk):
                if [row.get('request_id') for row in chunk] != publication['submitted_work']['request_ids']:
                    failures.append(f'sample {index}: captured rows differ from submitted requests')
            aligned.extend((row, publication) for row in chunk)
            offset += width
        for row, publication in aligned:
            if row['phase'] != 'decode':
                continue
            group = (publication.get('execution_manifest') or {}).get('physical_group') or {}
            work = publication.get('submitted_work') or {}
            if not group or not work.get('slot_ids'):
                unknown.append(f'sample {index}: resolved group or submitted slots unavailable')
                continue
            if row.get('request_id') is None:
                unknown.append(f'sample {index}: captured row request unavailable')
                continue
            request_ids = group.get('request_ids') or []
            if (request_ids != work.get('request_ids')
                    or request_ids.count(row['request_id']) != 1
                    or len(request_ids) != len(work['slot_ids'])
                    or group.get('global_slot_indices') != work['slot_ids']):
                failures.append(f'sample {index}: resolved group differs from submitted request/slots')
                continue
            expected_slot = work['slot_ids'][request_ids.index(row['request_id'])]
            if (row.get('physical_slot') is not None
                    and expected_slot != row['physical_slot']):
                failures.append(f'sample {index}: captured physical slot differs from published mapping')
    if not any(r.get('phase') == 'decode' for q, _ in samples for r in q.get('rows', [])):
        unknown.append('no decode rows observed')
    multi_request = any(len({row.get('request_id') for row in quality.get('rows', [])}) > 1
                        for quality, _ in samples)
    scope = ('multi-request' if multi_request else 'c1') + ' resolved owner mapping, not device memory ownership'
    return {'status': 'failed' if failures else 'unknown' if unknown else 'passed',
            'failures': failures, 'unknown': unknown, 'scope': scope}


def _scheduler_appends(samples):
    failures, unknown = [], [] if samples else ['no samples observed']
    for index, (quality, _) in enumerate(samples):
        appends, events = quality.get('scheduler_appends'), quality.get('scheduler_events')
        if not appends:
            unknown.append(f'sample {index}: append observations unavailable')
            continue
        if any(a.get('status') != 'returned' for a in appends):
            failures.append(f'sample {index}: scheduler append did not return successfully')
        if [a.get('ordinal') for a in appends] != list(range(len(appends))):
            failures.append(f'sample {index}: append observation order differs')
        if events is None:
            unknown.append(f'sample {index}: event observations unavailable')
            continue
        fields = ('request_id', 'token_id', 'finished', 'request_completed')
        if any(record.get(k) is None for record in (*appends, *events) for k in fields):
            unknown.append(f'sample {index}: append/event identity or completion fields unavailable')
        if ([tuple(a.get(k) for k in fields) for a in appends]
                != [tuple(e.get(k) for k in fields) for e in events]):
            failures.append(f'sample {index}: scheduler appends differ from returned events')
    return {'status': 'failed' if failures else 'unknown' if unknown else 'passed',
            'failures': failures, 'unknown': unknown,
            'scope': 'Observed host append outcomes, not complete device transactions'}


def _scheduler_events(samples, capture):
    failures, unknown = [], [] if samples else ['no samples observed']
    for index, ((quality, _), sample) in enumerate(zip(samples, capture['samples'], strict=True)):
        events = quality.get('scheduler_events')
        publications = quality.get('publications')
        if events is None or publications is None:
            unknown.append(f'sample {index}: scheduler or publication observations unavailable')
            continue
        actual = [(e['request_id'], e['token_id']) for e in events]
        published = [(t['request_id'], t['token_id']) for p in publications for t in p['tokens']]
        if not actual or actual != published or _request_token_sequences(actual) != sample['generated_token_ids']:
            failures.append(f'sample {index}: scheduler events differ from published/final outputs')
        by_request = {}
        for event in events:
            by_request.setdefault(event['request_id'], []).append(event)
        for request_events in by_request.values():
            if (any(e.get('request_completed') is not False for e in request_events[:-1])
                    or request_events[-1].get('request_completed') is not True):
                failures.append(f'sample {index}: request completion does not match final token')
    return {'status': 'failed' if failures else 'unknown' if unknown else 'passed',
            'failures': failures, 'unknown': unknown, 'complete_transaction_contract': False}


def _repeat_state(samples):
    failures, unknown = [], []
    def fingerprints(row):
        checkpoint = (row.get('state') or {}).get('checkpoint')
        if not checkpoint:
            return None
        result = {}
        for family, parts in (('linear_states', ('conv', 'recurrent')),
                              ('kv_states', ('key', 'value', 'k_scale', 'v_scale'))):
            for layer in checkpoint.get(family, []):
                for part in parts:
                    if part not in layer and part in ('k_scale', 'v_scale'):
                        continue
                    value = layer.get(part) or {}
                    key = (family, layer.get('layer'), part)
                    if key in result or key[1] is None or not value.get('blake2b_128') or not value.get('nbytes'):
                        return None
                    result[key] = (value['nbytes'], value['blake2b_128'])
        return result or None
    if len(samples) < 2:
        unknown.append('repeat samples unavailable')
    else:
        reference = samples[0]
        if not reference[0].get('rows'):
            unknown.append('reference state rows unavailable')
        for index, sample in enumerate(samples[1:], 1):
            if _schedule(reference) != _schedule(sample):
                unknown.append(f'sample {index}: input schedule differs')
                continue
            for step, (left, right) in enumerate(zip(reference[0]['rows'], sample[0]['rows'])):
                a, b = fingerprints(left), fingerprints(right)
                if a is None or b is None:
                    unknown.append(f'sample {index} row {step}: state fingerprints unavailable')
                elif a != b:
                    failures.append(f'sample {index} row {step}: recurrent or KV state differs')
    return {'status': 'failed' if failures else 'unknown' if unknown else 'passed',
            'failures': failures, 'unknown': unknown,
            'scope': 'Captured recurrent/KV fingerprints on identical repeat schedules; not neighbor isolation or complete state coverage.'}


def _sampling(samples):
    failures, unknown = [], [] if samples else ['no samples observed']
    applicable, greedy = 0, 0
    for index, (quality, _) in enumerate(samples):
        previous = {}
        if not quality.get('rows'):
            unknown.append(f'sample {index}: no sampling rows observed')
        for step, row in enumerate(quality.get('rows', [])):
            state = row.get('sampling_state') or {}
            label = f'sample {index} row {step}'
            fields = ('request_id', 'seed', 'row_index', 'step_index', 'rng_draw_count')
            if (state.get('native_greedy') is True and state.get('native_sampled') is False
                    and state.get('native_sampler') is False
                    and all(state.get(k) is None for k in fields)):
                greedy += 1
                continue
            applicable += 1
            if (row.get('request_id') is not None and state.get('request_id') is not None
                    and state['request_id'] != row['request_id']):
                failures.append(label + ': foreign sampling owner')
            if row.get('request_id') is None or any(state.get(k) is None for k in fields):
                unknown.append(label + ': sampling fields unavailable')
                continue
            counters = ('row_index', 'step_index', 'rng_draw_count')
            if any(type(state[k]) is not int or state[k] < 0 for k in counters):
                failures.append(label + ': invalid sampling counter')
                continue
            prior = previous.get(row['request_id'])
            if prior:
                if state['seed'] != prior['seed']:
                    failures.append(label + ': request seed changed')
                if any(state[k] < prior[k] for k in ('step_index', 'rng_draw_count')):
                    failures.append(label + ': sampling counter regressed')
            previous[row['request_id']] = state
    return {'status': 'failed' if failures else 'unknown' if unknown else
                     'not_applicable' if greedy and not applicable else 'passed',
            'failures': failures, 'unknown': unknown,
            'greedy_rows_without_sampling_state': greedy,
            'scope': 'Observed host sampler ownership and monotonic counters, not device RNG equivalence. Explicit native greedy without sampling state has no RNG-state check.'}


def _containment(samples):
    failures, unknown = [], []
    for index, (quality, _) in enumerate(samples):
        if not quality['rows']:
            unknown.append(f'sample {index}: no containment rows observed')
        multi_request = len({r.get('request_id') for r in quality['rows']}) > 1
        submitted_groups = []
        for publication in quality.get('publications', []):
            ids = (publication.get('submitted_work') or {}).get('request_ids') or []
            submitted_groups.extend([ids] * len(ids))
        for step, row in enumerate(quality['rows']):
            allowed = [row['request_id']]
            if multi_request:
                if len(submitted_groups) != len(quality['rows']):
                    unknown.append(f'sample {index} row {step}: submitted group alignment unavailable')
                    continue
                allowed = submitted_groups[step]
                if row['request_id'] not in allowed:
                    failures.append(f'sample {index} row {step}: row outside submitted group')
            fields = row.get('execution_state', {}).get('fields', {})
            label = f'sample {index} row {step}'
            for name in ('stepped_request_ids', 'completed_prefill_request_ids', 'committed_request_ids'):
                ids = fields.get(name)
                if ids is None:
                    unknown.append(label + ': ' + name + ' unavailable')
                    continue
                if any(request not in allowed for request in ids):
                    failures.append(label + ': foreign request in ' + name)
                required = name == 'stepped_request_ids' or (name == 'completed_prefill_request_ids' and row['phase'] == 'prefill')
                if required and row['request_id'] not in ids:
                    failures.append(label + ': active request missing from ' + name)
    return {'status': 'failed' if failures else 'unknown' if unknown or not samples else 'passed',
            'failures': failures, 'unknown': unknown, 'complete_transaction_contract': False}


def compare_quality(strict_path, candidate_path, *, root, base="HEAD"):
    """Use existing committed numerical thresholds on exactly aligned inputs.

    This is intentionally not a substitute for replay_evaluator: the c1 probe
    does not observe all device-control, isolation, or task-quality contracts.
    """
    import numpy as np
    strict, si = _load(strict_path)
    candidate, ci = _load(candidate_path)
    inputs = [si, ci]
    for capture in (strict, candidate):
        if capture.get("kind") != "perflint_owner_capture" or capture.get("collector_mode") != "quality":
            raise ValueError("expected an explicit public quality capture")
    if strict["profile"] != "strict": raise ValueError("reference capture must use strict profile")
    reference, samples = _samples(strict, inputs), _samples(candidate, inputs)
    reasons = []
    for key in ("model", "quant", "shape", "decode_tokens", "prompt_token_ids", "entry_point", "environment", "diagnostic_mutation"):
        if strict.get(key) is None or strict.get(key) != candidate.get(key): reasons.append(f"{key} differs or is unknown")
    for capture in (strict, candidate):
        if capture.get("work_valid") is not True or capture.get("source_changed_during_capture") is not False:
            reasons.append(f"{capture['run_id']}: incomplete work or unstable source")
    aligned = _schedule(reference[0]) == _schedule(samples[0]) and not reasons
    report = {"schema_version": 1, "kind": "perflint_public_quality_comparison", "status": "partial",
        "strict_run_id": strict["run_id"], "candidate_run_id": candidate["run_id"],
        "aligned_schedule": aligned, "reasons": reasons, "numerical": None, "scorer": None,
        "observed_logits_sha256": [sample[0]['logits']['sha256'] for sample in samples],
        "observed_schedules": [[{key: row.get(key) for key in
            ('phase', 'request_id', 'input_token_id', 'position', 'context_length')}
            for row in sample[0]['rows']] for sample in samples],
        "host_ownership": _ownership(samples, candidate), "strict_host_ownership": _ownership(reference, strict),
        "containment_consistency": _containment(samples),
        "sampling_consistency": _sampling(samples),
        "commit_event_consistency": _commit_events(samples),
        "publication_consistency": _publications(samples, candidate),
        "scheduler_event_consistency": _scheduler_events(samples, candidate),
        "scheduler_append_consistency": _scheduler_appends(samples),
        "submitted_work_consistency": _submitted_work(samples),
        "resolved_group_consistency": _resolved_groups(samples),
        "repeat_state_consistency": _repeat_state(samples),
        "repeat_logits_exact": _repeat_exact(samples),
        "strict_repeat_logits_exact": _repeat_exact(reference),
        "full_profile_contract": "unknown", "eligible_for_performance_claim": False,
        "inputs": inputs,
        "limitations": ["Short public-route numerical smoke, not the complete profile gate or task suite.",
            "Device ownership/transactions, neighbor isolation and task quality remain outside this adapter.",
            "Free-running schedules are compared only when every captured input token/position agrees."]}
    from .kv_write_probe import check_kv_writes
    report['kv_write_consistency'] = check_kv_writes([r for q, _ in samples for r in q['rows']])
    from .device_controls import check_span_rows, check_prefill_arguments, check_decode_arguments, check_allocation_coordinates
    from .kv_transfer_probe import check_kv_transfers
    report['kv_transfer_consistency'] = check_kv_transfers([r for q, _ in samples for r in q['rows']])
    from .device_controls import check_cache_views
    report['cache_view_consistency'] = check_cache_views([r for q, _ in samples for r in q['rows']])
    report['allocation_coordinate_consistency'] = check_allocation_coordinates([r for q, _ in samples for r in q['rows']])
    report["decode_argument_consistency"] = check_decode_arguments([r for q, _ in samples for r in q["rows"]])
    report["prefill_argument_consistency"] = check_prefill_arguments([r for q, _ in samples for r in q["rows"]])
    report["device_span_consistency"] = check_span_rows([r for q, _ in samples for r in q["rows"]])
    report["strict_device_span_consistency"] = check_span_rows([r for q, _ in reference for r in q["rows"]])
    report["device_span_consistency_by_phase"] = {
        phase: check_span_rows([r for q, _ in samples for r in q["rows"] if r["phase"] == phase])
        for phase in ("prefill", "decode")
    }
    report["state_finiteness"] = _state_finiteness(samples)
    report["strict_state_finiteness"] = _state_finiteness(reference)
    if aligned:
        rows = _scorer_rows(reference[0][0]['rows'])
        with frozen_scorer(root, base) as (frozen, scorer):
            report["scorer"] = scorer
            (frozen / "rows.json").write_text(json.dumps(rows))
            np.save(frozen / "strict.npy", reference[0][1]); np.save(frozen / "candidate.npy", samples[0][1])
            # Only the adapter invocation is new; all metrics and thresholds
            # come from the existing frozen profile evaluator.
            script = frozen / "smoke.py"
            script.write_text('import sys,json,numpy as np\nfrom pathlib import Path\nsys.path.insert(0,str(Path(__file__).parent))\n'
                'from hipengine.benchmark.execution_profiles import RowDescriptor,compare_profile_logits\n'
                'rows=[RowDescriptor(**r) for r in json.loads(Path("rows.json").read_text())]\n'
                'result=compare_profile_logits(np.load("strict.npy"),np.load("candidate.npy"),rows)\n'
                'Path("result.json").write_text(json.dumps(result,allow_nan=False))\n')
            try:
                result = subprocess.run([sys.executable, "-I", str(script)], cwd=frozen, capture_output=True, text=True,
                    timeout=120, env={k:v for k,v in os.environ.items() if not k.startswith("PYTHON")})
            except subprocess.TimeoutExpired as exc:
                raise ValueError("frozen numerical smoke exceeded replay timeout") from exc
            if result.returncode: raise ValueError("frozen numerical smoke failed: " + result.stderr[-2000:])
            report["numerical"] = json.loads((frozen / "result.json").read_text())
    elif not reasons:
        report["reasons"].append("free-running input schedules diverged; collect teacher-forced evidence instead")
    if any(file_digest(r["path"]) != r["sha256"] for r in inputs):
        raise ValueError("quality input hash changed during comparison")
    return report
