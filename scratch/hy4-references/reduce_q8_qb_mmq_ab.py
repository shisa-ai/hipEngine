"""Verify the Hy4 Q-B tiled timing run against the saved public control."""
import argparse
from collections import Counter
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import geometric_mean, median

ARMS = ('fp32', 'd4x3_tile64')
REPAIR_CASE = 'general_en_plan-p513'


def join_timeout_run(first, repair):
    """Combine complete per-case pairs without mixing measurements within a case."""
    assert first['status'] == 'running' and len(first['rows']) == 12
    assert repair['status'] == 'complete' and len(repair['rows']) == 4
    case, = [case for case in first['cases'] if case['id'] == REPAIR_CASE]
    assert repair['cases'] == [case]
    assert {row['case'] for row in repair['rows']} == {REPAIR_CASE}
    assert {row['case'] for row in first['rows']} == {c['id'] for c in first['cases']} - {REPAIR_CASE}
    for key in ('engine', 'host', 'kernel', 'hipcc', 'backend', 'quant', 'kv', 'concurrency',
                'context', 'revision', 'tracked_diff_sha256', 'power_at_start', 'environment',
                'model_shards', 'prompt_fixture_sha256', 'outputs', 'warmup'):
        assert first[key] == repair[key], key
    assert repair['power_at_start'] == repair['power_at_end']
    # The timed-out process did not sample end power or finalize peak memory.
    # Do not combine memory readings or impute an end power for that process.
    return dict(first, status='complete', rows=[*first['rows'], *repair['rows']])


def summarize(run, reference):
    assert run['status'] == 'complete' and run['engine'] == 'q8-qb-mmq-ab'
    assert run['outputs'] == 5 and len(run['rows']) == 16
    assert run['cases'] == reference['cases'] and len(run['cases']) == 4
    for key in ('host', 'kernel', 'hipcc', 'backend', 'quant', 'kv', 'concurrency',
                'environment', 'model_shards', 'prompt_fixture_sha256'):
        assert run[key] == reference[key], key
    if 'power_at_end' in run:
        assert run['power_at_start'] == run['power_at_end']
    cases = []
    for case in run['cases']:
        name, depth = case['id'], len(case['tokens'])
        assert depth in (129, 513)
        rows = [r for r in run['rows'] if r['case'] == name]
        assert [(r['arm'], r['repeat']) for r in rows] == [(ARMS[0], 0), (ARMS[1], 0), (ARMS[1], 1), (ARMS[0], 1)]
        expected, = {tuple(r['output_ids'][:5]) for r in reference['rows'] if r['case'] == name}
        control = next(r for r in reference['rows'] if r['case'] == name and r['arm'] == 'pairrows')
        eligible = {'1024x8192': 12 * (depth // 32), '1024x16384': 30 * (depth // 32)}
        for row in rows:
            assert len(row['output_ids']) == 5 and len(bytes.fromhex(row['logits_sha256'])) == 32
            assert row['eligible'] == eligible
            assert row['candidate'] == (eligible if row['arm'] == ARMS[1] else {})
            for key in ('prefill_rows', 'dense_tiles', 'selected_tiles', 'selected_codecs'):
                assert row[key] == control[key], (name, row['arm'], key)
            for key in ('prefill_s', 'decode_s', 'wall_s'):
                assert isfinite(row[key]) and row[key] > 0, (name, row['arm'], key)
            assert isclose(row['wall_s'], row['prefill_s'] + row['decode_s'], rel_tol=1e-9)
            assert isclose(row['prefill_tok_s'], depth / row['prefill_s'], rel_tol=1e-9)
            assert isclose(row['decode_tok_s'], 4 / row['decode_s'], rel_tol=1e-9)
        replay = {}
        for arm in ARMS:
            (ids, digest), = {(tuple(row['output_ids']), row['logits_sha256']) for row in rows if row['arm'] == arm}
            replay[arm] = (ids, digest)
        assert replay[ARMS[0]][0] == expected
        r = dict(case=name, greedy_match=replay[ARMS[0]][0] == replay[ARMS[1]][0],
                 logit_hash_match=replay[ARMS[0]][1] == replay[ARMS[1]][1])
        for phase in ('prefill', 'decode', 'wall'):
            samples = {arm: median(row[f'{phase}_s'] for row in rows if row['arm'] == arm) for arm in ARMS}
            r[phase] = dict(median_s=samples, speedup=samples[ARMS[0]] / samples[ARMS[1]])
        cases.append(r)
    assert Counter(len(c['tokens']) for c in run['cases']) == {129: 2, 513: 2}
    return dict(cases=cases, geomean_speedup={phase: geometric_mean(r[phase]['speedup'] for r in cases)
                                              for phase in ('prefill', 'decode', 'wall')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('--repair', type=Path, help='complete run for the single missing case')
    args = parser.parse_args()
    run = json.loads(args.run.read_bytes())
    if args.repair is not None:
        run = join_timeout_run(run, json.loads(args.repair.read_bytes()))
    else:
        assert run['power_at_start'] == run['power_at_end']
    print(json.dumps(summarize(run, json.loads(args.reference.read_bytes())), indent=2))
