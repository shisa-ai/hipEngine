"""Verify and summarize the Hy4 rocBLAS public attention A/B."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import geometric_mean, median

from rocblas_mla_ab import ARMS, ENGINE, MIN_PREFIX

PHASES = ('prefill', 'decode', 'wall')


def summarize(run, reference, *, engine=ENGINE, reference_engine='hy4-expert-activation-ab',
              reference_arm='scratch'):
    assert run['status'] == reference['status'] == 'complete'
    assert run['engine'] == engine and reference['engine'] == reference_engine
    for key in ('host', 'kernel', 'hipcc', 'backend', 'quant', 'kv', 'concurrency', 'context',
                'environment', 'model_shards', 'prompt_fixture_sha256', 'cases', 'outputs', 'warmup'):
        assert run[key] == reference[key], key
    assert len(run['cases']) == 4 and len(run['rows']) == 16 and run['outputs'] == 33
    assert run['power_at_start'] == run['power_at_end'] == reference['power_at_start']
    assert len({r['rocblas_version'] for r in run['rows']}) == 1 and run['rows'][0]['rocblas_version']
    cases = []
    for case in run['cases']:
        name, depth = case['id'], len(case['tokens'])
        assert depth in (65, 545) and depth % 32 == 1
        rows = [r for r in run['rows'] if r['case'] == name]
        assert [(r['arm'], r['repeat']) for r in rows] == [
            ('host', 0), ('rocblas', 0), ('rocblas', 1), ('host', 1)]
        controls = [r for r in reference['rows'] if r['case'] == name and r['arm'] == reference_arm]
        assert len(controls) == 2
        control = controls[0]
        geometry = ('prefill_rows', 'dense_tiles', 'selected_tiles', 'selected_codecs')
        outputs = ('prefill_logits_sha256', 'logits_sha256', 'output_ids')
        assert control['prefill_rows'] == 32
        for row in [*rows, *controls]:
            assert all(row[key] == control[key] for key in geometry)
            assert len(row['output_ids']) == run['outputs']
            assert all(len(bytes.fromhex(row[key])) == 32 for key in outputs[:2])
            if row['arm'] != 'rocblas' or depth == 65:
                assert all(row[key] == control[key] for key in outputs), name
        short = min(depth // 32, MIN_PREFIX // 32) * 42
        wrap = max(0, depth // 32 - 512 // 32) * 30
        eligible = depth // 32 * 42 - short - wrap
        for row in rows:
            paths = {'short': short}
            if wrap:
                paths['wrap'] = wrap
            if eligible:
                paths['eligible' if row['arm'] == 'host' else 'rocblas'] = eligible
            assert row['paths'] == paths, (name, row['arm'], row['paths'])
            assert all(isfinite(row[p + '_s']) and row[p + '_s'] > 0 for p in PHASES)
            assert isclose(row['wall_s'], row['prefill_s'] + row['decode_s'], rel_tol=1e-9)
            assert isclose(row['prefill_tok_s'], depth / row['prefill_s'], rel_tol=1e-9)
            assert isclose(row['decode_tok_s'], 32 / row['decode_s'], rel_tol=1e-9)
        a, b = [r for r in rows if r['arm'] == 'rocblas']
        assert all(a[key] == b[key] for key in outputs), name
        first_difference = next((i for i, (x, y) in enumerate(zip(
            a['output_ids'], control['output_ids'], strict=True)) if x != y), None)
        report = dict(case=name, depth=depth, rocblas_calls=eligible, first_difference=first_difference,
                      prefill_logits_match=a['prefill_logits_sha256'] == control['prefill_logits_sha256'],
                      full_logits_match=a['logits_sha256'] == control['logits_sha256'])
        pairs = [{r['arm']: r for r in rows if r['repeat'] == i} for i in range(2)]
        for phase in PHASES:
            key = phase + '_s'
            times = {arm: median(pair[arm][key] for pair in pairs) for arm in ARMS}
            report[phase] = dict(median_s=times, speedup=times['host'] / times['rocblas'],
                                 paired_speedup=[pair['host'][key] / pair['rocblas'][key] for pair in pairs])
        cases.append(report)
    return dict(cases=cases, replay_requests=len(run['rows']),
                greedy_match_cases=sum(r['first_difference'] is None for r in cases),
                by_depth={d: {p: geometric_mean(r[p]['speedup'] for r in cases if r['depth'] == d)
                              for p in PHASES} for d in (65, 545)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.run.read_bytes()), json.loads(args.reference.read_bytes())), indent=2))
