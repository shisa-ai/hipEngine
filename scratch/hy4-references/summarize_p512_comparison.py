"""Reduce the same-file Hy4 p512 diagnostic without conflating timing and quality."""
import json
import math
import statistics
import sys
from pathlib import Path


def read_run(path, engine):
    run = json.loads(path.read_text())
    if run['status'] != 'complete' or run['engine'] != engine:
        raise ValueError(f'Incomplete or wrong engine result: {path}')
    if run['power_at_start'] != run['power_at_end']:
        raise ValueError(f'Power profile changed: {path}')
    rows = {}
    for row in run['rows']:
        case = row['case']
        if row['arm'] != 'default' or not all(math.isfinite(row[k]) and row[k] > 0 for k in ('prefill_s', 'decode_s', 'wall_s')):
            raise ValueError(f'Invalid timing row: {engine}, {case}')
        if len(row['output_ids']) != run['outputs']:
            raise ValueError(f'Output length mismatch: {engine}, {case}')
        rows.setdefault(case, []).append(row)
    if set(rows) != {case['id'] for case in run['cases']} or len(rows) != len(run['cases']):
        raise ValueError(f'Case inventory mismatch: {path}')
    for case, samples in rows.items():
        if sorted(row['repeat'] for row in samples) != [0, 1, 2]:
            raise ValueError(f'Missing or duplicate repetition: {engine}, {case}')
        if len({tuple(row['output_ids']) for row in samples}) != 1:
            raise ValueError(f'Output IDs differ across repetitions: {engine}, {case}')
    return run, rows


def compare(native_path, llama_path):
    native, nrows = read_run(native_path, 'hipengine')
    llama, lrows = read_run(llama_path, 'llama.cpp')
    for k in ('cases', 'model_shards', 'host', 'kernel', 'context', 'kv', 'outputs',
              'backend', 'concurrency', 'quant', 'power_at_start', 'prompt_fixture_sha256'):
        if native[k] != llama[k]:
            raise ValueError(f'Unmatched comparison key: {k}')
    comparison = []
    for case in native['cases']:
        cid = case['id']
        keys = ('prefill_s', 'decode_s', 'wall_s')
        ns, ls = nrows[cid], lrows[cid]
        medians = {tag: {key: statistics.median(r[key] for r in rows) for key in keys}
                   for tag, rows in (('hipengine', ns), ('llama.cpp', ls))}
        a, b = ns[0]['output_ids'], ls[0]['output_ids']
        for m in medians.values():
            m.update(prefill_tok_s=len(case['tokens']) / m['prefill_s'],
                     decode_tok_s=(native['outputs'] - 1) / m['decode_s'])
        comparison.append(dict(case=cid, category=case['category'],
                               first_different_output_index=next((i for i,(x,y) in enumerate(zip(a,b,strict=True)) if x != y), None),
                               medians=medians))
    return dict(schema=1, performance_claim=False, scope='same-file diagnostic, not a quality-equivalence or fastest-engine claim',
                engine_order=['hipengine', 'llama.cpp'], comparison=comparison, runs=[native, llama])


if __name__ == '__main__':
    source, reference, output = map(Path, sys.argv[1:])
    output.write_text(json.dumps(compare(source, reference), indent=2) + '\n')
