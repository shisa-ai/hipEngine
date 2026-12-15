"""Verify public Hy4 feed-forward grouping dispatch and paired timings."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import geometric_mean, median

ARMS = ('current', 'grouped')
PHASES = ('prefill', 'decode', 'wall')
HELDOUT_PROMPTS = {'general_ja_plan', 'mixed_ja_en_translate'}
HELDOUT_DEPTHS = (129, 321, 577)
PRODUCTION_PROMPTS = {'code_topological_sort', 'general_en_explain'}
PRODUCTION_DEPTHS = (65, 545)
PRODUCTION_ENGINE = 'hy4-ffn-input-production-ab'
DECODE_ENGINE = 'hy4-ffn-input-decode-ab'
DECODE_PRODUCTION_ENGINE = 'hy4-ffn-input-decode-production-ab'
REQUEST_FIXTURE_ENGINES = (PRODUCTION_ENGINE, DECODE_ENGINE, DECODE_PRODUCTION_ENGINE)


def summarize(run, reference, *, heldout_cases=None):
    fixed_fixture = run['engine'] in REQUEST_FIXTURE_ENGINES
    production = run['engine'] in (PRODUCTION_ENGINE, DECODE_PRODUCTION_ENGINE)
    decode_only = run['engine'] in (DECODE_ENGINE, DECODE_PRODUCTION_ENGINE)
    assert run['status'] == 'complete' and (fixed_fixture or run['engine'] == 'hy4-ffn-input-group-ab')
    heldout = heldout_cases is not None
    assert heldout or not fixed_fixture
    cases = heldout_cases if heldout else reference['cases']
    depths = PRODUCTION_DEPTHS if fixed_fixture else HELDOUT_DEPTHS if heldout else (129, 513)
    assert len(cases) == (6 if heldout and not fixed_fixture else 4) and run['cases'] == cases
    assert run['outputs'] == (33 if decode_only else 9) and len(run['rows']) == 4 * len(cases)
    for key in ('host', 'kernel', 'hipcc', 'backend', 'quant', 'kv', 'concurrency', 'context',
                'environment', 'model_shards', 'prompt_fixture_sha256'):
        assert run[key] == reference[key], key
    assert run['power_at_start'] == run['power_at_end']
    order = [(ARMS[0], 0), (ARMS[1], 0), (ARMS[1], 1), (ARMS[0], 1)]
    summaries = []
    for case in cases:
        name, depth = case['id'], len(case['tokens'])
        assert depth in depths and depth % 32 == 1
        rows = [r for r in run['rows'] if r['case'] == name]
        assert [(r['arm'], r['repeat']) for r in rows] == order
        if heldout:
            # Each held-out case takes its own shipping-arm control. Compare
            # kernel metadata with the prior same-schedule benchmark.
            expected_ids = tuple(rows[0]['output_ids'])
            control = next(r for r in reference['rows'] if r['arm'] == 'pairrows')
        else:
            controls = [r for r in reference['rows'] if r['case'] == name and r['arm'] == 'pairrows']
            expected_ids, = {tuple(r['output_ids'][:run['outputs']]) for r in controls}
            control = controls[0]
        digest, = {r['logits_sha256'] for r in rows}
        assert len(digest) == 64 and len(bytes.fromhex(digest)) == 32
        counts = {'32': 41 * (depth // 32), '1': 41 * run['outputs']}
        grouped_counts = {'1': 41 * (run['outputs'] - 1)} if decode_only else counts
        if decode_only:
            prefill_digest, = {r['prefill_logits_sha256'] for r in rows}
            assert len(bytes.fromhex(prefill_digest)) == 32
        for row in rows:
            assert tuple(row['output_ids']) == expected_ids and len(row['output_ids']) == run['outputs']
            assert row['ffn_by_width'] == counts
            assert row['grouped_by_width'] == (grouped_counts if row['arm'] == ARMS[1] else {})
            if fixed_fixture:
                assert row['production_arm'] == ARMS[int(production)]
            for key in ('prefill_rows', 'dense_tiles', 'selected_tiles', 'selected_codecs'):
                assert row[key] == control[key], (name, key)
            assert all(isfinite(row[f'{p}_s']) and row[f'{p}_s'] > 0 for p in PHASES)
            assert isclose(row['wall_s'], row['prefill_s'] + row['decode_s'], rel_tol=1e-9)
            assert isclose(row['prefill_tok_s'], depth / row['prefill_s'], rel_tol=1e-9)
            assert isclose(row['decode_tok_s'], (run['outputs'] - 1) / row['decode_s'], rel_tol=1e-9)
        item = dict(case=name, grouped_by_width=grouped_counts)
        for phase in PHASES:
            times = {arm: median(row[f'{phase}_s'] for row in rows if row['arm'] == arm) for arm in ARMS}
            pairs = [{r['arm']: r[f'{phase}_s'] for r in rows if r['repeat'] == i} for i in range(2)]
            item[phase] = dict(median_s=times, speedup=times[ARMS[0]] / times[ARMS[1]],
                               paired_speedup=[p[ARMS[0]] / p[ARMS[1]] for p in pairs])
        summaries.append(item)
    return dict(cases=summaries, exact_output_and_logits_count=len(run['rows']),
                geomean_speedup={p: geometric_mean(r[p]['speedup'] for r in summaries) for p in PHASES})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('--heldout', action='store_true', help='verify the six held-out prompts and depths')
    args = parser.parse_args()
    run = json.loads(args.run.read_bytes())
    cases = None
    if args.heldout or run['engine'] in REQUEST_FIXTURE_ENGINES:
        from hipengine.loading.gguf import scan_gguf
        from hipengine.tokenization.gguf import Hy4GGUFTokenizer
        from scripts.hy4_ar_bench import ROOT, file_sha256, make_cases

        fixture = ROOT / 'benchmarks/prompts/mtpbench-code-general-ja.jsonl'
        assert file_sha256(fixture) == run['prompt_fixture_sha256']
        info = scan_gguf(Path(run['model_shards'][0]['path']))
        if run['engine'] in REQUEST_FIXTURE_ENGINES:
            depths, prompts = PRODUCTION_DEPTHS, PRODUCTION_PROMPTS
        else:
            depths, prompts = HELDOUT_DEPTHS, HELDOUT_PROMPTS
        cases = make_cases(Hy4GGUFTokenizer.from_gguf_info(info), fixture, depths, prompts)
    print(json.dumps(summarize(run, json.loads(args.reference.read_bytes()), heldout_cases=cases), indent=2))
