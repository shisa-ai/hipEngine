"""Verify the current 512-token Hy4 comparison against the previous session."""
import argparse
import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import geometric_mean

from summarize_p512_comparison import compare


def summarize(root, previous, prompts, revision):
    refreshed = compare(root / 'native.json', root / 'llama.json')
    prior = json.loads(previous.read_bytes())
    native, llama = refreshed['runs']
    cases = json.loads(prompts.read_bytes())['cases']
    assert native['cases'] == llama['cases'] == cases
    assert len(cases) == 4 and all(len(c['tokens']) == 512 for c in cases)
    assert native['outputs'] == llama['outputs'] == 33
    assert refreshed['engine_order'] == prior['engine_order']
    for run, old in zip(refreshed['runs'], prior['runs'], strict=True):
        assert run['engine'] == old['engine']
        assert run['revision'] == revision
        assert run['tracked_diff_sha256'] == hashlib.sha256(b'').hexdigest()
        for key in ('host', 'kernel', 'backend', 'hipcc', 'environment', 'context', 'kv',
                    'concurrency', 'quant', 'power_at_start', 'power_at_end',
                    'prompt_fixture_sha256', 'warmup', 'outputs'):
            assert run[key] == old[key], (run['engine'], key)
        assert run['model_shards'] == [
            {k: v for k, v in shard.items() if k != 'previously_verified_sha256'}
            for shard in old['model_shards']
        ]
        assert run['command'][:-1] == old['command'][:-1]
        expected = {(r['case'], r['repeat']): r for r in old['rows']}
        for row in run['rows']:
            control = expected[row['case'], row['repeat']]
            assert row['output_ids'] == control['output_ids']
            assert isclose(row['prefill_tok_s'], 512 / row['prefill_s'])
            assert isclose(row['decode_tok_s'], 32 / row['decode_s'])
            if run is native:
                assert row['prefill_rows'] == control['prefill_rows'] == 32
                for key in ('dense_tiles', 'selected_tiles', 'selected_codecs'):
                    assert row[key] == control[key], key
    prior_llama = prior['runs'][1]
    for key in ('llama_binary_sha256', 'llama_source_revision', 'server_command'):
        assert llama[key] == prior_llama[key], key
    digests = json.loads((root / 'llama-digests.json').read_bytes())
    assert digests == {Path(llama['server_command'][0]).name: llama['llama_binary_sha256'],
                       **prior['llama_library_sha256']}
    assert all(r['first_different_output_index'] is None for r in refreshed['comparison'])
    old_cases = {r['case']: r['medians'] for r in prior['comparison']}
    current = {r['case']: r['medians'] for r in refreshed['comparison']}
    assert current.keys() == old_cases.keys()
    ratios = {'llama_over_hipengine_geomean': {}, 'hipengine_over_previous_session_geomean': {}}
    for phase in ('prefill', 'decode'):
        metric = f'{phase}_tok_s'
        ratios['llama_over_hipengine_geomean'][phase] = geometric_mean(
            r['llama.cpp'][metric] / r['hipengine'][metric] for r in current.values())
        ratios['hipengine_over_previous_session_geomean'][phase] = geometric_mean(
            r['hipengine'][metric] / old_cases[name]['hipengine'][metric] for name, r in current.items())
    return dict(refreshed, **ratios, cases=cases, status='complete', gpu=prior['gpu'],
                model_revision=prior['model_revision'], ssd_engram=prior['ssd_engram'],
                llama_library_sha256=prior['llama_library_sha256'], previous_session=previous.name,
                quality_scope='All 24 greedy continuations match across engines and sessions. No full-logit or task-quality equivalence claim.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('previous', type=Path)
    parser.add_argument('prompts', type=Path, help='comparison artifact with exact prompt IDs')
    parser.add_argument('revision')
    args = parser.parse_args()
    print(json.dumps(summarize(args.root, args.previous, args.prompts, args.revision), separators=(',', ':')))
