"""Extend divergent Hy4 chat pairs, preserving the previous greedy prefixes."""
import argparse
from contextlib import ExitStack, closing
import json
import os
from pathlib import Path
import subprocess
import sys

from hipengine import LLM, SamplingParams
from hipengine.core.memory import DeviceMemoryArena
from hipengine.core.rocblas import Rocblas
from rocblas_mla_value_tasks import ARMS, cases, compare, file_digest, generate

MAX_TOKENS = 1536
RUBRICS = {
    'heldout_code_interval_schedule': (
        'Complete syntactically valid Python with the requested function and compact tests.',
        'Return a maximum-size subset, allow touching endpoints, and match the documented tie-break.',
        'Return code only. Inspect code and expected test outcomes without executing the generated code.',
    ),
    'heldout_general_ja_speculative': (
        'Give a technically accurate explanation in Japanese of why speedup is conditional.',
        'Explain acceptance rate and wasted proposals, verification cost, and memory usage.',
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('previous', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    previous = json.loads(args.previous.read_bytes())
    assert previous['status'] == 'complete' and not previous['production_admission']
    assert previous['temperature'] == 0 and previous['seed'] == 0 and previous['max_tokens'] == 384
    script, model, source_path = map(Path, previous['command'][1:4])
    assert file_digest(script) == previous['script_sha256']
    assert file_digest(source_path) == previous['category_report_sha256']
    source = json.loads(source_path.read_bytes())
    assert all(file_digest(p) == h for p, h in source['source_sha256'].items())
    assert all(Path(s['path']).stat().st_size == s['size'] for s in previous['model_shards'])
    assert model.resolve() == Path(previous['model_shards'][0]['path']).resolve()
    assert {k: os.environ.get(k) for k in previous['environment']} == previous['environment']
    subprocess.run(['git', 'diff', '--exit-code', previous['revision'], '--', 'hipengine'], check=True)
    fixtures = dict(canonical=Path(source['command'][5]), heldout=Path(source['command'][6]))
    assert all(file_digest(p) == source['inputs_sha256'][str(p)] for p in fixtures.values())
    prior = {c['id']: c for c in previous['cases'] if c['comparison']['status'] == 'review'}
    assert prior.keys() == RUBRICS.keys()
    assert all(r['finish'] == 'length' and len(r['token_ids']) == previous['max_tokens']
               for c in prior.values() for r in c['arms'].values())
    report = {k: previous[k] for k in ('backend', 'host', 'gpu', 'kernel', 'model_shards', 'environment', 'kv',
                                      'quant', 'context', 'temperature', 'seed', 'rocblas_version')}
    report.update(schema=1, status='running', production_admission=False, max_tokens=MAX_TOKENS,
                  command=[sys.executable, *sys.argv], script_sha256=file_digest(__file__),
                  revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                  previous_sha256=file_digest(args.previous), previous_max_tokens=previous['max_tokens'],
                  paired_rule='No required criterion may regress. If either arm reaches the cap, the pair is indeterminate.',
                  rubrics=RUBRICS, cases=[])
    assert not args.output.exists()

    def save():
        tmp = args.output.with_suffix('.tmp')
        tmp.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
        tmp.replace(args.output)

    with ExitStack() as stack:
        context = report['context']
        llm = stack.enter_context(closing(LLM(model, backend=report['backend'], max_sequence_length=context,
                                               max_active_requests=1)))
        gen = llm._get_text_generator()
        task_cases = [(case, ids) for case, ids in cases(gen, fixtures) if case['id'] in prior]
        for case, ids in task_cases:
            assert len(ids) + MAX_TOKENS - 1 <= context
            assert all(prior[case['id']][k] == v for k, v in case.items())
        assert {c['id'] for c, _ in task_cases} == prior.keys()
        llm.prepare()
        cfg, weights = gen.model.config, gen.weights
        rows, heads = weights.prefill_rows, max(cfg.heads)
        hidden, rank = cfg.kv_rank + cfg.rope, cfg.kv_rank
        sizes = tuple(4 * n for n in (rows * heads * hidden, context * hidden, rows * heads * context,
                                      rows * heads * rank))
        blas = stack.enter_context(closing(Rocblas.load()))
        assert blas.version_string() == report['rocblas_version']
        arena = stack.enter_context(closing(DeviceMemoryArena.create(sum(sizes) + 4 * 4096, runtime=weights.runtime)))
        gpu = blas, tuple(arena.allocate(n).ptr for n in sizes)
        params = SamplingParams(max_tokens=MAX_TOKENS, temperature=report['temperature'], seed=report['seed'])
        save()
        for i, (case, ids) in enumerate(task_cases):
            old = prior[case['id']]
            order = ARMS if i % 2 == 0 else ARMS[::-1]
            arms = {}
            for arm in order:
                got = generate(llm, gen, gpu, ids, params, arm)
                ref = old['arms'][arm]
                assert got['paths'] == ref['paths'] and got['rocblas_calls'] == ref['rocblas_calls']
                assert got['token_ids'][:previous['max_tokens']] == ref['token_ids'], (case['id'], arm)
                arms[arm] = got
                print(case['id'], arm, len(got['token_ids']), got['finish'], 'prefix exact', flush=True)
            report['cases'].append(dict(case, order=order, arms=arms, prefix_exact=True,
                                        comparison=compare(*(arms[arm] for arm in ARMS))))
            save()
    report['status'] = 'complete'
    save()


if __name__ == '__main__':
    main()
