"""Check Hy4 value-only attention on all prompt categories and the KV boundaries."""
import argparse
from contextlib import ExitStack, closing
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np

from hipengine import LLM, SamplingParams
from hipengine.benchmark.execution_profiles import EvaluationThresholds
from hipengine.benchmark.quant_quality_metrics import per_row_metrics
from hipengine.core.memory import DeviceMemoryArena
from hipengine.core.rocblas import Rocblas
from scripts.hy4_ar_bench import make_cases

import rocblas_mla_quality as replay
from rocblas_mla_value_screen import candidate

DEPTHS = (193, 289, 417)
CATEGORIES = {'code', 'general_en', 'general_ja', 'mixed_ja_en'}
STEPS = 28
REPEATS = 3
CONTEXT = 2304


def file_digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def suite_cases(tokenizer, canonical, heldout, boundary):
    cases = []
    for path, suite in ((canonical, 'canonical'), (heldout, 'heldout')):
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        assert {r['category'] for r in records} == CATEGORIES
        category_counts = dict.fromkeys(CATEGORIES, 0)
        for record in records:
            category = record['category']
            depth = DEPTHS[category_counts[category] % len(DEPTHS)]
            category_counts[category] += 1
            row, = make_cases(tokenizer, path, (depth,), {record['id']})
            cases.append(dict(row, suite=suite))
    assert len(cases) == len({c['id'] for c in cases}) == 18
    # Preserve the previous boundary prefix, then exercise a full 32-token
    # chunk beyond sparse onset as well as the instrumented boundary cuts.
    assert len(boundary['tokens']) == 2061
    cases.append(dict(boundary, id='sliding-and-sparse-p2113',
                      tokens=[*boundary['tokens'], *boundary['tokens'][:52]]))
    return cases


def capture_case(llm, generator, gpu, case, neighbors):
    host = replay.capture(generator, case, STEPS)
    repeats = []
    with patch.object(replay, 'candidate', candidate):
        for i in range(REPEATS):
            if i:
                llm.generate_detailed(neighbors[i - 1]['tokens'][:33],
                                      SamplingParams(max_tokens=2, temperature=0, ignore_eos=True))
            run = replay.capture(generator, case, STEPS, gpu, host['labels'])
            assert all(run[k] == host[k] for k in ('state', 'labels', 'paths', 'engram'))
            assert run['sparse'].keys() == host['sparse'].keys()
            digest = replay.digest_arrays((run['logits'],))
            if i:
                assert all(run[k] == first[k] for k in ('cache', 'sparse'))
            else:
                first = run
            repeats.append(digest)
    assert len(set(repeats)) == 1
    assert first['paths'].get('eligible', 0) > 0
    if case['suite'] == 'boundary':
        assert all(first['paths'].get(k, 0) > 0 for k in ('partial', 'wrap', 'sparse'))
    else:
        assert not first['sparse']
    labels = host['logits'].argmax(axis=1)
    stats = per_row_metrics(host['logits'], first['logits'], labels)
    rows = [dict(case=case['id'], suite=case['suite'], category=case['category'],
                 depth=len(case['tokens']), position=position, transition=phase,
                 kl_nats=float(stats['kl_nats'][i]), top1=bool(stats['top1_equal'][i]),
                 teacher_top1=int(labels[i]), candidate_top1=int(first['logits'][i].argmax()),
                 max_abs_logit_delta=float(stats['max_abs_logit_delta'][i]))
            for i, (position, _, phase) in enumerate(host['state'])]
    spans = host['sparse']
    control = dict(case, teacher_ids=host['labels'], paths=host['paths'],
                   host_logits=replay.digest_arrays((host['logits'],)), candidate_repeats=repeats,
                   engram_sha256=host['engram'], candidate_cache_sha256=first['cache'],
                   sparse_calls=len(spans), sparse_order_changes=sum(v[0] != first['sparse'][k][0] for k, v in spans.items()),
                   sparse_membership_changes=sum(v[1] != first['sparse'][k][1] for k, v in spans.items()))
    return control, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'pilot', 'boundary_reference', 'canonical', 'heldout', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    pilot = json.loads(args.pilot.read_bytes())
    assert pilot['status'] == 'complete' and pilot['numerical_limits_pass'] and not pilot['production_admission']
    assert file_digest(args.boundary_reference) == pilot['boundary_reference_sha256']
    assert all(file_digest(p) == h for p, h in pilot['source_sha256'].items())
    assert args.model.resolve() == Path(pilot['model_shards'][0]['path']).resolve()
    assert all(Path(s['path']).stat().st_size == s['size'] for s in pilot['model_shards'])
    assert {k: os.environ.get(k) for k in pilot['environment']} == pilot['environment']
    subprocess.run(['git', 'diff', '--exit-code', pilot['revision'], '--', 'hipengine'], check=True)
    boundary, = [c for c in json.loads(args.boundary_reference.read_bytes())['cases'] if c['suite'] == 'boundary']
    limits = EvaluationThresholds()
    report = {k: pilot[k] for k in ('host', 'gpu', 'backend', 'kernel', 'quant', 'kv', 'model_shards', 'environment')}
    report.update(status='running', production_admission=False, command=[sys.executable, *sys.argv],
                  revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                  context=CONTEXT, steps=STEPS, repeats=REPEATS, limits=limits.to_dict(), rows=[], cases=[],
                  inputs_sha256={str(p): file_digest(p) for p in (args.pilot, args.boundary_reference, args.canonical, args.heldout)},
                  source_sha256={str(Path(__file__).relative_to(Path.cwd())): file_digest(__file__), **pilot['source_sha256']})

    def save():
        temp = args.output.with_suffix('.tmp')
        temp.write_text(json.dumps(report, separators=(',', ':')) + '\n')
        temp.replace(args.output)

    with ExitStack() as resources:
        llm = resources.enter_context(closing(LLM(args.model, backend='hip_gfx1151',
                                                   max_sequence_length=CONTEXT, max_active_requests=1)))
        llm.prepare()
        gen = llm._get_text_generator()
        cases = suite_cases(gen.tokenizer, args.canonical, args.heldout, boundary)
        cfg, weights = gen.model.config, gen.weights
        rows, heads = weights.prefill_rows, max(cfg.heads)
        hidden, rank = cfg.kv_rank + cfg.rope, cfg.kv_rank
        sizes = tuple(4 * n for n in (rows * heads * hidden, CONTEXT * hidden,
                                       rows * heads * CONTEXT, rows * heads * rank))
        blas = resources.enter_context(closing(Rocblas.load()))
        assert blas.version_string() == pilot['rocblas_version']
        report['rocblas_version'] = blas.version_string()
        arena = resources.enter_context(closing(DeviceMemoryArena.create(sum(sizes) + 4 * 4096, runtime=weights.runtime)))
        gpu = blas, tuple(arena.allocate(n).ptr for n in sizes)
        save()
        for i, case in enumerate(cases):
            neighbors = [cases[(i + j) % len(cases)] for j in (1, 2)]
            control, rows = capture_case(llm, gen, gpu, case, neighbors)
            report['cases'].append(control)
            report['rows'].extend(rows)
            save()
            print(case['id'], 'max KL', max(r['kl_nats'] for r in rows), 'top-1', sum(r['top1'] for r in rows), flush=True)
    assert len(report['rows']) == len(cases) * (STEPS + 1) + 6 == 557
    scopes = replay.summarize(report['rows'], limits)
    report.update(status='complete', scopes=scopes,
                  numerical_limits_pass=scopes['all']['kl_within_global_limits']
                  and all(s['top1_within_scope_limit'] for s in scopes.values()))
    save()
    print(json.dumps(scopes['all']), flush=True)


if __name__ == '__main__':
    main()
