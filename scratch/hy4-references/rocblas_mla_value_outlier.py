"""Reproduce and diagnose the rows above the Hy4 value-only review boundary."""
import argparse
from contextlib import ExitStack, closing
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np

from hipengine import LLM
from hipengine.benchmark.quant_quality_metrics import per_row_metrics
from hipengine.core.memory import DeviceMemoryArena
from hipengine.core.rocblas import Rocblas
from hipengine.runtime.hy4_runner import Hy4Session
import rocblas_mla_quality as replay
from rocblas_mla_value_categories import file_digest
from rocblas_mla_value_screen import candidate


def live_cache(s):
    complete, partial = divmod(s.position, s.cfg.pool)
    return [*[(f'keys.{i}', k[:s.position]) for i, k in enumerate(s.keys)],
            *((f'indexer.{i}.{kind}', array[:live]) for i, buffers in s.pools.items()
              for kind, array, live in zip(('pool', 'values', 'gates'), buffers,
                                          (complete, partial, partial), strict=True))]


def capture_checked(gen, case, steps, positions, gpu=None, teacher=None):
    step = Hy4Session.step
    checks = {}

    def observe(s, *args, **kwargs):
        result = step(s, *args, **kwargs)
        if s.position in positions:
            assert s.position not in checks and not s.failed
            arrays = live_cache(s)
            assert all(np.isfinite(a).all() for _, a in arrays)
            checks[s.position] = dict(finite=True, arrays=len(arrays), scalars=sum(a.size for _, a in arrays))
        return result

    with patch.object(Hy4Session, 'step', observe), patch.object(replay, 'candidate', candidate):
        run = replay.capture(gen, case, steps, gpu, teacher)
    assert checks.keys() == positions
    return run, checks


def top_five(logits):
    ids = np.argsort(-logits, kind='stable')[:5]
    top = logits[ids].astype(np.float64)
    normalization = np.exp(logits.astype(np.float64) - top[0]).sum()
    return dict(ids=ids.tolist(), logits=top.tolist(), margin=float(top[0] - top[1]),
                top1_probability=float(1 / normalization))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'category_report', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    source = json.loads(args.category_report.read_bytes())
    assert source['status'] == 'complete' and source['numerical_limits_pass'] and not source['production_admission']
    assert args.model.resolve() == Path(source['model_shards'][0]['path']).resolve()
    assert all(Path(s['path']).stat().st_size == s['size'] for s in source['model_shards'])
    assert all(file_digest(p) == h for p, h in source['source_sha256'].items())
    assert {k: os.environ.get(k) for k in source['environment']} == source['environment']
    subprocess.run(['git', 'diff', '--exit-code', source['revision'], '--', 'hipengine'], check=True)
    rows = [r for r in source['rows'] if r['kl_nats'] > 0.02]
    assert rows and all(r['transition'] in ('first_decode', 'decode') for r in rows)
    context = source['context']
    report = {k: source[k] for k in ('backend', 'host', 'gpu', 'kernel', 'model_shards', 'environment', 'kv', 'quant')}
    report.update(schema=1, status='complete', production_admission=False,
                  scope='Fixed-continuation numerical diagnosis; no task-quality verdict.', context=context,
                  command=[sys.executable, *sys.argv], category_report_sha256=file_digest(args.category_report),
                  script_sha256=file_digest(__file__), revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'],
                                                                                          text=True).strip(),
                  rows=[])
    with ExitStack() as stack:
        llm = stack.enter_context(closing(LLM(args.model, backend=source['backend'], max_sequence_length=context,
                                               max_active_requests=1)))
        llm.prepare()
        gen = llm._get_text_generator()
        cfg, weights = gen.model.config, gen.weights
        batch, heads = weights.prefill_rows, max(cfg.heads)
        hidden, rank = cfg.kv_rank + cfg.rope, cfg.kv_rank
        sizes = tuple(4 * n for n in (batch * heads * hidden, context * hidden,
                                      batch * heads * context, batch * heads * rank))
        blas = stack.enter_context(closing(Rocblas.load()))
        assert blas.version_string() == source['rocblas_version']
        report['rocblas_version'] = blas.version_string()
        arena = stack.enter_context(closing(DeviceMemoryArena.create(sum(sizes) + 4 * 4096, runtime=weights.runtime)))
        gpu = blas, tuple(arena.allocate(n).ptr for n in sizes)
        for case_id in dict.fromkeys(r['case'] for r in rows):
            case, = [c for c in source['cases'] if c['id'] == case_id]
            targets = {r['position']: r for r in rows if r['case'] == case_id}
            steps = source['steps']
            host, host_checks = capture_checked(gen, case, steps, targets.keys())
            got, candidate_checks = capture_checked(gen, case, steps, targets.keys(), gpu, host['labels'])
            assert host['labels'] == case['teacher_ids']
            assert all(got[k] == host[k] for k in ('labels', 'state', 'paths', 'engram'))
            assert host['paths'] == case['paths'] and host['engram'] == case['engram_sha256']
            assert replay.digest_arrays((host['logits'],)) == case['host_logits']
            assert replay.digest_arrays((got['logits'],)) == case['candidate_repeats'][0]
            assert got['cache'] == case['candidate_cache_sha256']
            for i, (pos, _, phase) in enumerate(host['state']):
                if pos not in targets:
                    continue
                want = targets[pos]
                h, c = host['logits'][i], got['logits'][i]
                stats = per_row_metrics(h[None], c[None], np.asarray([h.argmax()]))
                assert phase == want['transition'] and stats['kl_nats'][0] == want['kl_nats']
                assert host_checks[pos] == candidate_checks[pos]
                host_top, candidate_top = top_five(h), top_five(c)
                overlap = len(set(host_top['ids']) & set(candidate_top['ids']))
                assert overlap / 5 == stats['topk_set_overlap'][0]
                assert host_top['margin'] == stats['reference_margin_logit'][0]
                report['rows'].append(dict(want, host=host_top, candidate=candidate_top,
                                           top5_overlap=overlap, cache=host_checks[pos],
                                           total_variation=float(stats['total_variation'][0])))
    assert len(report['rows']) == len(rows)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(report['rows'], indent=2))


if __name__ == '__main__':
    main()
