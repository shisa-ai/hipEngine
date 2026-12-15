"""Teacher-forced numerical pilot for the Hy4 rocBLAS prefill candidate."""
import argparse
from collections import Counter
from contextlib import ExitStack, closing
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np

from expert_q4_mmq_quality import digest_arrays, summarize
from hipengine import LLM, SamplingParams
from hipengine.benchmark.execution_profiles import EvaluationThresholds
from hipengine.benchmark.quant_quality_metrics import per_row_metrics
from hipengine.core.memory import DeviceMemoryArena
from hipengine.core.rocblas import Rocblas
from hipengine.loading.hy4_engram import EngramRowReader
from hipengine.runtime.hy4_runner import Hy4Session
from rocblas_mla_ab import ENGINE, MIN_PREFIX, contiguous_prefix, route
from rocblas_mla_screen import candidate


def capture(gen, case, steps, gpu=None, teacher=None):
    cfg, weights = gen.model.config, gen.weights
    tokens = tuple(case['tokens'])
    s = Hy4Session(cfg, weights, gen.engram, len(tokens) + steps, prompt_length=len(tokens))
    attend_chunk, select, read = Hy4Session._attend_chunk, Hy4Session._indexer_select, EngramRowReader.read_rows
    paths, sparse, engram = Counter(), {}, sha256()

    def attend(owner, layer, positions, query, latent, kr, index, sinks, scale, base):
        assert owner is s and int(positions[0]) == s.position and int(positions[-1]) < len(tokens)
        reason = route(s, layer, s.position, len(query))
        paths[reason] += 1
        if gpu is None or reason != 'eligible':
            return attend_chunk(owner, layer, positions, query, latent, kr, index, sinks, scale, base)
        keys, lengths = contiguous_prefix(s, layer, positions, latent, kr, index, base)
        assert keys.flags.c_contiguous and query.flags.c_contiguous
        return candidate(gpu[0], weights.runtime, gpu[1], query, keys, lengths, cfg.kv_rank, sinks, scale)

    def indexer(owner, layer, position, *operands):
        assert owner is s
        active = select(owner, layer, position, *operands)
        if not isinstance(active, slice):
            assert position >= cfg.index_top_k and len(active) <= cfg.index_top_k
            assert np.unique(active).size == len(active) and active.min() >= 0 and active.max() == position
            sparse[layer, position] = (sha256(active.astype('<i8').tobytes()).hexdigest(),
                                       sha256(np.sort(active).astype('<i8').tobytes()).hexdigest())
        return active

    def read_rows(owner, ids, valid=None):
        assert owner is gen.engram and valid is not None
        engram.update(np.asarray(ids.shape, dtype='<i8').tobytes())
        engram.update(ids.astype('<i8').tobytes())
        engram.update(valid.tobytes())
        return read(owner, ids, valid)

    width = weights.prefill_rows
    assert width == 32
    markers = {len(tokens): 'prefill_last'}
    if case['suite'] == 'boundary':
        for tag, pos in (('sliding', cfg.window), ('sparse', cfg.index_top_k)):
            for offset, suffix in ((-1, 'before'), (0, 'at'), (1, 'after')):
                markers[pos + offset + 1] = f'{tag}_{suffix}'
    cuts = sorted(set(range(width, len(tokens), width)) | markers.keys())
    rows, state, labels = [], [], []

    def record(logits, phase):
        assert logits.shape == (cfg.vocab,) and np.isfinite(logits).all()
        rows.append(logits)
        state.append((s.position, s.history, phase))

    with patch.object(Hy4Session, '_attend_chunk', attend), patch.object(Hy4Session, '_indexer_select', indexer), \
         patch.object(EngramRowReader, 'read_rows', read_rows):
        start = 0
        for end in cuts:
            logits = s.prefill_chunk(tokens[start:end], logits=end in markers)
            assert s.position == end and not s.failed
            if end in markers:
                record(logits, markers[end])
            start = end
        for i in range(steps + 1):
            label = int(logits.argmax()) if teacher is None else teacher[i]
            labels.append(label)
            if i != steps:
                logits = s.step(label)
                record(logits, 'first_decode' if i == 0 else 'decode')
    assert s.position == len(tokens) + steps and not s.failed
    assert s.history == (*tokens, *labels[:-1])[-(cfg.engram.ngram_size - 1):]
    expected = Counter()
    for start, end in zip([0, *cuts[:-1]], cuts, strict=True):
        if end - start == 1:
            continue
        for sliding, indexed in zip(cfg.sliding, cfg.indexed, strict=True):
            if end - start != width:
                key = 'partial'
            elif sliding and end > cfg.window:
                key = 'wrap'
            elif indexed and end > cfg.index_top_k:
                key = 'sparse'
            else:
                key = 'short' if start < MIN_PREFIX else 'eligible'
            expected[key] += 1
    assert paths == expected
    assert {layer for layer, _ in sparse} == ({i for i, indexed in enumerate(cfg.indexed) if indexed}
                                               if case['suite'] == 'boundary' else set())
    cache = [keys[:s.position] for keys in s.keys]
    for pools, values, gates in s.pools.values():
        complete, partial = divmod(s.position, cfg.pool)
        cache.extend((pools[:complete], values[:partial], gates[:partial]))
    return dict(logits=np.stack(rows), state=state, labels=labels, paths=dict(paths), sparse=sparse,
                engram=engram.hexdigest(), cache=digest_arrays(cache))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'timing', 'boundary_reference', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    timing = json.loads(args.timing.read_bytes())
    boundary, = [c for c in json.loads(args.boundary_reference.read_bytes())['cases'] if c['suite'] == 'boundary']
    assert timing['status'] == 'complete' and timing['engine'] == ENGINE and timing['outputs'] == 33
    assert len(timing['cases']) == 4 and len(boundary['tokens']) == 2061
    subprocess.run(['git', 'diff', '--exit-code', timing['revision'], '--', 'hipengine'], check=True)
    sha = lambda p: sha256(Path(p).read_bytes()).hexdigest()
    assert all(sha(p) == h for p, h in timing['source_sha256'].items())
    assert args.model.resolve() == Path(timing['model_shards'][0]['path']).resolve()
    assert all(Path(s['path']).stat().st_size == s['size'] for s in timing['model_shards'])
    environment = {k: os.environ.get(k) for k in timing['environment']}
    assert environment == timing['environment']
    thresholds = EvaluationThresholds()
    steps = timing['outputs'] - 1
    report = dict(status='running', production_admission=False, scope='Same-quant teacher-forced pilot, not a task-quality gate.',
                  command=[sys.executable, *sys.argv], timing_sha256=sha(args.timing),
                  boundary_reference_sha256=sha(args.boundary_reference), script_sha256=sha(__file__),
                  revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                  environment=environment, limits=thresholds.to_dict(), cases=[], rows=[])

    def save():
        temp = args.output.with_suffix('.tmp')
        temp.write_text(json.dumps(report, separators=(',', ':')) + '\n')
        temp.replace(args.output)

    max_context = 2304
    llm = LLM(args.model, backend='hip_gfx1151', max_sequence_length=max_context, max_active_requests=1)
    try:
        llm.prepare()
        gen = llm._get_text_generator()
        rt, cfg = gen.weights.runtime, gen.model.config
        rows, heads, rank = gen.weights.prefill_rows, max(cfg.heads), cfg.kv_rank
        hidden = rank + cfg.rope
        sizes = tuple(4 * n for n in (rows * heads * hidden, max_context * hidden,
                                       rows * heads * max_context, rows * heads * rank))
        with ExitStack() as resources:
            blas = resources.enter_context(closing(Rocblas.load()))
            report['rocblas_version'] = blas.version_string()
            assert {r['rocblas_version'] for r in timing['rows']} == {report['rocblas_version']}
            arena = resources.enter_context(closing(DeviceMemoryArena.create(sum(sizes) + 4 * 4096, runtime=rt)))
            gpu = blas, tuple(arena.allocate(size).ptr for size in sizes)
            save()
            for case in [*(dict(c, suite='timed') for c in timing['cases']), boundary]:
                name = case['id']
                ref = capture(gen, case, steps)
                cand = capture(gen, case, steps, gpu, ref['labels'])
                for key in ('state', 'labels', 'paths', 'engram'):
                    assert cand[key] == ref[key], (name, key)
                assert cand['sparse'].keys() == ref['sparse'].keys()
                other = next(c for c in timing['cases'] if c['id'] != name)
                llm.generate_detailed(other['tokens'][:33], SamplingParams(max_tokens=2, temperature=0, ignore_eos=True))
                replay = capture(gen, case, steps, gpu, ref['labels'])
                for key in ('state', 'labels', 'paths', 'engram', 'sparse', 'cache'):
                    assert replay[key] == cand[key], (name, key)
                ref_hash, cand_hash = (digest_arrays((r['logits'],)) for r in (ref, cand))
                assert cand_hash == digest_arrays((replay['logits'],))
                del replay
                if case['suite'] == 'timed':
                    host, device = [next(r for r in timing['rows'] if r['case'] == name and r['arm'] == arm)
                                    for arm in ('host', 'rocblas')]
                    assert host['output_ids'] == device['output_ids'] == ref['labels']
                    assert ref_hash == host['logits_sha256'] and cand_hash == device['logits_sha256'], name
                    assert cand['paths'].get('eligible', 0) == device['paths'].get('rocblas', 0)
                labels = ref['logits'].argmax(axis=1)
                metrics = per_row_metrics(ref['logits'], cand['logits'], labels)
                for i, (position, _, transition) in enumerate(ref['state']):
                    report['rows'].append(dict(case=name, category=case['category'], suite=case['suite'],
                        depth=len(case['tokens']), position=position, transition=transition, kl_nats=float(metrics['kl_nats'][i]),
                        top1=bool(metrics['top1_equal'][i]), teacher_top1=int(labels[i]),
                        candidate_top1=int(cand['logits'][i].argmax()), max_abs_logit_delta=float(metrics['max_abs_logit_delta'][i])))
                report['cases'].append(dict(id=name, prompt_tokens=len(case['tokens']),
                    prompt_sha256=sha256(np.asarray(case['tokens'], dtype='<i8').tobytes()).hexdigest(),
                    teacher_ids=ref['labels'], paths=cand['paths'], reference_logit_sha256=ref_hash,
                    candidate_logit_sha256=cand_hash, replay_exact=True, engram_trace_equal=True,
                    sparse_calls=len(ref['sparse']),
                    sparse_order_changes=sum(cand['sparse'][k][0] != v[0] for k, v in ref['sparse'].items()),
                    sparse_membership_changes=sum(cand['sparse'][k][1] != v[1] for k, v in ref['sparse'].items())))
                save()
                print(name, 'max KL', float(metrics['kl_nats'].max()), 'top-1', int(metrics['top1_equal'].sum()), flush=True)
    finally:
        llm.close()
    assert len(report['rows']) == 5 * (steps + 1) + 6
    scopes = summarize(report['rows'], thresholds)
    report.update(status='complete', scopes=scopes,
                  numerical_limits_pass=all(r['kl_within_global_limits'] and r['top1_within_scope_limit']
                                           for r in scopes.values()))
    save()
    print(json.dumps(scopes['all']), flush=True)


if __name__ == '__main__':
    main()
