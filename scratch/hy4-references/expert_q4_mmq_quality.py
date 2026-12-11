"""Teacher-forced pilot for compact Q4_K gate/up; never changes default dispatch."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np

from expert_q4_mmq_ab import CompactGateUp
from hipengine import LLM, SamplingParams
from hipengine.benchmark.execution_profiles import EvaluationThresholds
from hipengine.benchmark.quant_quality_metrics import per_row_metrics
from hipengine.kernels.backends import hip_target_arch_environment
from hipengine.kernels.hip_gfx1100.quant import gguf_q4_k_q8_1_selected_prefill as mmq
from hipengine.loading.hy4_engram import EngramRowReader
from hipengine.runtime.hy4_runner import Hy4Session
from hipengine.runtime.hy4_weights import Hy4Weights

TRANSITIONS = 28


def digest_arrays(arrays):
    digest = sha256()
    for a in arrays:
        assert np.isfinite(a).all()
        digest.update(memoryview(np.ascontiguousarray(a)).cast('B'))
    return digest.hexdigest()


def capture(gen, case, compact=None, teacher=None):
    cfg, w = gen.model.config, gen.weights
    tokens = tuple(case['tokens'])
    width = w.prefill_rows
    assert width == 32
    s = Hy4Session(cfg, w, gen.engram, len(tokens) + TRANSITIONS)
    original, select, read = Hy4Weights.selected_pair, Hy4Session._indexer_select, EngramRowReader.read_rows
    sparse, engram = {}, sha256()
    calls = compact_calls = 0

    def pair(owner, first, second, x, ids):
        nonlocal calls, compact_calls
        assert owner is w
        calls += 1
        if compact is not None and ids.ndim == 2 and len(ids) == width:
            assert s.position < len(tokens)
            compact_calls += 1
            return compact(owner, first, second, x, ids)
        return original(owner, first, second, x, ids)

    def indexer(session, layer, position, *operands):
        assert session is s
        active = select(session, layer, position, *operands)
        if not isinstance(active, slice):
            assert cfg.index_top_k <= position and len(active) <= cfg.index_top_k
            assert len(np.unique(active)) == len(active) and active.min() >= 0 and active.max() == position
            sparse[layer, position] = (sha256(active.astype('<i8').tobytes()).hexdigest(),
                                       sha256(np.sort(active).astype('<i8').tobytes()).hexdigest())
        return active

    def read_rows(owner, ids, valid=None):
        assert owner is gen.engram and valid is not None
        engram.update(np.asarray(ids.shape, dtype='<i8').tobytes())
        engram.update(ids.astype('<i8').tobytes())
        engram.update(valid.tobytes())
        return read(owner, ids, valid)

    cuts = set(range(width, len(tokens), width)) | {len(tokens)}
    markers = {len(tokens): 'prefill_last'}
    if case['suite'] == 'boundary':
        for tag, pos in (('sliding', cfg.window), ('sparse', cfg.index_top_k)):
            for offset, where in ((-1, 'before'), (0, 'at'), (1, 'after')):
                markers[pos + offset + 1] = f'{tag}_{where}'
        cuts.update(markers)
    rows, controls, labels = [], [], []

    def record(logits, tag):
        assert logits.shape == (cfg.vocab,) and np.isfinite(logits).all()
        rows.append(logits)
        controls.append((s.position, s.history, tag))

    full_chunks = 0
    with patch.object(Hy4Weights, 'selected_pair', pair), patch.object(Hy4Session, '_indexer_select', indexer), \
            patch.object(EngramRowReader, 'read_rows', read_rows):
        start = 0
        for end in sorted(cuts):
            full_chunks += end - start == width
            logits = s.prefill_chunk(tokens[start:end], logits=end in markers)
            assert s.position == end and not s.failed
            if end in markers:
                record(logits, markers[end])
            start = end
        for i in range(TRANSITIONS + 1):
            label = int(logits.argmax()) if teacher is None else teacher[i]
            labels.append(label)
            if i < TRANSITIONS:
                logits = s.step(label)
                record(logits, 'first_decode' if i == 0 else 'decode')
    assert s.position == len(tokens) + TRANSITIONS and not s.failed
    assert s.history == (*tokens, *labels[:-1])[-(cfg.engram.ngram_size - 1):]
    layers = cfg.layers - cfg.dense_layers
    assert calls == (len(cuts) + TRANSITIONS) * layers
    assert compact_calls == (full_chunks * layers if compact is not None else 0)
    assert {layer for layer, _ in sparse} == ({i for i, indexed in enumerate(cfg.indexed) if indexed}
                                               if case['suite'] == 'boundary' else set())
    arrays = [keys[:s.position] for keys in s.keys]
    for pools, values, gates in s.pools.values():
        complete, partial = divmod(s.position, cfg.pool)
        arrays.extend((pools[:complete], values[:partial], gates[:partial]))
    return dict(logits=np.stack(rows), labels=labels, controls=controls, calls=calls, compact_calls=compact_calls,
                sparse=sparse, engram=engram.hexdigest(), state=digest_arrays(arrays))


def summarize(rows, thresholds):
    groups = defaultdict(list)
    for row in rows:
        groups['all'].append(row)
        for key in ('suite', 'category', 'depth', 'transition'):
            groups[f'{key}={row[key]}'].append(row)
    summary = {}
    for group, entries in groups.items():
        kl = np.array([r['kl_nats'] for r in entries])
        top1 = sum(r['top1'] for r in entries) / len(entries)
        mean, maximum = float(kl.mean()), float(kl.max())
        p95, p99 = map(float, np.percentile(kl, (95, 99)))
        kl_ok = (mean <= thresholds.mean_kl_max and p95 <= thresholds.p95_kl_max
                 and p99 <= thresholds.p99_kl_max and maximum <= thresholds.max_kl_max)
        top1_ok = top1 >= (thresholds.top1_min if group == 'all' else thresholds.per_scope_top1_min)
        summary[group] = dict(rows=len(entries), mean_kl=mean, p95_kl=p95, p99_kl=p99, max_kl=maximum,
                              top1=top1, kl_within_global_limits=kl_ok, top1_within_scope_limit=top1_ok)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'timing', 'boundary_reference', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    timing_bytes = args.timing.read_bytes()
    timing = json.loads(timing_bytes)
    boundary_bytes = args.boundary_reference.read_bytes()
    boundary, = [c for c in json.loads(boundary_bytes)['cases'] if c['suite'] == 'boundary']
    assert timing['engine'] == 'expert-q4-mmq-ab' and timing['status'] == 'complete'
    scope = ('hipengine/runtime/hy4_runner.py', 'hipengine/runtime/hy4_weights.py', 'hipengine/kernels',
             'hipengine/core', 'hipengine/loading', 'hipengine/generation', 'hipengine/kernels/cpu_reference')
    subprocess.run(['git', 'diff', '--exit-code', timing['revision'], '--', *scope], check=True)
    source = Path(__file__).parent
    assert all(sha256((source / n).read_bytes()).hexdigest() == h for n, h in timing['driver_sha256'].items())
    assert args.model.resolve() == Path(timing['model_shards'][0]['path']).resolve()
    assert all(Path(s['path']).stat().st_size == s['size'] for s in timing['model_shards'])
    environment = {k: os.environ.get(k) for k in timing['environment']}
    assert environment == timing['environment']
    thresholds = EvaluationThresholds()
    report = dict(status='running', production_admission=False, scope='Teacher-forced pilot, not a task-quality gate',
                  command=[sys.executable, *sys.argv], timing_sha256=sha256(timing_bytes).hexdigest(),
                  boundary_reference_sha256=sha256(boundary_bytes).hexdigest(),
                  script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                  software_reference=timing['revision'], environment=environment, limits=thresholds.to_dict(),
                  cases=[], rows=[])

    def save():
        temp = args.output.with_suffix('.tmp')
        temp.write_text(json.dumps(report, separators=(',', ':')) + '\n')
        temp.replace(args.output)

    with hip_target_arch_environment('gfx1151'):
        library = mmq.build_gguf_q4_k_q8_1_selected_prefill()
    llm = LLM(args.model, backend='hip_gfx1151', max_sequence_length=2304, max_active_requests=1)
    try:
        llm.prepare()
        gen = llm._get_text_generator()
        assert len(boundary['tokens']) == max(gen.model.config.window, gen.model.config.index_top_k) + 13
        assert len(timing['cases']) == 4
        with ExitStack() as resources:
            compact = CompactGateUp(library, resources)
            save()
            for case in [*(dict(c, suite='timed') for c in timing['cases']), boundary]:
                key = case['id']
                ref = capture(gen, case)
                cand = capture(gen, case, compact, ref['labels'])
                assert cand['controls'] == ref['controls'] and cand['calls'] == ref['calls']
                assert cand['engram'] == ref['engram'] and set(cand['sparse']) == set(ref['sparse'])
                neighbor = timing['cases'][0 if key != timing['cases'][0]['id'] else 1]['tokens'][:33]
                llm.generate_detailed(neighbor, SamplingParams(max_tokens=2, temperature=0, ignore_eos=True))
                replay = capture(gen, case, compact, ref['labels'])
                for name in ('controls', 'calls', 'compact_calls', 'engram', 'sparse', 'state'):
                    assert cand[name] == replay[name], (key, name)
                cand_digest = digest_arrays((cand['logits'],))
                assert cand_digest == digest_arrays((replay['logits'],))
                teacher_labels = ref['logits'].argmax(axis=1)
                candidate_labels = cand['logits'].argmax(axis=1)
                first_difference = None
                if case['suite'] == 'timed':
                    rc, cc = [next(r for r in timing['rows'] if r['case'] == key and r['arm'] == a)
                              for a in ('fp32', 'mmq_k32')]
                    assert ref['labels'][:5] == rc['output_ids']
                    assert digest_arrays((ref['logits'][:5],)) == rc['logits_sha256']
                    assert cand['compact_calls'] == cc['compact_gate_up_calls']
                    first_difference = next((i for i in range(5) if candidate_labels[i] != teacher_labels[i]), None)
                    end = 5 if first_difference is None else first_difference + 1
                    assert candidate_labels[:end].tolist() == cc['output_ids'][:end]
                    if first_difference is None or first_difference == 4:
                        assert digest_arrays((cand['logits'][:5],)) == cc['logits_sha256']
                metrics = per_row_metrics(ref['logits'], cand['logits'], teacher_labels)
                for i, (pos, _, transition) in enumerate(ref['controls']):
                    report['rows'].append(dict(case=key, category=case['category'], suite=case['suite'],
                        depth=len(case['tokens']), position=pos, transition=transition, kl_nats=float(metrics['kl_nats'][i]),
                        top1=bool(metrics['top1_equal'][i]), teacher_top1=int(teacher_labels[i]),
                        candidate_top1=int(candidate_labels[i]), reference_margin=float(metrics['reference_margin_logit'][i])))
                report['cases'].append(dict(id=key, prompt_tokens=len(case['tokens']),
                    prompt_sha256=sha256(np.asarray(case['tokens'], dtype='<i8').tobytes()).hexdigest(),
                    teacher_ids=ref['labels'], first_difference=first_difference, compact_calls=cand['compact_calls'],
                    reference_logit_sha256=digest_arrays((ref['logits'],)), candidate_logit_sha256=cand_digest,
                    replay_exact=True, engram_trace_equal=True, sparse_calls=len(ref['sparse']),
                    sparse_order_changes=sum(cand['sparse'][k][0] != v[0] for k, v in ref['sparse'].items()),
                    sparse_membership_changes=sum(cand['sparse'][k][1] != v[1] for k, v in ref['sparse'].items())))
                save()
                print(key, 'rows', len(ref['controls']), 'max KL', float(metrics['kl_nats'].max()),
                      'top-1', int(metrics['top1_equal'].sum()), flush=True)
    finally:
        llm.close()
    assert len(report['rows']) == 5 * (TRANSITIONS + 1) + 6
    report.update(status='complete', scopes=summarize(report['rows'], thresholds))
    save()
    print(json.dumps(report['scopes']['all']), flush=True)


if __name__ == '__main__':
    main()
