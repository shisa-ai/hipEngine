"""Verify the Hy4 value-only category replay and reconstruct its numerical verdict."""
import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path

from hipengine.benchmark.execution_profiles import EvaluationThresholds
from hipengine.loading.gguf import scan_gguf
from scripts.hy4_ar_bench import Hy4GGUFTokenizer

from rocblas_mla_value_categories import REPEATS, STEPS, file_digest, suite_cases
from rocblas_mla_quality import summarize


def verify(report):
    assert report['status'] == 'complete' and report['production_admission'] is False
    assert (report['repeats'], report['steps']) == (REPEATS, STEPS)
    for field in ('source_sha256', 'inputs_sha256'):
        for path, digest in report[field].items():
            assert file_digest(path) == digest, path
    model, pilot_path, boundary_path, canonical, heldout = map(Path, report['command'][2:7])
    assert set(report['inputs_sha256']) == set(map(str, (pilot_path, boundary_path, canonical, heldout)))
    pilot = json.loads(pilot_path.read_bytes())
    for key in ('backend', 'host', 'gpu', 'kernel', 'model_shards', 'environment', 'quant', 'kv', 'rocblas_version'):
        assert report[key] == pilot[key], key
    assert model.resolve() == Path(report['model_shards'][0]['path']).resolve()
    tokenizer = Hy4GGUFTokenizer.from_gguf_info(scan_gguf(model))
    boundary, = [c for c in json.loads(boundary_path.read_bytes())['cases'] if c['suite'] == 'boundary']
    expected = suite_cases(tokenizer, canonical, heldout, boundary)
    assert Counter(c['suite'] for c in expected) == {'canonical': 10, 'heldout': 8, 'boundary': 1}
    assert len(report['rows']) == 557
    assert {r['case'] for r in report['rows']} == {c['id'] for c in expected}
    for case, want in zip(report['cases'], expected, strict=True):
        assert all(case[k] == want[k] for k in ('id', 'suite', 'category', 'tokens'))
        name, depth = case['id'], len(case['tokens'])
        rows = [r for r in report['rows'] if r['case'] == name]
        positions = [(depth + i, 'prefill_last' if i == 0 else 'first_decode' if i == 1 else 'decode')
                     for i in range(STEPS + 1)]
        if want['suite'] == 'boundary':
            positions[:0] = list(zip((512, 513, 514, 2048, 2049, 2050),
                                     ('sliding_before', 'sliding_at', 'sliding_after',
                                      'sparse_before', 'sparse_at', 'sparse_after'), strict=True))
            assert case['sparse_calls'] == (depth - 2048 + STEPS) * 12
            assert all(case['paths'].get(k, 0) > 0 for k in ('wrap', 'partial', 'sparse'))
        else:
            assert case['sparse_calls'] == 0
            assert case['paths'] == {'short': 168, 'eligible': (depth // 32 - 4) * 42}
        assert 0 <= case['sparse_membership_changes'] <= case['sparse_order_changes'] <= case['sparse_calls']
        assert case['paths']['eligible'] > 0
        assert [(r['position'], r['transition']) for r in rows] == positions
        assert all((r['suite'], r['category'], r['depth']) == (case['suite'], case['category'], depth) for r in rows)
        assert all(isfinite(r['kl_nats']) and r['kl_nats'] >= 0 for r in rows)
        assert all(r['top1'] is (r['teacher_top1'] == r['candidate_top1']) for r in rows)
        assert [r['teacher_top1'] for r in rows[-(STEPS + 1):]] == case['teacher_ids']
        repeats = case['candidate_repeats']
        assert len(repeats) == REPEATS and len(set(repeats)) == 1
        assert all(len(bytes.fromhex(s)) == 32 for s in (*repeats, case['host_logits'],
                                                          case['engram_sha256'], case['candidate_cache_sha256']))
    limits = EvaluationThresholds()
    assert report['limits'] == limits.to_dict()
    scopes = summarize(report['rows'], limits)
    assert report['scopes'] == scopes
    passes = scopes['all']['kl_within_global_limits'] and all(s['top1_within_scope_limit'] for s in scopes.values())
    assert report['numerical_limits_pass'] is passes
    return dict(overall=scopes['all'], numerical_limits_pass=passes,
                top1_misses=sum(not r['top1'] for r in report['rows']),
                worst=max(report['rows'], key=lambda r: r['kl_nats']),
                sparse={k: report['cases'][-1][k] for k in ('sparse_calls', 'sparse_order_changes',
                                                           'sparse_membership_changes')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.report.read_bytes())), indent=2))
