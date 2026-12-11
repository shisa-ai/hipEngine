"""Verify the Hy4 paired chat-task capture without loading GPU weights."""
import argparse
from collections import Counter
import json
from pathlib import Path

from hipengine.generation.hy4_gguf import Hy4GGUFGenerator
from hipengine.loading.gguf import scan_gguf
from rocblas_mla_value_tasks import ARMS, MAX_TOKENS, cases, compare, file_digest


def verify(report):
    assert report['status'] == 'complete' and report['production_admission'] is False
    assert (report['max_tokens'], report['temperature'], report['seed']) == (MAX_TOKENS, 0, 0)
    script, model, source_path = map(Path, report['command'][1:4])
    assert file_digest(script) == report['script_sha256']
    assert file_digest(source_path) == report['category_report_sha256']
    source = json.loads(source_path.read_bytes())
    for key in ('backend', 'host', 'gpu', 'kernel', 'model_shards', 'environment', 'kv', 'quant',
                'rocblas_version', 'context'):
        assert report[key] == source[key], key
    assert model.resolve() == Path(source['model_shards'][0]['path']).resolve()
    fixtures = dict(canonical=Path(source['command'][5]), heldout=Path(source['command'][6]))
    assert all(file_digest(p) == source['inputs_sha256'][str(p)] for p in fixtures.values())
    gen = Hy4GGUFGenerator(model_path=model, weight_index=scan_gguf(model), backend=report['backend'],
                           max_sequence_length=report['context'])
    try:
        expected = list(cases(gen, fixtures))
        assert Counter(c['suite'] for c, _ in expected) == {'canonical': 10, 'heldout': 8}
        by_scope = {}
        for i, ((want, tokens), got) in enumerate(zip(expected, report['cases'], strict=True)):
            assert all(got[k] == value for k, value in want.items()), got['id']
            assert tuple(got['order']) == (ARMS if i % 2 == 0 else ARMS[::-1])
            assert set(got['arms']) == set(ARMS)
            full, tail = divmod(len(tokens), 32)
            paths = {'short': 168, 'eligible': (full - 4) * 42}
            if tail > 1:
                paths['partial'] = 42
            for arm in ARMS:
                record = got['arms'][arm]
                ids = record['token_ids']
                assert 0 < len(ids) <= MAX_TOKENS and all(0 <= t < gen.model.config.vocab for t in ids)
                assert record['paths'] == paths and paths['eligible'] > 0
                assert record['rocblas_calls'] == (paths['eligible'] if arm == 'rocblas' else 0)
                if record['finish'] == 'eos':
                    assert ids[-1] == gen.tokenizer.eos_token_id
                    visible = ids[:-1]
                else:
                    assert record['finish'] == 'length' and len(ids) == MAX_TOKENS
                    visible = ids
                assert gen.tokenizer.eos_token_id not in visible
                assert record['text'] == gen.detokenize(visible)
            assert got['comparison'] == compare(*(got['arms'][arm] for arm in ARMS))
            by_scope.setdefault(f"{got['suite']}/{got['category']}", Counter())[got['comparison']['status']] += 1
    finally:
        gen.close()
    counts = Counter(c['comparison']['status'] for c in report['cases'])
    assert report['summary'] == counts
    return dict(summary=counts, scopes=by_scope, completed_pairs=counts['equivalent'],
                differing=[c['id'] for c in report['cases'] if c['comparison']['status'] == 'review'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.report.read_bytes())), indent=2))
