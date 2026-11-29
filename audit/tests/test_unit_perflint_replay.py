"""Small known replay corpus: controls count equally with positive cases."""
import json
from pathlib import Path

from audit.hipaudit.perflint.source import analyze_source


def test_replay_reports_misses_false_positives_and_parse_errors(tmp_path):
    from audit.hipaudit.perflint.replay import replay_corpus
    path = tmp_path / 'cases.json'
    path.write_text(json.dumps({'schema_version': 1, 'cases': [
        {'id': 'miss', 'source': 'def decode(): pass', 'expected': ['PERF003']},
        {'id': 'extra', 'source': 'import ctypes\ndef step(): ctypes.CDLL("x")', 'expected': []},
        {'id': 'parse', 'source': 'def broken(', 'expected': []}]}))
    result = replay_corpus(path)
    assert result['status'] == 'failed'
    assert result['summary'] == dict(cases=3, true_positives=0, false_positives=1, false_negatives=1)
    assert not result['cases'][2]['matched']


def test_known_replay_corpus():
    path = Path(__file__).resolve().parents[1] / 'fixtures/perflint/replay.json'
    corpus = json.loads(path.read_text())
    from audit.hipaudit.perflint.replay import replay_corpus
    replay = replay_corpus(path)
    assert replay['status'] == 'passed'
    native = next(case for case in replay['cases'] if case['id'] == 'lane-reduction-small-control')
    assert native['analysis_status'] == 'partial'
    assert 'macros' in native['coverage_reason']
    assert native['matched']  # Expected lexical result, not complete native coverage.
    assert corpus['schema_version'] == 1
    assert len({c['id'] for c in corpus['cases']}) == len(corpus['cases'])
    for case in corpus['cases']:
        result = analyze_source(case['source'], case.get('path', 'hipengine/runtime/replay.py'))
        actual = {f['rule_id'] for f in result['findings']}
        assert actual == set(case['expected']), (case['id'], actual)
