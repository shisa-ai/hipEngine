"""Small known replay corpus: controls count equally with positive cases."""
import json
from pathlib import Path

from audit.hipaudit.perflint.source import analyze_source


def test_known_replay_corpus():
    path = Path(__file__).resolve().parents[1] / 'fixtures/perflint/replay.json'
    corpus = json.loads(path.read_text())
    assert corpus['schema_version'] == 1
    assert len({c['id'] for c in corpus['cases']}) == len(corpus['cases'])
    for case in corpus['cases']:
        result = analyze_source(case['source'], 'hipengine/runtime/replay.py')
        actual = {f['rule_id'] for f in result['findings']}
        assert actual == set(case['expected']), (case['id'], actual)
