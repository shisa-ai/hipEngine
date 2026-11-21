from types import SimpleNamespace

import pytest

from scripts.hy4_ar_bench import checked_output, completion_row, make_cases


def test_hy4_bench_refuses_cached_or_partial_rows():
    timing = dict(prompt_n=2, cache_n=0, predicted_n=3, prompt_ms=10, predicted_ms=20)
    response = dict(tokens_evaluated=2, timings=timing, tokens=[3, 4, 5])
    assert completion_row(response, [1, 2], 3) == ([3, 4, 5], .01, .02)
    for key in ('prompt_n', 'cache_n', 'predicted_n'):
        altered = dict(response, timings={**timing, key: timing[key] + 1})
        with pytest.raises(ValueError, match='complete uncached'):
            completion_row(altered, [1, 2], 3)


def test_hy4_bench_exact_ab_requires_logits_and_output_identity():
    original = dict(case='x', arm='grouped', output_ids=[1], logits_sha256='a')
    scalar = dict(original, arm='independent')
    checked_output([original, scalar], True)
    with pytest.raises(ValueError, match='differ'):
        checked_output([original, dict(scalar, logits_sha256='b')], True)
    with pytest.raises(ValueError, match='differ'):
        checked_output([original, dict(scalar, output_ids=[2])], True)
    with pytest.raises(ValueError, match='missing'):
        checked_output([dict(original, logits_sha256=None)], True)


def test_hy4_bench_constructs_exact_length_token_prefixes(tmp_path):
    fixture = tmp_path / 'cases.jsonl'
    fixture.write_text('{"id":"a","category":"code","messages":[{"content":"xy"}]}\n')
    cases = make_cases(SimpleNamespace(encode=lambda text: list(map(ord, text))), fixture, (3, 6), {'a'})
    assert [case['id'] for case in cases] == ['a-p3', 'a-p6']
    assert cases[0]['tokens'] == cases[1]['tokens'][:3] == list(map(ord, 'xy\n'))
    with pytest.raises(ValueError, match='unknown prompt'):
        make_cases(None, fixture, (3,), {'absent'})
