import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import hy4_ar_bench
from scripts.hy4_ar_bench import checked_output, completion_row, make_cases


def test_hy4_bench_refuses_cached_or_partial_rows():
    timing = dict(prompt_n=2, cache_n=0, predicted_n=3, prompt_ms=10, predicted_ms=20)
    response = dict(tokens_evaluated=2, timings=timing, tokens=[3, 4, 5])
    assert completion_row(response, [1, 2], 3) == ([3, 4, 5], .01, .02)
    with pytest.raises(ValueError, match='complete uncached'):
        completion_row(dict(response, truncated=True), [1, 2], 3)
    for key in ('prompt_n', 'cache_n', 'predicted_n'):
        altered = dict(response, timings={**timing, key: timing[key] + 1})
        with pytest.raises(ValueError, match='complete uncached'):
            completion_row(altered, [1, 2], 3)


def test_hy4_stream_windows_count_transitions_and_require_final_result():
    import json

    def event(**fields):
        return b'data: ' + json.dumps(fields).encode() + b'\n'

    events = [event(tokens=[n], stop=False, tokens_predicted=n, timings={'predicted_ms': (n - 1) * 10})
              for n in range(1, 5)]
    final = event(tokens=[], stop=True, tokens_evaluated=2,
                  timings=dict(prompt_n=2, cache_n=0, predicted_n=4, prompt_ms=42, predicted_ms=35))
    result, marks = hy4_ar_bench.stream_completion([*events, final], 2)
    assert completion_row(result, [12, 13], 4) == ([1, 2, 3, 4], .042, .035)
    windows = hy4_ar_bench.decode_windows(marks, 3, .035, 2)
    assert [w['transitions'] for w in windows] == [2, 1]
    assert [w['seconds'] for w in windows] == pytest.approx([.02, .015])
    with pytest.raises(ValueError):
        hy4_ar_bench.stream_completion(events, 2)
    with pytest.raises(ValueError):
        hy4_ar_bench.stream_completion([events[0], events[2], final], 2)
    with pytest.raises(ValueError):
        hy4_ar_bench.decode_windows({}, 3, .035, 2)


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


def test_hy4_bench_hashes_singleton_chunk_tail_once(monkeypatch):
    weights = SimpleNamespace(prefill_rows=1)
    rows = np.arange(6, dtype=np.float32).reshape(2, 3)

    class Session:
        position = 0

        def step(self, token, *, logits=True):
            self.position += 1
            return self._logits(rows[token]) if logits else None

        def _logits(self, row):
            return row

        def prefill_chunk(self, prompt, *, logits=True):
            if len(prompt) == 1:
                return self.step(prompt[0], logits=logits)
            self.position += len(prompt)
            return self._logits(rows[prompt[-1]]) if logits else None

    def generate(prompt, _params):
        session = Session()
        width = weights.prefill_rows
        for offset in range(0, len(prompt), width):
            chunk = prompt[offset:offset + width]
            last = offset + len(chunk) == len(prompt)
            if width == 1:
                session.step(chunk[0], logits=last)
            else:
                session.prefill_chunk(chunk, logits=last)
        session.step(1)
        return (SimpleNamespace(prompt_tokens=len(prompt), generated_token_ids=(1, 2),
                                finish_details=SimpleNamespace(sampler_mode='greedy_fast')),)

    llm = SimpleNamespace(prepare=lambda: None, close=lambda: None, generate_detailed=generate,
                          _get_text_generator=lambda: SimpleNamespace(weights=weights))
    original = Session._logits
    monkeypatch.setattr(hy4_ar_bench, 'Hy4Session', Session)
    monkeypatch.setattr(hy4_ar_bench, 'LLM', lambda *args, **kwargs: llm)
    monkeypatch.setattr(hy4_ar_bench, 'HY4_PREFILL_ROWS', 2)
    with hy4_ar_bench.native(SimpleNamespace(model=None, context=8, engine='prefill-ab')) as run:
        serial = run([0, 0, 0], 2, 'serial')
        chunked = run([0, 0, 0], 2, 'chunked')
    assert serial['prefill_rows'] == 1 and chunked['prefill_rows'] == 2
    assert serial['logits_sha256'] == chunked['logits_sha256'] == hashlib.sha256(rows.tobytes()).hexdigest()
    assert Session._logits is original


def test_hy4_bench_constructs_exact_length_token_prefixes(tmp_path):
    fixture = tmp_path / 'cases.jsonl'
    fixture.write_text('{"id":"a","category":"code","messages":[{"content":"xy"}]}\n')
    cases = make_cases(SimpleNamespace(encode=lambda text: list(map(ord, text))), fixture, (3, 6), {'a'})
    assert [case['id'] for case in cases] == ['a-p3', 'a-p6']
    assert cases[0]['tokens'] == cases[1]['tokens'][:3] == list(map(ord, 'xy\n'))
    with pytest.raises(ValueError, match='unknown prompt'):
        make_cases(None, fixture, (3,), {'absent'})
