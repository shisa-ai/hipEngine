from contextlib import ExitStack, closing
from types import SimpleNamespace

import numpy as np
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from hipengine.generation import GenerationRequest
from hipengine.generation.engine_loop import EngineLoopConfig, SubmitPollTextGenerator
from hipengine.generation.inkling2_gguf import Inkling2GGUFGenerator


def _generator():
    calls = []
    sessions = []

    class Session:
        def __init__(self, capacity):
            self.identity = len(sessions)
            self.closed = False
            self.position = 0
            self.capacity = capacity
            self.first = None
            sessions.append(self)

        def prefill_block(self, tokens, *, logits=True):
            assert not self.closed
            if self.position == 0:
                self.first = tokens[0]
            self.position += len(tokens)
            assert self.position <= self.capacity
            calls.append((self.identity, tuple(tokens), logits))
            row = np.zeros(16, np.float32)
            row[self.first + self.position % 3] = 10
            return row if logits else None

        def step(self, token, *, logits=True):
            return self.prefill_block((token,), logits=logits)

        def close(self):
            assert not self.closed
            self.closed = True

    inner = Inkling2GGUFGenerator.__new__(Inkling2GGUFGenerator)
    inner._owned = ExitStack()
    inner.model = SimpleNamespace(session=Session, ffn_device_output=True,
                                  decode_rows=lambda rows: tuple(s.step(t) for s, t in rows),
                                  projection=SimpleNamespace(supports_device_activation=False))
    inner.tokenizer = Tokenizer(WordLevel({f'x{i}': i for i in range(16)}))
    inner.eos_token_id = 15
    inner.max_sequence_length = 24
    inner.prefill_block_width = 3
    return inner, calls, sessions


@pytest.mark.parametrize('reason', ['disconnect', 'timeout'])
def test_refill_after_interrupted_prefill_keeps_sibling_state(monkeypatch, reason):
    inner, _, sessions = _generator()
    config = EngineLoopConfig(max_active_requests=2, max_prefill_chunk_tokens=3,
                              round_prefill_token_budget=6, prefix_cache='off', speculative_mtp_serving='off')
    expired = False
    monkeypatch.setattr('hipengine.generation.engine_loop.generation_deadline_expired',
                        lambda deadline: expired and deadline is not None)

    def request(token, length, outputs, deadline=None):
        return GenerationRequest(prompts=((token,) * length,), max_tokens=outputs, temperature=0.,
                                 top_p=1., ignore_eos=True, deadline_at=deadline)

    with closing(SubmitPollTextGenerator(inner, config=config)) as driver:
        interrupted = driver.submit_detailed(request(1, 9, 2, 1e12))
        sibling = driver.submit_detailed(request(8, 2, 9))
        driver.poll(max_ticks=1)
        assert len(sessions) == 2 and not any(s.closed for s in sessions)
        if reason == 'timeout':
            expired = True
            driver.poll(max_ticks=1)
        else:
            driver.abort_submission(interrupted, reason=reason)
        assert sessions[0].closed and not sessions[1].closed
        refill = driver.submit_detailed(request(4, 1, 2))
        driver.poll(max_ticks=1)
        # Admission reuses the free slot even when decode takes priority over prefill.
        assert len(sessions) == 3 and not sessions[1].closed and not sessions[2].closed
        for _ in range(16):
            if driver.generation_complete(refill):
                break
            driver.poll(max_ticks=1)
        assert driver.take_result(refill)[0].generated_token_ids == (5, 6)
        for _ in range(12):
            if driver.generation_complete(sibling):
                break
            driver.poll(max_ticks=1)
        assert driver.take_result(sibling)[0].generated_token_ids == (10, 8, 9) * 3
        assert len(sessions) == 3 and all(s.closed for s in sessions)


def test_inkling_gguf_resident_prefill_yields_and_cancel_does_not_close_sibling():
    inner, calls, sessions = _generator()
    params = dict(max_tokens=2, temperature=0.0, top_p=1.0, ignore_eos=True)
    long = GenerationRequest(prompts=((1, 1, 1, 1, 1, 1, 1, 1),), **params)
    short = GenerationRequest(prompts=((8, 8),), **params)
    config = EngineLoopConfig(max_active_requests=2, max_prefill_chunk_tokens=3,
                              round_prefill_token_budget=3, prefix_cache='off', speculative_mtp_serving='off')
    with closing(SubmitPollTextGenerator(inner, config=config)) as driver:
        assert driver.supports_controlled_streaming
        long_sub = driver.submit_detailed(long)
        driver.poll(max_ticks=1)
        assert calls == [(0, (1, 1, 1), False)]
        assert sessions[0].position == 3 and not sessions[0].closed
        short_sub = driver.submit_detailed(short)
        driver.poll(max_ticks=1)
        driver.abort_submission(long_sub, reason='disconnect')
        assert sessions[0].closed
        for _ in range(12):
            if driver.generation_complete(short_sub):
                break
            driver.poll(max_ticks=1)
        assert driver.generation_complete(short_sub)
        out, = driver.take_result(short_sub)
        assert out.generated_token_ids == (10, 8)
        assert out.prompt_tokens == 2 and out.finish_details.reason == 'length'
        assert all(s.closed for s in sessions)
        assert all(len(part) <= 3 for _, part, _ in calls)


@pytest.mark.parametrize("options", [
    dict(max_tokens=0, temperature=0.0),
    dict(max_tokens=4, temperature=0.0, stop_token_sequences=((10, 8),)),
    dict(max_tokens=4, temperature=3.0, row_seeds=(453, 197)),
])
def test_resident_keeps_prefill_chunk_arithmetic_and_sampling_contract(options):
    inner, calls, sessions = _generator()
    request = GenerationRequest(prompts=((3,) * 8, (8, 8)), top_p=1.0, ignore_eos=True, **options)
    expected = inner.generate_detailed(request)
    direct_schedule = [list((tokens, logits) for identity, tokens, logits in calls if identity == session.identity)
                       for session in sessions]
    calls.clear()
    sessions.clear()
    config = EngineLoopConfig(max_active_requests=2, max_prefill_chunk_tokens=2,
                              round_prefill_token_budget=2, prefix_cache='off', speculative_mtp_serving='off')
    with closing(SubmitPollTextGenerator(inner, config=config)) as driver:
        actual = driver.generate_detailed(request)
    assert [(o.generated_token_ids, o.text, o.finish_details) for o in actual] == [
        (o.generated_token_ids, o.text, o.finish_details) for o in expected]
    schedule = [list((tokens, logits) for identity, tokens, logits in calls if identity == session.identity)
                for session in sessions]
    assert sorted(schedule) == sorted(direct_schedule)
    assert all(session.closed for session in sessions)


@pytest.mark.parametrize('fast', [False, True])
def test_gguf_prompt_block_is_collected_and_computed_in_one_round(fast):
    """The scheduler hands over a whole block per round; a narrower budget would idle the row."""
    width, defaults = Inkling2GGUFGenerator.prefill_schedule(fast)
    assert width > 0
    assert defaults['max_prefill_chunk_tokens'] == width
    assert defaults['round_prefill_token_budget'] == width


def test_gguf_fast_reads_wider_prompt_blocks_than_strict():
    """Fast blocks are 1,024 rows; strict keeps the 64 rows where it is faster to the first token."""
    strict_width, strict_defaults = Inkling2GGUFGenerator.prefill_schedule(False)
    fast_width, fast_defaults = Inkling2GGUFGenerator.prefill_schedule(True)
    assert (strict_width, fast_width) == (64, 1024)
    assert fast_defaults["max_prefill_chunk_tokens"] == fast_defaults["round_prefill_token_budget"] == 1024
    assert strict_defaults is Inkling2GGUFGenerator.engine_loop_config_defaults
    assert fast_defaults is Inkling2GGUFGenerator.fast_engine_loop_config_defaults


def test_resident_waits_for_a_whole_block_when_the_budget_splits_it():
    """A block runs only after the scheduler has handed over its whole width."""
    inner, calls, _sessions = _generator()
    request = GenerationRequest(prompts=((1,) * 7,), max_tokens=1, temperature=0.0, ignore_eos=True, top_p=1.0)

    def blocks_per_tick(chunk):
        calls.clear()
        config = EngineLoopConfig(max_active_requests=1, max_prefill_chunk_tokens=chunk,
                                  round_prefill_token_budget=chunk, prefix_cache='off', speculative_mtp_serving='off')
        ticks = []
        with closing(SubmitPollTextGenerator(inner, config=config)) as driver:
            driver.submit_detailed(request)
            for _ in range(3):
                driver.poll(max_ticks=1)
                ticks.append([part for _, part, _ in calls])
        return ticks

    # One three-token block per round, then the one-token tail that yields logits.
    assert blocks_per_tick(3) == [[(1, 1, 1)], [(1, 1, 1), (1, 1, 1)], [(1, 1, 1), (1, 1, 1), (1,)]]
    # Two tokens per round: the first block waits for the second round and the row idles between blocks.
    assert blocks_per_tick(2) == [[], [(1, 1, 1)], [(1, 1, 1), (1, 1, 1)]]


def test_several_greedy_requests_take_tokens_and_only_a_forbidden_winner_needs_scores():
    inner, _, _ = _generator()
    asked, looked = [], []

    def decode_rows(rows, *, greedy=False):
        asked.append((len(rows), greedy))
        found = [session.step(token) for session, token in rows]
        decode_rows.scores = found
        return [int(row.argmax()) for row in found] if greedy else found

    def greedy_scores(row):
        looked.append(row)
        return decode_rows.scores[row]

    inner.model.decode_greedy = None
    params = dict(max_tokens=5, temperature=0.0, top_p=1.0, ignore_eos=True)

    def answers(**extra):
        request = GenerationRequest(prompts=((1, 1), (8, 8, 8)), **params, **extra)
        config = EngineLoopConfig(max_active_requests=2, max_prefill_chunk_tokens=3, round_prefill_token_budget=6,
                                  prefill_decode_policy='fair', prefix_cache='off', speculative_mtp_serving='off')
        with closing(SubmitPollTextGenerator(inner, config=config)) as driver:
            return [out.generated_token_ids for out in driver.generate_detailed(request)]

    expected = answers(), answers(suppress_token_ids=(2, 14))
    inner.model.decode_rows, inner.model.decode_greedy, inner.model.greedy_scores = decode_rows, object(), greedy_scores
    assert answers() == expected[0] and (2, True) in asked and not looked
    assert answers(suppress_token_ids=(2, 14)) == expected[1] and looked and len(looked) < 8
    asked.clear()
    answers(logit_bias=((3, -1.0),))
    assert asked and not any(greedy for _, greedy in asked)
