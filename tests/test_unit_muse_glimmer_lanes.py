"""Which conversation a Glimmer request gets, and which checks run together. Without a model."""

from __future__ import annotations

import threading
from types import SimpleNamespace as NS

import numpy as np
import pytest

from hipengine.generation.frames import Pass
from hipengine.generation.muse_glimmer_gguf import MuseGlimmerGGUFGenerator, _Lane
from hipengine.generation.registry import GenerationRequest
from hipengine.runtime.muse_glimmer_shared import Check, drafted


class Session:
    def __init__(self, held=(), int8=None):
        self.history, self._int8_verify, self.closed, self.siblings = np.asarray(held, np.int64), int8, False, []
        self.max_context, self.runtime = 100, NS(mem_get_info=lambda: (self.free, 1 << 40))
        self.free = 1 << 36

    def sibling(self):
        self.siblings.append(Session())
        return self.siblings[-1]

    def close(self):
        self.closed = True

    def prefill_steps(self, ids, *, start, check_stop):
        self.history = np.asarray(ids, np.int64)
        yield len(ids)
        return self._scores()

    def decode_step(self, token, *, remaining_steps):
        self.history = np.append(self.history, token)
        return self._scores()

    def _scores(self):
        return np.eye(32, dtype=np.float32)[int(self.history.sum() * 7 + 3) % 32]

    decode_launches: dict = {}

    def decode_graph_stats(self, before):
        return {}


def _generator(session, **attributes):
    gen = object.__new__(MuseGlimmerGGUFGenerator)
    gen._session, gen._lanes, gen._shared_checks, gen._speculative_provider = session, [], None, None
    gen._lock, gen._closed, gen._reuse = threading.RLock(), False, NS(mode="off", with_room=lambda make: make())
    gen.config, gen.context_length = NS(n_layers=2, kv_dim=8), 100
    gen.tokenizer = NS(decode=lambda ids, skip_special=False: " ".join(map(str, ids)))
    gen._ensure_session, gen.prefix_reuse_start = (lambda: session), lambda session, ids: 0
    gen.stop_ids = lambda request: frozenset()
    for name, value in attributes.items():
        setattr(gen, name, value)
    return gen


def _request(tokens=4):
    return GenerationRequest(prompts=((1, 2),), max_tokens=tokens, temperature=0.0, top_p=1.0, ignore_eos=True)


def test_a_request_gets_the_free_conversation_that_has_most_of_its_prompt():
    main = Session((1, 2, 3, 4))
    gen = _generator(main)
    first = gen._take_lane((9, 9))
    assert first.session is main and first.busy
    second, third = gen._take_lane((1, 2, 3)), gen._take_lane((5,))
    assert [second.session, third.session] == main.siblings
    second.session.history, third.session.history = np.asarray([1, 2, 7]), np.asarray([1, 2, 3, 4, 5, 6])
    for lane in (first, second, third):
        gen._give_back(lane)
    assert gen._take_lane((1, 2, 3, 4, 5, 6, 7)) is third
    assert gen._take_lane((1, 2, 7, 8)) is second
    gen._give_back(third)
    assert gen._take_lane((8, 8)) is first  # Nobody has any of it. The one with fewer tokens loses less.
    assert len(gen._lanes) == 3


def test_another_conversation_needs_memory_that_stays_free():
    main = Session()
    gen = _generator(main)
    gen._take_lane((1,))
    main.free = (1 << 30) + 100
    with pytest.raises(MemoryError, match="lower --max-context-tokens"):
        gen._take_lane((1,))
    assert len(gen._lanes) == 1 and not main.siblings


def test_a_conversation_is_given_back_however_its_answer_ends():
    gen = _generator(Session())
    done, left = (gen.open_frame(_request(), 0, (1, 2)) for _ in range(2))
    assert next(done) == next(left) == 0 and [lane.busy for lane in gen._lanes] == [True, True]
    assert gen.check_rows(16) is None
    for frame in (done, left):
        assert next(frame) == 2
        next(frame)
    assert gen.check_rows(16) == 8 and gen.check_rows(1) == 1
    left.close()
    assert [lane.busy for lane in gen._lanes] == [True, False] and gen.check_rows(16) is None
    gen._lanes[1].session._decode_poisoned = True
    broken = gen.open_frame(_request(), 0, (1, 2))
    next(broken)
    session = gen._lanes[1].session
    broken.close()
    assert session.closed and len(gen._lanes) == 1  # One that failed inside a pass is not used again.
    assert gen.open_frame(_request(0), 0, (1, 2)).gi_frame is not None and len(gen._lanes) == 1


def _pass(session, rows, *, taps=(1, 2), host=False, **options):
    return Pass(Check(session, (1,) * rows, taps, None if host or not taps else NS(nbytes=1 << 20), **options))


def test_checks_share_a_tile_with_others_of_their_arithmetic(monkeypatch):
    gen, ran = _generator(Session()), []
    shared = NS(run=lambda checks: ran.append([len(check.tokens) for check in checks]) or [len(c.tokens) for c in checks])
    wanted = []
    gen._checks_for = lambda taps: wanted.append(taps) or shared
    monkeypatch.setattr(Check, "alone", lambda self: ran.append(len(self.tokens)) or (len(self.tokens), "host"))
    int8, exact = (lambda: Session(int8=object())), Session
    found = gen.run_passes([_pass(int8(), 8), _pass(exact(), 1, taps=(), greedy=False, remaining=3), _pass(int8(), 8),
                            _pass(int8(), 4), _pass(exact(), 1, taps=(), greedy=False, remaining=3), _pass(int8(), 16)])
    # Sixteen INT8 rows fill a tile, and the exact rows have tiles of eight.
    assert ran == [[8, 8], [1, 1], 4, 16] and wanted == [(1, 2), ()]
    assert found == [(8, None, []), (1, None, []), (8, None, []), (4, "host", []), (1, None, []), (16, "host", [])]
    ran.clear()
    # Taps that go to the host, or are too many for one launch, need the session's own pass.
    gen.run_passes([_pass(int8(), 2, host=True), _pass(int8(), 2, host=True), _pass(int8(), 2, taps=tuple(range(6)))])
    assert ran == [2, 2, 2]


def test_drafts_of_several_requests_are_made_in_one_pass_and_then_checked():
    made = []

    class Drafter:
        config = NS(block_size=16)

        def draft_blocks(self, drafts, **options):
            made.append(([len(block) for _, block in drafts], *options))
            return [[int(block[0]) * 10 + i for i in range(1, len(block))] for _, block in drafts]

        def draft_block_ids(self, block, **options):
            return self.draft_blocks([(self, block)], **options)[0]

    def draft(session, anchor, rows):
        return Check(session, (anchor,), draft=(Drafter(), np.array([anchor] + [0] * (rows - 1))))

    int8, exact = Session(int8=object()), Session()
    checks = [draft(int8, 1, 6), Check(int8, (9, 9)), draft(int8, 2, 8), draft(int8, 3, 3), draft(exact, 4, 2)]
    assert [check.rows for check in checks] == [6, 2, 8, 3, 2]
    ready, proposed = drafted(checks)
    assert made == [([6, 8], "verifier"), ([3], "verifier"), ([2],)]
    assert proposed == [[11, 12, 13, 14, 15], [], [21, 22, 23, 24, 25, 26, 27], [31, 32], [41]]
    assert [check.tokens for check in ready] == [(1, *proposed[0]), (9, 9), (2, *proposed[2]), (3, *proposed[3]), (4, 41)]
    assert [check.rows for check in ready] == [check.rows for check in checks]
    Drafter.draft_blocks = lambda self, drafts, **options: [[1]] * len(drafts)
    with pytest.raises(RuntimeError, match="1 ids for a 5-row draft"):
        drafted(checks[:1])


def test_a_shared_pass_refuses_what_it_cannot_mix():
    from hipengine.runtime.muse_glimmer_shared import SharedChecks

    owner = Session()
    owner.config, owner._scratch_of = NS(n_embd=4, vocab_size=8), None
    shared = object.__new__(SharedChecks)
    shared.owner, shared.tap_layers = owner, (1,)

    def sibling(**attributes):
        session = Session()
        session._scratch_of, session._images, session._length, session._require_open = owner, None, 90, lambda: None
        vars(session).update(attributes)
        return session

    same = sibling()
    for checks, message in (
            ([], "1 to 32 rows"), ([Check(sibling(), (1,) * 20), Check(sibling(), (1,) * 13)], "1 to 32 rows"),
            ([Check(same, (1,)), Check(same, (2,))], "one check in a pass"),
            ([Check(sibling(_scratch_of=None), (1,))], "share their scratch"),
            ([Check(sibling(), (1,)), Check(sibling(_int8_verify=object()), (1,))], "different arithmetic"),
            ([Check(sibling(), (1,) * 11)], "fits the K/V"), ([Check(sibling(_images=object()), (1,))], "takes text"),
            ([Check(sibling(), (1,), (2,), NS(nbytes=99))], "taps does not fit"),
            ([Check(sibling(), (1, 1), (1,), NS(nbytes=8))], "taps does not fit")):
        for check in checks:
            check.session._cross_attn_split_threshold = lambda: None
        with pytest.raises(ValueError, match=message):
            shared.run(checks)
