"""DFlash2 prompt reuse: a resumed turn must see exactly the state a full prefill leaves."""
from types import MethodType, SimpleNamespace as NS

import numpy as np
import pytest

from hipengine.core.memory import DeviceBuffer
from hipengine.generation import qwen35_gguf_dflash2 as provider_module
from hipengine.speculative import dflash2_cycle as cycle
from hipengine.speculative.dflash2_native import DFlash2NativeDrafter
from tests.support.failures import FAULTS, shortage

WINDOW = 600
KV_ROWS = 4096
TAIL = 32


class _Memory:
    """Byte-addressed host stand-in for device memory; catches use after free."""

    def __init__(self, free=1 << 30):
        self.live, self.next, self.room = {}, 1 << 20, free

    def malloc(self, nbytes):
        if nbytes > self.room:
            raise shortage()
        self.room -= nbytes
        self.live[self.next] = np.zeros(nbytes, np.uint8)
        self.next += nbytes + 4096
        return self.next - nbytes - 4096

    def free(self, ptr):
        self.room += self.live.pop(ptr).size

    def mem_get_info(self):
        return self.room, 1 << 30

    def view(self, ptr, nbytes):
        base = max(b for b in self.live if b <= ptr)
        assert ptr - base + nbytes <= self.live[base].size, "access outside a live buffer"
        return self.live[base][ptr - base:ptr - base + nbytes]

    def memcpy(self, dst, src, nbytes, kind):
        self.view(dst, nbytes)[:] = self.view(src, nbytes).copy()

    def device_synchronize(self):
        pass


def _hash(tokens):
    value = 7
    for token in tokens:
        value = (value * 1000003 + int(token) + 1) % (1 << 61)
    return value


class _Session:
    """Target state is a running hash; K/V rows are the tokens themselves."""

    def __init__(self, rig):
        self.rig, self.runtime, memory = rig, rig.memory, rig.memory
        self.state, self.key, self.value = (
            DeviceBuffer(memory.malloc(size), size) for size in (8, KV_ROWS * 8, KV_ROWS * 4))
        none = (None, None)
        self.scratch = NS(slot_count=1, max_positions=KV_ROWS, block_size=256,
                          full_key_caches=(None, self.key), full_value_caches=(self.value, None),
                          full_bf16_mirror_key_caches=none, full_bf16_mirror_value_caches=none,
                          full_k_scale_caches=none, full_v_scale_caches=none)
        self.runner = NS(hidden_size=4, weights=NS(config=NS(ssm_conv_kernel=4)))
        self.last_native_spec_target_submitted = True
        self.reset()

    @property
    def kv(self):
        return self.runtime.view(self.key.ptr, KV_ROWS * 8).view(np.int64)

    @property
    def hash(self):
        return int(self.runtime.view(self.state.ptr, 8).view(np.int64)[0])

    def recurrent_buffers(self):
        return (self.state,)

    def reset(self):
        self.runtime.view(self.state.ptr, 8).view(np.int64)[0] = 7
        self.position = 0

    def go_on_from(self, position):
        self.position = position

    def put(self, start, tokens):
        self.kv[start:start + len(tokens)] = tokens
        self.runtime.view(self.value.ptr, KV_ROWS * 4).view(np.int32)[start:start + len(tokens)] = tokens

    def advance(self, tokens):
        value = self.hash
        for token in tokens:
            value = (value * 1000003 + int(token) + 1) % (1 << 61)
        self.runtime.view(self.state.ptr, 8).view(np.int64)[0] = value
        self.put(self.position, tokens)
        self.position += len(tokens)

    def prefill(self, ids, *, resume=0, dflash2_capture=None, **_):
        if resume:
            assert self.position == resume
        else:
            self.reset()
        assert len(ids) - resume >= 4
        assert self.kv[:resume].tolist() == list(ids[:resume]), "resumed on stale K/V"
        assert self.runtime.view(self.value.ptr, resume * 4).view(np.int32).tolist() == list(ids[:resume])
        self.rig.prefills.append((resume, len(ids)))
        self.advance(ids[resume:])
        # The state of a full prefill is the hash of every prompt token.
        assert self.hash == _hash(ids)
        if dflash2_capture is not None:  # The drafter needs no rows from before its window.
            self.captured = list(ids[dflash2_capture.start_row:])
        return NS(token_id=self.hash % 50, logits=None)

    def _commit_verify_linear_state_row(self, row, *, position):
        self.position = position - row - 1
        self.advance(self.block[:row + 1])
        assert self.position == position


def _drafter(session):
    memory = session.runtime
    native = NS(block_size=8, vocab_size=1000, ctx_len=0, _kv_start=0, sliding_window=WINDOW, kv_features=1, runtime=memory,
                max_context_len=KV_ROWS, config=NS(target_layer_ids=(0,), mask_token_id=0),
                ctx_k=[DeviceBuffer(memory.malloc(KV_ROWS * 4), KV_ROWS * 4)],
                ctx_v=[DeviceBuffer(memory.malloc(KV_ROWS * 2), KV_ROWS * 2)])
    # How the drafter finds and takes back its window is the real code, over host memory.
    for name in ("window_rows", "stand_at", "reset_context"):
        setattr(native, name, MethodType(getattr(DFlash2NativeDrafter, name), native))
    native.skip_to = lambda p: native.__dict__.update(ctx_len=p, _kv_start=p)

    def append(ptrs, rows, positions, *, tap_dtype):
        assert list(positions) == list(range(native.ctx_len, native.ctx_len + rows))
        held = native.ctx_len - native._kv_start
        tokens = session.captured if tap_dtype == "bf16" else session.kv[positions[0]:positions[-1] + 1]
        assert len(tokens) == rows
        memory.view(native.ctx_k[0].ptr + held * 4, rows * 4).view(np.int32)[:] = tokens
        memory.view(native.ctx_v[0].ptr + held * 2, rows * 2).view(np.int16)[:] = tokens
        native.ctx_len += rows

    def check():
        """The drafter holds its whole window, and each row is that position's token."""
        assert native.ctx_len == session.position
        held = native.ctx_len - native._kv_start
        assert held >= min(native.ctx_len, WINDOW)
        want = session.kv[native._kv_start:native.ctx_len]
        assert np.array_equal(memory.view(native.ctx_k[0].ptr, held * 4).view(np.int32), want)
        assert np.array_equal(memory.view(native.ctx_v[0].ptr, held * 2).view(np.int16), want)

    native.append_target_taps_device, native.check = append, check
    return native


class _Rig:
    """One provider, with the target and the drafter that it leases to a request."""

    def __init__(self, monkeypatch, free=1 << 30, mode="radix"):
        self.memory = memory = _Memory(free)
        self.prefills = []
        monkeypatch.setattr(cycle, "malloc", lambda nbytes, *, runtime: DeviceBuffer(memory.malloc(nbytes), nbytes))
        monkeypatch.setattr(cycle, "free", lambda buffer, *, runtime: memory.free(buffer.ptr))
        monkeypatch.setattr(cycle, "verify_qwen35_gguf_native_b2_target", self.verify)
        monkeypatch.setattr(cycle, "_propose", self.propose)
        monkeypatch.setattr(provider_module, "TargetControl", self.control)
        self.provider = provider_module.Qwen35DFlash2TextProvider(
            NS(tokenizer=None, prefix_cache_mode=mode), NS(provider="dflash2", draft_model="unused", candidate_budget=7))
        self.session = None
        self.restart()
        self.owned = len(self.memory.live)

    @property
    def stored(self):
        return self.provider._prompts

    def restart(self):
        if self.session is not None:
            session, native = self.session, self.native
            for buffer in (session.state, session.key, session.value, *native.ctx_k, *native.ctx_v):
                self.memory.free(buffer.ptr)
        self.session = _Session(self)
        self.native = _drafter(self.session)

    @staticmethod
    def control(request, _prompt_ids, _tokenizer):
        control = cycle.RawArgmaxControl(request.max_tokens)
        control.annotate = lambda update: update
        return control

    @staticmethod
    def verify(session, tokens, **_):
        # Provisional rows: K/V is written for the whole block, state is not.
        start = session.position
        session.put(start, tokens)
        session.block = list(tokens)
        history = session.kv[:start].tolist()
        return NS(token_ids=[_hash(history + tokens[:i + 1]) % 50 for i in range(len(tokens))],
                  layer_output_hidden_device={0: 1}, layer_output_device_dtype="fp32")

    @staticmethod
    def propose(session, native, _ids, root, _runtime, _scored=None):
        native.check()
        history, drafts = session.kv[:session.position].tolist() + [root], []
        for i in range(7):
            drafts.append(_hash(history) % 50 if i != 4 else 99)
            history.append(drafts[-1])
        return cycle.Drafts(drafts, (1.0,) * 7)

    def ask(self, prompt, tokens=20):
        result = None
        for update in self.provider._cycle_steps(self.session, self.native, tuple(prompt), NS(max_tokens=tokens, temperature=0.0)):
            result = result if update is None else update
        assert not any(entry.leases for entry in self.stored._store.held())
        return result

    def reused(self, prompt, **kwargs):
        got = self.ask(prompt, **kwargs)
        history, want = list(prompt), []
        for _ in got["output_ids"]:
            want.append(_hash(history + want) % 50)
        assert got["output_ids"] == want
        return got["diagnostics"]["prefix_cache"]["reused_tokens"], got["output_ids"]


def _prompt(seed, n):
    return [int(t) for t in np.random.default_rng(seed).integers(0, 1000, n)]


@pytest.mark.parametrize("length", [110, 159, 160, 161, 700, 1500])
def test_following_turn_resumes_after_the_whole_reply(monkeypatch, length):
    rig = _Rig(monkeypatch)
    first = _prompt(0, length)
    reused, reply = rig.reused(first)
    assert reused == 0
    # The last sampled token was never run through the target.
    second = first + reply + _prompt(1, 30)
    assert rig.reused(second)[0] == length + len(reply) - 1


@pytest.mark.parametrize("available,expected", [(125, 0), (127, 0), (128, 128), (129, 129), (178, 178)])
def test_following_turn_uses_the_committed_length_at_the_storage_threshold(monkeypatch, available, expected):
    rig = _Rig(monkeypatch)
    prompt = _prompt(0, available - 16)
    reused, reply = rig.reused(prompt, tokens=17)
    assert reused == 0 and len(prompt) + len(reply) - 1 == available
    following = prompt + reply + _prompt(1, 7)
    hit, resumed = rig.reused(following)
    assert hit == expected
    rig.stored.clear()
    assert rig.reused(following) == (0, resumed)


def test_a_short_beginning_is_not_worth_a_state(monkeypatch):
    rig = _Rig(monkeypatch)
    rig.reused(_prompt(0, 60))
    assert not len(rig.stored) and len(rig.memory.live) == rig.owned


def test_a_reply_reports_what_is_stored(monkeypatch):
    rig = _Rig(monkeypatch)
    report = rig.ask(_prompt(0, 900))["diagnostics"]["prefix_cache"]
    # Near the end of the prompt, and at the end of the reply. The second one lacks the rows of the first.
    assert report["cache_resident_entries"] == 2 and report["cache_resident_bytes"] == rig.stored.nbytes
    assert rig.stored.nbytes == (900 + 19) * 12 + 2 * (8 + WINDOW * 6)
    assert len(rig.memory.live) == rig.owned + 2 * 3


def test_rewritten_reply_resumes_near_the_end_of_the_prompt(monkeypatch):
    rig = _Rig(monkeypatch)
    first = _prompt(0, 900)
    rig.reused(first)
    # A template that drops the reasoning re-renders everything after the header.
    assert rig.reused(first[:-5] + _prompt(1, 40))[0] == 900 - TAIL


def test_shared_system_prompt_is_reused_after_its_second_use(monkeypatch):
    rig = _Rig(monkeypatch)
    system = _prompt(0, 400)
    assert [rig.reused(system + [2000 + i] + _prompt(i, 300))[0] for i in range(1, 5)] == [0, 0, 400, 400]
    # The second prompt was read in three calls: the shared part, up to the stop near its end, and the end.
    assert rig.prefills[2:5] == [(0, 400), (400, 701 - TAIL), (701 - TAIL, 701)]


def test_identical_prompt_and_shorter_prompt(monkeypatch):
    rig = _Rig(monkeypatch)
    prompt = _prompt(0, 800)
    rig.reused(prompt)
    assert rig.reused(prompt)[0] == 800 - TAIL
    # Nothing stored is short enough for a truncated prompt.
    assert rig.reused(prompt[:500])[0] == 0


def test_conversations_that_take_turns_all_go_on_from_their_last_reply(monkeypatch):
    rig = _Rig(monkeypatch)
    talks = [_prompt(seed, 300 + 90 * seed) for seed in range(5)]
    for turn in range(4):
        for i, talk in enumerate(talks):
            reused, reply = rig.reused(talk)
            assert reused == (0 if not turn else len(talk) - 31)
            talks[i] = talk + reply + _prompt(50 + turn, 30)


@pytest.mark.parametrize("room", [1 << 30, 140_000])
def test_long_random_conversation_never_resumes_wrong_state(monkeypatch, room):
    rig = _Rig(monkeypatch, free=room)
    rng = np.random.default_rng(3)
    transcript, total = _prompt(9, 300), 0
    for turn in range(40):
        if len(transcript) > 3000 or rng.random() < 0.15:
            transcript = transcript[:int(rng.integers(130, len(transcript)))] + _prompt(100 + turn, 9)
        if rng.random() < 0.2:
            rig.restart()
        reused, reply = rig.reused(transcript, tokens=int(rng.integers(1, 60)))
        total += reused
        transcript = transcript + reply + _prompt(200 + turn, int(rng.integers(4, 200)))
        assert rig.stored.nbytes <= rig.stored.budget
    assert total > 10_000
    rig.provider.close()
    assert len(rig.memory.live) == rig.owned


def test_a_new_session_and_drafter_take_over_what_is_stored(monkeypatch):
    rig = _Rig(monkeypatch)
    prompt = _prompt(0, 600)
    rig.reused(prompt)
    rig.restart()
    assert rig.reused(prompt)[0] == 600 - TAIL


def test_the_cache_can_be_turned_off(monkeypatch):
    rig = _Rig(monkeypatch, mode="off")
    prompt = _prompt(0, 600)
    for _ in range(2):
        got = rig.ask(prompt)
        assert got["diagnostics"]["prefix_cache"]["reused_tokens"] == 0
        assert got["diagnostics"]["prefix_cache"]["mode"] == "off"
    assert rig.prefills == [(0, 600)] * 2 and len(rig.memory.live) == rig.owned


def test_interrupted_prefill_keeps_only_rows_known_to_be_good(monkeypatch):
    rig = _Rig(monkeypatch)
    prompt = _prompt(0, 700)
    rig.reused(prompt)
    inner = rig.session.prefill

    def fail(ids, **kwargs):
        rig.session.kv[690:900] = -5  # partly written before the failure
        raise RuntimeError("cancelled")

    rig.session.prefill = fail
    with pytest.raises(RuntimeError, match="cancelled"):
        rig.ask(prompt + _prompt(1, 200))
    rig.session.prefill = inner
    assert rig.reused(prompt + _prompt(2, 200))[0] == 700 - TAIL


def test_a_request_that_is_given_up_returns_what_it_borrowed(monkeypatch):
    rig = _Rig(monkeypatch)
    prompt = _prompt(0, 700)
    rig.reused(prompt)
    steps = rig.provider._cycle_steps(rig.session, rig.native, tuple(prompt), NS(max_tokens=40, temperature=0.0))
    next(steps), next(steps), next(steps)
    steps.close()
    assert not any(entry.leases for entry in rig.stored._store.held())
    assert rig.reused(prompt)[0] == 700 - TAIL


def test_a_request_can_be_given_up_between_two_parts_of_its_prompt(monkeypatch):
    rig = _Rig(monkeypatch)
    rig.provider.target.single_request_max_prefill_chunk_tokens = 256
    first = _prompt(0, 900)
    rig.reused(first)
    longer = first + _prompt(1, 900)
    steps = rig.provider._cycle_steps(rig.session, rig.native, tuple(longer), NS(max_tokens=9, temperature=0.0))
    assert next(steps) is None and 900 < rig.session.position < len(longer) - 256
    steps.close()
    assert not any(entry.leases for entry in rig.stored._store.held())
    assert rig.reused(longer)[0] >= 900 - TAIL
    assert rig.reused(first + _prompt(2, 300))[0] >= 900 - TAIL


@pytest.mark.parametrize("name", ["out of memory", *FAULTS])
def test_a_failed_copy_costs_the_state_and_not_the_request(monkeypatch, name):
    rig = _Rig(monkeypatch)
    rig.reused(_prompt(0, 40), tokens=1)
    inner, calls = rig.memory.malloc, []

    def malloc(nbytes):
        calls.append(nbytes)
        if nbytes == WINDOW * 6:  # The last part of a state. The rows and the recurrence have their memory already.
            raise shortage() if name == "out of memory" else FAULTS[name]()
        return inner(nbytes)

    rig.memory.malloc = malloc
    if name == "out of memory":
        rig.reused(_prompt(1, 900))
        assert len(rig.memory.live) == rig.owned and not len(rig.stored)
    else:
        with pytest.raises(Exception):
            rig.ask(_prompt(1, 900))


def test_stored_prompts_give_way_to_a_session(monkeypatch):
    rig = _Rig(monkeypatch)
    rig.reused(_prompt(0, 900))
    rig.memory.room = 1000
    before = rig.stored.nbytes
    ptr = rig.provider.with_room(lambda: rig.memory.malloc(5000))
    assert rig.stored.nbytes < before
    rig.memory.free(ptr)
    rig.provider.close()
    assert len(rig.memory.live) == rig.owned


def test_copied_drafts_leave_the_drafter_and_the_reply_as_they_should_be(monkeypatch):
    """The drafter does not run for a copy. ``check`` in its next turn finds every row in place."""
    rig = _Rig(monkeypatch, mode="off")
    prompt = _prompt(0, 200)
    want = []
    for _ in range(60):
        want.append(_hash(prompt + want) % 50)
    offers = []

    class Copies:
        def __init__(self, ids, **_):
            assert list(ids) == prompt

        def propose(self, generated, limit, *, sure):
            if len(offers) % 3 == 2:  # Let the drafter have a turn.
                offers.append(None)
                return ()
            copied = want[len(generated):len(generated) + limit]
            if len(offers) % 3 == 1 and len(copied) > 2:
                copied[2] = 99  # A wrong one in the middle.
            offers.append(len(copied))
            return tuple(copied)

        def observe(self, accepted, checked):
            assert accepted in (2, offers[-1], offers[-1] - 1)

    monkeypatch.setattr("hipengine.speculative.draft_policy.CopyDrafts", Copies)
    got = rig.ask(prompt, tokens=60)
    assert got["output_ids"] == want
    assert got["copy_cycles"] >= 4 and got["draft_forwards"] == offers.count(None)
