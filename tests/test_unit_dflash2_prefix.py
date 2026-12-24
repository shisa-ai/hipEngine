"""DFlash2 prompt-prefix reuse: a resumed turn must see exactly the state a full prefill leaves."""
from types import MethodType, SimpleNamespace as NS

import numpy as np
import pytest

from hipengine.core.memory import DeviceBuffer
from hipengine.runtime.qwen35_gguf_state import RecurrentStateCopy, StateMemory
from hipengine.speculative import dflash2_cycle as cycle
from hipengine.speculative import dflash2_native as native_module
from hipengine.speculative import dflash2_prefix as prefix_module
from hipengine.speculative.dflash2_native import DFlash2NativeDrafter
from hipengine.speculative.dflash2_prefix import DFlash2PrefixCache, common_prefix

WINDOW = 600
KV_ROWS = 4096


class _Memory:
    """Byte-addressed host stand-in for device memory; catches use after free."""

    def __init__(self):
        self.live, self.next = {}, 1 << 20

    def malloc(self, nbytes, *, runtime=None):
        buffer = DeviceBuffer(self.next, nbytes)
        self.live[self.next] = np.zeros(nbytes, np.uint8)
        self.next += nbytes + 4096
        return buffer

    def free(self, buffer, *, runtime=None):
        del self.live[buffer.ptr]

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


class _Rig:
    """Target state is a running hash; K/V and drafter rows are the tokens themselves."""

    def __init__(self, monkeypatch):
        self.memory = memory = _Memory()
        self.prefills = []
        for module in (cycle, native_module):
            monkeypatch.setattr(module, "malloc", memory.malloc)
            monkeypatch.setattr(module, "free", memory.free)
        self.state = memory.malloc(8)
        self.kv = np.full(KV_ROWS, -1, np.int64)
        self.session = session = NS(
            runner=NS(hidden_size=4, weights=NS(config=NS(ssm_conv_kernel=4))), position=0,
            last_native_spec_target_submitted=True)

        def reset():
            memory.view(self.state.ptr, 8).view(np.int64)[0] = 7
            session.position = 0

        def capture():
            return RecurrentStateCopy.capture(
                NS(buffers=(self.state,)), position=session.position,
                memory=StateMemory(memory, memory.malloc, memory.free))

        def restore(copy):
            copy.require_source(NS(buffers=(self.state,)))
            copy.storage.restore(copy.states, memory)
            session.position = copy.position

        def prefill(ids, *, resume=None, dflash2_capture=None, **_):
            reset()
            if resume is not None:
                restore(resume)
            start = session.position
            assert len(ids) - start >= 4
            assert [int(t) for t in self.kv[:start]] == list(ids[:start]), "resumed on stale K/V"
            self.prefills.append((start, len(ids)))
            self.advance(ids[start:])
            # The state of a full prefill is the hash of every prompt token.
            assert self.hash == _hash(ids)
            self.captured = list(ids[dflash2_capture.start_row:])
            return NS(token_id=self.hash % 50, logits=None)

        session.reset, session.prefill = reset, prefill
        session.capture_recurrent_state = capture
        self.native = native = NS(
            block_size=8, ctx_len=0, _kv_start=0, sliding_window=WINDOW, kv_features=1,
            runtime=memory, max_context_len=KV_ROWS, _kv_capacity=KV_ROWS,
            ctx_k=[memory.malloc(KV_ROWS * 4)], ctx_v=[memory.malloc(KV_ROWS * 2)],
            config=NS(target_layer_ids=(0,), mask_token_id=0))
        native.reset_context = lambda: native.__dict__.update(ctx_len=0, _kv_start=0)
        # The drafter's own window copies run for real, over host memory.
        for name in ("save_window", "restore_window", "release_window"):
            setattr(native, name, MethodType(getattr(DFlash2NativeDrafter, name), native))
        native.skip_to = lambda p: native.__dict__.update(ctx_len=p, _kv_start=p)

        def append(ptrs, rows, positions, *, tap_dtype):
            assert list(positions) == list(range(native.ctx_len, native.ctx_len + rows))
            held = native.ctx_len - native._kv_start
            tokens = self.captured if tap_dtype == "bf16" else list(self.kv[positions[0]:positions[-1] + 1])
            assert len(tokens) == rows
            memory.view(native.ctx_k[0].ptr + held * 4, rows * 4).view(np.int32)[:] = tokens
            memory.view(native.ctx_v[0].ptr + held * 2, rows * 2).view(np.int16)[:] = tokens
            native.ctx_len += rows

        native.append_target_taps_device = append
        self.cache = DFlash2PrefixCache(native)

        def verify(_session, tokens, **_):
            # Provisional rows: K/V is written for the whole block, state is not.
            start = session.position
            self.kv[start:start + len(tokens)] = tokens
            self.block = list(tokens)
            history = [int(t) for t in self.kv[:start]]
            return NS(token_ids=[_hash(history + tokens[:i + 1]) % 50 for i in range(len(tokens))],
                      layer_output_hidden_device={0: 1})

        def commit(row, *, position):
            session.position = position - row - 1
            self.advance(self.block[:row + 1])
            assert session.position == position

        session._commit_verify_linear_state_row = commit

        def propose(_session, _native, _ids, root, _runtime):
            self.check_drafter()
            history, drafts = [int(t) for t in self.kv[:session.position]] + [root], []
            for i in range(7):
                drafts.append(_hash(history) % 50 if i != 4 else 99)
                history.append(drafts[-1])
            return drafts

        monkeypatch.setattr(cycle, "_propose", propose)
        monkeypatch.setattr(cycle, "verify_qwen35_gguf_native_b2_target", verify)

    @property
    def hash(self):
        return int(self.memory.view(self.state.ptr, 8).view(np.int64)[0])

    def advance(self, tokens):
        value, start = self.hash, self.session.position
        for token in tokens:
            value = (value * 1000003 + int(token) + 1) % (1 << 61)
        self.memory.view(self.state.ptr, 8).view(np.int64)[0] = value
        self.kv[start:start + len(tokens)] = tokens
        self.session.position = start + len(tokens)

    def check_drafter(self):
        """The drafter holds its whole window, and each row is that position's token."""
        native = self.native
        assert native.ctx_len == self.session.position
        held = native.ctx_len - native._kv_start
        assert held >= min(native.ctx_len, WINDOW)
        want = self.kv[native._kv_start:native.ctx_len]
        assert np.array_equal(self.memory.view(native.ctx_k[0].ptr, held * 4).view(np.int32), want)
        assert np.array_equal(self.memory.view(native.ctx_v[0].ptr, held * 2).view(np.int16), want)

    def ask(self, prompt, tokens=20, cached=True):
        return cycle.run_dflash2_cycle(
            self.session, self.native, prompt_ids=tuple(prompt), max_new_tokens=tokens,
            runtime=self.memory, prefix=self.cache if cached else None)

    def reused(self, prompt, **kwargs):
        got = self.ask(prompt, **kwargs)
        want = _Reference.ids(prompt, len(got["output_ids"]))
        assert got["output_ids"] == want
        return got["diagnostics"]["prefix_cache"]["reused_tokens"], got["output_ids"]


class _Reference:
    @staticmethod
    def ids(prompt, count):
        history, out = list(prompt), []
        for _ in range(count):
            out.append(_hash(history + out) % 50)
        return out


def _prompt(seed, n):
    return [int(t) for t in np.random.default_rng(seed).integers(0, 1000, n)]


def test_common_prefix():
    assert [common_prefix(a, b) for a, b in (
        ([], [1]), ([1, 2], [1, 2, 3]), ([1, 2, 3], [1, 5, 3]), ([4], [4]))] == [0, 2, 1, 1]


@pytest.mark.parametrize("length", [5, 159, 160, 161, 700, 1500])
def test_following_turn_resumes_after_the_whole_reply(monkeypatch, length):
    rig = _Rig(monkeypatch)
    first = _prompt(0, length)
    reused, reply = rig.reused(first)
    assert reused == 0
    # The last sampled token was never run through the target.
    second = first + reply + _prompt(1, 30)
    assert rig.reused(second)[0] == length + len(reply) - 1


def test_rewritten_reply_resumes_near_the_end_of_the_prompt(monkeypatch):
    rig = _Rig(monkeypatch)
    first = _prompt(0, 900)
    rig.reused(first)
    # A template that drops the reasoning re-renders everything after the header.
    assert rig.reused(first[:-5] + _prompt(1, 40))[0] == 900 - prefix_module.TAIL_TOKENS


def test_shared_system_prompt_is_reused_after_its_second_use(monkeypatch):
    rig = _Rig(monkeypatch)
    system = _prompt(0, 400)
    assert [rig.reused(system + [2000 + i] + _prompt(i, 300))[0] for i in range(1, 5)] == [0, 0, 400, 400]


def test_identical_prompt_and_shorter_prompt(monkeypatch):
    rig = _Rig(monkeypatch)
    prompt = _prompt(0, 800)
    rig.reused(prompt)
    assert rig.reused(prompt)[0] == 800 - prefix_module.TAIL_TOKENS
    # Nothing saved is short enough for a truncated prompt.
    assert rig.reused(prompt[:500])[0] == 0


def test_long_random_conversation_never_resumes_wrong_state(monkeypatch):
    rig = _Rig(monkeypatch)
    rng = np.random.default_rng(3)
    transcript, total = _prompt(9, 300), 0
    for turn in range(40):
        if len(transcript) > 3000 or rng.random() < 0.15:
            transcript = transcript[:int(rng.integers(1, len(transcript)))] + _prompt(100 + turn, 9)
        reused, reply = rig.reused(transcript, tokens=int(rng.integers(1, 60)))
        total += reused
        transcript = transcript + reply + _prompt(200 + turn, int(rng.integers(4, 200)))
        assert len(rig.cache.saves) <= prefix_module.MAX_SAVES
    assert total > 10_000


def test_another_session_and_clear_release_every_copy(monkeypatch):
    rig = _Rig(monkeypatch)
    owned = len(rig.memory.live)
    prompt = _prompt(0, 600)
    rig.reused(prompt)
    assert len(rig.memory.live) > owned and rig.cache.nbytes > 0
    old, rig.cache.session = rig.cache.session, object()
    assert rig.reused(prompt)[0] == 0 and rig.cache.session is old
    rig.cache.clear()
    assert len(rig.memory.live) == owned and rig.cache.nbytes == 0


def test_interrupted_prefill_keeps_only_rows_known_to_be_good(monkeypatch):
    rig = _Rig(monkeypatch)
    prompt = _prompt(0, 700)
    rig.reused(prompt)
    inner = rig.session.prefill

    def fail(ids, **kwargs):
        rig.kv[690:900] = -5  # partly written before the failure
        raise RuntimeError("cancelled")

    rig.session.prefill = fail
    with pytest.raises(RuntimeError, match="cancelled"):
        rig.ask(prompt + _prompt(1, 200))
    rig.session.prefill = inner
    assert rig.reused(prompt + _prompt(2, 200))[0] == 700 - prefix_module.TAIL_TOKENS


def test_failed_copy_releases_its_partial_buffers(monkeypatch):
    rig = _Rig(monkeypatch)
    rig.ask(_prompt(0, 40), tokens=1)
    rig.cache.session, rig.cache.tokens = rig.session, list(range(rig.session.position))
    before, inner = len(rig.memory.live), rig.memory.malloc
    calls = []

    def malloc(nbytes, *, runtime=None):
        calls.append(nbytes)
        if len(calls) == 2:
            raise MemoryError("full")
        return inner(nbytes)

    monkeypatch.setattr(native_module, "malloc", malloc)
    with pytest.raises(MemoryError):
        rig.cache.save()
    assert len(rig.memory.live) == before and not rig.cache.saves


def test_a_copy_is_refused_once_the_session_state_moved(monkeypatch):
    rig = _Rig(monkeypatch)
    copy = rig.session.capture_recurrent_state()
    with pytest.raises(RuntimeError, match="does not belong"):
        copy.require_source(NS(buffers=(rig.memory.malloc(8),)))
    copy.close()
    copy.close()
    with pytest.raises(RuntimeError, match="does not belong"):
        copy.require_source(NS(buffers=(rig.state,)))
