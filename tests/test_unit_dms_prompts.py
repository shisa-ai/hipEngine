"""Stored DMS prompts, through the generator, on a session whose state depends on every token it has read.

The session keeps its "device" memory in one array, and its compact store is the real one on
the host. It reads a prompt in chunks and makes the calls of the real prefill. So a restore
that puts anything in the wrong place changes what follows.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.core.memory import DeviceBuffer
from hipengine.generation import qwen35_gguf_dms_prompts as dms_prompts
from hipengine.generation.qwen35_gguf_prompts import DrafterPrompt
from hipengine.generation.qwen35_gguf import Qwen35GGUFResidentModelRunner
from hipengine.kvcache.dms import DMSCompactBackend, DMSRetrofitConfig, build_dms_exact_budget_eviction
from tests.support.failures import FAULTS, shortage
from tests.support.gguf_prompts import drafter_copy

LAYERS, HEADS, DIM, HIDDEN, STATE, CHUNK, POSITIONS = 2, 2, 16, 8, 24, 100, 4096
CONFIG = DMSRetrofitConfig(
    artifact_fingerprint="fixture:prompts", model_family="qwen35", num_layers=LAYERS, num_q_heads=4,
    num_kv_heads=HEADS, head_dim=DIM, window_size=16, target_compression_ratio=2, alpha_scale=100.,
    alpha_offset=5., borrowed_query_channel=15, corrected_mask=True, trained_checkpoint=True,
    evidence_source="unit fixture", source_path="fixture")
# Of one token: K/V, decisions and scores in each layer, and the hidden row.
ROW = LAYERS * HEADS * (2 * DIM * 2 + 1 + 4) + 2 * HIDDEN


class _Memory:
    def __init__(self, nbytes=1 << 23):
        self.data, self.at = np.zeros(nbytes, np.uint8), 64

    def malloc(self, nbytes, **_):
        buffer, self.at = DeviceBuffer(self.at, nbytes), self.at + nbytes
        return buffer

    def view(self, buffer, dtype=np.uint8):
        return self.data[buffer.ptr:buffer.ptr + buffer.nbytes].view(dtype)

    def read(self, host, buffer, nbytes):
        import ctypes
        piece = self.data[buffer.ptr:buffer.ptr + nbytes]
        ctypes.memmove(host, piece.ctypes.data, nbytes)

    def write(self, buffer, data, nbytes):
        self.data[buffer.ptr:buffer.ptr + nbytes] = np.ascontiguousarray(data).view(np.uint8).reshape(-1)[:nbytes]


def _compact(**options):
    options.pop("device_backend", None)
    return DMSCompactBackend(**{**options, "codec": "bf16", "device_payloads": False})


class _Session:
    backend, dms_max_new_tokens, _logits_buf = "fake", 8, None
    dms_backend_factory = staticmethod(_compact)

    def __init__(self, memory, model):
        self.memory, self.runner, self.position, self._position = memory, model, 0, 0
        self.runtime = SimpleNamespace(device_synchronize=lambda: None)
        self._dms_source = SimpleNamespace(config=CONFIG)
        self._dms_backend = self._dms_dense_prefill_pool = self._dms_prompt = None
        self.scratch = SimpleNamespace(
            max_positions=POSITIONS, layer_conv_states=[memory.malloc(STATE), None, memory.malloc(STATE)],
            layer_recurrent_states=[None, None, memory.malloc(2 * STATE)])
        self.caches = [(memory.malloc(POSITIONS * HEADS * DIM * 2), memory.malloc(POSITIONS * HEADS * DIM * 2))
                       for _ in range(LAYERS)]
        self._logits_buf = memory.malloc(32)
        self.read, self.fail, self.skips, self.room = [], None, (), CHUNK

    def hold_prompt_rows(self, rows):
        self.room = max(self.room, rows)

    def _check_prefill_control(self):
        self.prefill_control()

    def prefill(self, tokens, *, return_logits, target_hidden_chunk_sink=None, **_):
        memory, prompt, n, sink = self.memory, self._dms_prompt, len(tokens), target_hidden_chunk_sink
        assert sink is None or sink.room >= n, "the storage grew after the sink had taken its size"
        shape = (LAYERS, n, HEADS)
        collector = SimpleNamespace(token_count=n, num_kv_heads=HEADS, _next=np.zeros(LAYERS, int),
                                    _decisions=memory.malloc(LAYERS * n * HEADS), _logits=memory.malloc(4 * LAYERS * n * HEADS))
        start = 0 if prompt is None else prompt.start
        if start:
            prompt.seed(collector)
            assert collector._next.tolist() == [start] * LAYERS
        states = [b for layer in dms_prompts.recurrent_buffers(self).values() for b in layer]
        for buffer in states:
            memory.view(buffer)[:] = 0
        if start:
            prompt.write_state()
            for layer in range(LAYERS):
                prompt.write_rows(layer, self.caches[layer])
        ends = [*range(start + CHUNK, n, CHUNK), n]
        if prompt is not None:
            prompt.plan(ends)
        hidden, first = memory.malloc(n * 2 * HIDDEN), start
        scores, decisions = memory.view(collector._logits, np.float32).reshape(shape), memory.view(collector._decisions).reshape(shape)
        for end in ends:
            if self.fail is not None and end > self.fail[0]:
                raise self.fail[1]
            for at in range(first, end):
                for i, buffer in enumerate(states):
                    view = memory.view(buffer, np.uint32)
                    view[:] = view * 31 + np.arange(len(view), dtype=np.uint32) + tokens[at] * (i + 7)
                seen = int(memory.view(states[0], np.uint32)[0])
                memory.view(hidden, np.uint16).reshape(n, HIDDEN)[at] = (seen + np.arange(HIDDEN)) % 60000
                for layer, pair in enumerate(self.caches):
                    for k, buffer in enumerate(pair):
                        memory.view(buffer, np.uint16).reshape(POSITIONS, -1)[at] = (seen * (layer + 2) + k + np.arange(HEADS * DIM)) % 30000
                    scores[layer, at] = [(seen * (layer + 3) + head) % 997 for head in range(HEADS)]
                    decisions[layer, at] = seen % 2
            self.read.append(end - first)
            if prompt is not None:
                for layer in dms_prompts.recurrent_buffers(self):
                    if (layer, end) not in self.skips:
                        prompt.read_state(layer, end)
                prompt.read_hidden(hidden.ptr + first * 2 * HIDDEN, first, end - first)
            if sink is not None:
                sink.consume(request_id=0, chunk_start=first - (n - sink.total_rows), hidden_ptr=hidden.ptr + first * 2 * HIDDEN, rows=end - first, stream=0)
            first = end
        if prompt is not None:
            for layer in range(LAYERS):
                prompt.read_rows(layer, self.caches[layer])
            prompt.read_scores(collector)
        evict = build_dms_exact_budget_eviction(np.moveaxis(scores, 1, 0).copy(), current_position=n - 1, window_size=16,
                                                target_compression_ratio=2)
        keys, values = ((np.stack([memory.view(self.caches[layer][k], np.uint16).reshape(POSITIONS, HEADS, DIM)[:n]
                                   for layer in range(LAYERS)], axis=1).astype(np.uint32) << 16).view(np.float32) for k in (0, 1))
        self._dms_backend = _compact(retrofit=CONFIG, slots_per_layer=HEADS * (n + 8), max_request_rows=1, max_pack_rows=n)
        self._dms_backend.reserve(self._dms_backend.estimate(SimpleNamespace(request_id=0, prompt_tokens=(), max_new_tokens=8), None, {
            "kind": "admission", "tokens": 0, "max_new_tokens": 8, "per_head_slots": n + 8, "logical_prompt_tokens": n}))
        self._dms_backend.streaming_pack(0, keys, values, evict)
        logits = np.array([seen % 97, seen % 89, seen % 83, n], np.float32)
        memory.write(self._logits_buf, logits, logits.nbytes)
        self.position = self._position = n
        return SimpleNamespace(token_id=int(np.argmax(logits)), logits=logits if return_logits else None)

    def dump(self):
        """What the decode of a prompt starts from."""

        state = self._dms_backend.state_for_request(0)
        rows = [(state.live_counts.tolist(), state.logical_tokens)]
        for key in np.ndindex(LAYERS, HEADS):
            live = int(state.live_counts[key])
            rows.append([np.asarray(a[key][:live]).tobytes() for a in (state.k_payload, state.v_payload, state.token_positions, state.evict_mask)])
        states = [self.memory.view(b).tobytes() for layer in dms_prompts.recurrent_buffers(self).values() for b in layer]
        return rows, states, self._position


class _Drafter:
    """Reads what its streams get. ``known`` says how far the copies go that it takes."""

    def __init__(self):
        self.sinks = []


def _runner(monkeypatch, *, limit=1 << 24, drafter=None, mode="radix"):
    memory = _Memory()
    monkeypatch.setattr(dms_prompts, "copy_device_to_host", memory.read)
    monkeypatch.setattr(dms_prompts, "copy_host_array_to_device", memory.write)
    monkeypatch.setattr(dms_prompts, "malloc", memory.malloc)
    monkeypatch.setattr(dms_prompts, "free", lambda buffer, **_: None)
    generator = SimpleNamespace(backend="hip_gfx1151", target_arch="gfx1151", dms_metadata_path="fixture", _get_shared_runner=lambda: None,
                                _defer_resident_session_policy_resolution=True)
    runner = Qwen35GGUFResidentModelRunner(generator, capacity=1)
    runner._prefix_retained_state_bytes_limit = runner._prefix_host_bytes_limit = limit
    runner._prompts.mode = mode
    runner.sessions, runner.model, runner.begin_with = [], SimpleNamespace(hidden_size=HIDDEN), lambda session: None
    runner._mtp2_adapter, runner._mtp2_adapter_resolved = drafter, True

    def lease():
        runner.sessions.append(_Session(memory, runner.model))
        runner.begin_with(runner.sessions[-1])
        return SimpleNamespace(session=runner.sessions[-1])

    def begin(rows):
        if drafter is None:
            return (None,)
        row, taken = rows[0], []
        start, copy = row.drafter.start, row.drafter.copy
        assert start == (0 if copy is None else copy.prefix_len)

        def consume(*, chunk_start, hidden_ptr, rows, **_):
            at = start + chunk_start
            assert at == (taken[-1][0] + len(taken[-1][1]) // (2 * HIDDEN) if taken else start)
            taken.append((at, memory.view(DeviceBuffer(hidden_ptr, rows * 2 * HIDDEN)).tobytes()))
            if at + rows in row.drafter.ends():
                row.drafter.copies[at + rows] = drafter_copy(at + rows)

        sink = SimpleNamespace(consume=consume, taken=taken, start_position=start, total_rows=len(row.prompt_ids) - start,
                               row=row, room=row.lease.session.room)
        drafter.sinks.append(sink)
        return (sink,)

    def finish(rows, sinks, *, success):
        pass

    runner._acquire_lease, runner._begin_mtp2_prompt_streaming, runner._finish_mtp2_prompt_streaming = lease, begin, finish
    runner.results = []
    runner._prepare_sampled_prefill = lambda row: None
    runner._finish_native_prefill = lambda row, result, **_: runner.results.append(result)
    runner._finish_sampled_prefill = lambda row, result, **_: runner.results.append(result)
    return runner


def _ask(runner, tokens, *, sampled=False, drafts=False):
    row = SimpleNamespace(
        lease=None, request=SimpleNamespace(max_tokens=4, deadline_at=None), prompt_ids=tuple(tokens), request_id=len(runner.sessions),
        mtp2_candidate_budget=2 * drafts, native_sampled=sampled, native_sampler=False, prefill_ms=0, prefill_chunk_count=0,
        prefix_reused_tokens=0, drafter=DrafterPrompt())
    runner._rows[row.request_id] = row
    try:
        runner._prefill_dms_row(row)
    finally:
        assert row.lease.session._dms_prompt is None
        assert not any(entry.leases for entry in runner._prompts._store.held())
    return row


def _tokens(count, seed):
    return np.random.default_rng(seed).integers(1, 200, count).tolist()


def _same_as_cold(monkeypatch, runner, tokens, **how):
    """Compare the last request with a cold one. It comes last: the device now belongs to that other runner."""

    cold = _runner(monkeypatch, mode="off")
    row = _ask(cold, tokens, **how)
    assert row.prefix_reused_tokens == 0 and row.prefix_fallback_reason == "cache_off" and not len(cold._prompts)
    assert runner.sessions[-1].dump() == cold.sessions[-1].dump()
    assert runner.results[-1].token_id == cold.results[-1].token_id


def test_a_longer_prompt_goes_on_as_if_it_had_been_read(monkeypatch):
    runner = _runner(monkeypatch)
    first = _tokens(730, 1)
    assert _ask(runner, first).prefix_reused_tokens == 0
    assert runner.sessions[-1].read == [CHUNK] * 7 + [30]
    longer = [*first, *_tokens(150, 2)]
    row = _ask(runner, longer)
    assert (row.prefix_reused_tokens, row.prefix_source_kind, runner.sessions[-1].read) == (730, "dms_cold_prefill", [100, 50])
    _same_as_cold(monkeypatch, runner, longer)


def test_a_prompt_that_parts_goes_on_from_the_stop_before(monkeypatch):
    runner = _runner(monkeypatch)
    first = _tokens(1250, 3)
    _ask(runner, first)
    stops = sorted(state.tokens for state in runner._prompts._store)
    assert stops[0] == CHUNK and stops[-1] == 1250 and stops[-2] == 1200
    other = [*first[:1220], *_tokens(40, 4)]
    assert _ask(runner, other).prefix_reused_tokens == 1200
    _same_as_cold(monkeypatch, runner, other)
    # The rows that two prompts share exist once.
    states = 4 * STATE * (len(stops) + 1)
    compact = sum(state.kept[("dms compact",)].nbytes for state in runner._prompts.states() if ("dms compact",) in state.kept)
    assert runner._prompts.nbytes == (1250 + 60) * ROW + states + compact


@pytest.mark.parametrize("sampled", [False, True])
def test_the_same_prompt_again_is_not_read(monkeypatch, sampled):
    runner, prompt = _runner(monkeypatch), _tokens(430, 5)
    _ask(runner, prompt, sampled=sampled)
    row = _ask(runner, prompt, sampled=sampled)
    assert (row.prefix_reused_tokens, row.prefix_source_kind, row.prefill_chunk_count) == (430, "dms_owned_prompt", 0)
    assert not runner.sessions[-1].read and bool(runner.results[-1].logits.size) == sampled
    if sampled:
        assert runner.sessions[-1].memory.view(runner.sessions[-1]._logits_buf, np.float32)[:4].tolist() == runner.results[0].logits.tolist()
    _same_as_cold(monkeypatch, runner, prompt, sampled=sampled)


def test_a_sampler_gets_its_own_logits_for_a_prompt_that_a_greedy_request_stored(monkeypatch):
    runner, prompt = _runner(monkeypatch), _tokens(430, 5)
    # The greedy one left no logits, so the first sampled request reads the end once more. After that, both are answered.
    for sampled, reused in ((False, 0), (False, 430), (True, CHUNK), (True, 430), (False, 430)):
        assert _ask(runner, prompt, sampled=sampled).prefix_reused_tokens == reused
        session, result = runner.sessions[-1], runner.results[-1]
        assert result.token_id == runner.results[0].token_id
        if sampled:
            assert session.memory.view(session._logits_buf, np.float32)[:4].tolist() == result.logits.tolist()
    _same_as_cold(monkeypatch, runner, prompt)


def test_a_prompt_that_ends_where_a_longer_one_stopped_is_answered_the_next_time(monkeypatch):
    runner = _runner(monkeypatch)
    longer = _tokens(330, 6)
    _ask(runner, longer)
    short = longer[:CHUNK]
    assert _ask(runner, short).prefix_reused_tokens == 0  # That stop had no compact rows.
    assert _ask(runner, short).prefix_source_kind == "dms_owned_prompt"
    _same_as_cold(monkeypatch, runner, short)
    assert _ask(runner, [*short, 7]).prefix_reused_tokens == CHUNK


@pytest.mark.parametrize("length, stops", [
    (430, [100, 430]), (1000, [100, 900, 1000]), (1650, [100, 700, 1600, 1650]), (3650, [100, 1000, 1900, 2800, 3600, 3650])])
def test_a_change_anywhere_in_a_long_prompt_finds_a_stop_nearby(monkeypatch, length, stops):
    runner = _runner(monkeypatch)
    _ask(runner, _tokens(length, 25))
    assert [entry.tokens for entry in runner._prompts._store] == stops


def test_a_prompt_that_does_not_fit_keeps_what_does(monkeypatch):
    prompt = _tokens(1250, 7)
    # The first has room for the compact rows too.
    for rows, stops in ((3000, [1250]), (1500, [1200]), (1000, [900]), (150, [100]), (50, [])):
        runner = _runner(monkeypatch, limit=rows * ROW)
        _ask(runner, prompt)
        assert [entry.tokens for entry in runner._prompts._store][-1:] == stops, rows
        assert runner._prompts.nbytes <= rows * ROW
        row = _ask(runner, [*prompt, 1, 2, 3])
        assert row.prefix_reused_tokens == (stops or [0])[0]


def test_conversations_give_way_to_the_newest(monkeypatch):
    runner = _runner(monkeypatch, limit=int(2.5 * (430 * ROW + 430 * LAYERS * HEADS * 77 // 2)))
    talks = [_tokens(430, seed) for seed in range(8, 12)]
    for talk in talks:
        _ask(runner, talk)
        assert runner._prompts.nbytes <= runner._prefix_retained_state_bytes_limit
    assert _ask(runner, [*talks[-1], 1]).prefix_reused_tokens == 430
    assert _ask(runner, [*talks[0], 1]).prefix_reused_tokens < 430


def test_with_room_for_one_prompt_the_longer_one_takes_the_place_of_what_it_continues(monkeypatch):
    runner, prompt = _runner(monkeypatch), _tokens(100, 23)
    runner._prompts.most = 1
    longer = [*prompt, *_tokens(100, 24)]
    for tokens, reused in ((prompt, 0), (prompt, 100), (longer, 100), (longer, 200), (prompt, 0), (prompt, 100)):
        assert _ask(runner, tokens).prefix_reused_tokens == reused
        assert len(runner._prompts.states()) == 1
    assert _ask(runner, [*prompt, 5]).prefix_reused_tokens == 100
    _same_as_cold(monkeypatch, runner, [*prompt, 5])


def test_a_stop_that_a_layer_passed_is_not_stored(monkeypatch):
    runner, prompt = _runner(monkeypatch), _tokens(330, 13)
    runner.begin_with = lambda session: setattr(session, "skips", {(2, CHUNK)})
    _ask(runner, prompt)
    assert [entry.tokens for entry in runner._prompts._store] == [330]
    longer = [*prompt, *_tokens(20, 14)]
    assert _ask(runner, longer).prefix_reused_tokens == 330
    _same_as_cold(monkeypatch, runner, longer)


def _copies(runner):
    """Where stored prompts have a copy of the drafter's state."""

    return sorted(entry.tokens for entry in runner._prompts._store if "drafter" in entry.state.kept)


@pytest.mark.parametrize("known", [330, 100, 0])
def test_a_drafter_that_missed_the_beginning_gets_its_hidden_rows(monkeypatch, known):
    drafter = _Drafter()
    runner, prompt = _runner(monkeypatch, drafter=drafter), _tokens(330, 15)
    longer = [*prompt, *_tokens(150, 16)]
    _ask(runner, prompt, drafts=True)
    cold = b"".join(rows for _at, rows in drafter.sinks[-1].taken)
    assert _copies(runner) == [100, 330]
    for entry in runner._prompts._store:  # As if somebody without drafts had stored the rest.
        if entry.tokens > known:
            entry.state.release(lambda kind: kind == "drafter")
    for again, stops in ((longer, [430, 480]), ([*longer, *_tokens(20, 17)], [500])):
        row, sink = _ask(runner, again, drafts=True), drafter.sinks[-1]
        assert row.prefix_reused_tokens >= 330 and sink.start_position == known
        read = b"".join(rows for _at, rows in sink.taken)
        assert read[:len(cold) - known * 2 * HIDDEN] == cold[known * 2 * HIDDEN:]
        assert len(read) == (len(again) - known) * 2 * HIDDEN
        # What it has read now is stored, so the next one need not replay it.
        assert _copies(runner)[-1] == len(again)
        known = len(again)


@pytest.mark.parametrize("name", [*FAULTS, "memory"])
def test_a_failed_repeat_becomes_a_cold_prompt_unless_the_device_failed(monkeypatch, name):
    error = {**FAULTS, "memory": shortage}[name]()
    runner, prompt = _runner(monkeypatch), _tokens(330, 18)
    _ask(runner, prompt)

    def fail(**_):
        raise error

    runner.begin_with = lambda session: setattr(session, "dms_backend_factory", _Session.dms_backend_factory)
    kept = dms_prompts.restore_prefix
    monkeypatch.setattr(dms_prompts, "restore_prefix", lambda *args: fail())
    if name == "memory":
        row = _ask(runner, prompt)
        assert row.prefix_reused_tokens == 0 and row.prefix_fallback_reason == "restore_failed"
        _same_as_cold(monkeypatch, runner, prompt)
    else:
        with pytest.raises(type(error)) as caught:
            _ask(runner, prompt)
        assert caught.value is error
    monkeypatch.setattr(dms_prompts, "restore_prefix", kept)
    assert runner._prompts.nbytes > 0


def test_a_prefill_that_fails_stores_nothing_and_returns_what_it_borrowed(monkeypatch):
    runner, prompt = _runner(monkeypatch), _tokens(330, 19)
    _ask(runner, prompt)
    held = runner._prompts.nbytes
    runner.begin_with = lambda session: setattr(session, "fail", (400, RuntimeError("no result")))
    with pytest.raises(RuntimeError, match="no result"):
        _ask(runner, [*prompt, *_tokens(200, 20)])
    assert runner._prompts.nbytes == held
    runner.begin_with = lambda session: None
    assert _ask(runner, [*prompt, 1]).prefix_reused_tokens == 330


def test_stored_prompts_outlive_a_session_but_not_another_configuration(monkeypatch):
    runner = _runner(monkeypatch)
    config = SimpleNamespace(prefix_cache="radix")
    runner.configure_engine_loop(config)
    runner._reserve_sessions = lambda **_: None
    _ask(runner, _tokens(330, 21))
    runner._rows.clear()
    runner.prepare(max_sequence_length=512)  # The server does this before each request, because no session is left.
    assert _ask(runner, _tokens(330, 21)).prefix_reused_tokens == 330
    runner._rows.clear()
    runner.configure_engine_loop(SimpleNamespace(prefix_cache="off"))
    assert not len(runner._prompts) and not runner._prompts.nbytes


def test_another_model_or_policy_never_gets_these_prompts(monkeypatch):
    runner, prompt = _runner(monkeypatch), _tokens(330, 22)
    _ask(runner, prompt)
    policy = SimpleNamespace(**{name: getattr(CONFIG, name) for name in ("num_layers", "num_kv_heads", "head_dim")}, fingerprint="other")

    def other_model(session):
        session.runner = SimpleNamespace(hidden_size=HIDDEN)

    for change in (other_model, lambda session: setattr(session, "dms_backend_factory", lambda **options: _compact(**options)),
                   lambda session: setattr(session, "_dms_source", SimpleNamespace(config=policy))):
        runner.begin_with = change
        assert _ask(runner, [*prompt, 1]).prefix_reused_tokens == 0
    runner.begin_with = lambda session: None
    assert _ask(runner, [*prompt, 1]).prefix_reused_tokens == 330


def test_a_selection_over_a_longer_prompt_is_made_again():
    scores = np.random.default_rng(9).normal(size=(40, 2, 2)).astype(np.float32)
    options = dict(window_size=4, target_compression_ratio=2)
    fresh = build_dms_exact_budget_eviction(scores, current_position=39, **options)
    old = build_dms_exact_budget_eviction(scores[:17].copy(), current_position=16, **options)
    assert np.any(old != fresh[:17])
