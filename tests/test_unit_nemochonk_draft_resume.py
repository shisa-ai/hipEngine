"""A row that stops drafting keeps its target cursor, sampler and next token."""
from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest

from hipengine.generation.nemochonk import (
    NemochonkGenerator,
    NemochonkResidentModelRunner,
    _NemochonkResidentRow,
)
from hipengine.generation.registry import GenerationRequest
from hipengine.kvcache.prompt_reuse import PromptReuse


class _Target:
    """Token n produces n+1. Its hidden row has the value n, including during verification."""

    verification_rows = 8
    spec = SimpleNamespace(hidden_size=1, mtp=SimpleNamespace(depth=1))
    runtime = None
    max_tokens = 16

    def __init__(self):
        self.memory, self.allocations, self.passes = {}, set(), []
        self.allocator = SimpleNamespace(alloc=self.allocate, free=self.allocations.remove)
        self.kv_store = SimpleNamespace(reset_slot=lambda slot: None)

    def allocate(self, nbytes):
        assert 0 < nbytes <= 6
        self.allocations.add(400)
        return 400

    def forward_batch(self, segments, **opts):
        segment, = segments
        assert segment.slot == 2
        self.passes.append((segment.start_pos, segment.token_ids))
        for index, token in enumerate(segment.token_ids):
            self.memory[100 + index * 2] = token
        return 200, 100 if opts.get('return_hidden') else 0

    def argmax_logits(self, logits, rows):
        assert logits == 200
        return [self.memory[100 + 2 * i] + 1 for i in range(rows)]

    def row_scores(self, logits, index):
        return self.memory[100 + index * 2]


class _Draft:
    max_tokens = 3  # Exercise several full and partial flushes.

    def __init__(self, target):
        self.memory, self.position, self.calls = target.memory, 5, []
        self.prior, self.reset = None, []

    def position_for(self, slot):
        assert slot == 2
        return self.position

    def set_draft_prior(self, scores, *, slot):
        assert slot == 2
        self.prior = scores

    def reset_slot(self, slot):
        self.reset.append(slot)

    def copy_hidden_row(self, dst, src):
        self.memory[dst] = self.memory[src]

    def forward_device(self, tokens, *, target_hidden_ptr, start_pos, compute_logits, return_hidden, slot):
        assert slot == 2 and start_pos == self.position
        assert 0 < len(tokens) <= self.max_tokens
        assert compute_logits == return_hidden
        for i, token in enumerate(tokens):
            assert self.memory[target_hidden_ptr + i * 2] == token - 1
            self.memory[300 + i * 2] = token
        self.calls.append((start_pos, tuple(tokens), compute_logits))
        self.position += len(tokens)
        if compute_logits:
            assert self.prior == tokens[-1] - 1
            return tokens[-1] + 1, 300
        return 0, 0

    def draft_probabilities(self, rows):
        assert rows == 1
        return [0.75]

    def argmax_logits(self, logits, count):
        assert count == 1
        return [logits]


def _fixture(*, automatic=True):
    device = _Target()
    draft = _Draft(device)
    generator = SimpleNamespace(
        spec=device.spec, tokenizer=SimpleNamespace(eos_id=-1), _reuse=PromptReuse(0),
        _lock=contextlib.nullcontext(), _ensure_mtp_runner=lambda **kw: draft,
        _validate_request=lambda *a, **kw: None, speculative_candidate_budget=1, _automatic_draft_slots=2,
    )
    runner = NemochonkResidentModelRunner(generator, capacity=3)
    runner._prepared, runner._device_runner = True, device
    request = GenerationRequest(prompts=('x',), max_tokens=40, temperature=0.0, top_p=1.0,
                                ignore_eos=True, speculative_mtp_automatic=automatic)
    observed = [10]
    row = _NemochonkResidentRow(7, request, (1, 2, 3, 4, 5), 0, SimpleNamespace(observe=observed.append))
    runner._rows[7] = row
    runner.register_speculative_request(7, 1)
    row.text_stream = SimpleNamespace(push=lambda token: '', finish=lambda: '')
    row.prefill_tokens_seen = row.position = 5
    row.slot, row.mtp_ready, row.verify_root = 2, True, 10
    device.allocations.add(600)
    row.draft_hidden_buf, row.draft_next_token = 600, 11
    row.generated_ids = [10]
    if not automatic:
        row.depth_controller.ar_fallback = True
    runner._rows[8] = SimpleNamespace(slot=0)
    runner._rows[9] = SimpleNamespace(slot=1)
    runner._free_slots = []
    return runner, row, observed, device, draft


@pytest.mark.parametrize('automatic', (True, False))
@pytest.mark.parametrize('ticks', (1, 2, 3, 6, 9))
def test_drafter_catches_up_without_reselecting_the_last_plain_token(automatic, ticks):
    runner, row, observed, device, draft = _fixture(automatic=automatic)
    work = SimpleNamespace(request_ids=(7,))
    for _ in range(ticks):
        runner.decode_batch(work, commit=True)
        assert not row.speculative and not row.pending
    assert not any(logits for _, _, logits in draft.calls)
    del runner._rows[8]
    runner._free_slots.append(0)
    runner.decode_batch(work, commit=True)
    assert row.speculative and row.mtp_ready and not row.pending
    assert draft.position == row.position == 5 + ticks + 1
    assert observed == row.generated_ids == list(range(10, 12 + ticks))
    assert [token for _, tokens, _ in draft.calls for token in tokens] == observed[1:]
    assert sum(logits for _, _, logits in draft.calls) == 1
    assert device.passes == [(5 + i, (10 + i,)) for i in range(ticks + 1)]
    assert row.verify_root == observed[-1] and row.next_token is None
    assert row.draft_next_token == observed[-1] + 1 and row.draft_next_probability == 0.75
    assert device.memory[row.draft_hidden_buf] == observed[-1]
    assert not row.depth_controller.ar_fallback
    runner._release_slot(row)
    assert draft.reset == [2] and not device.allocations


def test_a_queued_request_does_not_delay_the_active_rows_resume():
    runner, row, observed, _, draft = _fixture()
    work = SimpleNamespace(request_ids=(7,))
    runner.decode_batch(work, commit=True)
    assert not row.speculative
    runner._rows[8].slot = None  # A queued request has not reserved GPU state.
    runner._free_slots.append(0)
    runner.decode_batch(work, commit=True)
    assert row.speculative and draft.position == row.position
    assert observed == row.generated_ids == [10, 11, 12]


def test_a_second_pause_uses_the_latest_target_rows_and_scores():
    runner, row, observed, device, draft = _fixture()
    work = SimpleNamespace(request_ids=(7,))
    for _ in range(2):
        runner._free_slots = []
        runner.decode_batch(work, commit=True)
        assert not row.speculative
        runner._free_slots.append(0)
        runner.decode_batch(work, commit=True)
        assert row.speculative and row.paused_draft is None
    assert row.mtp_stats['first_fallback_position'] == 1
    assert row.mtp_stats['ar_fallback_tokens'] == 2
    assert row.mtp_stats['mtp_output_tokens'] == 0
    assert draft.calls == [(5, (11, 12), True), (7, (13, 14), True)]
    assert row.generated_ids == observed == [10, 11, 12, 13, 14]
    runner._release_slot(row)
    assert not device.allocations


def test_failure_to_catch_up_leaves_the_buffer_owned_until_cleanup(monkeypatch):
    runner, row, _, device, draft = _fixture()
    work = SimpleNamespace(request_ids=(7,))
    runner.decode_batch(work, commit=True)
    del runner._rows[8], runner._rows[9]
    runner._free_slots += [0, 1]

    def fail(*args, **kwargs):
        raise RuntimeError('draft head failed')

    monkeypatch.setattr(draft, 'forward_device', fail)
    with pytest.raises(RuntimeError, match='draft head failed'):
        runner.decode_batch(work, commit=True)
    assert not row.speculative and row.paused_draft.hidden in device.allocations
    runner.discard([7])
    assert draft.reset == [2] and not device.allocations
    assert not runner._rows and runner._free_slots == [0, 1, 2]


def test_cancel_during_a_pause_releases_both_slots_and_discards_unread_rows():
    runner, row, _, device, draft = _fixture()
    runner.decode_batch(SimpleNamespace(request_ids=(7,)), commit=True)
    runner._release_slot(row)
    assert not draft.calls and draft.reset == [2]
    assert not device.allocations and runner._free_slots == [2]


def test_resident_telemetry_counts_only_draft_tokens_actually_delivered_across_pauses():
    stats = dict(iterations=6, drafts_drafted=7, drafts_accepted=3, first_fallback_position=3,
                 ar_fallback_tokens=2, depth_histogram={'0': 2, '1': 1, '2': 3}, mtp_output_tokens=7)
    block = NemochonkGenerator._mtp_telemetry(
        stats, PromptReuse(0).unread(range(5)), generated_tokens=19,
        sampler_mode='greedy', execution_path='nemochonk_resident_mtp_batch',
    ).diagnostics['specdec2_mtp2']
    assert block['mtp_output_tokens'] == 7
    assert block['ar_output_tokens_in_cycles'] == 2
    assert block['first_fallback_position'] == 3


def test_a_direct_call_leaves_the_head_to_a_paused_request():
    runner, row, *_ = _fixture()
    runner.decode_batch(SimpleNamespace(request_ids=(7,)), commit=True)
    assert not row.speculative and row.paused_draft is not None
    generator = runner.generator
    generator._resident_model_runner = runner
    generator._require_open = lambda: None
    generator._prompt_ids = lambda request, index: (1, 2, 3)
    generator._validate_prompt_length = lambda tokens, answer: None
    with pytest.raises(RuntimeError, match='draft head is in use'):
        NemochonkGenerator.generate_speculative_mtp_detailed(generator, row.request)
