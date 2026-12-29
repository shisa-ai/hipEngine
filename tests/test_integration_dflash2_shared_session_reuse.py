"""A request that gets the pooled session of an earlier one, and that one's slot in the shared check.

The scheduler, the DFlash2 provider, the session pool, the slot records and the choice of the K/V rows
to copy are real. Model passes and device copies are not: a slot is labelled by the request that
its first rows came from.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

from hipengine.generation import SubmitPollTextGenerator
from hipengine.generation.qwen35_gguf import Qwen35GGUFBringupGenerator
from hipengine.generation.qwen35_gguf_dflash2 import Qwen35DFlash2TextProvider
from hipengine.runtime.qwen35_gguf_runner import Qwen35GGUFResidentSession
from hipengine.speculative import dflash2_cycle
from tests.test_unit_gguf_packed_verify_commit_ownership import _Group
from tests.test_unit_gguf_packed_verify_layout import _rebind_test_state
from tests.test_unit_qwen35_dflash2_cycle import _Tokenizer, _request

CONTEXT = 8192


def test_the_next_request_in_a_pooled_session_is_checked_on_its_own_rows(monkeypatch) -> None:
    group = _Group(monkeypatch)
    checker, runtime = group.owner, group.runtime
    group.runner.weights.config.ssm_conv_kernel = 4
    packed = replace(
        _rebind_test_state(slot_count=4, blocks_per_slot=4),
        layer_conv_states=group.packed.layer_conv_states,
        layer_recurrent_states=group.packed.layer_recurrent_states)
    checker._packed_slots.forget()

    target = object.__new__(Qwen35GGUFBringupGenerator)
    for name, value in dict(
        backend="hip_gfx1151", tokenizer=_Tokenizer(), single_request_max_prefill_chunk_tokens=256,
        _prepared_kv_signature=("bf16",), _prepared_max_sequence_length=CONTEXT,
        _configure_session=lambda session: None, _get_shared_runner=lambda: group.runner,
        _sizing_prefix_cache_mode=lambda: "off", _prepare_kv_policy=lambda *args: None,
    ).items():
        setattr(target, name, value)

    def open_session(*args, max_sequence_length, **kwargs):
        if max_sequence_length != CONTEXT:
            checker.scratch = group.a.scratch
            checker._target_scratch_owner = checker.scratch
            checker._reset_current_slot_only = False
            return checker
        session = group._session("request")
        del session.__dict__["_packed_ws_state"]  # A session of the pool has slots of its own.
        session._reset_current_slot_only = False
        session.close = lambda: None
        return session

    target._construct_shared_session = open_session

    rows_of: dict[int, int] = {}
    checked: list[tuple[int, int]] = []
    sessions: dict[int, object] = {}

    def copy_rows(self, session, packed_state, slot, layer, *, start_position, packed_to_session, **kwargs):
        if not packed_to_session and start_position == 0:
            rows_of[slot] = session.label

    monkeypatch.setattr(Qwen35GGUFResidentSession, "_copy_session_packed_kv_segments", copy_rows)

    def verify(jobs, **kwargs):
        members = [job["session"] for job in jobs]
        layout = SimpleNamespace(
            cu_seqlens=tuple(range(0, 2 * len(jobs) + 1, 2)),
            row_positions=tuple(session.position + row for session in members for row in (0, 1)))
        checker._sync_packed_verify_initial_state(jobs, layout, packed, runtime=runtime, stream=0)
        checked.extend((session.label, rows_of[slot]) for slot, session in enumerate(members))
        return [SimpleNamespace(
            token_ids=[11, 11], layer_output_device_dtype="bf16", layer_output_hidden_device={0: 1},
            deferred_packed_state=SimpleNamespace(
                owner=checker, packed_state=packed, slot_index=slot, row_start=2 * slot, row_end=2 * slot + 2,
                start_position=session.position, end_position=session.position + 2,
                ticket=checker._packed_slots.ticket(slot)),
        ) for slot, session in enumerate(members)]

    checker.verify_target_blocks_batch = verify

    provider = Qwen35DFlash2TextProvider(
        target, SimpleNamespace(provider="dflash2", draft_model="unused", candidate_budget=1))
    provider._loaded, provider._config = True, SimpleNamespace(block_size=8)
    provider._make_native = lambda *args: SimpleNamespace(
        runtime=runtime, config=SimpleNamespace(target_layer_ids=[0]), block_size=8, vocab_size=40,
        sliding_window=2048, max_context_len=CONTEXT, ctx_len=0,
        append_target_taps_device=lambda *args, **kwargs: None, close=lambda: None)

    def prefill(session, native, prompt_ids, *args, **kwargs):
        session.label, session._position, native.ctx_len = prompt_ids[0], len(prompt_ids), len(prompt_ids)
        sessions[session.label] = session
        return SimpleNamespace(token_id=11)

    monkeypatch.setattr(dflash2_cycle, "_prefill_with_taps", prefill)
    monkeypatch.setattr(dflash2_cycle, "_propose", lambda *args: dflash2_cycle.Drafts([9], (.99,)))
    monkeypatch.setattr(dflash2_cycle, "malloc", lambda *args, **kwargs: object())
    monkeypatch.setattr(dflash2_cycle, "free", lambda *args, **kwargs: None)

    driver = SubmitPollTextGenerator(
        SimpleNamespace(supports_speculative_mtp=False, create_generic_speculative_child=provider.create_child),
        capacity=4)

    def submit(label: int, prompt_tokens: int, max_tokens: int) -> None:
        driver.submit_speculative_detailed(
            _request(prompts=((label,) * prompt_tokens,), ignore_eos=True, max_tokens=max_tokens))

    def poll(times: int) -> None:
        for _ in range(times):
            for event in driver.poll():
                if event.kind == "failed":
                    raise event.error

    try:
        for request in ((1, 256, 4), (2, 260, 3), (3, 256, 30), (4, 260, 30)):
            submit(*request)
        poll(14)
        submit(5, 256, 30)  # It waits for the place of the second one.
        poll(9)
    finally:
        driver.close()

    assert sessions[5] is sessions[2], "the pool gave the fifth request another session"
    assert (5, 5) in checked
    assert [pair for pair in checked if pair[0] != pair[1]] == []
