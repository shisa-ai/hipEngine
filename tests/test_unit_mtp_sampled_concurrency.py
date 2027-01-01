from types import SimpleNamespace

import pytest

from hipengine.generation.qwen35_gguf_mtp2 import Qwen35GGUFMTP2Adapter, _commit_eager_cycle_row
from hipengine.generation.sampling import RowSamplingState
from hipengine.llm import SamplingParams
from hipengine.models.qwen35 import Qwen35GGUFModel
from hipengine.speculative.serving import resolve_speculative_mtp_serving_plan
from tests.test_unit_speculative_mtp_serving_capability import _key


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_sampled_concurrent_policy_is_automatic(width):
    decision = resolve_speculative_mtp_serving_plan(
        Qwen35GGUFModel().speculative_mtp_serving_evidence,
        key=_key(resident_capacity=4, realized_group_rows=width, sampling_mode="sampled"),
    )
    assert decision.admitted and decision.automatic_eligible


def test_packed_sampler_uses_each_request_span_seed_and_step():
    adapter = Qwen35GGUFMTP2Adapter.__new__(Qwen35GGUFMTP2Adapter)
    states = (RowSamplingState(seed=17), RowSamplingState(seed=29))
    states[1].observe(4)
    rows = tuple(SimpleNamespace(
        request_id=rid, native_sampler=True, sampling_state=state,
        sampling_request=SamplingParams(temperature=0.7, top_p=0.95),
    ) for rid, state in zip((9, 3), states))
    owner = SimpleNamespace(
        block_logits=lambda: SimpleNamespace(ptr=4096, nbytes=8*100*4),
        runner=SimpleNamespace(vocab_size=100),
        runtime=object(),
    )
    results = (
        SimpleNamespace(request_id=9, transaction_id=7, row_start=0, rows=4, target_top1=SimpleNamespace(ptr=8192)),
        SimpleNamespace(request_id=3, transaction_id=7, row_start=4, rows=3, target_top1=SimpleNamespace(ptr=8208)),
    )
    calls = []
    class Sampler:
        def stage(self, inputs):
            calls.append(("stage", inputs.seed, inputs.step_index, inputs.rows))
        def enqueue(self, ptr, out):
            calls.append(("enqueue", ptr, out))
    adapter._packed_native_sampler = lambda owner, count: Sampler()
    adapter._sample_packed_target_rows(owner, results, rows, transaction_id=7)
    assert calls == [
        ("stage", 17, 0, 4), ("enqueue", 4096, 8192),
        ("stage", 29, 1, 3), ("enqueue", 5696, 8208),
    ]
    assert [state.step_index for state in states] == [0, 1]
    assert all(row.full_vocab_logits_d2h is False for row in rows)


@pytest.mark.parametrize('budget,forced,expected', [
    (12, (), [1, 2]),
    (2, (), [1, 2]),  # Only the closing brace fits.
    (3, (), [1, 3]),  # Whitespace still fits before the brace.
    (12, (3, 1), [3, 0]),  # Rejected draft: the second slot is unused.
])
def test_packed_host_selection_masks_invalid_json_and_advances_draft_text(monkeypatch, budget, forced, expected):
    import ctypes
    import numpy as np
    from hipengine.generation import qwen35_gguf_mtp2 as module

    texts = ['invalid', '{"x":7', '}', ' ']
    tokenizer = SimpleNamespace(decode=lambda ids: texts[ids[0]], encode=lambda text: [2])
    adapter = Qwen35GGUFMTP2Adapter.__new__(Qwen35GGUFMTP2Adapter)
    adapter.generator = SimpleNamespace(tokenizer=tokenizer)
    params = SamplingParams(max_tokens=budget, temperature=0, json_object_close_forcing=True)
    state = RowSamplingState(seed=7, json_object_close_forcing=True, forced_tokens_pending=forced)
    row = SimpleNamespace(request_id=9, native_sampled=True, native_sampler=False,
                          sampling_request=params, sampling_state=state, slot=SimpleNamespace(generated_ids=[]))
    logits = np.array([[9, 8, 0, 1], [9, 8, 7, 10 if budget <= 3 else 1]], dtype=np.float32)
    tokens = np.array([3, 1], dtype=np.int64)
    selected = np.full(2, -1, dtype=np.int32)
    owner = SimpleNamespace(runner=SimpleNamespace(vocab_size=4), runtime=None,
                            block_logits=lambda: SimpleNamespace(ptr=logits.ctypes.data, nbytes=logits.nbytes))
    result = SimpleNamespace(request_id=9, transaction_id=7, row_start=0, start_position=0, rows=2,
                             input_token_ids=SimpleNamespace(ptr=tokens.ctypes.data),
                             target_top1=SimpleNamespace(ptr=selected.ctypes.data))
    monkeypatch.setattr(module, 'copy_device_to_host',
                        lambda dst, src, runtime: ctypes.memmove(dst, src.ptr, src.nbytes))
    monkeypatch.setattr(module, 'copy_host_array_to_device',
                        lambda dst, src, size, runtime: ctypes.memmove(dst.ptr, src.ctypes.data, size))
    adapter._sample_packed_target_rows(owner, [result], [row], transaction_id=7)
    assert selected.tolist() == expected
    assert state.forced_tokens == forced
    assert state.generated_tokens == []
    assert state.accepts_token_text('{') and not state.accepts_token_text('}')


@pytest.mark.parametrize('temperature,forced,visible', [
    (1., (1,), 2), (1., (1,), 1), (0., (), 2), (1., (), 2), (1., (), 1),
])
def test_packed_host_draws_match_serial_selection(monkeypatch, temperature, forced, visible):
    import ctypes
    import numpy as np
    from hipengine.generation import GenerationRequest, qwen35_gguf_mtp2 as module
    from hipengine.generation.qwen35_gguf import _GGUFResidentLoopRow
    from hipengine.generation.sampling import select_token

    params = GenerationRequest(prompts=('p',), max_tokens=8, temperature=temperature, top_p=1., ignore_eos=True)
    row = _GGUFResidentLoopRow(
        request_id=9, batch_id=1, row_index=0, prompt_ids=(5,), request=params,
        native_greedy=False, native_sampled=True, native_sampler=False, submitted_at=0,
    )
    row.slot = SimpleNamespace(generated_ids=[], native_decode_steps=0)
    row.sampling_request = params
    state = row.sampling_state = RowSamplingState(seed=0, forced_tokens_pending=forced)
    logits = np.array([[-100, 10, -100, -100], [0, 0, 5, 5]], dtype=np.float32)
    tokens = np.array([3, 1], dtype=np.int64)
    selected = np.full(2, -1, dtype=np.int32)
    owner = SimpleNamespace(runner=SimpleNamespace(vocab_size=4), runtime=None,
                            block_logits=lambda: SimpleNamespace(ptr=logits.ctypes.data, nbytes=logits.nbytes))
    result = SimpleNamespace(request_id=9, transaction_id=7, row_start=0, start_position=0, rows=2,
                             input_token_ids=SimpleNamespace(ptr=tokens.ctypes.data),
                             target_top1=SimpleNamespace(ptr=selected.ctypes.data))
    monkeypatch.setattr(module, 'copy_device_to_host',
                        lambda dst, src, runtime: ctypes.memmove(dst, src.ptr, src.nbytes))
    monkeypatch.setattr(module, 'copy_host_array_to_device',
                        lambda dst, src, size, runtime: ctypes.memmove(dst.ptr, src.ctypes.data, size))
    adapter = object.__new__(Qwen35GGUFMTP2Adapter)
    adapter._sample_packed_target_rows(owner, [result], [row], transaction_id=7)
    assert state.step_index == 0 and state.forced_tokens == forced
    serial = state.clone()
    expected = [select_token(scores, params, serial).token_id for scores in logits[:visible]]
    assert selected[:visible].tolist() == expected
    _commit_eager_cycle_row(
        row, visible=selected[:visible], accepted=1, candidate_count=1,
        plan_reason='speculative_qualified', target_position=visible + 1,
    )
    assert state.step_index == serial.step_index
    assert state.random_unit() == serial.random_unit()
    assert state.generated_tokens == serial.generated_tokens


def test_packed_sampler_validates_all_identities_before_launch():
    adapter = Qwen35GGUFMTP2Adapter.__new__(Qwen35GGUFMTP2Adapter)
    adapter._packed_native_sampler = lambda *args: pytest.fail("launched before validation")
    rows = (SimpleNamespace(request_id=9), SimpleNamespace(request_id=3))
    results = (SimpleNamespace(request_id=9, transaction_id=7), SimpleNamespace(request_id=8, transaction_id=7))
    with pytest.raises(ValueError, match="identit"):
        adapter._sample_packed_target_rows(SimpleNamespace(), results, rows, transaction_id=7)


def test_batched_commit_advances_only_its_sampler_history():
    from hipengine.generation.qwen35_gguf import _GGUFResidentLoopRow
    from hipengine.generation import GenerationRequest

    row = _GGUFResidentLoopRow(
        request_id=9, batch_id=1, row_index=2, prompt_ids=(5,),
        request=GenerationRequest(prompts=("p",), max_tokens=8, temperature=0.7, top_p=0.95, ignore_eos=True),
        native_greedy=False, native_sampled=True, native_sampler=True, submitted_at=0,
    )
    row.sampling_state = RowSamplingState(seed=17)
    row.sampling_state.observe(2)
    row.slot = SimpleNamespace(generated_ids=[2], native_decode_steps=0)
    _commit_eager_cycle_row(
        row, visible=(3, 4), accepted=1, candidate_count=3,
        plan_reason="speculative_qualified", target_position=4,
    )
    assert tuple(row.sampling_state.generated_tokens) == (2, 3, 4)
    assert row.sampling_state.step_index == 3


def test_packed_commit_consumes_the_close_it_publishes():
    from hipengine.generation import GenerationRequest
    from hipengine.generation.qwen35_gguf import _GGUFResidentLoopRow
    from hipengine.generation.sampling import thinking_budget_state_from_params

    params = GenerationRequest(prompts=('p',), max_tokens=8, temperature=0, top_p=1, ignore_eos=False,
                               thinking_close_token_ids=(9,), thinking_hard_token_cap=1)
    row = _GGUFResidentLoopRow(
        request_id=9, batch_id=1, row_index=0, prompt_ids=(5,), request=params,
        native_greedy=False, native_sampled=True, native_sampler=False, submitted_at=0,
    )
    row.sampling_state = RowSamplingState(seed=17, thinking_budget=thinking_budget_state_from_params(params))
    row.sampling_state.observe(2)
    row.sampling_state.prepare_for_selection()
    assert row.sampling_state.peek_forced_token() == 9
    row.slot = SimpleNamespace(generated_ids=[2], native_decode_steps=0)
    _commit_eager_cycle_row(row, visible=(9, 4), accepted=1, candidate_count=3,
                            plan_reason='speculative_qualified', target_position=4)
    assert not row.sampling_state.has_forced_tokens
    assert row.sampling_state.thinking_budget.phase == 'answer'


def test_packed_verifier_requires_logits_when_any_job_samples():
    import ast
    import inspect
    import textwrap
    from hipengine.runtime.qwen35_gguf_runner import Qwen35GGUFResidentSession

    tree = ast.parse(textwrap.dedent(inspect.getsource(
        Qwen35GGUFResidentSession.verify_target_blocks_batch)))
    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_enqueue_target_block_rows_from_hidden"
    ]
    assert len(calls) == 1
    keyword = next((kw for kw in calls[0].keywords if kw.arg == "require_logits"), None)
    assert keyword is not None, "sampling must not use the fused greedy-only LM head"
    assigned = next(node.value for node in ast.walk(tree)
                    if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == ast.unparse(keyword.value))
    expression = ast.Expression(assigned)
    for jobs, expected in (
        ([{}], False), ([{"require_logits": True}], True),
        ([{}, {"require_logits": True}], True),
    ):
        assert eval(compile(expression, "<require_logits>", "eval"), {"job_list": jobs}) is expected


def test_packed_verifier_preserves_resident_initial_state_owner():
    import ast
    import inspect
    import textwrap
    from hipengine.runtime.qwen35_gguf_runner import Qwen35GGUFResidentSession

    tree = ast.parse(textwrap.dedent(inspect.getsource(
        Qwen35GGUFResidentSession._packed_verify_layer_stack_plan)))
    assignment = next(node for node in ast.walk(tree)
                      if isinstance(node, ast.Assign) and isinstance(node.value, ast.IfExp)
                      and any(isinstance(t, ast.Name) and t.id == "linear_state_owner" for t in node.targets))
    resident, packed, explicit = object(), object(), object()
    for direct, expected in ((None, resident), (((), explicit), explicit)):
        assert eval(compile(ast.Expression(assignment.value), "<state-owner>", "eval"), {
            "linear_state_owner": resident, "packed_state": packed, "direct_linear_state": direct,
        }) is expected


def _planning_adapter(prepare, *, error=None):
    adapter = Qwen35GGUFMTP2Adapter.__new__(Qwen35GGUFMTP2Adapter)
    row = SimpleNamespace(
        request_id=7, native_sampler=True, sampling_state=RowSamplingState(seed=5),
        sampling_request=SamplingParams(temperature=0.7))
    adapter.owner = SimpleNamespace(capacity=4, _row=lambda request_id: row)
    adapter._sampling_mode_by_request = {7: "sampled"}
    adapter._intents = {7: 3}
    adapter._states = {7: SimpleNamespace(device_chain_prepare_error=error)}
    return adapter, SimpleNamespace(prepare_native_spec_target_graph=prepare)


@pytest.mark.parametrize(
    ("drafts", "error", "captures"), [(3, None, True), (2, None, False), (3, "failed", False)])
def test_a_sampled_row_captures_its_closed_graph_again(drafts, error, captures):
    """Another request's prefill closed it. Only the row's usual depth repays a capture."""

    asked = []

    def prepare(tokens, *, sampled_accept, **kwargs):
        asked.append((len(tokens) - 1, sampled_accept))
        return True

    adapter, target = _planning_adapter(prepare, error=error)
    plan = adapter._device_sampled_accept_plan(7, target, drafts)
    assert (plan is not None, asked) == ((True, [(3, True)]) if captures else (False, []))


def test_a_failed_capture_is_not_repeated_every_cycle():
    asked = []

    def prepare(tokens, **kwargs):
        asked.append(len(tokens))
        raise RuntimeError("no room")

    adapter, target = _planning_adapter(prepare)
    assert adapter._device_sampled_accept_plan(7, target, 3) is None
    assert adapter._device_sampled_accept_plan(7, target, 3) is None
    assert asked == [4]
