"""Single-slot scheduler replay must not outlive its model slot."""
from collections import Counter
from types import SimpleNamespace

import pytest

from hipengine.core.dtype import DType
from hipengine.generation.qwen35_paro import Qwen35ParoResidentModelRunner


@pytest.mark.parametrize("capacity, resets", [(1, 2), (2, 3)])
def test_slot_reset_after_rollback(capacity, resets):
    calls = []
    owner = Qwen35ParoResidentModelRunner(SimpleNamespace(_get_runner=lambda: None), capacity=capacity)
    owner._session = SimpleNamespace(reset_slots=calls.append)
    row = SimpleNamespace(request_id=1, model_slot=None, decode_graph=None)
    owner._rows[1] = row
    owner.reserve_admission(row)
    assert calls == [(0,)]
    owner.rollback_admission(row)
    assert calls == [(0,), (0,)]
    owner.reserve_admission(row)
    assert calls == [(0,)] * resets
    owner.rollback_admission(row)
    assert len(calls) == resets + 1


@pytest.mark.parametrize('steps,capacity,mtp,ignore_eos,done,expected', [
    (127, 1, 0, True, 0, False), (128, 1, 0, True, 0, True), (256, 1, 0, True, 0, True),
    (128, 2, 0, True, 0, False), (128, 1, 2, True, 0, False),
    (128, 1, 0, False, 0, False), (256, 1, 0, False, 31, False),
    (160, 1, 0, False, 32, True), (159, 1, 0, False, 32, False),
])
def test_request_graph_lifetime(steps, capacity, mtp, ignore_eos, done, expected, monkeypatch):
    monkeypatch.delenv('HIPENGINE_SUBMISSION_TRANSPORT', raising=False)
    calls = []
    graph = SimpleNamespace(replay=lambda n: calls.append(n), read_sample=lambda: 7,
                            close=lambda: calls.append('close'))
    owner = Qwen35ParoResidentModelRunner.__new__(Qwen35ParoResidentModelRunner)
    owner.capacity = capacity
    owner._route_counts = Counter()
    owner._available_model_slots = []
    owner._session = SimpleNamespace(
        backend='hip_gfx1151', kv_storage_dtype=DType.BF16, kv_storage_layout='uniform',
        capture_decode_graph=lambda **kw: calls.append(kw) or graph,
        reset_slots=lambda slots: calls.append('reset'),
    )
    row = SimpleNamespace(request=SimpleNamespace(max_tokens=steps + 1), model_slot=0,
                          sampling_request=SimpleNamespace(ignore_eos=ignore_eos, stop_token_ids=(), stop_token_sequences=()),
                          generated_steps=[1] * (done + 1), native_prefill=True, mtp2_requested_budget=mtp,
                          mtp2_candidate_budget=mtp, decode_graph=None, sampling_state=None)
    assert owner._try_greedy_graph(row, 512) is expected
    if expected:
        assert owner._try_greedy_graph(row, 513)
        assert row.generated_steps == [1] * (done + 1) + [7, 7]
    owner._release_model_slot(row)
    assert row.decode_graph is None
    assert calls == ([{'position': 512, 'max_replay_steps': steps - done, 'submission_transport': 'pm4'}, 1, 1, 'close', 'reset']
                     if expected else ['reset'])
