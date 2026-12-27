"""A lone batch slot decodes in the cache of the runner that read its prompt."""

from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.core.memory import DeviceBuffer
from hipengine.runtime.qwen4_exp_batch_qsa_index import Qwen4ExpBatchQsaIndexState
from hipengine.runtime.qwen4_exp_batch_state import Qwen4ExpBatchAttentionState
from tests._qwen4exp_ar_batch_fixtures import FakeBatchRunner, make_generator
from tests.test_unit_qwen4exp_ar_batch_decode import _decode, _prefill_work, _register


class Runtime:
    def __init__(self):
        self.next, self.live, self.cleared = 1 << 20, {}, []

    def malloc(self, nbytes):
        pointer, self.next = self.next, self.next + int(nbytes) + 4096
        self.live[pointer] = int(nbytes)
        return pointer

    def free(self, pointer):
        del self.live[pointer]

    def memset(self, pointer, value, nbytes):
        self.cleared.append((pointer, nbytes))

    def memcpy(self, *args):
        pass


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setattr(
        "hipengine.runtime.qwen4_exp_batch_runner.Qwen4ExpGGUFBatchRunner", FakeBatchRunner)
    made = []

    def build(capacity):
        made.append(make_generator().create_resident_model_runner(capacity=capacity))
        return made[-1]

    yield build
    for runner in made:
        runner.close()


def test_the_row_keeps_the_runner_whose_cache_it_uses(native):
    n = native(1)
    _register(n, 1, (1, 2))
    n.reserve_admission(SimpleNamespace(request_id=1))
    runner = n._row(1).runner
    assert n._ar_batch.runner.storage is runner
    assert n._ar_batch.max_positions == runner.max_sequence_length
    n.prefill_batch(_prefill_work(1, (1, 2)), commit=True)
    row = n._row(1)
    assert row.runner is None and row.cache_owner is runner
    assert runner not in n._available, "a second prompt would overwrite the live cache"
    assert not n._demotion_wanted(row)
    _decode(n, (1,))
    n.discard((1,))
    assert n._available == [runner]
    assert n._ar_batch.live_request_ids == ()


def test_an_automatic_draft_row_is_not_demoted_into_its_own_cache(native):
    n = native(1)
    for request_id in (1, 2):
        _register(n, request_id, (1, 2))
    n.reserve_admission(SimpleNamespace(request_id=1))
    row = n._row(1)
    row.request = SimpleNamespace(speculative_mtp_automatic=True, max_tokens=4)
    row.mtp_budget, row.generated_ids = 1, [3]
    n._ar_batch.release(1)
    assert not n._demotion_wanted(row)
    n._shares_cache = False
    assert n._demotion_wanted(row)


def test_borrowed_buffers_survive_the_batch_and_are_cleared_by_release():
    runtime = Runtime()
    positions, block, dim = 700, 256, 8
    pages = 3
    keys, values = (DeviceBuffer(runtime.malloc(pages * block * 2 * 16 * 2), pages * block * 2 * 16 * 2)
                    for _ in range(2))
    raw = DeviceBuffer(runtime.malloc(pages * block * dim * 4), pages * block * dim * 4)
    pooled = DeviceBuffer(runtime.malloc(175 * dim * 4), 175 * dim * 4)
    held = set(runtime.live)
    source = SimpleNamespace(key_cache=keys, value_cache=values, block_size=block)
    table = np.arange(pages, dtype=np.int32)[None]
    shape = dict(max_positions=positions, block_size=block, kv_heads=2, head_dim=16, runtime=runtime)
    state = Qwen4ExpBatchAttentionState.allocate(
        state_slots=1, pool_blocks=pages, block_host=table, storage=source, **shape)
    index = Qwen4ExpBatchQsaIndexState.allocate(
        attention_state=state, index_heads=2, index_dim=dim, compression_ratio=4,
        block_budget=8, runtime=runtime,
        storage=SimpleNamespace(raw_keys=raw, pooled_keys=pooled))
    assert (state.key_cache, state.value_cache) == (keys, values)
    assert (index.raw_keys, index.pooled_keys) == (raw, pooled)
    assert not held & {pointer for pointer, _ in runtime.cleared}, "a live cache was cleared"
    state.reset_slot(0, blocks=range(pages))
    index.reset_slot(0, blocks=range(pages))
    assert (keys.ptr, keys.nbytes) in runtime.cleared and (raw.ptr, raw.nbytes) in runtime.cleared
    index.close()
    state.close()
    assert set(runtime.live) == held

    with pytest.raises(ValueError, match="one pooled slot"):
        Qwen4ExpBatchAttentionState.allocate(
            state_slots=2, pool_blocks=pages, storage=source, **shape)
    assert set(runtime.live) == held
