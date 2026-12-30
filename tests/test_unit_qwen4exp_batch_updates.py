"""Which recurrent updates a slot's state in memory lacks, checked against a model of the kernels."""
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.runtime import qwen4_exp_batch_updates as module

SLOTS, LAYERS = 3, 2


class Memory:
    """A state is the list of tokens in it, a ring place holds one token. Every layer does the same."""

    def __init__(self, monkeypatch, rows):
        self.states, self.staged, self.freed = [[] for _ in range(SLOTS)], None, []
        monkeypatch.setattr(module, "malloc", lambda nbytes, runtime: SimpleNamespace(ptr=1 << 20, nbytes=nbytes))
        monkeypatch.setattr(module, "free", lambda buffer, runtime: self.freed.append(buffer))
        monkeypatch.setattr(module, "copy_host_array_to_device", lambda *args, **kwargs: None)
        monkeypatch.setattr(module, "enqueue_host_array_to_device",
                            lambda buffer, array, nbytes, runtime: setattr(self, "staged", array.copy()))
        monkeypatch.setattr(module, "update_kernels", lambda backend: (None, self.settle))
        state = SimpleNamespace(num_k_heads=16, num_v_heads=32, recurrent_state=SimpleNamespace(ptr=4096))
        self.updates = module.RecurrentUpdates([state] * LAYERS, backend="any", slots=SLOTS, rows=rows, runtime=None)
        self.rings = [[None] * self.updates.places for _ in range(SLOTS)]

    def noted(self, slot, word):
        oldest, count = word & 255, word >> 8 & 255
        places = [(oldest + n) % self.updates.places for n in range(self.updates.places)]
        return [self.rings[slot][place] for place in places[:count]], places[count:], bool(word >> 16)

    def settle(self, states, rings, jobs, count, layers, k_heads, v_heads, places, *, runtime):
        assert (count, layers, places) == (len(self.staged), LAYERS, self.updates.places)
        for slot, word in self.staged.tolist():
            noted, _, write = self.noted(slot, word)
            assert noted and not write
            self.states[slot] += noted

    def run(self, slot, word, rows):
        """What a pass sees as the state before its first row. It notes ``rows`` behind that."""

        noted, places, write = self.noted(slot, word)
        assert len(rows) <= len(places), "a new update would go over one that is still read"
        seen = self.states[slot] + noted
        if write:
            self.states[slot] = list(seen)
        for place, row in zip(places, rows):
            self.rings[slot][place] = row
        return seen


@pytest.mark.parametrize("most", (1, 4, 16))
def test_every_pass_reads_all_tokens_that_were_kept(monkeypatch, most):
    memory, rng = Memory(monkeypatch, most), np.random.default_rng(most)
    updates, kept, token = memory.updates, [[] for _ in range(SLOTS)], 0
    written = passes = 0
    for _ in range(600):
        slots = rng.permutation(SLOTS)[:rng.integers(1, SLOTS + 1)].tolist()
        rows = {slot: [token := token + 1 for _ in range(rng.integers(1, most + 1))] for slot in slots}
        words = updates.plan([(slot, len(rows[slot])) for slot in slots])
        for slot in slots:
            assert memory.run(slot, words[slot], rows[slot]) == kept[slot]
            count = int(rng.integers(0, len(rows[slot]) + 1)) if most > 1 else 1  # None after a discarded check.
            updates.keep(slot, count)
            kept[slot] += rows[slot][:count]
            written += words[slot] >> 16
            passes += 1
        if rng.random() < 0.03:
            slot = int(rng.integers(SLOTS))
            updates.settle([slot])
            assert memory.states[slot] == kept[slot] and not updates.count[slot]
        if rng.random() < 0.02:
            slot = int(rng.integers(SLOTS))
            updates.forget(slot)
            memory.states[slot], kept[slot] = [], []
    # One pass writes, the next eight do not.
    assert written < passes / (updates.WRITE_AFTER if most == 1 else 1)


def test_a_check_without_room_in_the_ring_brings_the_state_up_to_date_first(monkeypatch):
    memory = Memory(monkeypatch, 16)
    updates = memory.updates
    memory.run(1, updates.plan([(1, 16)])[1], list(range(16)))
    updates.keep(1, 16)
    assert not memory.states[1]
    word = updates.plan([(1, 16)])[1]
    assert memory.states[1] == list(range(16)) and word >> 8 == 0
    assert memory.run(1, word, [16] * 16) == list(range(16))


def test_a_new_request_does_not_get_the_updates_of_the_last_one(monkeypatch):
    memory = Memory(monkeypatch, 1)
    updates = memory.updates
    for token in range(8):
        memory.run(0, updates.plan([(0, 1)])[0], [token])
        updates.keep(0, 1)
    assert updates.plan([(0, 1)])[0] >> 16 == 1
    updates.forget(0)  # The pass failed, and the slot was given to another request.
    assert updates.plan([(0, 1)]) == {0: 0}


def test_buffers_are_freed_once_and_a_backend_without_kernels_is_named(monkeypatch):
    memory = Memory(monkeypatch, 1)
    memory.updates.close()
    memory.updates.close()
    assert len(memory.freed) == 3
    monkeypatch.setattr(module, "update_kernels", lambda backend: None)
    with pytest.raises(NotImplementedError, match="recurrent updates"):
        module.RecurrentUpdates([], backend="none", slots=1, rows=1, runtime=None)
