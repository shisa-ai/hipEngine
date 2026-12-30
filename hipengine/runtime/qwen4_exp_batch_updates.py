"""The latest updates of each request's recurrent states that the states in memory do not hold yet.

A recurrent state has 2 MB per layer and request on Qwen4-35B-A3B. A pass reads it whole. If it also wrote it
whole, the memory would still be busy with that while the next launches read the experts. So a pass notes in a
ring what it adds to the state, 24 KB per token, and the next passes repeat that on what they read. After
``WRITE_AFTER`` tokens a pass writes the state with everything noted before it, and the ring goes on from there.

A check of drafts notes all its rows, and keeping some of them only moves the count: the others are written over.
All layers of a request are at the same place. The kernels are in ``linear_attn/qwen4_exp_gdn.hip`` (GdnUpdates).
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

from hipengine.core.hip import HipRuntime
from hipengine.core.memory import (
    DeviceBuffer, copy_host_array_to_device, enqueue_host_array_to_device, free, malloc)
from hipengine.kernels.registry import KernelKey, is_registered, resolve


def update_kernels(backend: str) -> tuple | None:
    """The decode step that notes updates and the launch that settles them, or None where the backend has none."""

    keys = [KernelKey(backend, "gdn_updates", "f32_state", variant) for variant in ("decode", "settle")]
    if not all(map(is_registered, keys)):
        return None
    return tuple(resolve(backend=key.backend, layer=key.layer, quant=key.quant, variant=key.variant) for key in keys)


class RecurrentUpdates:
    """A ring of updates per layer and slot, and how much of it each slot uses."""

    WRITE_AFTER = 8

    def __init__(self, gdn_states: Sequence[object], *, backend: str, slots: int, rows: int, runtime: HipRuntime) -> None:
        kernels = update_kernels(backend)
        if kernels is None:
            raise NotImplementedError("this backend has no kernels that note recurrent updates")
        self.decode, self._settle = kernels
        state = gdn_states[0]
        self.k_heads, self.v_heads = int(state.num_k_heads), int(state.num_v_heads)
        self.slots, self.runtime, self.layers = int(slots), runtime, len(gdn_states)
        # Room for the rows of the longest check behind the updates that wait for the next write.
        self.places = self.WRITE_AFTER + int(rows)
        self.record_bytes = ((self.k_heads + self.v_heads) * 128 + self.v_heads) * 4
        self.oldest, self.count = np.zeros(self.slots, np.int64), np.zeros(self.slots, np.int64)
        self._writing: set[int] = set()  # Slots whose states the pass under way brings up to date.
        self._buffers: list[DeviceBuffer] = []
        try:
            self.ring = self._own(self.layers * self.slots * self.places * self.record_bytes)
            self._jobs = self._own(self.slots * 16)
            # The addresses of the states, then those of the rings from an even place on, for 16-byte alignment.
            pointers = np.zeros((2, self.layers + self.layers % 2), dtype=np.int64)
            pointers[0, :self.layers] = [item.recurrent_state.ptr for item in gdn_states]
            pointers[1, :self.layers] = [self.ring_ptr(layer) for layer in range(self.layers)]
            self._states = self._own(pointers.nbytes)
            self._rings_ptr = self._states.ptr + pointers[0].nbytes
            copy_host_array_to_device(self._states, pointers, runtime=runtime)
        except BaseException:
            self.close()
            raise

    def _own(self, nbytes: int) -> DeviceBuffer:
        self._buffers.append(malloc(nbytes, runtime=self.runtime))
        return self._buffers[-1]

    def ring_ptr(self, layer: int) -> int:
        return self.ring.ptr + layer * self.slots * self.places * self.record_bytes

    def _word(self, slot: int, write: bool = False) -> int:
        return int(self.oldest[slot]) | int(self.count[slot]) << 8 | int(write) << 16

    def plan(self, rows: Iterable[tuple[int, int]]) -> dict[int, int]:
        """What the kernels have to know of each slot in a pass with these numbers of rows."""

        rows = list(rows)
        self.settle([slot for slot, count in rows if self.count[slot] + count > self.places])
        self._writing = {slot for slot, _ in rows if self.count[slot] >= self.WRITE_AFTER}
        return {slot: self._word(slot, slot in self._writing) for slot, _ in rows}

    def keep(self, slot: int, rows: int) -> None:
        """Take the first ``rows`` rows that the last pass noted for ``slot``."""

        if slot in self._writing:
            self._writing.discard(slot)
            self._drop(slot)
        self.count[slot] += rows

    def _drop(self, slot: int) -> None:
        self.oldest[slot] = (self.oldest[slot] + self.count[slot]) % self.places
        self.count[slot] = 0

    def forget(self, slot: int) -> None:
        """The state of ``slot`` in memory is replaced by another."""

        self._writing.discard(slot)
        self.oldest[slot] = self.count[slot] = 0

    def settle(self, slots: Iterable[int]) -> None:
        """Bring the states of these slots in memory up to date."""

        slots = [slot for slot in slots if self.count[slot]]
        if not slots:
            return
        jobs = np.array([(slot, self._word(slot)) for slot in slots], dtype=np.int64)
        enqueue_host_array_to_device(self._jobs, jobs, jobs.nbytes, runtime=self.runtime)
        self._settle(self._states.ptr, self._rings_ptr, self._jobs.ptr, len(slots), self.layers, self.k_heads,
                     self.v_heads, self.places, runtime=self.runtime)
        for slot in slots:
            self._drop(slot)

    def close(self) -> None:
        while self._buffers:
            free(self._buffers[-1], runtime=self.runtime)
            self._buffers.pop()


__all__ = ["RecurrentUpdates", "update_kernels"]
