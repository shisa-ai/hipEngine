"""What the check of several requests' drafts leaves behind until each request keeps a part of it.

A pass of the batch runner has one row per request. A check has several successive rows of each, up to the row
capacity of the runner. The kernels that compute a row by itself do not care; three things do:

- Attention writes the keys and values of all rows first. Each row then reads up to its own position, so the
  rows a request does not keep are forgotten by moving its cursors back.
- The linear attention (GDN) notes the updates of all rows, and a request keeps the first ones by moving a count
  (``qwen4_exp_batch_updates``).
- The convolutions of the linear attention and of the PLE continue from row to row. They read the live history of
  every request, leave it alone, and record here the inputs that a commit needs.

A request without drafts always keeps its one row. It comes first in the pass and advances in place, as in a plain
step.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np

from hipengine.core.hip import HipMemcpyKind, HipRuntime
from hipengine.core.memory import DeviceBuffer, enqueue_host_array_to_device, free, malloc
from hipengine.kernels.registry import KernelKey, is_registered, resolve
from hipengine.runtime.qwen4_exp_batch_gdn import (
    Qwen4ExpBatchGdnMixerPlan, run_qwen4_exp_batch_gdn_recurrence)
from hipengine.runtime.qwen4_exp_batch_ple import run_qwen4_exp_batch_ple_convolution


#: Most rows of one request in a check. The ring of updates of every slot has room for so many, 24 KB each per layer.
CHAIN_ROWS = 32


@dataclass(frozen=True)
class CheckedRequest:
    """One request's part of a pass: its rows ``first`` to ``first + len(tokens) - 1``."""

    slot: int
    first: int
    position: int
    tokens: tuple[int, ...]


def check_kernels(backend: str, config: object) -> tuple | None:
    """The convolution, recurrence and commit of successive rows, or None where the backend has none."""
    if (int(config.gdn_state_size) != 128 or not 1 <= int(config.gdn_group_count) <= 64
            or not 4 <= int(config.gdn_time_step_rank) <= 256 or int(config.gdn_time_step_rank) % 4
            or len(config.ple_layers) > 1):
        return None
    keys = [KernelKey(backend, "gdn_chains", "f32_state", variant) for variant in ("conv", "recurrence", "commit")]
    if not all(is_registered(key) for key in keys):
        return None
    return tuple(resolve(backend=key.backend, layer=key.layer, quant=key.quant, variant=key.variant) for key in keys)


class Qwen4ExpBatchCheck:
    """Buffers for checks of up to ``rows`` rows, and the launches that read and write them."""

    def __init__(self, config: object, *, backend: str, rows: int, slots: int, gdn_states: Sequence[object],
                 updates: object, ple_state: object | None, runtime: HipRuntime) -> None:
        kernels = check_kernels(backend, config)
        if kernels is None:
            raise NotImplementedError("this model's shapes have no kernels for a shared check of drafts")
        self._conv, self._recurrence, self._commit = kernels
        self.rows, self.slots, self.runtime = int(rows), int(slots), runtime
        self.gdn_states, self.updates, self.ple_state = tuple(gdn_states), updates, ple_state
        self.k_heads, self.v_heads = int(config.gdn_group_count), int(config.gdn_time_step_rank)
        self.channels = (2 * self.k_heads + self.v_heads) * 128
        self.requests: tuple[CheckedRequest, ...] = ()
        self.direct = 0  # Rows that advance in place, one per request, before those of the requests with drafts.
        self._ple: dict | None = None
        self._buffers: list[DeviceBuffer] = []
        self._tap_rows: dict[int, DeviceBuffer] = {}
        layers = len(self.gdn_states)
        jobs = max(1, layers * self.slots)
        try:
            # The row table and the table of requests with drafts, int32[4] per entry, then int64 slots of the others.
            self.tables = self._own(2 * self.rows * 16 + self.rows * 8)
            self.jobs = self._own(jobs * 3 * 8)
            self.inputs = self._own(max(1, layers) * self.rows * self.channels * 4)
            self.history = None if ple_state is None else self._own(slots * ple_state.history_bytes_per_slot)
        except BaseException:
            self.close()
            raise

    def _own(self, nbytes: int) -> DeviceBuffer:
        self._buffers.append(malloc(nbytes, runtime=self.runtime))
        return self._buffers[-1]

    def tap_rows(self, layer: int, row_bytes: int) -> int:
        """A place for the mixer inputs of ``layer``, the same in every pass, as a recording needs."""

        if layer not in self._tap_rows:
            self._tap_rows[layer] = self._own(self.rows * row_bytes)
        return self._tap_rows[layer].ptr

    @property
    def shape(self) -> tuple[int, int]:
        """What the launches of a pass depend on besides its rows."""

        return self.direct, len(self.requests) - self.direct

    def begin(self, requests: Sequence[CheckedRequest], words: Mapping[int, int]) -> None:
        """``words`` says for every slot where its recurrent updates are."""

        self.requests, self._ple = tuple(requests), None
        chains = self._chains()
        self.direct = direct = len(self.requests) - len(chains)
        packed = np.zeros(10 * self.rows, dtype=np.int32)
        table, slots = packed[:8 * self.rows].reshape(-1, 4), packed[8 * self.rows:].view(np.int64)
        for request in self.requests:
            if len(request.tokens) == 1:
                if request.first >= direct:
                    raise ValueError("requests without drafts come first in a check")
                slots[request.first] = request.slot
        for index, request in enumerate(chains):
            count, first = len(request.tokens), request.first - direct
            table[first:first + count, :2] = first, request.slot
            table[self.rows + index] = first, count, request.slot, words.get(request.slot, 0)
        enqueue_host_array_to_device(self.tables, packed, packed.nbytes, runtime=self.runtime)

    def _chains(self) -> list[CheckedRequest]:
        return [request for request in self.requests if len(request.tokens) > 1]

    def run_recurrence(self, layer: int, weights: object, scratch: object, rows: int, *, words_ptr: int,
                       stream: int = 0) -> None:
        """The convolution and recurrence of GDN layer ``layer``. The histories of requests with drafts stay as they are."""
        state, direct = self.gdn_states[layer], self.direct
        if direct:
            run_qwen4_exp_batch_gdn_recurrence(
                Qwen4ExpBatchGdnMixerPlan(self.runtime, direct, state.qkv_width, state.core_width, self._slots_ptr),
                state=state, scratch=scratch, conv_weight_ptr=weights.conv_weight_ptr,
                dt_bias_ptr=weights.dt_bias_ptr, a_ptr=weights.a_ptr, norm_weight_ptr=weights.norm_weight_ptr,
                stream=stream, updates=(self.updates, self.updates.ring_ptr(layer), words_ptr))
        if rows == direct:
            return
        conv, core, heads = direct * self.channels * 4, direct * self.v_heads * 128 * 4, direct * self.v_heads * 4
        self._conv(
            scratch.qkv.ptr + conv, state.conv_state.ptr, weights.conv_weight_ptr, scratch.conv.ptr + conv,
            self.inputs.ptr + (layer * self.rows + direct) * self.channels * 4, self.tables.ptr,
            rows - direct, self.channels, state.conv_kernel, stream=stream, runtime=self.runtime)
        self._recurrence(
            scratch.conv.ptr + conv, scratch.gate.ptr + core, scratch.alpha.ptr + heads, scratch.beta.ptr + heads,
            weights.dt_bias_ptr, weights.a_ptr, weights.norm_weight_ptr, state.recurrent_state.ptr,
            scratch.core.ptr + core, self.updates.ring_ptr(layer),
            self.tables.ptr + self.rows * 16, len(self.requests) - direct, rows - direct,
            self.k_heads, self.v_heads, self.updates.places, stream=stream, runtime=self.runtime)

    @property
    def _slots_ptr(self) -> int:
        return self.tables.ptr + 2 * self.rows * 16

    def run_ple(self, plan: object, scratch: object, conv_weight_ptr: int, *, stream: int = 0) -> None:
        """The PLE convolution. Every request with drafts runs on a copy of its history."""
        from hipengine.kernels.hip_gfx1100.fused.qwen4_exp_ple import qwen4_exp_ple_dilated_depthwise_conv_f32

        state, size = self.ple_state, self.ple_state.history_bytes_per_slot
        row_bytes = plan.channels * 4
        if self.direct:
            run_qwen4_exp_batch_ple_convolution(
                replace(plan, rows=self.direct, indices_ptr=self._slots_ptr), state=state, scratch=scratch,
                conv_weight_ptr=conv_weight_ptr, stream=stream)

        def convolve(request: CheckedRequest, history: int, count: int) -> None:
            qwen4_exp_ple_dilated_depthwise_conv_f32(
                scratch.normalized.ptr + request.first * row_bytes, conv_weight_ptr, history,
                scratch.conv.ptr + request.first * row_bytes, count, plan.channels, state.conv_kernel,
                state.dilation, stream=stream, runtime=self.runtime)

        for request in self._chains():
            history = self.history.ptr + request.slot * size
            self.runtime.memcpy_async(
                history, state.history_slot_ptr(request.slot), size, HipMemcpyKind.DEVICE_TO_DEVICE, stream)
            convolve(request, history, len(request.tokens))
        # The inputs stay where they are until the next pass, so the commit repeats it for the kept rows.
        self._ple = {"convolve": convolve}

    def commit(self, kept: Sequence[int]) -> None:
        """Take the first ``kept[i]`` rows of request ``i`` into its recurrent state and histories."""
        if self.updates is not None:
            for request, count in zip(self.requests, kept, strict=True):
                self.updates.keep(request.slot, count)
        chains = [(request, count) for request, count in zip(self.requests, kept, strict=True)
                  if len(request.tokens) > 1]
        self.requests = ()
        jobs = np.empty((len(self.gdn_states) * len(chains), 3), dtype=np.int64)
        job = 0
        for layer, state in enumerate(self.gdn_states):
            for request, count in chains:
                row = layer * self.rows + request.first
                jobs[job] = state.conv_slot_ptr(request.slot), self.inputs.ptr + row * self.channels * 4, count
                job += 1
        if job:
            enqueue_host_array_to_device(self.jobs, jobs, jobs.nbytes, runtime=self.runtime)
            self._commit(self.jobs.ptr, job, self.channels, self.gdn_states[0].conv_kernel, runtime=self.runtime)
        if self._ple is not None:
            for request, count in chains:
                self._ple["convolve"](request, self.ple_state.history_slot_ptr(request.slot), count)
            self._ple = None

    def discard(self) -> None:
        if self.updates is not None:
            for request in self.requests:
                self.updates.keep(request.slot, 0)
        self.requests, self._ple = (), None

    def close(self) -> None:
        self._tap_rows.clear()
        while self._buffers:
            free(self._buffers[-1], runtime=self.runtime)
            self._buffers.pop()


__all__ = ["CheckedRequest", "Qwen4ExpBatchCheck", "check_kernels"]
