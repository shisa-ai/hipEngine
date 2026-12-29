"""What the check of several requests' drafts leaves behind until each request keeps a part of it.

A pass of the batch runner has one row per request. A check has several successive rows of each, up to the row
capacity of the runner. The kernels that compute a row by itself do not care; three things do:

- Attention writes the keys and values of all rows first. Each row then reads up to its own position, so the
  rows a request does not keep are forgotten by moving its cursors back.
- The linear attention (GDN) and the PLE convolution continue from row to row. They read the live state of
  every request, leave it alone, and record here what a commit needs: update records of the recurrent state,
  and the inputs of the convolutions.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from hipengine.core.hip import HipMemcpyKind, HipRuntime
from hipengine.core.memory import DeviceBuffer, enqueue_host_array_to_device, free, malloc
from hipengine.kernels.registry import KernelKey, is_registered, resolve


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
                 ple_state: object | None, runtime: HipRuntime) -> None:
        kernels = check_kernels(backend, config)
        if kernels is None:
            raise NotImplementedError("this model's shapes have no kernels for a shared check of drafts")
        self._conv, self._recurrence, self._commit = kernels
        self.rows, self.slots, self.runtime = int(rows), int(slots), runtime
        self.gdn_states, self.ple_state = tuple(gdn_states), ple_state
        self.k_heads, self.v_heads = int(config.gdn_group_count), int(config.gdn_time_step_rank)
        self.channels = (2 * self.k_heads + self.v_heads) * 128
        self.record_bytes = ((self.k_heads + self.v_heads) * 128 + 3 * self.v_heads) * 4
        self.requests: tuple[CheckedRequest, ...] = ()
        self._ple: dict | None = None
        self._buffers: list[DeviceBuffer] = []
        layers = len(self.gdn_states)
        jobs = max(1, layers * self.slots)
        try:
            # The row table and the table of requests, int32[4] per entry.
            self.tables = self._own(2 * self.rows * 16)
            self.jobs = self._own(jobs * 5 * 8)
            self.records = self._own(max(1, layers) * self.rows * self.record_bytes)
            self.inputs = self._own(max(1, layers) * self.rows * self.channels * 4)
            self.history = None if ple_state is None else self._own(slots * ple_state.history_bytes_per_slot)
        except BaseException:
            self.close()
            raise

    def _own(self, nbytes: int) -> DeviceBuffer:
        self._buffers.append(malloc(nbytes, runtime=self.runtime))
        return self._buffers[-1]

    def begin(self, requests: Sequence[CheckedRequest]) -> None:
        self.requests, self._ple = tuple(requests), None
        table = np.zeros((2 * self.rows, 4), dtype=np.int32)
        for index, request in enumerate(self.requests):
            count = len(request.tokens)
            table[request.first:request.first + count, :2] = request.first, request.slot
            table[self.rows + index, :3] = request.first, count, request.slot
        enqueue_host_array_to_device(self.tables, table, table.nbytes, runtime=self.runtime)

    def run_recurrence(self, layer: int, weights: object, scratch: object, rows: int, *, stream: int = 0) -> None:
        """The convolution and recurrence of GDN layer ``layer``, from the live states, which stay as they are."""
        state = self.gdn_states[layer]
        self._conv(
            scratch.qkv.ptr, state.conv_state.ptr, weights.conv_weight_ptr, scratch.conv.ptr,
            self.inputs.ptr + layer * self.rows * self.channels * 4, self.tables.ptr,
            rows, self.channels, state.conv_kernel, stream=stream, runtime=self.runtime)
        self._recurrence(
            scratch.conv.ptr, scratch.gate.ptr, scratch.alpha.ptr, scratch.beta.ptr, weights.dt_bias_ptr,
            weights.a_ptr, weights.norm_weight_ptr, state.recurrent_state.ptr, scratch.core.ptr,
            self.records.ptr + layer * self.rows * self.record_bytes, self.tables.ptr + self.rows * 16,
            len(self.requests), rows, self.k_heads, self.v_heads, stream=stream, runtime=self.runtime)

    def run_ple(self, plan: object, scratch: object, conv_weight_ptr: int, *, stream: int = 0) -> None:
        """The PLE convolution of every request, each on a copy of its history."""
        from hipengine.kernels.hip_gfx1100.fused.qwen4_exp_ple import qwen4_exp_ple_dilated_depthwise_conv_f32

        state, size = self.ple_state, self.ple_state.history_bytes_per_slot
        row_bytes = plan.channels * 4

        def convolve(request: CheckedRequest, history: int, count: int) -> None:
            qwen4_exp_ple_dilated_depthwise_conv_f32(
                scratch.normalized.ptr + request.first * row_bytes, conv_weight_ptr, history,
                scratch.conv.ptr + request.first * row_bytes, count, plan.channels, state.conv_kernel,
                state.dilation, stream=stream, runtime=self.runtime)

        for request in self.requests:
            history = self.history.ptr + request.slot * size
            self.runtime.memcpy_async(
                history, state.history_slot_ptr(request.slot), size, HipMemcpyKind.DEVICE_TO_DEVICE, stream)
            convolve(request, history, len(request.tokens))
        # The inputs stay where they are until the next pass, so the commit repeats it for the kept rows.
        self._ple = {"convolve": convolve}

    def commit(self, kept: Sequence[int]) -> None:
        """Take the first ``kept[i]`` rows of request ``i`` into its live recurrent state and histories."""
        requests, self.requests = self.requests, ()
        jobs = np.empty((len(self.gdn_states) * len(requests), 5), dtype=np.int64)
        job = 0
        for layer, state in enumerate(self.gdn_states):
            for request, count in zip(requests, kept, strict=True):
                row = layer * self.rows + request.first
                jobs[job] = (
                    state.recurrent_slot_ptr(request.slot), self.records.ptr + row * self.record_bytes,
                    state.conv_slot_ptr(request.slot), self.inputs.ptr + row * self.channels * 4, count)
                job += 1
        if job:
            enqueue_host_array_to_device(self.jobs, jobs, jobs.nbytes, runtime=self.runtime)
            self._commit(self.jobs.ptr, job, self.k_heads, self.v_heads, self.channels,
                         self.gdn_states[0].conv_kernel, runtime=self.runtime)
        if self._ple is not None:
            for request, count in zip(requests, kept, strict=True):
                self._ple["convolve"](request, self.ple_state.history_slot_ptr(request.slot), count)
            self._ple = None

    def discard(self) -> None:
        self.requests, self._ple = (), None

    def close(self) -> None:
        while self._buffers:
            free(self._buffers[-1], runtime=self.runtime)
            self._buffers.pop()


__all__ = ["CheckedRequest", "Qwen4ExpBatchCheck", "check_kernels"]
