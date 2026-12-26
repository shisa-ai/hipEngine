"""The state of a DMS request, as the store of prompts sees it.

DMS compacts the K/V cache once a prompt has been read, and which rows stay depends on the
whole prompt. So a longer prompt needs what was there before that: the dense K/V rows, the
predictor's scores and decisions, and the recurrent state. A drafter that has not seen the
beginning needs its hidden rows. A prompt that comes again needs only the compact rows and
what followed. All of it is kept on the host.

The prefill of a DMS prompt is one call, so it copies this state on its way, for the
positions that are going to be stored.
"""
from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import numpy as np

from hipengine.core.memory import (
    DeviceBuffer, copy_device_to_host, copy_host_array_to_device, free, host_array_ptr, malloc,
)
from hipengine.generation.qwen35_gguf_prompts import DrafterState
from hipengine.kvcache.dms import create_dms_bf16_backend
from hipengine.kvcache.dms_prefix import DMSPrefixSnapshot, capture_prefix, restore_prefix
from hipengine.kvcache.prompt_parts import HostCopy, StatePart, Stops, StoredState
from hipengine.runtime.qwen35_gguf_results import Qwen35GGUFNextTokenProbeResult


def read(buffer: Any, start: int, nbytes: int) -> np.ndarray:
    """A copy of ``nbytes`` from ``start`` on, in memory of its own."""

    if start + nbytes > buffer.nbytes:
        raise ValueError("DMS prompt state exceeds its source buffer")
    data = np.empty(nbytes, np.uint8)
    copy_device_to_host(host_array_ptr(data), DeviceBuffer(buffer.ptr + start, nbytes), nbytes)
    data.flags.writeable = False
    return data


def write(buffer: Any, start: int, data: np.ndarray) -> None:
    if start + data.nbytes > buffer.nbytes:
        raise ValueError("DMS prompt state exceeds its destination buffer")
    copy_host_array_to_device(DeviceBuffer(buffer.ptr + start, data.nbytes), data, data.nbytes)


def recurrent_buffers(session: Any) -> dict[int, list[Any]]:
    """The buffers of each recurrent layer."""

    pairs = zip(session.scratch.layer_conv_states, session.scratch.layer_recurrent_states, strict=True)
    layers = {layer: [buffer for buffer in pair if buffer is not None] for layer, pair in enumerate(pairs)}
    return {layer: buffers for layer, buffers in layers.items() if buffers}


class Segment:
    """What the tokens from ``start`` to ``end`` left behind, in arrays that no other segment uses."""

    def __init__(self, start: int, end: int, hidden_bytes: int):
        self.start, self.end = start, end
        self.layers: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # Dense K/V rows.
        self.decisions = self.scores = None  # Of the predictor: [layer, token, head].
        self.hidden = np.empty((end - start, hidden_bytes), np.uint8)

    @property
    def nbytes(self) -> int:
        arrays = [self.hidden, self.decisions, self.scores, *(a for pair in self.layers.values() for a in pair)]
        return sum(array.nbytes for array in arrays if array is not None)


class DenseRows(StatePart):
    """What a longer prompt needs of each token. A stored prompt has it for the tokens that the one before it lacks."""

    follows = True

    def __init__(self, prompt: DMSPrompt):
        session, config = prompt.session, prompt.session._dms_source.config
        self.prompt, self.owners = prompt, (session.runner, session.dms_backend_factory)
        self.kind = ("dms rows", *map(id, self.owners), config.fingerprint)
        self.row_bytes = 2 * session.runner.hidden_size + config.num_layers * config.num_kv_heads * (4 * config.head_dim + 5)

    def _segments(self, start: int, end: int) -> list[Segment]:
        return [segment for segment in self.prompt.segments if start <= segment.start and segment.end <= end]

    def size(self, start: int, end: int) -> int:
        return sum(segment.nbytes for segment in self._segments(start, end)) or (end - start) * self.row_bytes

    def reaches(self, start: int, end: int, cursor: int) -> bool:
        found = self._segments(start, end)
        return bool(found) and (found[0].start, found[-1].end) == (start, end)

    def save(self, state: StoredState, start: int, end: int, cursor: int) -> tuple[Any, list[Segment]]:
        segments = self._segments(start, end)
        state.own(HostCopy(sum(segment.nbytes for segment in segments)), HostCopy.free)
        return self.owners, segments  # With the owners, nobody else gets their ids.

    def restore(self, kept: Sequence[tuple[Any, list[Segment]]], done: int, end: int) -> None:
        self.prompt.prefix = [segment for _owners, segments in kept for segment in segments]


class RecurrentRows(StatePart):
    """The Conv and GDN state of all layers at one position."""

    def __init__(self, prompt: DMSPrompt):
        self.prompt = prompt
        sizes = tuple(buffer.nbytes for buffers in recurrent_buffers(prompt.session).values() for buffer in buffers)
        self.kind, self.nbytes = ("dms recurrence", sizes), sum(sizes)

    def reaches(self, start: int, end: int, cursor: int) -> bool:
        """A position that some layer passed without a stop cannot be stored."""

        return self.prompt.states.get(end, {}).keys() == recurrent_buffers(self.prompt.session).keys()

    def save(self, state: StoredState, start: int, end: int, cursor: int) -> dict[int, list[np.ndarray]]:
        state.own(HostCopy(self.nbytes), HostCopy.free)
        return self.prompt.states[end]

    def restore(self, kept: Sequence[dict[int, list[np.ndarray]]], done: int, end: int) -> None:
        self.prompt.recurrence = kept[-1]


class CompactRows(StatePart):
    """The compacted cache of a whole prompt, for the same prompt again. Other stored positions have none."""

    kind = ("dms compact",)

    def __init__(self, prompt: DMSPrompt):
        config = prompt.session._dms_source.config
        self.prompt, self.row_bytes = prompt, config.num_layers * config.num_kv_heads * (4 * config.head_dim + 13)

    def exists(self, end: int) -> bool:
        return end == len(self.prompt.ids)

    def fits(self, stored: StoredState) -> bool:
        return True  # A longer prompt needs none, and only a prompt that has one is answered again.

    def size(self, start: int, end: int) -> int:
        if not self.exists(end):
            return 0
        return end * self.row_bytes if self.prompt.compact is None else self.prompt.compact.nbytes

    def reaches(self, start: int, end: int, cursor: int) -> bool:
        return not self.exists(end) or self.prompt.compact is not None

    def save(self, state: StoredState, start: int, end: int, cursor: int) -> DMSPrefixSnapshot:
        state.own(HostCopy(self.prompt.compact.nbytes), HostCopy.free)
        return self.prompt.compact

    def restore(self, kept: Sequence[Any], done: int, end: int) -> None:
        self.prompt.compact = kept[-1]


class PrimedDrafter(DrafterState):
    """The drafter's checkpoint. Without one, the hidden rows bring it to the same place."""

    def fits(self, stored: StoredState) -> bool:
        return True


class DMSPrompt(Stops):
    """One request. ``owner`` is the runner that serves it, and ``sink`` gets the hidden rows for a drafter."""

    runtime, prefill_rows, stays = None, 1, False
    held_tokens = (np.empty(0, np.int64), None)
    long = 1024  # Reading a token takes milliseconds here, so a state pays off much earlier.

    def __init__(self, owner: Any, row: Any, session: Any):
        self.owner, self.row, self.session = owner, row, session
        self.ids, self.start, self.call = tuple(row.prompt_ids), 0, 1
        self.run: Any = None
        self.sink: Any = None
        self.segments: list[Segment] = []  # What this prefill copies, and the recurrent state at the end of each.
        self.states: dict[int, dict[int, list[np.ndarray]]] = {}
        self.prefix: list[Segment] = []  # What a stored prompt gave.
        self.recurrence: dict[int, list[np.ndarray]] = {}
        self.compact: DMSPrefixSnapshot | None = None

    @property
    def stops(self) -> DMSPrompt:
        return self

    def kv_state(self) -> StatePart:
        return DenseRows(self)

    def other_state(self) -> tuple[StatePart, ...]:
        return RecurrentRows(self), CompactRows(self), PrimedDrafter(self)

    def tokens(self, end: int) -> tuple[int, ...]:
        return self.ids[:end]

    def pages(self, end: int) -> tuple[int, ...]:
        """The drafter compares this. Here the tokens say it all, because no page can change its owner."""

        return (end,)

    def resume(self, tokens: Sequence[int], tags: Any) -> None:
        """The prefill puts a beginning back, after it has reset the session. A whole prompt needs no prefill."""

        self.start = len(tokens)
        if not self.start:
            self.prefix, self.recurrence, self.compact = [], {}, None
        elif self.compact is not None:
            self._put_back(self.compact)

    def _put_back(self, compact: DMSPrefixSnapshot) -> None:
        session, config = self.session, self.session._dms_source.config
        if session.position != 0 or session._dms_backend is not None:
            raise ValueError("a stored DMS prompt needs a fresh session")
        if self.start >= session.scratch.max_positions:
            raise ValueError("the stored DMS prompt leaves no room to continue")
        more = int(session.dms_max_new_tokens)
        capacity = max(1, int(compact.live_counts.max())) + more
        backend = (session.dms_backend_factory or create_dms_bf16_backend)(
            retrofit=config, slots_per_layer=config.num_kv_heads * capacity, max_request_rows=1,
            max_pack_rows=max(1, min(self.start, 4096)), device_payloads=True, device_backend=session.backend)
        try:
            backend.reserve(backend.estimate(
                SimpleNamespace(request_id=0, prompt_tokens=(), max_new_tokens=more), None,
                {"kind": "admission", "tokens": 0, "max_new_tokens": more, "per_head_slots": capacity,
                 "logical_prompt_tokens": self.start}))
            restore_prefix(backend, 0, compact)
            self.write_state()
            pool = session._dms_dense_prefill_pool
            if pool is not None:
                pool.release(session.unbind_device_kv_allocation().request_id)
                pool.close()
                session._dms_dense_prefill_pool = None
        except BaseException:
            backend.close()
            raise
        session._dms_backend = backend
        session.runner.__dict__["_dms_decode_owner"] = session
        session._position = self.start

    def answered(self) -> Qwen35GGUFNextTokenProbeResult:
        """What the model answered to a prompt that is not read again. A sampler on the device finds the logits there."""

        token, logits = self.run.answer
        if not self.row.native_sampled:
            return Qwen35GGUFNextTokenProbeResult(token, 0.0, np.empty(0, np.float32))
        write(self.session._logits_buf, 0, np.ascontiguousarray(logits))
        return Qwen35GGUFNextTokenProbeResult(token, float(logits.reshape(-1)[token]), logits.copy())

    # The prefill calls these when it starts, to put back what is stored.

    def write_state(self) -> None:
        for layer, buffers in recurrent_buffers(self.session).items():
            for buffer, data in zip(buffers, self.recurrence[layer], strict=True):
                if buffer.nbytes != data.nbytes:
                    raise ValueError("the stored recurrent state has another size")
                write(buffer, 0, data)

    def write_rows(self, layer: int, buffers: Sequence[Any]) -> None:
        for segment in self.prefix:
            for buffer, data in zip(buffers, segment.layers[layer], strict=True):
                write(buffer, segment.start * (data.nbytes // (segment.end - segment.start)), data)

    def seed(self, collector: Any) -> None:
        """Give the predictor's collector what it had. It selects again, over the longer prompt."""

        heads = collector.num_kv_heads
        if self.start >= collector.token_count:
            raise ValueError("a DMS collector needs at least one new token")
        for segment in self.prefix:
            for layer in range(len(segment.decisions)):
                at = (layer * collector.token_count + segment.start) * heads
                write(collector._decisions, at, np.ascontiguousarray(segment.decisions[layer]))
                if segment.scores is not None:
                    if collector._logits is None:
                        raise ValueError("the DMS collector has no room for stored scores")
                    write(collector._logits, at * 4, np.ascontiguousarray(segment.scores[layer]))
        collector._next[:] = self.start

    def prime(self, sink: Any) -> None:
        """Bring a drafter without a checkpoint to ``start``."""

        for segment in self.prefix:
            buffer = malloc(segment.hidden.nbytes, runtime=self.session.runtime)
            try:
                write(buffer, 0, segment.hidden)
                sink.consume(request_id=self.row.request_id, chunk_start=segment.start, hidden_ptr=buffer.ptr,
                             rows=len(segment.hidden), stream=0)
                self.session.runtime.device_synchronize()
            finally:
                free(buffer, runtime=self.session.runtime)

    # And these on its way, to copy what will be stored.

    def plan(self, ends: Sequence[int]) -> None:
        """The recurrent layers are going to stop at ``ends``."""

        self.call = max(end - start for start, end in zip((self.start, *ends), ends))
        chosen, hidden_bytes = self.run.plan(ends), 2 * int(self.session.runner.hidden_size)
        self.segments = [Segment(start, end, hidden_bytes) for start, end in zip((self.start, *chosen), chosen)]
        self.states = {end: {} for end in chosen}
        if self.sink is not None:
            self.sink.capture_boundaries = tuple(chosen)

    def read_state(self, layer: int, end: int) -> None:
        if end in self.states:
            self.states[end][layer] = [read(buffer, 0, buffer.nbytes) for buffer in recurrent_buffers(self.session)[layer]]

    def read_rows(self, layer: int, buffers: Sequence[Any]) -> None:
        config = self.session._dms_source.config
        row = 2 * config.num_kv_heads * config.head_dim
        for segment in self.segments:
            segment.layers[layer] = tuple(
                read(buffer, segment.start * row, (segment.end - segment.start) * row) for buffer in buffers)

    def read_scores(self, collector: Any) -> None:
        shape = (self.session._dms_source.config.num_layers, collector.token_count, collector.num_kv_heads)
        decisions, scores = read(collector._decisions, 0, int(np.prod(shape))).reshape(shape), None
        if collector._logits is not None:
            scores = read(collector._logits, 0, 4 * int(np.prod(shape))).view(np.float32).reshape(shape)
        for segment in self.segments:
            segment.decisions = decisions[:, segment.start:segment.end].copy()
            segment.scores = None if scores is None else scores[:, segment.start:segment.end].copy()

    def read_hidden(self, ptr: int, start: int, rows: int) -> None:
        """Hidden rows of the tokens from ``start`` on."""

        for segment in self.segments:
            first, last = max(start, segment.start), min(start + rows, segment.end)
            if first < last:
                width = segment.hidden.shape[1]
                source = DeviceBuffer(ptr + (first - start) * width, (last - first) * width)
                segment.hidden[first - segment.start:last - segment.start] = read(source, 0, source.nbytes).reshape(-1, width)

    def finish(self) -> list[int]:
        """The prompt has been read. Returns the positions that can be stored now."""

        ends = [segment.end for segment in self.segments]
        if ends and ends[-1] == len(self.ids):
            self.compact = capture_prefix(self.session._dms_backend, 0)
        return ends
