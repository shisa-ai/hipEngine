"""Retained Qwen4 decode of one request, from the first layer through logits.

Embeddings and packed metadata are published before replay. The captured
kernels only reference runner-owned allocations, never a request's host data.
The slot and the length of the context come from those tables as well.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar

from hipengine.core.pm4.errors import Pm4InspectionError
from hipengine.core.pm4.transport import (
    create_graph_submission, create_graph_submission_context, resolve_submission_transport_factory,
    select_submission_transport,
)


AR_CAPTURE = ContextVar('qwen4_ar_capture', default=False)
# How many blocks of the context a captured draft check scores. 0 outside a capture.
VERIFY_CAPTURE = ContextVar('qwen4_verify_capture', default=0)
# Recording a check costs as much as 10 to 15 replays save. The rare widths, at the end of an answer, seldom get there.
VERIFY_CAPTURE_CHECKS = 8
# A step of several rows comes in more shapes. Recording one costs 32 ms more than running it on a Radeon 8060S, and each
# replay saves 1.8 ms. So 16 unrecorded ones have lost about as much.
ROWS_CAPTURE_STEPS = 16
MOST_ROWS_RECORDINGS = 64
# The uses of a shape fade: after so many steps of several rows they count half.
ROWS_MEMORY = 2048
# Whether the launches are being recorded, for a transport that may only hold kernels.
RECORDING = ContextVar('qwen4_recording', default=False)
_OVERLAPS = ContextVar('qwen4_replay_overlaps', default=None)


def overlap_next(runtime, stream) -> bool:
    """Let the replay run the next launch beside its predecessors.

    Only for a launch that touches nothing the launches since the last barrier
    write, and writes nothing they read. A barrier precedes every other launch,
    so the rest of the step still waits for all of them. Outside a capture this
    does nothing and returns False.
    """
    overlaps = _OVERLAPS.get()
    if overlaps is None:
        return False
    overlaps.add(runtime.stream_captured_nodes(stream))
    return True


def recording_overlaps() -> bool:
    return _OVERLAPS.get() is not None


def verify_replay_plan(runner, start, rows):
    """Require a fixed layer schedule, contiguous appends and no pooling backlog.

    Returns whether attention is sparse, how many blocks to score, and the transport.
    """
    policy = runner.qsa_flash_prefill_policy
    if runner.mixed_taps and not hasattr(runner.mixed_taps, 'replay_key'):
        return None
    if (not runner.qsa_batched_selection
            or not getattr(policy, 'split_sparse', False) or not runner.index_states
            or runner.config.attention_head_count != 16):
        return None
    sparse = start >= runner.index_states[0].dense_equivalent_limit
    # Flash gathers into scratch sized to the host context at capture time.
    if not sparse and policy.enabled:
        return None
    for ix in runner.index_states:
        if (ix.closed or ix.count != start or sparse != (start >= ix.dense_equivalent_limit)
                or (not sparse and start + rows > ix.dense_equivalent_limit)):
            return None
        if sparse and (ix.pooled_count != start // ix.compression_ratio
                       or runner.qsa_prefill_metadata.score_blocks > ix.capacity // ix.compression_ratio):
            return None
    transport = select_submission_transport(default_transport='pm4')
    if transport == 'hipgraph':
        return None
    resolve_submission_transport_factory(runner.backend, transport)
    # A graph scores the same number of blocks each time. The whole capacity would be slow
    # in a long context that is still nearly empty, so the number doubles as the context fills.
    blocks = 1
    while sparse and blocks < (start + rows) // runner.index_states[0].compression_ratio:
        blocks *= 2
    return sparse, min(blocks, runner.qsa_prefill_metadata.score_blocks), transport


def create_step_replay(batch, *, min_capture_steps: int = 0):
    """What records the passes of ``batch``, or None if it has launches that no recording can hold.

    Without the ordered attention, which has 16 heads, a step of a single row is recorded as one of any rows.
    """
    layers = (*batch.gdn_bindings.values(), *batch.qsa_bindings.values())
    if any(layer.attention_gr.inject is None or layer.ffn_gr.inject is None for layer in layers):
        return None
    transport = select_submission_transport(default_transport='pm4')
    if transport == 'hipgraph':
        return None
    resolve_submission_transport_factory(batch.backend, transport)
    return StepReplay(batch.runtime, batch.backend, transport, min_capture_steps=min_capture_steps,
                      ordered=batch.selection.ordered_c1_workspace is not None)


def capture_span(position: int, end: int | None, sparse: bool, dense_limit: int) -> int:
    """Remaining admitted steps (including this one) with the same attention mode."""
    if end is None:
        return 0
    return (end if sparse else min(end, dense_limit)) - position


def capture_mode(indices, position: int, slot: int = 0) -> bool | None:
    """Return dense (False), sparse (True), or segmented (None) for a step of ``slot``."""
    mode = None
    for ix in indices:
        if ix.cursor_host[slot] != position:
            return None
        blocks, tail = divmod(position + 1, ix.compression_ratio)
        sparse = blocks > ix.block_budget
        if mode is not None and sparse != mode:
            return None
        # Import and the dense-to-sparse transition may require pooling many
        # blocks. The replay kernel can only publish the just-completed one.
        if sparse and (blocks > ix.complete_blocks or ix.pooled_count_host[slot] != blocks - int(not tail)):
            return None
        mode = sparse
    return mode


class CannotRecord(RuntimeError):
    """A step has a launch that cannot be replayed. It has not run."""


class StepReplay:
    """One persistent transport context with one generation per attention mode and policy."""

    def __init__(self, runtime, backend: str, transport: str, *, min_capture_steps: int = 0, ordered: bool = True):
        self.runtime = runtime
        self.ordered = ordered  # Whether a step of a single row has an attention kernel and a recording of its own.
        self.min_capture_steps = min_capture_steps
        self._at_once = False
        self.options = dict(runtime=runtime, backend=backend, gfx_arch=backend.removeprefix('hip_'),
                            transport=transport)
        self.context = None
        self.stream = None
        self.entries = {}
        self.outputs = {}
        self.captures = self.replays = 0
        self.checks = Counter()
        self.recorded_rows = set()  # The keys of ``entries`` that are steps of several rows or checks.
        self._until_fade = ROWS_MEMORY
        self.refused = set()  # Shapes whose launches the transport cannot hold.
        self.tap_key = None

    @staticmethod
    def _key(sparse, policy) -> tuple:
        return sparse, policy

    def can_run(self, sparse, policy, remaining: int) -> bool:
        return self._at_once or remaining >= self.min_capture_steps or self._key(sparse, policy) in self.entries

    def run(self, indices, position, sparse, policy, execute, *, slot: int = 0):
        key = self._key(sparse, policy)
        output, recorded = self._play(key, execute, indices, single=bool(indices))
        if recorded:
            return output
        # Never retry an issued native step: the runner poisons the slot on
        # failure. Only successful replay needs an explicit host-side append.
        for ix in indices:
            ix.cursor_host[slot] = position + 1
            if sparse:
                ix.reuse_attention_positions_after_append()
                ix.pooled_count_host[slot] = (position + 1) // ix.compression_ratio
        return output

    @contextmanager
    def at_once(self):
        """Record every shape that runs inside, as before the first request."""

        self._at_once = True
        try:
            yield
        finally:
            self._at_once = False

    def often(self, key) -> bool:
        """Whether a step of several rows of this shape is recorded, or comes often enough to be.

        With no room left it has to come twice as often as the recorded shape that comes least, which then gives way.
        """

        self._until_fade -= 1
        if not self._until_fade:
            self._until_fade = ROWS_MEMORY
            for seen in list(self.checks):
                self.checks[seen] //= 2
        self.checks[key] += 1
        if key in self.refused:
            return False
        if key in self.entries:
            return True
        return self._at_once or self.checks[key] >= ROWS_CAPTURE_STEPS and (
            len(self.recorded_rows) < MOST_ROWS_RECORDINGS or self.checks[key] > 2 * self.checks[self._rarest()])

    def _rarest(self):
        return min(self.recorded_rows, key=self.checks.__getitem__)

    def _forget(self, key) -> None:
        """Drop the recording of ``key``. The device may still run it."""

        self.runtime.device_synchronize()
        self.entries[key].close()
        del self.entries[key], self.outputs[key]
        self.recorded_rows.discard(key)

    def run_rows(self, key, execute, *, single: bool) -> tuple:
        """Run a step of any rows whose shape is ``key``. Returns its output, and whether ``execute`` ran for it.

        ``CannotRecord`` says that nothing has run: the transport has no way to replay one of the launches.
        """

        if key not in self.entries and len(self.recorded_rows) >= MOST_ROWS_RECORDINGS:
            self._forget(self._rarest())
        try:
            output, recorded = self._play(key, execute, (), single=single)
        except Pm4InspectionError as error:
            self.refused.add(key)
            raise CannotRecord(str(error)) from error
        self.recorded_rows.add(key)
        return output, recorded

    def _play(self, key, execute, indices, *, single: bool) -> tuple:
        """Launch the recording of ``key``, which ``execute`` makes the first time."""

        recorded = key not in self.entries
        if recorded:
            if self.stream is None:
                self.stream = self.runtime.stream_create(nonblocking=True)
            if self.context is None:
                self.context = create_graph_submission_context(**self.options)
            graph = None
            try:
                self.runtime.stream_begin_capture(self.stream, 2)
                token = AR_CAPTURE.set(single)
                overlaps = set() if self.options['transport'] == 'pm4' else None
                overlap_token = _OVERLAPS.set(overlaps)
                recording_token = RECORDING.set(True)
                try:
                    for ix in indices:
                        ix.capture_step = True
                    output = execute(self.stream)
                finally:
                    RECORDING.reset(recording_token)
                    _OVERLAPS.reset(overlap_token)
                    AR_CAPTURE.reset(token)
                    for ix in indices:
                        ix.capture_step = False
                    graph = self.runtime.stream_end_capture(self.stream)
                submission = create_graph_submission(
                    **self.options, graph=graph, stream=self.stream, submission_context=self.context,
                    overlaps=frozenset(overlaps or ()))
                self.entries[key] = submission
                self.outputs[key] = output
            finally:
                if graph:
                    self.runtime.graph_destroy(graph)
            # Capture advanced the host mirrors but did not execute any kernels.
            submission.launch(0)
            self.captures += 1
        else:
            self.entries[key].launch(0)
            self.replays += 1
        return self.outputs[key], recorded

    def pays(self, sparse, policy) -> bool:
        """Whether this kind of draft check is there to replay, or comes often enough to record it."""
        key = self._key(sparse, policy)
        self.checks[key] += 1
        return key in self.entries or self.checks[key] >= VERIFY_CAPTURE_CHECKS

    def verify(self, runner, start, rows, sparse, blocks, policy, layers):
        """Rebind the position planes; only capture traverses the Python layers."""
        runner.qsa_prefill_metadata.set_contiguous(start, rows)

        def execute(stream):
            token = VERIFY_CAPTURE.set(blocks)
            try:
                steps = layers(stream)
                try:
                    next(steps)
                except StopIteration as done:
                    return done.value
                raise RuntimeError('verification cannot yield between layers')
            finally:
                VERIFY_CAPTURE.reset(token)

        taps = runner.mixed_taps
        key = taps.replay_key if taps else None
        if key is not self.tap_key:
            # Captured destinations are owned by the draft, not the target.
            # Never reuse stale addresses or retain the previous draft itself.
            self.close()
            self.tap_key = key
        if taps and taps.captured:
            raise RuntimeError('uncommitted mixed taps before verification')
        before = self.replays
        result = self.run((), start, sparse, policy, execute)
        if taps and self.replays != before:
            taps.publish_replay(rows)
        for ix in runner.index_states:
            ix.count = start + rows
            if sparse:
                ix.pooled_count = ix.count // ix.compression_ratio
        return result

    def close(self):
        for key in list(self.entries):
            self.entries[key].close()
            del self.entries[key]
            del self.outputs[key]
        self.recorded_rows.clear()
        if self.context is not None:
            self.context.close()
            self.context = None
        if self.stream is not None:
            self.runtime.stream_destroy(self.stream)
            self.stream = None
