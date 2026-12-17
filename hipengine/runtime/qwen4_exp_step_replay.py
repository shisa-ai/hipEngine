"""Retained one-slot Qwen4 decode, from the first layer through logits.

Embeddings and packed metadata are published before replay. The captured
kernels only reference runner-owned allocations, never a request's host data.
"""
from __future__ import annotations

from hipengine.core.pm4.transport import (
    create_graph_submission, create_graph_submission_context, resolve_submission_transport_factory,
    select_submission_transport,
)


def create_step_replay(batch):
    """The discrete profile opts in only for fixed, single-slot bindings."""
    if batch.state_slots != 1 or batch.selection.ordered_c1_workspace is None:
        return None
    layers = (*batch.gdn_bindings.values(), *batch.qsa_bindings.values())
    if any(layer.attention_gr.inject is None or layer.ffn_gr.inject is None for layer in layers):
        return None
    transport = select_submission_transport(default_transport='pm4')
    if transport == 'hipgraph':
        return None
    resolve_submission_transport_factory(batch.backend, transport)
    return StepReplay(batch.runtime, batch.backend, transport)


def capture_mode(indices, position: int) -> bool | None:
    """Return dense (False), sparse (True), or segmented (None) for a step."""
    mode = None
    for ix in indices:
        if ix.cursor_host[0] != position:
            return None
        blocks, tail = divmod(position + 1, ix.compression_ratio)
        sparse = blocks > ix.block_budget
        if mode is not None and sparse != mode:
            return None
        # Import and the dense-to-sparse transition may require pooling many
        # blocks. The replay kernel can only publish the just-completed one.
        if sparse and (blocks > ix.complete_blocks or ix.pooled_count_host[0] != blocks - int(not tail)):
            return None
        mode = sparse
    return mode


class StepReplay:
    """One persistent transport context with one generation per attention mode."""

    def __init__(self, runtime, backend: str, transport: str):
        self.runtime = runtime
        self.options = dict(runtime=runtime, backend=backend, gfx_arch=backend.removeprefix('hip_'),
                            transport=transport)
        self.context = None
        self.stream = None
        self.entries = {}
        self.captures = self.replays = 0

    def run(self, indices, position, sparse, policy, execute):
        key = sparse, policy
        if key not in self.entries:
            if self.stream is None:
                self.stream = self.runtime.stream_create(nonblocking=True)
            if self.context is None:
                self.context = create_graph_submission_context(**self.options)
            graph = None
            try:
                self.runtime.stream_begin_capture(self.stream, 2)
                try:
                    for ix in indices:
                        ix.capture_step = True
                    execute(self.stream)
                finally:
                    for ix in indices:
                        ix.capture_step = False
                    graph = self.runtime.stream_end_capture(self.stream)
                submission = create_graph_submission(
                    **self.options, graph=graph, stream=self.stream, submission_context=self.context)
                self.entries[key] = submission
            finally:
                if graph:
                    self.runtime.graph_destroy(graph)
            # Capture advanced the host mirrors but did not execute any kernels.
            submission.launch(0)
            self.captures += 1
            return

        self.entries[key].launch(0)
        # Never retry an issued native step: the runner poisons the slot on
        # failure. Only successful replay needs an explicit host-side append.
        for ix in indices:
            ix.cursor_host[0] = position + 1
            if sparse:
                ix.reuse_attention_positions_after_append()
                ix.pooled_count_host[0] = (position + 1) // ix.compression_ratio
        self.replays += 1

    def close(self):
        for key in list(self.entries):
            self.entries[key].close()
            del self.entries[key]
        if self.context is not None:
            self.context.close()
            self.context = None
        if self.stream is not None:
            self.runtime.stream_destroy(self.stream)
            self.stream = None
