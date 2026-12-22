"""DFlash2 target-corrected greedy cycle over the Qwen3.5 GGUF resident session.

The drafter fills its trained block in one forward, the target verifies a prefix
of it in one pass, and the accepted drafts plus the corrected token are
committed. Embedding lookup, LM head, target taps and draft K/V stay on device;
only the proposed and verified token ids cross to the host.
"""
from __future__ import annotations

import time

import numpy as np

from hipengine.core.dtype import DType
from hipengine.core.memory import copy_host_array_to_device, free, malloc
from hipengine.runtime.gguf_embedding import launch_gguf_embedding
from hipengine.runtime.gguf_linear import (
    GGUF_ACTIVATION_BF16,
    GGUF_OUTPUT_F32,
    launch_gguf_linear,
)
from hipengine.runtime.gguf_native_spec_cycle import verify_qwen35_gguf_native_b2_target
from hipengine.runtime.qwen35_gguf_runner import DFlash2HiddenCaptureTargets

STAGES = ("draft", "verify", "commit", "append")


def _prefill_with_taps(session, native, prompt_ids, tap_layers, runtime) -> int:
    """Prefill the target and seed the drafter from the prompt's tap rows."""
    hidden_size = int(session.runner.hidden_size)
    total = len(prompt_ids)
    window = int(native.sliding_window)
    start = max(0, total - window) if window > 0 else 0
    rows = total - start
    nbytes = rows * hidden_size * DType.BF16.itemsize
    buffers = {}
    try:
        for layer in tap_layers:
            buffers[layer + 1] = malloc(nbytes, runtime=runtime)
        targets = DFlash2HiddenCaptureTargets(
            hidden_size=hidden_size, rows=rows, buffers=buffers, start_row=start)
        probe = session.prefill(
            prompt_ids, use_bulk=True, dflash2_capture=targets, return_logits=False)
        native.reset_context()
        native.skip_to(start)
        native.append_target_taps_device(
            [buffers[layer + 1].ptr for layer in tap_layers], rows,
            np.arange(start, total, dtype=np.int32), tap_dtype="bf16")
        runtime.device_synchronize()
        return int(probe.token_id)
    finally:
        for buffer in buffers.values():
            free(buffer, runtime=runtime)


def _propose(session, native, ids_buf, bonus: int, runtime) -> list[int]:
    """Draft the full trained block and return the selector's path."""
    runner = session.runner
    block = native.block_size
    tokens = np.full(block, native.config.mask_token_id, dtype=np.int64)
    tokens[0] = bonus
    copy_host_array_to_device(ids_buf, tokens, tokens.nbytes, runtime=runtime)
    launch_gguf_embedding(
        session._device_token_embedding_weight(reason="dflash2_draft_block"),
        ids_buf.ptr, native.block_hidden_a.ptr,
        rows=block, hidden_size=runner.hidden_size, vocab_size=runner.vocab_size,
        runtime=runtime)
    hidden = native.forward_device(
        np.arange(native.ctx_len + block, dtype=np.int32))
    if not session._verify_lm_head_rowtile_chunked(
        hidden, native.logits.ptr, block - 1, runtime=runtime
    ):
        launch_gguf_linear(
            runner.weights.root("lm_head"), hidden, native.logits.ptr, rows=block - 1,
            in_features=runner.hidden_size, out_features=runner.vocab_size,
            activation_dtype=GGUF_ACTIVATION_BF16, output_dtype=GGUF_OUTPUT_F32,
            runtime=runtime)
    path, _ = native.select(hidden, None, native.logits.ptr, np.asarray([bonus], np.int32))
    return [int(token) for token in path]


def _append_verified_taps(native, verified, tap_layers, rows: int, runtime) -> None:
    positions = np.arange(native.ctx_len, native.ctx_len + rows, dtype=np.int32)
    device = verified.layer_output_hidden_device
    if device is not None:
        native.append_target_taps_device(
            [device[layer] for layer in tap_layers], rows, positions, tap_dtype="fp32")
        return
    # The eager verifier publishes host rows; upload them to the same projection.
    buffers = []
    try:
        for layer in tap_layers:
            tap = np.ascontiguousarray(
                verified.layer_output_hidden[layer][:rows], dtype=np.float32)
            buffers.append(malloc(tap.nbytes, runtime=runtime))
            copy_host_array_to_device(buffers[-1], tap, tap.nbytes, runtime=runtime)
        native.append_target_taps_device(
            [buffer.ptr for buffer in buffers], rows, positions, tap_dtype="fp32")
        runtime.device_synchronize()
    finally:
        for buffer in buffers:
            free(buffer, runtime=runtime)


def run_dflash2_cycle(*args, **kwargs) -> dict:
    """Consume the same bounded steps used by serving."""
    result = None
    for update in iter_dflash2_cycle(*args, **kwargs):
        if update is not None:
            result = update
    return result


def iter_dflash2_cycle(session, native, *, prompt_ids, max_new_tokens, runtime,
                       candidate_budget=None):
    """Yield ``None`` after prefill, then one update per verified block.

    ``candidate_budget`` truncates the verified prefix. The drafter always runs
    its trained block geometry.
    """
    tap_layers = [int(layer) for layer in native.config.target_layer_ids]
    trained = int(native.block_size) - 1
    n_verify = trained if candidate_budget is None else min(trained, int(candidate_budget))
    if n_verify < 1:
        raise ValueError("DFlash2 candidate budget must be positive")
    session.reset()
    bonus = _prefill_with_taps(session, native, prompt_ids, tap_layers, runtime)
    yield None  # Let the service handle cancellation after prefill.
    output_ids: list[int] = []
    accepted = cycles = graph_cycles = 0
    elapsed = 0.0
    stage_s = dict.fromkeys(STAGES, 0.0)

    def update(finished: bool) -> dict:
        return {
            "output_ids": list(output_ids), "elapsed_s": elapsed, "finished": finished,
            "draft_forwards": cycles, "graph_verify_cycles": graph_cycles,
            "mean_acceptance": accepted / (cycles * n_verify) if cycles else 0.0,
            "accepted_per_draft": accepted / cycles if cycles else 0.0,
            "tokens_per_s": len(output_ids) / elapsed if elapsed else 0.0,
            "finish_reason": "length",
            "diagnostics": {
                "accepted_draft_tokens": accepted,
                "proposed_draft_tokens": cycles * n_verify,
                **{f"{name}_s": value for name, value in stage_s.items()},
            },
        }

    ids_buf = malloc(int(native.block_size) * 8, runtime=runtime)
    try:
        while len(output_ids) < max_new_tokens:
            marks = [time.perf_counter()]
            drafts = _propose(session, native, ids_buf, bonus, runtime)[:n_verify]
            marks.append(time.perf_counter())
            start_pos = int(session.position)
            verified = verify_qwen35_gguf_native_b2_target(
                session, [bonus] + drafts, bulk_attention_mode="native",
                capture_layer_output_hidden=tap_layers,
                capture_linear_state_rows=True, defer_linear_state_commit=True,
                fallback=True)
            graph_cycles += bool(session.last_native_spec_target_submitted)
            marks.append(time.perf_counter())
            remaining = max_new_tokens - len(output_ids)
            k = 0
            while k < n_verify and k + 1 < remaining and int(verified.token_ids[k]) == drafts[k]:
                k += 1
            session._commit_verify_linear_state_row(k, position=start_pos + k + 1)
            marks.append(time.perf_counter())
            output_ids += [bonus] + drafts[:k]
            bonus = int(verified.token_ids[k])
            finished = len(output_ids) >= max_new_tokens
            if not finished:
                _append_verified_taps(native, verified, tap_layers, k + 1, runtime)
            marks.append(time.perf_counter())
            for name, begin, end in zip(STAGES, marks, marks[1:]):
                stage_s[name] += end - begin
            elapsed += marks[-1] - marks[0]
            accepted += k
            cycles += 1
            if not finished:
                yield update(False)
        yield update(True)
    finally:
        free(ids_buf, runtime=runtime)
