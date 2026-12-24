"""DFlash2 target-corrected cycle over the Qwen3.5 GGUF resident session.

The drafter fills its trained block in one forward, the target verifies a prefix
of it in one pass, and the accepted drafts plus the corrected token are
committed. Embedding lookup, LM head, target taps and draft K/V stay on device;
only the proposed and verified token ids cross to the host, plus the target
logits rows a ``control`` asks for.

``control`` supplies the request's token selection and finish rule. Drafts are
deterministic proposals: each verified row is selected exactly as autoregressive
decoding would select it, and the cycle continues while that selection equals
the draft. The emitted sequence therefore follows the target's own sampling law
and random stream for any processors or temperature.
"""
from __future__ import annotations

import time

import numpy as np

from hipengine.core.dtype import DType
from hipengine.core.memory import (
    DeviceBuffer,
    copy_device_to_host,
    copy_host_array_to_device,
    free,
    host_array_ptr,
    malloc,
)
from hipengine.runtime.gguf_embedding import launch_gguf_embedding
from hipengine.runtime.gguf_linear import (
    GGUF_ACTIVATION_BF16,
    GGUF_OUTPUT_F32,
    launch_gguf_linear,
)
from hipengine.runtime.gguf_native_spec_cycle import verify_qwen35_gguf_native_b2_target
from hipengine.runtime.qwen35_gguf_runner import DFlash2HiddenCaptureTargets

STAGES = ("draft", "verify", "commit", "append")

# Verify a draft only while the selector gives the whole prefix up to it at
# least this probability. Each extra target row costs 3-4 ms on gfx1151 against
# about 30 ms per delivered token, and the selector is overconfident at the low
# end (0.34 stated, 0.12 accepted). The optimum is flat from 0.2 to 0.35.
MIN_PREFIX_CONFIDENCE = 0.25


class RawArgmaxControl:
    """Plain greedy selection with a length-only finish rule."""

    def __init__(self, max_new_tokens: int) -> None:
        self.max_new_tokens = int(max_new_tokens)
        self.output_ids: list[int] = []

    needs_prefill_logits = False

    def select(self, top1: int, read_logits) -> int:
        self.output_ids.append(int(top1))
        return int(top1)

    @property
    def finished(self) -> bool:
        return len(self.output_ids) >= self.max_new_tokens


def _read_verify_logits(session, verified, row: int, runtime) -> np.ndarray:
    """Read one target logits row of the block that was just verified."""
    vocab = int(session.runner.vocab_size)
    logits = np.empty(vocab, dtype=np.float32)
    source = session._verify_logits_buf
    if source is None:
        raise RuntimeError("target verify published no logits")
    copy_device_to_host(
        host_array_ptr(logits), DeviceBuffer(int(source.ptr) + row * logits.nbytes, logits.nbytes),
        logits.nbytes, runtime=runtime)
    # The buffer is shared by every LM-head route, so prove it holds this block.
    if logits[int(verified.token_ids[row])] != logits.max():
        raise RuntimeError("target verify logits do not match the verified block")
    return logits


def _prefill_with_taps(session, native, prompt_ids, tap_layers, runtime, *,
                       return_logits: bool = False, start: int = 0, resume=None):
    """Prefill the target from ``start`` and feed the drafter its tap rows.

    ``resume`` is the prefix save at ``start``; the drafter's context already
    ends there.
    """
    hidden_size = int(session.runner.hidden_size)
    total = len(prompt_ids)
    window = int(native.sliding_window)
    first = max(start, total - window) if window > 0 else start
    rows = total - first
    nbytes = rows * hidden_size * DType.BF16.itemsize
    buffers = {}
    try:
        for layer in tap_layers:
            buffers[layer + 1] = malloc(nbytes, runtime=runtime)
        targets = DFlash2HiddenCaptureTargets(
            hidden_size=hidden_size, rows=rows, buffers=buffers, start_row=first)
        probe = session.prefill(
            prompt_ids, use_bulk=True, dflash2_capture=targets, return_logits=return_logits,
            **({"resume": resume.target} if resume is not None else {}))
        if not start:
            native.reset_context()
        if first > native.ctx_len:
            native.skip_to(first)  # drops the held rows, which the window has passed
        native.append_target_taps_device(
            [buffers[layer + 1].ptr for layer in tap_layers], rows,
            np.arange(first, total, dtype=np.int32), tap_dtype="bf16")
        runtime.device_synchronize()
        return probe
    finally:
        for buffer in buffers.values():
            free(buffer, runtime=runtime)


def _prefill_reusing_prefix(session, native, prompt_ids, tap_layers, runtime, prefix, *,
                            return_logits: bool):
    """Prefill only what the session does not hold; return the probe and reused count."""
    min_tail = int(session.runner.weights.config.ssm_conv_kernel)
    resume, cuts = prefix.begin(session, prompt_ids, min_tail=min_tail)
    reused = start = 0
    if resume is not None:
        reused = start = resume.position
        native.restore_window(resume.draft)
    # Until a segment completes, only the rows before it are known to be good.
    prefix.tokens = prefix.tokens[:start]
    for end in (*cuts, len(prompt_ids)):
        probe = _prefill_with_taps(
            session, native, prompt_ids[:end], tap_layers, runtime,
            return_logits=return_logits and end == len(prompt_ids), start=start, resume=resume)
        prefix.extend(prompt_ids[start:end])
        if end in cuts:
            prefix.save()
            start, resume = end, prefix.saves[-1]
    return probe, reused


def _confident_prefix(scores) -> int:
    """Count the leading drafts worth a target row; at least one.

    The selector's path takes the best score of every row, so the softmax of
    that best score is its confidence in the draft given the ones before it.
    """
    scores = np.asarray(scores, dtype=np.float64)
    confidence = 1.0 / np.exp(scores - scores.max(axis=1, keepdims=True)).sum(axis=1)
    return max(1, int((np.cumprod(confidence) >= MIN_PREFIX_CONFIDENCE).sum()))


def _propose(session, native, ids_buf, bonus: int, runtime) -> list[int]:
    """Draft the full trained block and return the selector's confident prefix."""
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
    path, scores = native.select(hidden, None, native.logits.ptr, np.asarray([bonus], np.int32))
    return [int(token) for token in path[:_confident_prefix(scores)]]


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
                       candidate_budget=None, control=None, prefix=None):
    """Yield ``None`` after prefill, then an update per committed group of tokens.

    ``candidate_budget`` caps the verified prefix, which also ends early where
    the selector loses confidence. The drafter always runs its trained block.
    ``prefix`` is the drafter's ``DFlash2PrefixCache``; without one every prompt is
    prefilled in full.
    """
    tap_layers = [int(layer) for layer in native.config.target_layer_ids]
    trained = int(native.block_size) - 1
    n_verify = trained if candidate_budget is None else min(trained, int(candidate_budget))
    if n_verify < 1:
        raise ValueError("DFlash2 candidate budget must be positive")
    if control is None:
        control = RawArgmaxControl(max_new_tokens)
    accepted = proposed = cycles = graph_cycles = logits_rows = 0
    reused = 0
    elapsed = 0.0
    stage_s = dict.fromkeys(STAGES, 0.0)

    def update(finished: bool) -> dict:
        count = len(control.output_ids)
        return {
            "output_ids": list(control.output_ids), "elapsed_s": elapsed, "finished": finished,
            "draft_forwards": cycles, "graph_verify_cycles": graph_cycles,
            "mean_acceptance": accepted / proposed if proposed else 0.0,
            "accepted_per_draft": accepted / cycles if cycles else 0.0,
            # The first token belongs to prefill, not to the timed cycles.
            "tokens_per_s": (count - 1) / elapsed if elapsed else 0.0,
            "finish_reason": "length",
            "diagnostics": {
                "accepted_draft_tokens": accepted,
                "proposed_draft_tokens": proposed,
                "target_logits_rows_read": logits_rows,
                **{f"{name}_s": value for name, value in stage_s.items()},
                **({} if prefix is None else {"prefix_cache": {
                    "enabled": True, "reused_tokens": reused, "saved_states": len(prefix.saves),
                    "saved_bytes": prefix.nbytes,
                }}),
            },
        }

    session.reset()
    if prefix is None:
        probe = _prefill_with_taps(
            session, native, prompt_ids, tap_layers, runtime,
            return_logits=control.needs_prefill_logits)
    else:
        probe, reused = _prefill_reusing_prefix(
            session, native, prompt_ids, tap_layers, runtime, prefix,
            return_logits=control.needs_prefill_logits)
    yield None  # Let the service handle cancellation after prefill.
    if max_new_tokens < 1:
        yield update(True)
        return
    root = control.select(
        int(probe.token_id), lambda: np.asarray(probe.logits, dtype=np.float32).reshape(-1))
    yield update(control.finished)
    ids_buf = malloc(int(native.block_size) * 8, runtime=runtime)
    try:
        while not control.finished:
            marks = [time.perf_counter()]
            drafts = _propose(session, native, ids_buf, root, runtime)[:n_verify]
            marks.append(time.perf_counter())
            start_pos, block_root = int(session.position), root
            verified = verify_qwen35_gguf_native_b2_target(
                session, [root] + drafts, bulk_attention_mode="native",
                capture_layer_output_hidden=tap_layers,
                capture_linear_state_rows=True, defer_linear_state_commit=True,
                fallback=True)
            graph_cycles += bool(session.last_native_spec_target_submitted)
            marks.append(time.perf_counter())

            def read_logits():
                nonlocal logits_rows
                logits_rows += 1
                return _read_verify_logits(session, verified, k, runtime)

            # Row k holds the target's decision after root + drafts[:k].
            k = 0
            while True:
                root = control.select(int(verified.token_ids[k]), read_logits)
                if control.finished or k >= len(drafts) or root != drafts[k]:
                    break
                k += 1
            session._commit_verify_linear_state_row(k, position=start_pos + k + 1)
            marks.append(time.perf_counter())
            # The last block's rows only matter to a later turn that resumes here.
            if prefix is not None or not control.finished:
                _append_verified_taps(native, verified, tap_layers, k + 1, runtime)
            if prefix is not None:
                prefix.extend([block_root, *drafts[:k]])
                if control.finished:
                    prefix.save()
            marks.append(time.perf_counter())
            for name, begin, end in zip(STAGES, marks, marks[1:]):
                stage_s[name] += end - begin
            elapsed += marks[-1] - marks[0]
            accepted += k
            proposed += len(drafts)
            cycles += 1
            yield update(control.finished)
    finally:
        free(ids_buf, runtime=runtime)
