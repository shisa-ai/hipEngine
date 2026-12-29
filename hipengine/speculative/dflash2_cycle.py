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

from collections.abc import Callable, Iterator
import contextlib
from dataclasses import dataclass
import time
from typing import Any

import numpy as np

from hipengine.core.dtype import DType
from hipengine.core.memory import (
    copy_host_array_to_device,
    free,
    malloc,
)
from hipengine.kvcache.prompt_reuse import PromptReuse
from hipengine.runtime.gguf_embedding import launch_gguf_embedding
from hipengine.runtime.gguf_linear import (
    GGUF_ACTIVATION_BF16,
    GGUF_OUTPUT_F32,
    launch_gguf_linear,
)
from hipengine.runtime.gguf_native_spec_cycle import verify_qwen35_gguf_native_b2_target
from hipengine.runtime.qwen35_gguf_runner import DFlash2HiddenCaptureTargets, _chunk_ranges
from hipengine.speculative.draft_policy import CopyDrafts
from hipengine.speculative.draft_vocab import DEFAULT_WINDOW, common_tokens

STAGES = ("draft", "verify", "commit", "append")

# Verify a draft only while the selector gives the whole prefix up to it at
# least this probability. Each extra target row costs 3-4 ms on gfx1151 against
# about 30 ms per delivered token, and the selector is overconfident at the low
# end (0.34 stated, 0.12 accepted). The optimum is flat from 0.2 to 0.35.
MIN_PREFIX_CONFIDENCE = 0.25

# The chance that one more copied token is right, after a match that is long enough to be copied unasked.
COPIED_CONFIDENCE = 0.97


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


def _window_start(native, end: int) -> int:
    """The first token that a draft after ``end`` tokens can see."""
    window = int(native.sliding_window)
    return max(0, end - window) if window > 0 else 0


def _prefill_with_taps(session, native, prompt_ids, tap_layers, runtime, *,
                       return_logits: bool = False, start: int = 0, first: int | None = None):
    """Prefill the target from ``start``, where it and the drafter stand, and feed the drafter its tap rows.

    The drafter gets the rows from ``first`` on, without it the last of its window. It gets none
    if the prompt ends before that.
    """
    hidden_size = int(session.runner.hidden_size)
    total = len(prompt_ids)
    if first is None:
        first = _window_start(native, total)
    if first >= total:
        probe = session.prefill(
            prompt_ids, use_bulk=True, return_logits=return_logits, **({"resume": start} if start else {}))
        if not start:
            native.reset_context()
        native.skip_to(total)
        return probe
    first = max(start, first)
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
            **({"resume": start} if start else {}))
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


def _read_prompt(session, native, prompt_ids, tap_layers, runtime, run, *, return_logits: bool,
                 chunk: int | None = None):
    """Prefill what ``run`` has not put back, and stop where it wants to store the state.

    Yields before each further chunk, so that other requests go on meanwhile, and returns the last result.
    ``chunk`` is how many tokens the target reads fastest at a time; without it, as many as its scratch holds.
    """
    at, total, probe = run.start, len(prompt_ids), None
    least = int(session.runner.weights.config.ssm_conv_kernel) if chunk else 1
    while at < total:
        end = at + run.take(at, total - at)
        first = _window_start(native, end)
        for start, stop in _chunk_ranges(end - at, max(least, chunk or total), min_chunk_size=least):
            if probe is not None:
                yield None
            probe = _prefill_with_taps(
                session, native, prompt_ids[:at + stop], tap_layers, runtime,
                return_logits=return_logits and at + stop == total, start=at + start, first=first)
        run.done(end)
        at = end
    return probe


@dataclass(frozen=True)
class Drafts:
    """Tokens to check after the root. ``likely[i]`` is the chance that all up to ``tokens[i]`` are right."""

    tokens: list[int]
    likely: tuple[float, ...]
    copied: bool = False

    def first(self, count: int) -> "Drafts":
        return Drafts(self.tokens[:count], self.likely[:count], self.copied)


def _likely_prefix(scores) -> tuple[float, ...]:
    """How likely each leading draft and all before it are right, for those worth a target row; at least one.

    The selector's path takes the best score of every row, so the softmax of
    that best score is its confidence in the draft given the ones before it.
    """
    scores = np.asarray(scores, dtype=np.float64)
    likely = np.cumprod(1.0 / np.exp(scores - scores.max(axis=1, keepdims=True)).sum(axis=1))
    return tuple(likely[:max(1, int((likely >= MIN_PREFIX_CONFIDENCE).sum()))].tolist())


def _propose(session, native, ids_buf, bonus: int, runtime, scored: int | None = None) -> Drafts:
    """Draft the full trained block and return the selector's confident prefix.

    ``scored`` leaves out all but that many first tokens of the vocabulary.
    """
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
        hidden, native.logits.ptr, block - 1, runtime=runtime, scored=scored
    ):
        scored = None
        launch_gguf_linear(
            runner.weights.root("lm_head"), hidden, native.logits.ptr, rows=block - 1,
            in_features=runner.hidden_size, out_features=runner.vocab_size,
            activation_dtype=GGUF_ACTIVATION_BF16, output_dtype=GGUF_OUTPUT_F32,
            runtime=runtime)
    path, scores = native.select(hidden, None, native.logits.ptr, np.asarray([bonus], np.int32), scored=scored)
    likely = _likely_prefix(scores)
    return Drafts([int(token) for token in path[:len(likely)]], likely)


def _append_verified_taps(native, verified, tap_layers, rows: int, runtime) -> None:
    positions = np.arange(native.ctx_len, native.ctx_len + rows, dtype=np.int32)
    device = verified.layer_output_hidden_device
    if device is not None:
        native.append_target_taps_device(
            [device[layer] for layer in tap_layers], rows, positions, tap_dtype=verified.layer_output_device_dtype)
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


class DFlash2Cycle:
    """One request behind its prompt: what it drafts, and what becomes of the target's verdict.

    ``step`` does a whole cycle. ``SharedChecks`` calls its parts for several requests, with one check for all.
    """

    def __init__(self, session, native, *, max_new_tokens, runtime, candidate_budget=None, control=None,
                 run=None, copies: CopyDrafts | None = None, prompt_ids) -> None:
        trained = int(native.block_size) - 1
        self.most = trained if candidate_budget is None else min(trained, int(candidate_budget))
        if self.most < 1:
            raise ValueError("DFlash2 candidate budget must be positive")
        self.session, self.native, self.runtime = session, native, runtime
        self.prompt_ids, self.max_new_tokens = prompt_ids, max_new_tokens
        self.control = RawArgmaxControl(max_new_tokens) if control is None else control
        self.run = PromptReuse(0).unread(prompt_ids) if run is None else run
        self.copies = copies
        self.tap_layers = [int(layer) for layer in native.config.target_layer_ids]
        self.root: int | None = None
        self.accepted = self.proposed = self.cycles = self.copy_cycles = self.draft_forwards = 0
        self.graph_cycles = self.shared_checks = self.logits_rows = 0
        self.elapsed = 0.0
        self.stage_s = dict.fromkeys(STAGES, 0.0)
        self._recent = [int(token) for token in prompt_ids[-DEFAULT_WINDOW:]]
        self._ids_buf = None

    @property
    def finished(self) -> bool:
        return self.control.finished

    def update(self, finished: bool) -> dict:
        count = len(self.control.output_ids)
        return {
            "output_ids": list(self.control.output_ids), "elapsed_s": self.elapsed, "finished": finished,
            "draft_forwards": self.draft_forwards, "graph_verify_cycles": self.graph_cycles,
            "mean_acceptance": self.accepted / self.proposed if self.proposed else 0.0,
            "accepted_per_draft": self.accepted / self.cycles if self.cycles else 0.0,
            "copy_cycles": self.copy_cycles,
            # The first token belongs to prefill, not to the timed cycles.
            "tokens_per_s": (count - 1) / self.elapsed if self.elapsed else 0.0,
            "finish_reason": "length",
            "diagnostics": {
                "accepted_draft_tokens": self.accepted,
                "proposed_draft_tokens": self.proposed,
                "target_logits_rows_read": self.logits_rows,
                "shared_target_checks": self.shared_checks,
                **{f"{name}_s": value for name, value in self.stage_s.items()},
                "prefix_cache": self.run.diagnostics(),
            },
        }

    def start(self, probe) -> dict:
        """Take the first token from the end of the prompt."""
        self.root = self.control.select(
            int(probe.token_id), lambda: np.asarray(probe.logits, dtype=np.float32).reshape(-1))
        return self.update(self.finished)

    def offer(self) -> Drafts:
        """What to check next. It changes nothing that a later offer depends on."""
        started = time.perf_counter()
        # The check itself adds one token.
        limit = min(self.most, self.max_new_tokens - len(self.control.output_ids) - 1)
        if limit < 1:
            return Drafts([], ())
        copied = () if self.copies is None else self.copies.propose(self.control.output_ids, limit, sure=True)
        if copied:
            drafts = Drafts(
                list(copied), tuple(COPIED_CONFIDENCE ** (i + 1) for i in range(len(copied))), copied=True)
        else:
            if self._ids_buf is None:
                self._ids_buf = malloc(int(self.native.block_size) * 8, runtime=self.runtime)
            self.draft_forwards += 1
            drafts = _propose(
                self.session, self.native, self._ids_buf, self.root, self.runtime,
                common_tokens([*self._recent, *self.control.output_ids], self.native.vocab_size)).first(limit)
        self.stage_s["draft"] += time.perf_counter() - started
        return drafts

    def step(self) -> dict:
        """Draft, check and commit for this request alone."""
        started = time.perf_counter()
        return self.check(self.offer(), started)

    def check(self, drafts: Drafts, started: float) -> dict:
        checking = time.perf_counter()
        session, position = self.session, int(self.session.position)
        verified = verify_qwen35_gguf_native_b2_target(
            session, [self.root] + drafts.tokens, bulk_attention_mode="native",
            capture_layer_output_hidden=self.tap_layers,
            capture_linear_state_rows=True, defer_linear_state_commit=True,
            fallback=True)
        self.graph_cycles += bool(session.last_native_spec_target_submitted)
        self.stage_s["verify"] += time.perf_counter() - checking
        return self.settle(
            drafts, verified, lambda row: session._commit_verify_linear_state_row(row, position=position + row + 1),
            started)

    def settle(self, drafts: Drafts, verified, commit: Callable[[int], Any], started: float) -> dict:
        """Take the tokens that the target confirms, and its own next one.

        ``commit(row)`` leaves the target behind that row of the check. ``started`` is when the cycle began.
        """

        def read_logits():
            self.logits_rows += 1
            if verified.logits is None:
                raise RuntimeError("target verify published no logits")
            return verified.logits.read(k, runtime=self.runtime)

        settling = time.perf_counter()
        control, tokens = self.control, drafts.tokens
        # Row k holds the target's decision after root + tokens[:k].
        k = 0
        while True:
            self.root = control.select(int(verified.token_ids[k]), read_logits)
            if control.finished or k >= len(tokens) or self.root != tokens[k]:
                break
            k += 1
        commit(k)
        appending = time.perf_counter()
        # The last block's rows only matter to a later turn that resumes here.
        if self.run.session is not None or not control.finished:
            _append_verified_taps(self.native, verified, self.tap_layers, k + 1, self.runtime)
        if control.finished:  # The last token has been selected, but the target has not read it.
            self.run.here([*self.prompt_ids, *control.output_ids][:int(self.session.position)])
        ended = time.perf_counter()
        self.stage_s["commit"] += appending - settling
        self.stage_s["append"] += ended - appending
        self.elapsed += ended - started
        if drafts.copied:
            self.copies.observe(k, len(tokens))
            self.copy_cycles += bool(tokens)
        self.accepted += k
        self.proposed += len(tokens)
        self.cycles += 1
        return self.update(control.finished)

    def close(self) -> None:
        if self._ids_buf is not None:
            buffer, self._ids_buf = self._ids_buf, None
            free(buffer, runtime=self.runtime)


def iter_dflash2_cycle(session, native, *, prompt_ids, max_new_tokens, runtime,
                       candidate_budget=None, control=None, run=None, copies: CopyDrafts | None = None,
                       chunk: int | None = None, checks: Any = None) -> Iterator[dict | None]:
    """Yield ``None`` for each part of the prompt, then an update per committed group of tokens.

    ``candidate_budget`` caps the verified prefix, which also ends early where
    the selector loses confidence. The drafter always runs its trained block.
    With ``copies``, text that repeats is copied up to the same cap. The drafter does
    not run for it: all it keeps are the target's rows of the accepted tokens.
    ``run`` is the ``PromptRun`` of this prompt, which put back what was stored of it.
    Without one the whole prompt is read, ``chunk`` tokens at a time.
    ``checks`` is the ``SharedChecks`` of the requests that use this target.
    """
    cycle = DFlash2Cycle(
        session, native, prompt_ids=prompt_ids, max_new_tokens=max_new_tokens, runtime=runtime,
        candidate_budget=candidate_budget, control=control, run=run, copies=copies)
    if not cycle.run.start:
        session.reset()
    probe = yield from _read_prompt(
        session, native, prompt_ids, cycle.tap_layers, runtime, cycle.run,
        return_logits=cycle.control.needs_prefill_logits, chunk=chunk)
    yield None  # Let the service handle cancellation after prefill.
    if max_new_tokens < 1:
        yield cycle.update(True)
        return
    first = cycle.start(probe)
    with contextlib.closing(cycle), (
            contextlib.nullcontext(cycle) if checks is None else checks.joined(cycle)) as member:
        yield first
        done = first["finished"]
        while not done:
            update = member.step()
            done = update["finished"]
            yield update
