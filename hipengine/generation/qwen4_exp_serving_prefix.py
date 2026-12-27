"""Prompt reuse for Flash-Next (Qwen4Exp): what the state of a request is, and where its prefill can stop.

``PromptReuse`` decides the rest. A request reads its prompt in a runner of its own, so every
row can be copied until the prompt has been read. Beside K/V rows, raw index keys and pooled
index blocks there is state of one position: the recurrent matrices, the convolution
histories, the residual, and the n-gram history of the PLE on the host. A drafting request
adds the rows of its draft and the hidden state that the draft reads next, or the window of DFlash2.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
import os
import time
from types import SimpleNamespace
from typing import Any

import numpy as np

from hipengine.generation.prefix_cohort import MIN_COHORT_PREFIX_TOKENS
from hipengine.generation.qwen4_exp_ar_batch import serving_reserve_bytes
from hipengine.kvcache.prefix_store import host_available_bytes
from hipengine.kvcache.prompt_parts import Answer, CopiedArrays, CopiedRows, HostValue, KVRows, StatePart, Stops
from hipengine.kvcache.prompt_reuse import STORED_PROMPT_BYTES, PromptReuse, PromptRun

PAGE_TOKENS = 256  # Of a K/V block. A shorter beginning saves nothing.
WIDE_ROWS = 512  # A narrower rest of a prompt switches to projections that are slower and round differently.
SPLIT_CYCLE = 12  # The row-split recurrence cycles through three windows of four tokens.
HOST_BYTES = 8 << 30
_LIMIT_ENV = "HIPENGINE_GGUF_PREFIX_RETAINED_STATE_BYTES"
_HOST_ENV = "HIPENGINE_PREFIX_HOST_PARK_BYTES"


def _bytes_from(name: str) -> int | None:
    raw = os.environ.get(name)
    if raw in (None, ""):
        return None
    value = int(raw)
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


def _host_limit() -> int:
    """Memory for prompts that the device has no room for: a quarter of what is available, up to 8 GiB."""

    limit = _bytes_from(_HOST_ENV)
    return min(HOST_BYTES, (host_available_bytes() or 0) // 4) if limit is None else limit


def _rows(attention: Any, index: Any) -> list[KVRows]:
    """The append-only arrays of one layer, or none if they are not contiguous or the index is too short."""

    blocks = np.asarray(attention.block_host)
    rows, ratio, capacity = blocks.size * int(attention.block_size), int(index.compression_ratio), int(index.capacity)
    if not np.array_equal(blocks, np.arange(blocks.size)) or capacity < int(attention.max_positions) or capacity < ratio:
        return []
    pooled = capacity // ratio
    return [
        *(KVRows(int(cache.ptr), int(cache.nbytes) // rows, rows) for cache in (attention.key_cache, attention.value_cache)),
        KVRows(int(index.raw_keys.ptr), int(index.raw_keys.nbytes) // rows, rows),
        KVRows(int(index.pooled_keys.ptr), int(index.pooled_keys.nbytes) // pooled, pooled, tokens=ratio),
    ]


class FlashNextStops(Stops):
    """A prompt can go on, and a call can stop early, where enough of the prompt is left for a wide step."""

    least = PAGE_TOKENS

    def __init__(self, runner: Any):
        self.call = max(1, int(runner.prefill_chunk_size))

    def resumes(self, at: int, prompt_tokens: int, whole: bool) -> bool:
        return whole or prompt_tokens - at >= WIDE_ROWS

    def split(self, start: int, limit: int, end: int) -> int:
        limit = min(limit, end - WIDE_ROWS)
        return max(start, limit - (limit - start) % SPLIT_CYCLE)


class FlashNextPrompt:
    """The state of one request that reads its prompt."""

    stays = False  # The runner goes back to the pool.
    held_tokens = (np.zeros(0, np.int64), None)

    def __init__(self, runner: Any, prompt_tokens: int, row: Any = None):
        self.runner, self.row, self.prompt_tokens = runner, row, prompt_tokens
        self.draft = None if row is None else row.draft
        self.runtime, self.stops = runner.runtime, FlashNextStops(runner)
        self.prefill_rows = min(PAGE_TOKENS, self.stops.call)
        self._ngrams: Any = {}
        self._begun = False

    def kv_rows(self) -> Sequence[KVRows]:
        layers = [_rows(*pair) for pair in zip(getattr(self.runner, "attention_states", ()),
                                               getattr(self.runner, "index_states", ()), strict=True)]
        return [rows for layer in layers for rows in layer] if all(layers) else ()

    def other_state(self) -> Sequence[StatePart]:
        buffers = self.runner.state.owned_buffers
        parts = [CopiedArrays(self.runtime, "recurrent", lambda end: [(b.ptr, b.nbytes) for b in buffers.values()]),
                 HostValue("ngrams", lambda: dict(self.runner.ple_hash_states), self._put_ngrams)]
        window = getattr(self.draft, "window_rows", None)
        if window is not None:  # DFlash2 reads the target's layers, and nothing on the host.
            parts.append(CopiedArrays(self.runtime, "draft window", window, late=True))
        elif self.draft is not None:
            parts += [CopiedRows(self.runtime, _rows(self.draft.attention, self.draft.index), self.prefill_rows,
                                 "draft rows", late=True),
                      HostValue("draft hidden", self._hidden, self._put_hidden, late=True)]
        return parts

    def _put_ngrams(self, value: Any) -> None:
        self._ngrams = value

    def _hidden(self) -> np.ndarray | None:
        hidden = self.row.previous_hidden
        return None if hidden is None else np.array(hidden, dtype=np.float32)

    def _put_hidden(self, value: np.ndarray | None) -> None:
        """The target's hidden row of the last token that was read. Nobody has that if it was read without drafts."""

        self.row.previous_hidden = np.zeros(self.draft.config.residual_width, np.float32) if value is None else value.copy()

    def resume(self, tokens: Sequence[int], tags: Any) -> None:
        at = len(tokens)
        if at:
            self.runner.adopt_prefix_cursor(at, self._ngrams)
            if self.draft is not None:
                self.draft.adopt_prefix_position(at)
        elif self._begun:  # A restore failed. A reset clears K/V below the cursor only, so put it behind all it wrote.
            self.runner.adopt_prefix_cursor(self.prompt_tokens, {})
            self.runner.reset()
            if self.draft is not None:
                self.draft.reset()
                self.row.previous_hidden = None
        self._begun = True


class Qwen4ExpServingPrefix:
    """The serving runner's calls to ``PromptReuse``, and its reports."""

    def _init_prefix(self) -> None:
        limit = _bytes_from(_LIMIT_ENV)
        self._spare_bytes: int | None = None
        available = self._device_room if limit is None else lambda: limit
        self._prompts = PromptReuse(int(self.generator.runner.max_sequence_length), host_limit=_host_limit(),
                                    limit=STORED_PROMPT_BYTES if limit is None else limit, available=available,
                                    save_to_host=True)
        self._prompts.mode = "off"  # Until the engine loop says otherwise.
        self._storing = False
        reclaimers = getattr(self.generator.runner.runtime, "reclaimers", None)
        if reclaimers is not None:
            reclaimers.append(self._reclaim_prefix)
        self._prefix_reasons: dict[str, int] = {}
        self._prefix_counts = {"hits": 0, "reused_tokens": 0, "restore_bytes": 0, "host_restores": 0,
                               "exact_retries": 0, "exact_logit_retries": 0}

    def _device_room(self) -> int:
        """Device memory for more stored prompts: what no buffer of a running request will need."""

        runner = self.generator.runner
        free = int(runner.runtime.mem_get_info()[0])
        if self._spare_bytes is None:  # The first request is about to start.
            admitted = getattr(self.generator, "context_admission", None) is not None
            self._spare_bytes = free - (serving_reserve_bytes(self.generator) if admitted else free // 2)
        return min(self._spare_bytes - self._prompts.nbytes, free)

    def configure_engine_loop(self, config: Any) -> None:
        self._prompts.configure(config)

    def _close_prefix(self) -> None:
        reclaimers = getattr(self.generator.runner.runtime, "reclaimers", ())
        if self._reclaim_prefix in reclaimers:
            reclaimers.remove(self._reclaim_prefix)
        self._prompts.close()

    def _reclaim_prefix(self) -> bool:
        """Generation needs memory: drop a stored prompt. A prompt that is being stored gets none this way."""

        return not self._storing and self._prompts.give_way()

    # -- admission --------------------------------------------------------

    def _restore_prefix(self, row, request):
        """Put back what is stored of the prompt. Returns the request, moved past that, or None if it starts cold."""

        length, started = len(row.prompt_ids), time.perf_counter()
        exact = row.draft is None and not getattr(row, "mtp_budget", 0)
        run = row.prompt_run = self._prompts.begin(
            FlashNextPrompt(row.runner, length, row), row.prompt_ids, shared=int(getattr(row, "cohort_prefix_target", 0)),
            repeat=(lambda answer: answer.logits is not None or not row.controlled) if exact else None)
        now = time.perf_counter()
        row.prefix_reused_tokens = row.prefill_tokens_seen = run.start
        if not run.start:
            reason = self._prefix_reason(row)
            self._prefix_reasons[reason] = self._prefix_reasons.get(reason, 0) + 1
            return None
        row.prefix_restore_ms = (now - started) * 1e3
        counts = self._prefix_counts
        for name, count in (("hits", 1), ("reused_tokens", run.start), ("restore_bytes", run.copied),
                            ("host_restores", run.hosted), ("exact_retries", run.answer is not None),
                            ("exact_logit_retries", run.answer is not None and run.answer.logits is not None)):
            counts[name] += int(count)
        if run.answer is not None:
            token, logits = run.answer
            # Nobody sampled this token on the device, so the next step has to upload it.
            row.next_result = SimpleNamespace(token_id=token, logits=None if logits is None else logits.copy(),
                                              hidden_seeds=None, native_sample=None, stored=True)
            row.prefill_started_at = row.prefill_completed_at = now
            run.close()
            self._import_ar_batch(row)
        return replace(request, next_prompt_index=run.start)

    def _holds_prefix(self, row, tokens: int) -> bool:
        """Whether ``row``, which does not draft, could go on from a stored beginning of at least ``tokens``."""

        return tokens >= MIN_COHORT_PREFIX_TOKENS and self._prompts.holds(
            FlashNextPrompt(self.generator.runner, len(row.prompt_ids)), row.prompt_ids, tokens)

    # -- prefill ----------------------------------------------------------

    def _capture_prefix(self, row, result=None) -> None:
        """The prefill has completed a call. ``result`` is that of the last one."""

        run, depth = row.prompt_run, int(row.prefill_tokens_seen)
        if run is None:
            return
        answer = None
        if depth == len(row.prompt_ids) and row.draft is None:
            token, logits = getattr(result, "token_id", None), getattr(result, "logits", None)
            if logits is not None:
                logits = np.array(logits, dtype=np.float32)
                token = int(np.argmax(logits)) if token is None else token
            answer = None if token is None else Answer(int(token), logits)
        self._storing = True
        try:
            run.done(depth, answer)
        finally:
            self._storing = False
        if depth == len(row.prompt_ids):
            run.close()

    def _release_prefix(self, row) -> None:
        if row.prompt_run is not None:
            row.prompt_run.close()

    # -- telemetry --------------------------------------------------------

    def _prefix_reason(self, row) -> str | None:
        """Why a prompt was read from its beginning."""

        run: PromptRun | None = row.prompt_run
        if run is not None and run.start:
            return None
        if self._prompts.mode == "off" or run is None:
            return "cache_off"
        if run.missed == "miss" and run.prompt_tokens <= PAGE_TOKENS:
            return "prompt_too_short"
        return {"miss": "no_cached_prefix"}.get(run.missed, run.missed)

    def _prefix_request_telemetry(self, row) -> dict[str, Any]:
        run: PromptRun | None = row.prompt_run
        reused, prompts = 0 if run is None else run.start, self._prompts
        answer = None if run is None else run.answer
        return {
            "mode": prompts.mode,
            "block_size_tokens": PAGE_TOKENS,
            "reuse_scope": "prompt_prefix",
            "eligible": run is not None and run.session is not None,
            "lookup": run is not None and run.session is not None,
            "hit": bool(reused),
            "source": None if not reused else "host_parked" if run.hosted else "checkpoint",
            "matched_tokens": 0 if run is None else max(run.matched, reused),
            "reused_tokens": reused,
            "avoided_prefill_tokens": reused,
            "executed_prefill_tokens": len(row.prompt_ids) - reused,
            "state_clone_bytes": run.copied if reused else 0,
            "restore_ms": round(float(row.prefix_restore_ms), 3),
            "captures": 0 if run is None else run.saves,
            "exact_retry": answer is not None,
            "exact_logits": answer is not None and answer.logits is not None,
            "fallback_reason": self._prefix_reason(row),
            "cache_resident_entries": len(prompts),
            "cache_resident_bytes": prompts.nbytes,
        }

    def prefix_cache_observability(self) -> dict[str, Any]:
        prompts = self._prompts
        counts = prompts.counts
        return {
            "mode": prompts.mode,
            "block_size_tokens": PAGE_TOKENS,
            "snapshot_entries": len(prompts),
            "snapshot_limit": prompts.most,
            "retained_snapshot_entries": len(prompts),
            "snapshot_bytes": prompts.nbytes,
            "retained_kv_pages": 0,
            "retained_kv_bytes": 0,
            "resident_bytes": prompts.nbytes,
            "resident_limit_bytes": prompts.budget,
            "host_bytes": counts.get("host_bytes", 0),
            "host_limit_bytes": prompts.host_limit,
            "host_parks": counts.get("host_moves", 0),
            "host_restores": self._prefix_counts["host_restores"],
            "stats": {"lookups": counts["hits"] + counts["misses"], "captures": counts["saves"],
                      "evictions": counts["evictions"], **self._prefix_counts,
                      "fallback_reasons": dict(self._prefix_reasons)},
        }

    def observability_snapshot(self) -> dict[str, Any]:
        return {"prefix_cache": self.prefix_cache_observability()}
