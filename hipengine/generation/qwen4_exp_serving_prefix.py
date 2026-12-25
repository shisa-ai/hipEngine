"""Prompt-prefix reuse for the Flash-Next resident serving runner.

Admission looks up the deepest cached checkpoint that is a strict prefix of the
new prompt, writes it into the request's freshly reset staging runner (and MTP
draft), and advances the scheduler's prompt cursor past the reused tokens. Only
the suffix is prefilled. Each request then checkpoints its own prompt end and a
few earlier prefill boundaries for the requests after it. See
``hipengine/runtime/qwen4_exp_prefix_cache.py`` for what a checkpoint holds.
"""

from __future__ import annotations

from dataclasses import replace
import time
from types import SimpleNamespace
from typing import Any

import numpy as np

from hipengine.core.hip import is_device_fault
from hipengine.kvcache import resolve_prefix_cache_mode
from hipengine.generation.prefix_cohort import MIN_COHORT_PREFIX_TOKENS
from hipengine.runtime.qwen4_exp_prefix_cache import (
    MIN_BRANCH_SUFFIX_TOKENS,
    MIN_CAPTURE_SPACING_TOKENS,
    MIN_PREFIX_TOKENS,
    ROOT_PREFIX_TOKENS,
    ParkedPrefixSnapshot,
    PrefixCacheUnsupported,
    PrefixChain,
    Qwen4ExpPrefixCache,
    capture_targets,
)


class Qwen4ExpServingPrefix:
    """Mixin over the resident runner's row table and staging runners."""

    def _init_prefix(self) -> None:
        self._prefix_mode = "off"
        self._prefix: Qwen4ExpPrefixCache | None = None
        self._prefix_unsupported: str | None = None

    def configure_engine_loop(self, config: Any) -> None:
        mode = resolve_prefix_cache_mode(getattr(config, "prefix_cache", "off"))
        if mode == self._prefix_mode:
            return
        if self._rows:
            raise RuntimeError("cannot change the Flash-Next prefix cache while requests are active")
        self._close_prefix()
        self._prefix_mode = mode
        if mode == "radix":
            self._prefix = Qwen4ExpPrefixCache(self.generator.runner.runtime)

    def _close_prefix(self) -> None:
        cache, self._prefix = self._prefix, None
        if cache is not None:
            for row in self._rows.values():
                chain = getattr(row, "prefix_chain", None)
                if chain is not None:
                    cache.release_chain(chain)
            cache.close()

    # -- admission --------------------------------------------------------

    def _restore_prefix(self, row, request):
        """Restore the best checkpoint into ``row``; return the moved request."""

        cache = self._prefix
        row.prefix_chain = PrefixChain()
        row.prefix_source = None
        row.prefix_exact_retry = False
        row.prefix_exact_logits = False
        if cache is None:
            row.prefix_reason = "cache_off"
            return None
        row.prefix_eligible = self._prefix_unsupported is None
        if not row.prefix_eligible:
            row.prefix_reason = self._prefix_unsupported
            return None
        length = len(row.prompt_ids)
        chunk = max(1, int(self.generator.runner.prefill_chunk_size))
        # Restore on the same boundaries a cold prefill would use. Otherwise
        # an earlier turn can strand a short suffix on the scalar route.
        plan_grid = getattr(row.runner, "prefill_chunk_grid", None)
        grid = plan_grid(length) if callable(plan_grid) else None
        restored = 0
        cohort_target = int(getattr(row, "cohort_prefix_target", 0))
        cohort_short_ok = (
            cohort_target >= MIN_COHORT_PREFIX_TOKENS
            and length > cohort_target
        )
        if length <= MIN_PREFIX_TOKENS and not cohort_short_ok:
            row.prefix_reason = "prompt_too_short"
        else:
            started = time.perf_counter()
            exact_eligible = (
                row.draft is None
                and not bool(getattr(row, "mtp_budget", 0))
            )
            lookup = cache.lookup(
                row.prompt_ids,
                need_draft=row.draft is not None,
                chunk_grid=grid,
                allow_exact=exact_eligible,
                need_logits=bool(row.controlled),
            )
            row.prefix_lookup = True
            row.prefix_matched_tokens = int(lookup.matched_tokens)
            snapshot = lookup.snapshot
            if snapshot is None:
                row.prefix_reason = lookup.reason
            elif snapshot.depth < MIN_PREFIX_TOKENS and not (
                snapshot.kind == "cohort"
                and snapshot.depth >= MIN_COHORT_PREFIX_TOKENS
            ):
                row.prefix_reason = "cached_prefix_too_short"
            else:
                source = (
                    "host_parked"
                    if isinstance(snapshot, ParkedPrefixSnapshot)
                    else "checkpoint"
                )
                try:
                    chain, copied = cache.restore(snapshot, row.runner, row.draft)
                except PrefixCacheUnsupported as error:
                    self._prefix_unsupported = f"unsupported_layout: {error}"
                    row.prefix_reason = self._prefix_unsupported
                    self._reset_after_failed_restore(row, snapshot.depth)
                except Exception as error:  # a failed copy leaves partial state
                    if is_device_fault(error):
                        raise
                    row.prefix_reason = f"restore_failed: {type(error).__name__}"
                    self._reset_after_failed_restore(row, snapshot.depth)
                else:
                    row.prefix_chain = chain
                    row.prefix_source = source
                    restored = snapshot.depth
                    row.prefix_restore_bytes = int(copied)
                    if row.draft is not None:
                        row.previous_hidden = np.array(snapshot.previous_hidden, copy=True)
                    row.prefill_tokens_seen = restored
                    row.prefix_reason = None
                    if lookup.exact:
                        logits = (
                            None if snapshot.logits is None
                            else np.array(snapshot.logits, dtype=np.float32, copy=True)
                        )
                        token_id = snapshot.token_id
                        if token_id is None and logits is not None:
                            token_id = int(np.argmax(logits))
                        if token_id is not None:
                            row.prefix_exact_retry = True
                            row.prefix_exact_logits = logits is not None
                            row.next_result = SimpleNamespace(
                                token_id=int(token_id), logits=logits,
                                hidden_seeds=None, native_sample=None,
                            )
                            row.prefill_tokens_seen = length
                            now = time.perf_counter()
                            row.prefill_started_at = now
                            row.prefill_completed_at = now
                            row.prefix_reused_tokens = length
                            row.prefix_last_capture = length
                            row.prefix_targets = []
                            row.prefix_restore_ms = (now - started) * 1e3
                            cache.note_exact_retry(used_logits=logits is not None)
                            self._import_ar_batch(row)
                            return replace(request, next_prompt_index=length)
            row.prefix_restore_ms = (time.perf_counter() - started) * 1e3
            if row.prefix_reason is not None:
                cache.note_fallback(row.prefix_reason.split(":", 1)[0])
        row.prefix_reused_tokens = restored
        row.prefix_last_capture = restored
        targets = []
        for target in capture_targets(length, chunk):
            if target == ROOT_PREFIX_TOKENS:
                if target > restored:
                    targets.append((target, length - 1, "root"))
            elif target > restored + MIN_CAPTURE_SPACING_TOKENS // 2:
                targets.append((target, length - 1, "grid"))
        if (
            cohort_target >= MIN_COHORT_PREFIX_TOKENS
            and cohort_target < length
            and cohort_target > restored
        ):
            targets.append((cohort_target, cohort_target, "cohort"))
        matched = int(getattr(row, "prefix_matched_tokens", 0))
        if grid is not None:
            if grid[1] > restored:
                targets.append((grid[1], grid[1], "grid"))
        elif restored + MIN_CAPTURE_SPACING_TOKENS <= matched < length:
            # A new branch off cached history: checkpoint near the divergence so
            # the next branch from the same point restores there.
            targets.append((max(restored + 1, matched - chunk + 1), matched, "divergence"))
        row.prefix_targets = sorted(targets)
        if restored:
            return replace(request, next_prompt_index=restored)
        return None

    def _reset_after_failed_restore(self, row, depth: int) -> None:
        # The bounded K/V reset clears below the cursor only, so point it past
        # every row the partial restore may have written first.
        row.runner.adopt_prefix_cursor(depth, {})
        row.runner.reset()
        if row.draft is not None:
            row.draft.reset()
        row.previous_hidden = None
        row.prefill_tokens_seen = 0

    # -- prefill ----------------------------------------------------------

    @staticmethod
    def _prefix_chunk_length(row, length: int) -> int:
        """Stop at a known branch point rather than checkpointing past it."""
        start = row.prefill_tokens_seen
        for earliest, depth, kind in row.prefix_targets:
            if kind == "cohort":
                if start < depth < start + length:
                    return depth - start
                continue
            if kind != "divergence" or not start < depth < start + length:
                continue
            # The row-split recurrence cycles through three four-token windows.
            # Restarting mid-cycle changes FP32 rounding, which can change
            # expert selection. Preserve the phase relative to this append.
            cycle = 3 * 4
            # A narrow suffix switches projection arithmetic and was slower
            # than a wide tail on short edits. Replay some shared rows instead.
            limit = min(depth, start + length - MIN_BRANCH_SUFFIX_TOKENS)
            split = limit - (limit - start) % cycle
            if (split >= earliest and split > start
                    and split - row.prefix_last_capture >= MIN_CAPTURE_SPACING_TOKENS):
                return split - start
        return length

    def _capture_prefix(self, row, result=None) -> None:
        """Checkpoint a completed prefill boundary when it is worth keeping."""

        cache = self._prefix
        if cache is None or row.runner is None or not row.prefix_eligible:
            return
        depth = int(row.prefill_tokens_seen)
        final = depth == len(row.prompt_ids)
        kind = None
        if final:
            kind = "prompt_end"
        else:
            due = [target for target in row.prefix_targets if target[0] <= depth]
            row.prefix_targets = [target for target in row.prefix_targets if target[0] > depth]
            hits = [target for target in due if depth <= target[1]]
            if hits and (
                hits[-1][2] in ("cohort", "root")
                or depth - row.prefix_last_capture >= MIN_CAPTURE_SPACING_TOKENS
            ):
                kind = hits[-1][2]
        if kind is None or depth <= row.prefix_last_capture:
            return
        if depth < MIN_PREFIX_TOKENS and not (
            kind == "cohort" and depth >= MIN_COHORT_PREFIX_TOKENS
        ):
            return
        draft = row.draft if row.draft is not None and row.previous_hidden is not None else None
        logits = None
        token_id = None
        if kind == "prompt_end" and result is not None and draft is None:
            logits = getattr(result, "logits", None)
            token_id = getattr(result, "token_id", None)
        try:
            chain, snapshot, _ = cache.capture(
                row.prompt_ids[:depth], row.runner, draft,
                chain=row.prefix_chain, previous_hidden=row.previous_hidden, kind=kind,
                logits=logits, token_id=token_id, shared=(kind == "cohort"),
            )
        except PrefixCacheUnsupported as error:
            self._prefix_unsupported = f"unsupported_layout: {error}"
            row.prefix_eligible = False
            return
        row.prefix_chain = chain
        if snapshot is not None:
            row.prefix_captures += 1
            row.prefix_last_capture = depth

    def _release_prefix(self, row) -> None:
        chain = getattr(row, "prefix_chain", None)
        if chain is not None and self._prefix is not None:
            self._prefix.release_chain(chain)
        row.prefix_chain = None

    # -- telemetry --------------------------------------------------------

    def _prefix_request_telemetry(self, row) -> dict[str, Any]:
        cache = self._prefix
        reused = int(row.prefix_reused_tokens)
        reason = row.prefix_reason
        if reason is None and cache is None:
            reason = "cache_off"
        return {
            "mode": self._prefix_mode,
            "block_size_tokens": 256,
            "reuse_scope": "prompt_prefix",
            "eligible": bool(row.prefix_eligible),
            "lookup": bool(row.prefix_lookup),
            "hit": bool(reused),
            "source": getattr(row, "prefix_source", None) if reused else None,
            "matched_tokens": int(row.prefix_matched_tokens),
            "reused_tokens": reused,
            "avoided_prefill_tokens": reused,
            "executed_prefill_tokens": max(0, len(row.prompt_ids) - reused),
            "state_clone_bytes": int(row.prefix_restore_bytes),
            "restore_ms": round(float(row.prefix_restore_ms), 3),
            "captures": int(row.prefix_captures),
            "exact_retry": bool(getattr(row, "prefix_exact_retry", False)),
            "exact_logits": bool(getattr(row, "prefix_exact_logits", False)),
            "fallback_reason": reason,
            "cache_resident_entries": 0 if cache is None else cache.entries,
            "cache_resident_bytes": 0 if cache is None else cache.resident_bytes,
        }

    def prefix_cache_observability(self) -> dict[str, Any]:
        cache = self._prefix
        stats = {} if cache is None else cache.stats()
        resident = int(stats.get("resident_bytes", 0))
        return {
            "mode": self._prefix_mode,
            "block_size_tokens": 256,
            "snapshot_entries": int(stats.get("snapshot_entries", 0)),
            "snapshot_limit": int(stats.get("snapshot_limit", 0)),
            "retained_snapshot_entries": int(stats.get("snapshot_entries", 0)),
            "snapshot_bytes": resident,
            "retained_kv_pages": 0,
            "retained_kv_bytes": int(stats.get("segment_bytes", 0)),
            "resident_bytes": resident,
            "resident_limit_bytes": int(stats.get("resident_limit_bytes", 0)),
            "parked_entries": int(stats.get("parked_entries", 0)),
            "host_bytes": int(stats.get("host_bytes", 0)),
            "host_limit_bytes": int(stats.get("host_limit_bytes", 0)),
            "host_parks": int(stats.get("host_parks", 0)),
            "host_restores": int(stats.get("host_restores", 0)),
            "unsupported": self._prefix_unsupported,
            "stats": stats,
        }

    def observability_snapshot(self) -> dict[str, Any]:
        return {"prefix_cache": self.prefix_cache_observability()}
