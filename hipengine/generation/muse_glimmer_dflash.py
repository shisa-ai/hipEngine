"""Muse Glimmer DFlash speculative provider (block-diffusion drafting).

Capability-gated attachment: the draft artifact must declare the ``dflash``
architecture with a hidden size matching the target and readable
``target_layers``/``block_size`` metadata — no model-name, path, or hash
allowlists. The cycle is target-corrected: draft a masked block, verify
it with one target forward, accept the matching prefix plus the corrected
token, and roll both KV caches back to the committed length. The execution
profile may verify with INT8 activations for uniform Q4_K projections, for
greedy requests and separately for those that sample or process logits. Such a
request discards the changed KV; strict keeps ordinary decode arithmetic.

One request. Adaptive greedy selectors can verify branches; fixed budgets,
lookup hits, processed target draws and short tails use chain verification.
Sample only reachable target rows, in ordinary decode order.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import numpy as np

from hipengine.generation.deadline import raise_if_generation_stop_requested
from hipengine.generation.muse_glimmer_gguf import prefix_cache_telemetry
from hipengine.generation.prompt_images import prompt_images
from hipengine.generation.registry import (
    FinishDetails,
    GenerationOutput,
    GenerationRequest,
    GenerationStreamChunk,
)
from hipengine.kvcache.prompt_parts import CopiedRows
from hipengine.speculative.adaptive_depth import AdaptiveDepthController
from hipengine.speculative.draft_policy import CopyDrafts
from hipengine.generation.sampling import row_sampling_state, select_token
from hipengine.generation.speculative_controls import ControlSupport, requested_controls
from hipengine.generation.token_steps import TokenSteps, run_steps, stream_steps
from hipengine.speculative.registry import (
    SpeculativeProviderConfig,
    SpeculativeProviderKey,
    register_speculative_provider,
)

MUSE_GLIMMER_DFLASH_EXECUTION_PATH = "muse_glimmer_dflash_block16_greedy"
_PROCESSED_PATH = "muse_glimmer_dflash_block16_target_draws"
_INT8_PATH = "muse_glimmer_dflash_uniform_int8"


@dataclass
class _CycleCounters:
    target_forwards: int = 0
    draft_forwards: int = 0
    tree_forwards: int = 0
    lookup_forwards: int = 0
    lookup_accepted: int = 0
    proposed: int = 0
    accepted: int = 0
    committed: int = 0


def _inject_prompt_taps(
    drafter: Any, window: int, prompt_length: int, taps: np.ndarray | int, begin: int,
) -> None:
    """Inject host taps or a count of staged BF16 rows in the final window."""
    tokens = taps if isinstance(taps, int) else len(taps)
    end = int(begin) + tokens
    if int(window) > 0 and int(prompt_length) - end > int(window):
        drafter.skip_to(end)
        return
    if isinstance(taps, int):
        drafter.inject_staged(tokens, begin)
    else:
        drafter.inject(taps, begin)


class DrafterRows(CopiedRows):
    """The drafter's K/V rows, which are stored with the target's.

    It only reads its last window, so its first rows may be gone. It can hold another prompt than the target does,
    because the target also answers requests without drafts.
    """

    def __init__(self, provider: Any, drafter: Any, session: Any):
        super().__init__(drafter.runtime, drafter.kv_rows(), session.prefill_chunk, "drafter", late=True)
        self.provider, self.drafter, self.session = provider, drafter, session
        self.window = int(drafter.config.sliding_window)  # 0 if it reads everything.
        self.prompt: np.ndarray | None = None  # Of the drafting request that begins now.

    def size(self, start: int, end: int) -> int:
        return super().size(max(start, end - self.window - self.step) if self.window else start, end)

    def _shared(self, tokens: np.ndarray) -> int:
        """How many of ``tokens`` the drafter has read."""

        held = self.provider._drafter_tokens[:self.drafter.context_length][:len(tokens)]
        mismatch = np.flatnonzero(held != tokens[:held.size])
        return int(mismatch[0]) if mismatch.size else int(held.size)

    def _live(self, end: int) -> int:
        """Up to where, at most ``end``, it can follow the prompt with the rows that it has."""

        live = self.session.align_resume(min(self._shared(self.prompt), end))
        return live if self.drafter.can_resume(live) else 0

    def _stored(self, kept: Sequence[Any], known: int, end: int) -> Sequence[Any]:
        """The blocks with the last window before ``end``, if ``kept`` has all of it."""

        first = max(0, end - self.window) if self.window else 0
        blocks = [block for block in kept if block[2] > first]
        return blocks if known == end and blocks and blocks[0][1] <= first else ()

    def reaches(self, start: int, end: int, cursor: int) -> bool:
        held, tags = self.session.held_tokens  # The drafter reads no images, and their tokens are all alike.
        return start >= self.drafter.kv_start and end <= self._shared(held) and not np.any(tags[:end])

    def _copies(self, block: int, start: int, end: int, cursor: int, only: int | None = None) -> Iterator[tuple[int, int, int]]:
        first = self.drafter.kv_start
        return super()._copies(block, start - first, end - first, end - first, only)

    def replays(self, kept: Sequence[Any], known: int, end: int) -> int:
        """The target makes what the drafter reads. So it reads the last window again if that is nowhere else."""

        if self.prompt is None or self._stored(kept, known, end):
            return end
        again = self.session.align_resume(max(0, self.prompt.size - self.window)) if self.window else 0
        return min(end, max(again, self._live(end)))

    def resume(self, kept: Sequence[Any], known: int, end: int) -> None:
        if self.prompt is None:
            return  # The target reads this prompt without the drafter, which keeps what it has.
        if self._live(end) == end:
            return self.drafter.truncate(end)
        blocks = self._stored(kept, known, end)
        self.drafter.reset()
        self.drafter.skip_to(blocks[0][1] if blocks else end)
        if blocks:
            self.restore(blocks, blocks[0][1], end)
            self.drafter.extend_to(end)


class MuseGlimmerDFlashTextProvider:
    """DFlash owner for one Muse Glimmer target generator."""

    provider_name = "dflash"
    label = "Muse Glimmer DFlash"
    _finish_controls = ("ignore_eos", "eos_token_id", "stop_token_ids")
    controls = ControlSupport(_finish_controls + (
        "temperature", "seed", "row_seeds", "top_p", "top_k", "min_p", "logit_bias",
        "repetition_penalty", "presence_penalty", "frequency_penalty", "suppress_token_ids",
    ), processed=True)

    def __init__(self, target_generator: Any, config: SpeculativeProviderConfig) -> None:
        if str(config.provider) != self.provider_name:
            raise ValueError(f"{self.label} provider config must select {self.provider_name}")
        self.target = target_generator
        self.config = config
        self.draft_model = Path(config.draft_model).expanduser().resolve()
        self.candidate_budget = int(config.candidate_budget)
        self.adaptive_depth = bool(getattr(config, "adaptive_depth", True))
        self.last_depth_summary: dict[str, Any] | None = None
        self._drafter: Any = None
        self._dcfg: Any = None
        # Token ids behind the drafter's KV rows: the drafter keeps a prefix
        # only while the target session still holds the same tokens.
        self._drafter_tokens = np.zeros(0, dtype=np.int64)
        self._closed = False
        self.counters = _CycleCounters()
        self.last_load_seconds: float | None = None
        self.last_prefill_seconds: float | None = None
        self.last_decode_seconds: float | None = None

    # -- attachment --------------------------------------------------------
    def _ensure_drafter(self):
        if self._drafter is not None:
            return self._drafter
        from hipengine.kernels.cpu_reference.muse_glimmer_dflash import MuseGlimmerDFlashConfig
        from hipengine.loading.gguf import GGUFReader
        from hipengine.runtime.muse_glimmer_dflash import MuseGlimmerDFlashDrafter

        started = time.perf_counter()
        reader = GGUFReader(self.draft_model)
        md = reader.info.metadata
        mask_token = md.get("tokenizer.ggml.mask_token_id")
        if mask_token is None:
            raise ValueError("the DFlash draft artifact declares no mask_token_id")
        dcfg = MuseGlimmerDFlashConfig.from_gguf_info(reader.info, mask_token_id=int(mask_token))
        session = self.target._ensure_session()
        if dcfg.n_embd != session.config.n_embd:
            raise ValueError(
                f"draft hidden size {dcfg.n_embd} does not match target {session.config.n_embd}"
            )
        if dcfg.head_dim != session.config.head_dim:
            raise ValueError("draft head_dim does not match the target")
        if (not dcfg.target_layers or len(set(dcfg.target_layers)) != len(dcfg.target_layers)
                or min(dcfg.target_layers) < 0 or max(dcfg.target_layers) >= session.config.n_layers):
            raise ValueError("draft target_layers must name distinct layer inputs within the target")
        if self.candidate_budget > dcfg.block_size - 1:
            raise ValueError(
                f"candidate budget {self.candidate_budget} exceeds the trained "
                f"block capacity {dcfg.block_size - 1}"
            )
        if dcfg.is_dflash2:
            present = {tensor.name for tensor in reader.info.tensors}
            required = []
            if dcfg.conv_kernel_size > 0:
                for layer in range(dcfg.n_layers):
                    p = f"blk.{layer}."
                    required.extend(
                        [
                            p + "attn_conv_base",
                            p + "attn_conv_proj.weight",
                            p + "ffn_conv_base",
                            p + "ffn_conv_proj.weight",
                        ]
                    )
            if dcfg.selector_top_k > 0:
                required.extend(
                    [
                        "selector_hidden.weight",
                        "selector_predecessor.weight",
                        "selector_successor.weight",
                    ]
                )
                if dcfg.selector_top_k > session.config.vocab_size:
                    raise ValueError(
                        f"draft selector_top_k {dcfg.selector_top_k} exceeds target "
                        f"vocab {session.config.vocab_size}"
                    )
            missing = [name for name in required if name not in present]
            if missing:
                raise ValueError(
                    "DFlash2 draft artifact is missing required tensors: "
                    + ", ".join(missing)
                )
        return self._attach(session, dcfg, lambda: MuseGlimmerDFlashDrafter(
            reader, dcfg, target_weights=session.loaded,
            backend=self.target.backend, max_context=session.max_context,
        ), started)

    def _attach(self, session: Any, config: Any, make: Callable[[], Any], started: float) -> Any:
        """Load the drafter with ``make``, and have its rows stored with the target's."""

        self._dcfg = config
        drafter = self.target.with_room(make)
        session.drafter_rows = DrafterRows(self, drafter, session)
        self._drafter = drafter
        self.last_load_seconds = time.perf_counter() - started
        return drafter

    def _resume(self, session: Any, drafter: Any, prompt_ids: tuple[int, ...]) -> int:
        """Leave the drafter ready for ``prompt_ids`` and return where the prefill starts."""

        session.drafter_rows.prompt = np.asarray(prompt_ids, dtype=np.int64)
        try:
            start = self.target.prefix_reuse_start(session, prompt_ids)
        finally:
            session.drafter_rows.prompt = None
        if not start:
            drafter.truncate(0)
        return start

    @property
    def draft_kv_start(self) -> int:
        return self._drafter.kv_start if self._drafter is not None else 0

    def save_draft_context(self, path: Path, tokens: np.ndarray) -> int:
        """Write the drafter rows that match the target snapshot's ``tokens``."""

        drafter = self._drafter
        if drafter is None:
            return 0
        held = self._drafter_tokens[:min(drafter.context_length, tokens.size)]
        mismatch = np.flatnonzero(held != tokens[:held.size])
        rows = int(mismatch[0]) if mismatch.size else int(held.size)
        if not drafter.can_resume(rows):
            return 0
        if rows:
            drafter.save_kv(path, rows)
        return rows

    def load_draft_context(self, path: Path, tokens: np.ndarray, *, start: int = 0) -> None:
        drafter = self._ensure_drafter()
        if tokens.size:
            drafter.load_kv(path, int(tokens.size), start=start)
        else:
            drafter.reset()
        self._drafter_tokens = np.asarray(tokens, dtype=np.int64).copy()

    @property
    def chooses_depth(self) -> bool:
        """Only an unpinned request may spend extra rows on siblings or copies."""
        return self.adaptive_depth and getattr(self.target, 'speculative_candidate_budget_is_default', True)

    def _supports_tree(self, rows: int) -> bool:
        cfg = self._dcfg
        return self.chooses_depth and (cfg is None or (
            cfg.selector_top_k > 1 and cfg.block_size >= rows and 1 <= len(cfg.target_layers) <= 5))

    def _budget(self, integer: bool) -> int:
        # One integer tile covers a pending root plus 15 proposals.
        # Respect explicitly fixed widths and the trained block capacity.
        budget = 15 if integer and self.chooses_depth else self.candidate_budget
        return min(budget, self._dcfg.block_size - 1) if self._dcfg is not None else budget

    def capabilities(self) -> dict[str, Any]:
        integer = bool(getattr(self.target, 'uniform_verify_variant', None))
        tree = self._supports_tree(16 if integer else 8)
        return {
            "provider": self.provider_name,
            "attachment_mode": "independent",
            "supported_modes": ["verify_chain", "verify_tree"] if tree else ["verify_chain"],
            "tree_supported": tree,
            "transaction_mode": "kv_truncate",
            "resource_ownership": "provider draft weights/KV; target session shared",
            "policy": "automatic",
            "streaming_compatible": True,
            "candidate_budget": self._budget(integer),
            "adaptive_depth": self.chooses_depth and not integer,
            "exactness_mode": ("target_corrected" if not integer else
                               "uniform_int8" if getattr(self.target, 'sampled_verify_variant', None) else
                               "uniform_int8_greedy"),
            "execution_path": _INT8_PATH if integer else MUSE_GLIMMER_DFLASH_EXECUTION_PATH,
            "sampling": "target_draws",
            **self.controls.as_capabilities(),
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        drafter, self._drafter = self._drafter, None
        if drafter is not None:
            drafter.close()

    # -- request validation ------------------------------------------------
    def _prepare_request(self, request: GenerationRequest) -> tuple[int, ...]:
        if len(request.prompts) != 1:
            raise ValueError(f"{self.label} serves one prompt per request")
        self.controls.require(request, provider=self.label)
        if prompt_images(request.prompts[0]) is not None:
            raise NotImplementedError(f"{self.label} does not draft prompts with images")
        prompt_ids = request.prompt_token_ids(0, self.target.tokenize)
        if not prompt_ids:
            raise ValueError("the prompt produced no token ids")
        return tuple(int(t) for t in prompt_ids)

    def _processed(self, request: GenerationRequest) -> bool:
        """Whether this request samples or changes the target's logits."""
        return any(c not in self._finish_controls for c in requested_controls(request))

    def _integer_variant(self, request: GenerationRequest) -> str | None:
        """The INT8 verifier the profile selected for this kind of request."""
        name = 'sampled_verify_variant' if self._processed(request) else 'uniform_verify_variant'
        return getattr(self.target, name, None)

    # -- cycle -------------------------------------------------------------
    def _row_steps(self, request: GenerationRequest, prompt_ids: tuple[int, ...]) -> TokenSteps:
        session = self.target._ensure_session()
        drafter = self._ensure_drafter()
        dcfg = self._dcfg
        tap_layers = dcfg.target_layers
        verifier = getattr(session, '_int8_verify', None)
        integer = verifier is not None
        launches_before = session.verify_launches.copy() if integer else None
        draft_options = {'verifier': verifier} if integer else {}
        depth_controller = AdaptiveDepthController(
            enabled=self.chooses_depth and not integer,
            initial_budget=self._budget(integer),
            max_budget_cap=dcfg.block_size - 1,
            # Seven proposals plus the pending root fit one exact rowtile.
            # DFlash2 can exploit short copy runs before a timed probe settles.
            full_accept_streak=2 if dcfg.is_dflash2 else None,
        )
        stop_ids = self.target.stop_ids(request)
        before = replace(self.counters)

        started = time.perf_counter()
        reused = self._resume(session, drafter, prompt_ids)
        self._drafter_tokens = self._drafter_tokens[:0]
        # Stream each prefill chunk's taps into the draft KV instead of
        # materializing the whole prompt's taps on the host. Chunks entirely
        # before the drafter's sliding window are skipped: they can never be
        # attended by generation, and advancing the absolute cursor keeps the
        # remaining chunks contiguous.
        window = int(getattr(dcfg, "sliding_window", 0) or 0)
        prompt_length = len(prompt_ids)
        def inject_prompt(taps, begin):
            _inject_prompt_taps(drafter, window, prompt_length, taps, begin)

        destination = drafter.tap_destination
        staged = {'staged_sink': (destination, inject_prompt)} if destination is not None else {}
        logits, _ = session.prefill_with_taps(
            prompt_ids, tap_layers, tap_sink=inject_prompt, start=reused,
            check_stop=lambda: raise_if_generation_stop_requested(request), **staged,
        )
        self.counters.target_forwards += 1
        length = len(prompt_ids)
        last_committed = prompt_ids[-1]
        processed = self._processed(request)
        state = row_sampling_state(request, prompt_ids) if processed else None
        sampler_mode = "greedy"
        verify = session.verify_with_taps if processed else session.verify_greedy_with_taps

        def draw(row):
            nonlocal sampler_mode
            if not processed:
                return int(row)  # The target already picked on the GPU.
            selection = select_token(row, request, state)
            if request.temperature > 0:
                sampler_mode = selection.mode.value
            return int(selection.token_id)

        first = draw(logits) if processed else int(np.argmax(logits))
        # Deferred boundary token: the bonus/corrected token from the previous
        # cycle whose target KV is not yet written. It is processed as row 0 of
        # the next verify (amortized with the draft block) instead of a separate
        # decode forward, mirroring llama.cpp's deferred boundary pair.
        pending_root: int | None = None

        generated: list[int] = []
        copies = CopyDrafts(prompt_ids, sampled=request.temperature > 0, tokenizer=getattr(self.target, 'tokenizer', None))
        most_copied = dcfg.block_size - 1 if self.chooses_depth else 0
        finish_reason = "length"
        eos_token_id: int | None = None

        def _stop_check(token: int) -> bool:
            nonlocal finish_reason, eos_token_id
            if token in stop_ids:
                finish_reason = "stop"
                eos_token_id = token
                return True
            return False

        decode_started = time.perf_counter()
        self.last_prefill_seconds = decode_started - started
        if integer:
            # Prefill already selected this token. Its KV belongs to row zero
            # of the first verification, just like later correction tokens.
            raise_if_generation_stop_requested(request)
            generated.append(first)
            self.counters.committed += 1
            pending_root = last_committed = first
            if not _stop_check(first):
                yield generated
        while finish_reason != "stop" and len(generated) < request.max_tokens:
            raise_if_generation_stop_requested(request)
            cycle_start = time.perf_counter()
            root_rows = 1 if pending_root is not None else 0
            # Reserve one slot for the correction/bonus. A full draft may no
            # longer fit even though the request fits the target context.
            room = session.max_context - length - root_rows
            if (integer and room >= 16 and len(generated) + 1 == request.max_tokens
                    and self._supports_tree(16) and session.can_verify_tree(tap_layers, 16)):
                # Only the root's causal prediction is visible. Reuse the full
                # chain graph; the fast cleanup below discards all padded KV.
                picks, _ = verify([pending_root] * 16, tap_layers, tap_destination=drafter.tap_destination)
                self.counters.target_forwards += 1
                self.counters.committed += 1
                generated.append(draw(picks[0]))
                _stop_check(generated[-1])
                break
            if room == 1:
                if pending_root is not None:
                    picks, taps = verify([pending_root], tap_layers)
                    self.counters.target_forwards += 1
                    drafter.inject(taps, length)
                    first = draw(picks[0])
                generated.append(first)
                self.counters.committed += 1
                _stop_check(first)
                break
            n_draft = min(depth_controller.begin_cycle(), room - 1)
            # A short match may replace the planned block, not widen it. A
            # long match can skip the drafter and fill the whole verifier.
            copied = copies.propose(generated, max(n_draft, min(most_copied, room - 1)), short_limit=n_draft)
            if len(copied) < n_draft:
                copied = ()
            tree = None
            if copied:
                draft_ids = list(copied)
                n_draft = len(draft_ids)
                self.counters.lookup_forwards += 1
            else:
                # INT8 already pays for a full tile. Spend unused depth on
                # siblings rather than applying the exact kernel's row cost.
                rows = 16 if integer else 8
                use_edges = (not processed and pending_root is not None and room >= rows
                             and (n_draft == 15 if integer else n_draft <= 7)
                             and self._supports_tree(rows) and session.can_verify_tree(tap_layers, rows))
                width = rows - 1 if use_edges else n_draft
                block = np.asarray([last_committed] + [dcfg.mask_token_id] * width, dtype=np.int64)
                if use_edges:
                    from hipengine.speculative.dflash2_tree import proposal_tree

                    ids, scores = drafter.draft_block_edges(block, **draft_options)
                    tree = proposal_tree(ids, scores, anchor=last_committed, position=length,
                                         budget=width, calibrated=not integer, select=drafter.select_tree)
                    draft_ids = list(tree.tokens[1:])
                    n_draft = len(draft_ids)
                    if tree.parent_rows == tuple(range(-1, n_draft)):
                        tree = None  # No siblings: use the shared chain kernel.
                else:
                    draft_ids = drafter.draft_block_ids(block, **draft_options)
                self.counters.draft_forwards += 1
            if len(draft_ids) != n_draft:
                raise RuntimeError(
                    f"drafter returned {len(draft_ids)} ids for a {n_draft}-row draft"
                )
            self.counters.proposed += len(draft_ids)

            # Verify the deferred root (if any) plus the draft block in one
            # forward. Row 0 of a pending-root verify writes the root's KV and
            # predicts draft_ids[0] under the target selection rule.
            if tree is not None:
                result = session.verify_tree_greedy(tree, tap_layers, drafter.tap_destination)
                self.counters.tree_forwards += 1
                accepted_ids = list(result.accepted_tokens[0])
                corrected = int(result.next_tokens[0])
                vtaps = None
            else:
                verify_ids = ([pending_root] + draft_ids) if pending_root is not None else draft_ids
                rows, vtaps = verify(verify_ids, tap_layers, tap_destination=drafter.tap_destination)
                # Lazy: never advance penalties or RNG for a rejected suffix.
                predictions = map(draw, rows)
                corrected = next(predictions) if root_rows else first
                accepted_ids = []
                for token in draft_ids:
                    if (token != corrected or corrected in stop_ids
                            or len(generated) + len(accepted_ids) + 1 >= request.max_tokens):
                        break
                    accepted_ids.append(token)
                    corrected = next(predictions)
                session.truncate(length + root_rows + len(accepted_ids))
            self.counters.target_forwards += 1
            accepted = len(accepted_ids)
            if copied:
                copies.observe(accepted)
                self.counters.lookup_accepted += accepted
            # The pending root and accepted candidates form a contiguous
            # prefix. Neither rejected rows nor the next root have valid taps.
            kept = root_rows + accepted
            commit = accepted_ids + [corrected]
            # Fast requests discard generated KV. No draft consumes the last block.
            if not integer or len(generated) + len(commit) < request.max_tokens:
                if vtaps is None:
                    drafter.inject_staged(kept, length, **draft_options)
                else:
                    drafter.inject(vtaps[:kept], length)
            length += kept
            pending_root = last_committed = corrected

            depth_controller.record_cycle(
                budget=n_draft,
                visible_tokens=len(commit),
                cycle_wall_ms=(time.perf_counter() - cycle_start) * 1000.0,
                accepted_tokens=accepted,
                proposed_tokens=n_draft,
            )
            start = len(generated)
            for token in commit:
                if len(generated) >= request.max_tokens:
                    break
                generated.append(token)
                self.counters.committed += 1
                if _stop_check(token):
                    break
            # A tree can accept beyond a stop or the output limit. Only its
            # returned prefix, never the correction, counts as drafted output.
            self.counters.accepted += min(accepted, len(generated) - start)
            if finish_reason == "stop":
                break
            yield generated

        # A block can verify past EOS or max_tokens. Do not expose those
        # accepted but unreturned rows to prefix reuse or snapshots.
        # A later ordinary request or snapshot must never inherit an INT8
        # continuation. The prefill itself used the unchanged prompt route.
        limit = len(prompt_ids) if integer else len(prompt_ids) + len(generated)
        rows = min(drafter.context_length, session.history.size, limit)
        session.truncate(rows)
        if integer and not drafter.can_resume(rows):
            drafter.reset()
        else:
            drafter.truncate(rows)
        self._drafter_tokens = session.history[:drafter.context_length].copy()
        text = self.target.tokenizer.decode(generated, skip_special=False)
        self.last_decode_seconds = time.perf_counter() - decode_started
        self.last_depth_summary = depth_controller.summary()
        self.target.last_generation_seconds = time.perf_counter() - started
        return GenerationOutput(
            text=text,
            generated_token_ids=tuple(generated),
            prompt_tokens=len(prompt_ids),
            finish_details=FinishDetails(
                reason=finish_reason,
                eos_token_id=eos_token_id,
                length_limit=request.max_tokens if finish_reason == "length" else None,
                sampler_mode=sampler_mode,
                phase="decode",
            ),
            telemetry=prefix_cache_telemetry(
                mode=self.target.prefix_cache_mode, prompt_tokens=len(prompt_ids),
                generated_tokens=len(generated), reused_tokens=reused,
                verify_graph=session.verify_graph_stats(launches_before) if integer else None,
                execution_path=(_INT8_PATH if integer else
                                _PROCESSED_PATH if processed else MUSE_GLIMMER_DFLASH_EXECUTION_PATH),
                drafts=self._draft_counts(before, len(generated)),
                verify_fallback=getattr(self.target, 'verify_fallback', None),
            ),
        )

    def _draft_counts(self, before: _CycleCounters, output_tokens: int) -> dict[str, int]:
        """What one request drafted, as the server reports it for every drafter."""

        now = self.counters
        return {
            "cycles": now.draft_forwards + now.lookup_forwards - before.draft_forwards - before.lookup_forwards,
            "generated_draft_tokens": now.proposed - before.proposed,
            "accepted_draft_tokens": min(now.accepted - before.accepted, output_tokens),
            "mtp_output_tokens": output_tokens,
        }

    # -- provider protocol -------------------------------------------------
    def _request_steps(self, request: GenerationRequest) -> TokenSteps:
        prompt_ids = self._prepare_request(request)
        if request.max_tokens == 0:
            return GenerationOutput(
                text="", generated_token_ids=(), prompt_tokens=len(prompt_ids),
                finish_details=FinishDetails(reason="length", length_limit=0, sampler_mode="greedy"),
            )
        with self.target._lock:
            self.target._require_open()
            self.target._validate_prompt_length(len(prompt_ids), request.max_tokens)
            raise_if_generation_stop_requested(request)
            # Loading can resolve an exact fallback for a nonuniform target.
            session = self.target._ensure_session()
            variant = self._integer_variant(request)
            if variant:
                with session.uniform_verification(variant):
                    try:
                        return (yield from self._row_steps(request, prompt_ids))
                    except BaseException:
                        self._drafter_tokens = self._drafter_tokens[:0]
                        if self._drafter is not None:
                            self._drafter.reset()
                        if not getattr(session, '_decode_poisoned', False):
                            session.reset()
                        raise
            return (yield from self._row_steps(request, prompt_ids))

    def generate_detailed(self, request: GenerationRequest) -> list[GenerationOutput]:
        return [run_steps(self._request_steps(request))]

    def stream_detailed(self, request: GenerationRequest) -> Iterator[GenerationStreamChunk]:
        yield from stream_steps(self._request_steps(request), self.target.tokenizer)


def make_muse_glimmer_dflash_text_provider(
    *,
    target_generator: Any,
    config: SpeculativeProviderConfig,
) -> MuseGlimmerDFlashTextProvider:
    return MuseGlimmerDFlashTextProvider(target_generator, config)


register_speculative_provider(
    SpeculativeProviderKey(
        provider="dflash",
        target_model="muse_glimmer_gguf",
        backend="hip_gfx1151",
        quant="gguf_q4_k_m",
    ),
    make_muse_glimmer_dflash_text_provider,
    # Empirical optimum on the mtpbench suite (gfx1151): budgets 3-5 peak
    # (~21.3-21.7 tok/s); acceptance decays with draft depth and the verify
    # cost grows, while >=8 crosses the rowtile chunk boundary and collapses.
    # budget=4 is the sweep peak (worklog 20261106T150626, /tmp budget sweep).
    candidate_budget=4,
)

register_speculative_provider(
    SpeculativeProviderKey(
        provider="dflash",
        target_model="muse_glimmer_gguf",
        backend="hip_gfx1100",
        quant="gguf_q4_k_m",
    ),
    make_muse_glimmer_dflash_text_provider,
    candidate_budget=4,
)


__all__ = [
    "MUSE_GLIMMER_DFLASH_EXECUTION_PATH",
    "MuseGlimmerDFlashTextProvider",
    "make_muse_glimmer_dflash_text_provider",
]