"""Muse Glimmer SoloSpec provider: the target drafts its own next block.

A small LoRA adapter turns mask rows into guesses for the coming positions.
They share one forward pass with the rows that check the previous guesses, so
there is no draft model and no draft cache. The checking rows never read the
adapter or the mask rows: the target alone picks every token.

One pass is worth it only while its rows cost about one decode step. That is
true of the INT8 verifier's 16-row tile, so this needs a profile that selects
it. Sampled requests draw from its logits where the profile allows that, and are
refused by name where it does not.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from hipengine.generation.deadline import raise_if_generation_stop_requested
from hipengine.generation.frames import Frame, Written
from hipengine.generation.muse_glimmer_dflash import MuseGlimmerDFlashTextProvider, _CycleCounters
from hipengine.generation.muse_glimmer_gguf import prefix_cache_telemetry
from hipengine.generation.registry import FinishDetails, GenerationOutput, GenerationRequest
from hipengine.generation.sampling import row_sampling_state, select_token
from hipengine.generation.speculative_controls import ControlSupport
from hipengine.speculative.draft_policy import CopyDrafts
from hipengine.speculative.registry import (
    SpeculativeProviderConfig,
    SpeculativeProviderKey,
    register_speculative_provider,
)
from hipengine.speculative.solospec import chain, padded, plan_proposal

MUSE_GLIMMER_SOLOSPEC_EXECUTION_PATH = "muse_glimmer_solospec_uniform_int8"
_BLOCK = 16  # One INT8 tile. A 17th row costs almost another decode step.
_COPY_ROWS = 12  # Checked rows when a long copy is likelier than the drafts.


class MuseGlimmerSoloSpecTextProvider(MuseGlimmerDFlashTextProvider):
    """SoloSpec owner for one Muse Glimmer target generator."""

    provider_name = "solospec"
    label = "Muse Glimmer SoloSpec"
    shares_checks = False  # The adapter belongs to one session, and its drafts fill the rows of a check.

    def __init__(self, target_generator: Any, config: SpeculativeProviderConfig) -> None:
        super().__init__(target_generator, config)
        if self.candidate_budget > _BLOCK - 2:
            raise ValueError(f"SoloSpec checks at most {_BLOCK - 2} tokens in a pass, got {self.candidate_budget}")
        if not getattr(self.target, "uniform_verify_variant", None):
            reason = getattr(self.target, "verify_fallback", None) or (
                f"the {getattr(self.target, 'execution_profile', None)} profile on {self.target.backend} "
                "checks drafts exactly; load with execution_profile='production' or 'fast'")
            raise NotImplementedError(f"SoloSpec needs the INT8 verifier: {reason}")
        self._draws = bool(getattr(self.target, "sampled_verify_variant", None))
        if not self._draws:
            self.controls = ControlSupport(self._finish_controls)

    def _ensure_adapter(self, session: Any) -> Any:
        adapter = session.draft_adapter
        if adapter is None:
            from hipengine.loading.solospec_gguf import load_solospec_adapter

            started = time.perf_counter()
            adapter = self.target.with_room(
                lambda: load_solospec_adapter(self.draft_model, session.config, runtime=session.runtime))
            session.attach_draft_adapter(adapter)
            if not session.can_draft_packed(_BLOCK):
                raise NotImplementedError("SoloSpec needs uniform Q4_K attention projections in every target layer")
            self.last_load_seconds = time.perf_counter() - started
        return adapter

    def load_draft_context(self, path: Any, tokens: np.ndarray, *, start: int = 0) -> None:
        """There is no drafter cache to restore: the drafts read the target's."""

    def capabilities(self) -> dict[str, Any]:
        return {
            "provider": self.provider_name,
            "attachment_mode": "target_adapter",
            "supported_modes": ["verify_chain", "verify_tree"],
            "tree_supported": True,
            "transaction_mode": "kv_truncate",
            "resource_ownership": "adapter and KV on the target session",
            "policy": "automatic",
            "streaming_compatible": True,
            "candidate_budget": self.candidate_budget,
            "adaptive_depth": False,
            "exactness_mode": "uniform_int8" if self._draws else "uniform_int8_greedy",
            "execution_path": MUSE_GLIMMER_SOLOSPEC_EXECUTION_PATH,
            "sampling": "target_draws",
            **self.controls.as_capabilities(),
        }

    def _row_steps(self, request: GenerationRequest, prompt_ids: tuple[int, ...], lane: Any) -> Frame:
        session, counters = lane.session, _CycleCounters()
        adapter = self._ensure_adapter(session)
        mask, launches = adapter.mask_token_id, session.verify_launches.copy()
        stop_ids = self.target.stop_ids(request)
        processed = self._processed(request)
        state = row_sampling_state(request, prompt_ids) if processed else None
        sampler_mode = "greedy"

        def draw(row: Any) -> int:
            nonlocal sampler_mode
            if not processed:
                return int(row)  # The device already took the argmax.
            selection = select_token(row, request, state)
            if request.temperature > 0:
                sampler_mode = selection.mode.value
            return int(selection.token_id)

        started = time.perf_counter()
        reused = self.target.prefix_reuse_start(session, prompt_ids)
        logits = yield from session.prefill_steps(prompt_ids, start=reused,
                                                  check_stop=lambda: raise_if_generation_stop_requested(request))
        counters.target_forwards += 1
        generated = [draw(logits if processed else np.argmax(logits))]
        counters.committed += 1
        copies = CopyDrafts(prompt_ids, sampled=request.temperature > 0,
                            tokenizer=getattr(self.target, "tokenizer", None))
        plan, copied = chain(generated[0], ()), ()
        decode_started = time.perf_counter()
        self.last_prefill_seconds = decode_started - started

        while generated[-1] not in stop_ids and len(generated) < request.max_tokens:
            yield Written(generated)
            raise_if_generation_stop_requested(request)
            counters.target_forwards += 1
            if session.max_context - session.history.size < _BLOCK:
                # The last places of the context hold no whole block.
                verify = session.verify_with_taps if processed else session.verify_greedy_with_taps
                generated.append(draw(verify([generated[-1]], ())[0][0]))
                counters.committed += 1
                continue
            checked = max(self.candidate_budget + 1, len(plan.tokens))
            drafts = min(_BLOCK - checked, adapter.draft_width or _BLOCK)
            rows, ids, scores = session.verify_and_draft(padded(plan, checked, mask), drafts, logits=processed)
            path, token = plan.accept(lambda row: draw(rows[row]))
            session.commit_path(path)
            new = [plan.tokens[row] for row in path[1:]] + [token]
            new = new[:request.max_tokens - len(generated)]
            end = next((i + 1 for i, t in enumerate(new) if t in stop_ids), len(new))
            generated += new[:end]
            accepted = min(len(path) - 1, end)
            counters.draft_forwards += not copied
            counters.lookup_forwards += bool(copied)
            counters.proposed += len(plan.tokens) - 1
            counters.accepted += accepted
            counters.committed += end
            if copied:
                copies.observe(len(path) - 1)
                counters.lookup_accepted += accepted

            ids, scores = ids[len(path):], scores[len(path):]
            limit = _COPY_ROWS - 1 if self.chooses_depth else self.candidate_budget
            copied = copies.propose(generated, limit, first=int(ids[0, 0]) if len(ids) else None,
                                    short_limit=self.candidate_budget)
            plan = (chain(generated[-1], copied) if copied
                    else plan_proposal(generated[-1], ids, scores, self.candidate_budget + 1))

        self.counters.add(counters)
        stopped = generated[-1] in stop_ids
        # Later requests must never continue from K/V that the INT8 rows wrote.
        session.truncate(min(session.history.size, len(prompt_ids)))
        text = self.target.tokenizer.decode(generated, skip_special=False)
        self.last_decode_seconds = time.perf_counter() - decode_started
        self.target.last_generation_seconds = time.perf_counter() - started
        return GenerationOutput(
            text=text,
            generated_token_ids=tuple(generated),
            prompt_tokens=len(prompt_ids),
            finish_details=FinishDetails(
                reason="stop" if stopped else "length",
                eos_token_id=generated[-1] if stopped else None,
                length_limit=None if stopped else request.max_tokens,
                sampler_mode=sampler_mode,
                phase="decode",
            ),
            telemetry=prefix_cache_telemetry(
                mode=self.target.prefix_cache_mode, prompt_tokens=len(prompt_ids),
                generated_tokens=len(generated), reused_tokens=reused,
                verify_graph=session.verify_graph_stats(launches),
                execution_path=MUSE_GLIMMER_SOLOSPEC_EXECUTION_PATH,
                drafts=self._draft_counts(counters, len(generated)),
            ),
        )


def make_muse_glimmer_solospec_text_provider(
    *, target_generator: Any, config: SpeculativeProviderConfig,
) -> MuseGlimmerSoloSpecTextProvider:
    return MuseGlimmerSoloSpecTextProvider(target_generator, config)


for _backend in ("hip_gfx1151", "hip_gfx1100"):
    register_speculative_provider(
        SpeculativeProviderKey(
            provider="solospec", target_model="muse_glimmer_gguf", backend=_backend, quant="gguf_q4_k_m",
        ),
        make_muse_glimmer_solospec_text_provider,
        # Six checked tokens and nine drafts fill the tile. Checking more leaves
        # fewer drafts for the next pass.
        candidate_budget=6,
    )


__all__ = [
    "MUSE_GLIMMER_SOLOSPEC_EXECUTION_PATH",
    "MuseGlimmerSoloSpecTextProvider",
    "make_muse_glimmer_solospec_text_provider",
]
