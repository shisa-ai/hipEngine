"""Qwen3.5/3.8 GGUF DFlash2 speculative provider.

Attachment is capability-gated on the drafter's declared geometry (hidden size,
vocabulary, tap layers), never on names, paths or hashes. One request at a time;
a prompt that continues an earlier one resumes from the state that one left.
"""
from __future__ import annotations

import contextlib
import time
from pathlib import Path
from typing import Any

from hipengine.generation.deadline import raise_if_generation_deadline_expired
from hipengine.generation.feature_draft import FeatureDraftTextProvider
from hipengine.generation.registry import GenerationRequest
from hipengine.speculative.registry import (
    SpeculativeProviderConfig,
    SpeculativeProviderKey,
    register_speculative_provider,
)

QWEN35_DFLASH2_EXECUTION_PATH = "qwen35_gguf_dflash2_block"

# Processors that can leave the raw target argmax unchanged at a given step.
_ARGMAX_PRESERVING = frozenset({"thinking_budget", "stop_token_ids", "stop_token_sequences"})


class TargetControl:
    """One request's token selection and finish rule, shared with AR decoding.

    Selection, constraints, forced tokens and finish details are the resident AR
    route's own functions, so a draw here is the draw AR would make from the same
    logits. Greedy requests read a logits row only when a processor can change
    that row's argmax.
    """

    def __init__(self, request: GenerationRequest, prompt_ids, tokenizer) -> None:
        from hipengine.generation import qwen35_gguf as ar
        from hipengine.generation.sampling import (
            SamplingMode,
            logprobs_requested,
            plan_sampler,
            row_sampling_state,
        )

        self._ar = ar
        self.request = ar._request_with_tokenizer_eos(request, tokenizer)
        self.tokenizer = tokenizer
        self.plan = plan_sampler(self.request)
        self.output_ids: list[int] = []
        self._logprobs = [] if logprobs_requested(request) else None
        self._last_sample = None
        self.state = (
            None if self.plan.mode is SamplingMode.GREEDY_FAST
            else row_sampling_state(self.request, list(prompt_ids), row_index=0))
        self._raw_argmax_usable = (
            request.temperature <= 0.0 and self._logprobs is None
            and _ARGMAX_PRESERVING.issuperset(self.plan.active_processors))

    @property
    def needs_prefill_logits(self) -> bool:
        return self.state is not None

    def _raw_argmax(self, top1: int) -> int | None:
        """The processed argmax when it is known without logits, else ``None``."""
        state = self.state
        budget = state.thinking_budget
        if budget is not None:
            state.prepare_for_selection()
            if state.has_forced_tokens or budget.soft_close_bias is not None:
                return None
            if budget.eos_suppression_active and top1 == self.request.eos_token_id:
                return None
        state.observe(top1)
        return top1

    def select(self, top1: int, read_logits) -> int:
        ar, state = self._ar, self.state
        token = int(top1)
        self._last_sample = None
        if state is not None:
            raw = self._raw_argmax(token) if self._raw_argmax_usable else None
            if raw is None:
                sample = ar.select_token(
                    read_logits(), self.request, state,
                    token_text_for_id=lambda token_id: self.tokenizer.decode([int(token_id)]))
                token = int(sample.token_id)
                self._last_sample = sample
                if self._logprobs is not None:
                    self._logprobs.append(ar._gguf_token_logprob(self.tokenizer, sample))
                if state.has_token_text_constraint:
                    ar._gguf_queue_json_object_close_if_needed(
                        state, self.tokenizer, ar._gguf_token_text(self.tokenizer, sample),
                        remaining_tokens=self.request.max_tokens - len(self.output_ids) - 1)
        self.output_ids.append(token)
        return token

    @property
    def finished(self) -> bool:
        return (len(self.output_ids) >= self.request.max_tokens
                or self._ar._gguf_finished(self.output_ids, self.tokenizer, self.request))

    def annotate(self, update: dict) -> dict:
        """Attach the finish decision and per-request telemetry to one update."""
        ar = self._ar
        update["finish_details"] = (
            ar._gguf_finish_details(
                self.output_ids, self.tokenizer, self.request, self.state, sampler_plan=self.plan)
            if update["finished"] else None)
        if self._logprobs is not None:
            update["token_logprobs"] = tuple(self._logprobs)
        if update["finished"]:
            forced_id, forced_reason, forced_left = ar._gguf_forced_token_metadata(self._last_sample)
            update["decode_state"] = {
                "sampler_mode": self.plan.mode.value,
                "active_processors": self.plan.active_processors,
                "sampler_fast_path_blockers": self.plan.fast_path_blockers,
                "sampler_fallback_reason": self.plan.fallback_reason,
                "stop_suffix_state": ar._gguf_stop_suffix_state(
                    self.output_ids, self.request.stop_token_sequences),
                "forced_token_id": forced_id, "forced_token_reason": forced_reason,
                "forced_tokens_remaining": forced_left,
                **ar._gguf_decode_state_from_sampling_state(self.state),
            }
        return update


class Qwen35DFlash2TextProvider(FeatureDraftTextProvider):
    """DFlash2 owner for one Qwen3.5/3.8 GGUF target generator."""

    provider_name = "dflash2"
    execution_path = QWEN35_DFLASH2_EXECUTION_PATH
    # Large enough that a 2048-token draft window already has its full K/V ring.
    _min_context = 8192

    def __init__(self, target_generator: Any, config: SpeculativeProviderConfig) -> None:
        if str(config.provider) != self.provider_name:
            raise ValueError("Qwen3.5 DFlash2 provider config must select dflash2")
        self.target = target_generator
        self.config = config
        self.draft_model = Path(config.draft_model).expanduser().resolve()
        self.candidate_budget = int(config.candidate_budget)
        self._loaded = False
        self._closed = False
        self._native = None
        self._config = None
        self._context_capacity = 0
        self.last_load_seconds: float | None = None
        self.last_decode_seconds: float | None = None
        self._init_request_owner()

    def _target_config(self):
        from hipengine.loading.qwen35_gguf import qwen35_gguf_config_from_metadata

        return qwen35_gguf_config_from_metadata(self.target.weight_index)

    def _drafter_config(self):
        """Read the drafter's declared geometry and pair it with the target, without weights."""
        if self._config is None:
            from hipengine.loading.dflash import (
                validate_dflash_drafter_against_gguf_target,
                validate_dflash_drafter_metadata,
            )
            from hipengine.loading.safetensors import load_weight_index

            config = validate_dflash_drafter_metadata(
                load_weight_index(self.draft_model), raise_on_error=True).config
            if not config.is_dflash2:
                raise ValueError(
                    f"dflash2 provider needs a DFlash2 drafter, got {config.architecture}")
            target = self._target_config()
            errors = validate_dflash_drafter_against_gguf_target(
                config, num_target_layers=target.block_count,
                hidden_size=target.hidden_size, vocab_size=target.vocab_size)
            if config.hidden_size != target.hidden_size:
                # The drafter runs on the target's own embedding rows and LM head.
                errors += (
                    f"hidden_size {config.hidden_size} does not match GGUF hidden_size "
                    f"{target.hidden_size}",)
            if errors:
                raise ValueError("DFlash2 drafter does not fit the target: " + "; ".join(errors))
            if self.candidate_budget > int(config.block_size) - 1:
                raise ValueError(
                    f"candidate budget {self.candidate_budget} exceeds trained block capacity "
                    f"{int(config.block_size) - 1}")
            self._config = config
        return self._config

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        from hipengine.loading.safetensors import load_weight_index
        from hipengine.speculative.dflash2_drafter import load_dflash2_numpy_weights

        started = time.perf_counter()
        self._drafter_config()
        self._weights = load_dflash2_numpy_weights(load_weight_index(self.draft_model))
        self._loaded = True
        self.last_load_seconds = time.perf_counter() - started

    def _request_limits(self) -> dict[str, int | None]:
        """Sizes a request must have to run here; the server refuses or reroutes others."""
        return {
            # Prompt taps come from bulk prefill, which needs one full Conv window.
            "min_prompt_tokens": int(self._target_config().ssm_conv_kernel),
            # Rows needed past the prompt and the longest reply.
            "workspace_tokens": self._workspace_tokens(),
            "max_context_tokens": getattr(self.target, "_prepared_max_sequence_length", None),
        }

    def _request_context(self, required: int) -> int:
        """Return a context shared across requests, so sessions pool and drafts persist.

        Capacity only grows, by doubling: one session size per request length
        would allocate a new target session (and drafter) for each of them.
        """
        limit = super()._request_context(required)
        if required > self._context_capacity:
            capacity = max(self._min_context, 1 << (int(required) - 1).bit_length())
            prepared = getattr(self.target, "_prepared_max_sequence_length", None)
            self._context_capacity = min(capacity, limit) if prepared else capacity
        return self._context_capacity

    def capabilities(self) -> dict[str, Any]:
        return {
            "provider": self.provider_name,
            "attachment_mode": "independent",
            "supported_modes": ["verify_chain"],
            "tree_supported": False,
            "transaction_mode": "kv_truncate",
            "resource_ownership": "request-private draft state + target-owned pooled session",
            "policy": "automatic",
            "streaming_compatible": True,
            "candidate_budget": self.candidate_budget,
            "exactness_mode": "target_corrected",
            "execution_path": QWEN35_DFLASH2_EXECUTION_PATH,
            "processed_target_verification": True,
            "compatibility_guard": "target_distribution_bf16_c1",
            "sampling_algorithm": "target_draw_match_deterministic_draft",
            "request_limits": self._request_limits(),
            "supported_sampling_fields": [
                "temperature", "top_k", "top_p", "min_p", "seed", "row_seeds",
                "logit_bias", "repetition_penalty", "presence_penalty",
                "frequency_penalty", "suppress_token_ids", "ignore_eos",
                "logprobs", "top_logprobs", "stop_token_ids", "stop_token_sequences",
                "min_tokens", "eos_token_id", "thinking_budget",
                "forced_tokens_pending", "post_thinking_forced_tokens_pending",
                "force_sequence_completion_token_sequences", "json_object_close_forcing",
                "tool_call_constraint",
            ],
        }

    def _prepare_request(self, request: GenerationRequest) -> tuple[int, ...]:
        if self._closed:
            raise RuntimeError("DFlash2 provider is closed")
        raise_if_generation_deadline_expired(request)
        if len(request.prompts) != 1:
            raise ValueError("Qwen3.5 DFlash2 serves one prompt per request")
        if request.grammar is not None:
            raise NotImplementedError("Qwen3.5 DFlash2 does not implement grammar-constrained decoding")
        if request.resident_session_key:
            raise NotImplementedError("Qwen3.5 DFlash2 does not implement resident session reuse")
        prompt_ids = request.prompt_token_ids(0, self.target.tokenize)
        if not prompt_ids:
            raise ValueError("the prompt produced no token ids")
        return tuple(int(token) for token in prompt_ids)

    def _workspace_tokens(self) -> int:
        return int(self._drafter_config().block_size) + 2

    def _make_native(self, session, max_seq):
        from hipengine.speculative.dflash2_native import DFlash2NativeDrafter
        from hipengine.speculative.dflash2_prefix import DFlash2PrefixCache

        native = DFlash2NativeDrafter(
            self._config, self._weights, runtime=session.runtime, max_context_len=max_seq)
        native.prefix_cache = DFlash2PrefixCache(native)
        return native

    def _cycle_steps(self, session, native, prompt_ids, request):
        from hipengine.speculative.dflash2_cycle import iter_dflash2_cycle

        control = TargetControl(request, prompt_ids, self.target.tokenizer)
        steps = iter_dflash2_cycle(
            session, native, prompt_ids=prompt_ids, max_new_tokens=request.max_tokens,
            runtime=session.runtime, candidate_budget=self.candidate_budget, control=control,
            prefix=getattr(native, "prefix_cache", None))
        with contextlib.closing(steps):
            for update in steps:
                yield None if update is None else control.annotate(update)


def make_qwen35_dflash2_text_provider(*, target_generator: Any, config: SpeculativeProviderConfig):
    return Qwen35DFlash2TextProvider(target_generator, config)


register_speculative_provider(
    SpeculativeProviderKey(
        provider="dflash2",
        target_model="qwen3_5_gguf",
        backend="hip_gfx1151",
        quant="gguf_q4_k_m",
    ),
    make_qwen35_dflash2_text_provider,
    # Seven drafts plus the root fill the eight-row target verify bucket.
    candidate_budget=7,
)


__all__ = [
    "QWEN35_DFLASH2_EXECUTION_PATH",
    "Qwen35DFlash2TextProvider",
    "TargetControl",
    "make_qwen35_dflash2_text_provider",
]
