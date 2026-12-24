"""Qwen3.5/3.8 GGUF SoloSpec two-pass self-speculative provider.

The released SoloSpec PEFT adapter turns the target model into its own
bidirectional drafter: a LoRA draft pass proposes a masked chain, then the
target verifies it causally with LoRA off. The cycle is target-corrected
greedy: every emitted token is the target verifier's own choice.

Bring-up scope: greedy (temperature <= 0), one request, chain proposals, a
target-owned pooled resident session, and request-private LoRA state. Sampled
acceptance, LiteTree, and prompt-prefix reuse are not implemented.
"""
from __future__ import annotations

import time
from collections.abc import Mapping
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

QWEN35_SOLOSPEC_EXECUTION_PATH = "qwen35_gguf_solospec_chain_greedy"
_SOLOSPEC_MASK_TOKEN = "<|fim_pad|>"


class _SoloSpecNativeState:
    """Per-session uploaded adapter state with the drafter lifecycle contract."""

    def __init__(self, lora_state: Any, *, max_context_len: int) -> None:
        self.lora_state = lora_state
        self.max_context_len = int(max_context_len)

    def close(self) -> None:
        self.lora_state.close()


class Qwen35SoloSpecTextProvider(FeatureDraftTextProvider):
    """SoloSpec owner for one Qwen3.5/3.8 GGUF target generator."""

    provider_name = "solospec"
    execution_path = QWEN35_SOLOSPEC_EXECUTION_PATH

    def __init__(self, target_generator: Any, config: SpeculativeProviderConfig) -> None:
        if str(config.provider) != self.provider_name:
            raise ValueError("Qwen3.5 SoloSpec provider config must select solospec")
        self.target = target_generator
        self.config = config
        self.draft_model = Path(config.draft_model).expanduser().resolve()
        self.candidate_budget = int(config.candidate_budget)
        if self.candidate_budget < 2:
            raise ValueError(
                "Qwen3.5 SoloSpec block width (candidate_budget) must be at least 2"
            )
        self.block_width = self.candidate_budget
        self._loaded = False
        self._closed = False
        self._native = None
        self._adapter = None
        self._mask_token_id: int | None = None
        self.last_load_seconds: float | None = None
        self.last_decode_seconds: float | None = None
        self._init_request_owner()

    def _resolve_mask_token_id(self) -> int:
        tokenizer = getattr(self.target, "tokenizer", None)
        token_to_id = getattr(tokenizer, "token_to_id", None)
        if isinstance(token_to_id, Mapping):
            value = token_to_id.get(_SOLOSPEC_MASK_TOKEN)
            if value is not None:
                return int(value)
        encode = getattr(tokenizer, "encode", None)
        if callable(encode):
            try:
                ids = encode(_SOLOSPEC_MASK_TOKEN, allow_special=True)
            except TypeError:
                ids = encode(_SOLOSPEC_MASK_TOKEN)
            if isinstance(ids, (list, tuple)) and len(ids) == 1:
                return int(ids[0])
        raise ValueError(
            "target tokenizer does not define the SoloSpec "
            f"{_SOLOSPEC_MASK_TOKEN!r} mask token"
        )

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        from hipengine.loading.solospec import load_solospec_adapter

        started = time.perf_counter()
        self._adapter = load_solospec_adapter(self.draft_model)
        self._mask_token_id = self._resolve_mask_token_id()
        self._loaded = True
        self.last_load_seconds = time.perf_counter() - started

    def capabilities(self) -> dict[str, Any]:
        return {
            "provider": self.provider_name,
            "attachment_mode": "independent",
            "supported_modes": ["verify_chain"],
            "tree_supported": False,
            "transaction_mode": "target_state_rows",
            "resource_ownership": (
                "request-private uploaded LoRA state + target-owned pooled session"
            ),
            "policy": "explicit_attach",
            "streaming_compatible": True,
            "candidate_budget": self.candidate_budget,
            "block_width": self.block_width,
            "max_verifier_rows": self.block_width,
            "exactness_mode": "target_corrected_greedy",
            "execution_path": QWEN35_SOLOSPEC_EXECUTION_PATH,
            "sampling": "greedy_only",
        }

    def _prepare_request(self, request: GenerationRequest) -> tuple[int, ...]:
        if self._closed:
            raise RuntimeError("SoloSpec provider is closed")
        raise_if_generation_deadline_expired(request)
        if len(request.prompts) != 1:
            raise ValueError("Qwen3.5 SoloSpec serves one prompt per request")
        if request.temperature > 0.0:
            raise NotImplementedError(
                "Qwen3.5 SoloSpec bring-up implements greedy (temperature=0); "
                "sampled speculative acceptance is not implemented"
            )
        blockers = []
        if request.grammar is not None:
            blockers.append("grammar-constrained decoding")
        if request.logprobs or request.top_logprobs:
            blockers.append("logprobs")
        if blockers:
            raise NotImplementedError(
                "Qwen3.5 SoloSpec does not implement: " + ", ".join(blockers)
            )
        prompt_ids = request.prompt_token_ids(0, self.target.tokenize)
        if not prompt_ids:
            raise ValueError("the prompt produced no token ids")
        return tuple(int(token) for token in prompt_ids)

    def _workspace_tokens(self):
        return self.block_width + 2

    def _make_native(self, session, max_seq):
        if self._adapter is None:
            raise RuntimeError("SoloSpec provider adapter is not loaded")
        from hipengine.runtime.qwen35_gguf_solospec import load_solospec_lora_state

        lora_state = load_solospec_lora_state(
            session,
            adapter=self._adapter,
            max_rows=self.block_width,
        )
        return _SoloSpecNativeState(lora_state, max_context_len=max_seq)

    def _cycle_steps(self, session, native, prompt_ids, request):
        from hipengine.speculative.solospec_cycle import iter_solospec_cycle

        if self._mask_token_id is None:
            raise RuntimeError("SoloSpec mask token is not resolved")
        return iter_solospec_cycle(
            session,
            native.lora_state,
            prompt_ids=prompt_ids,
            max_new_tokens=request.max_tokens,
            width=self.block_width,
            mask_token_id=int(self._mask_token_id),
            ignore_eos=True,
        )

    def close(self) -> None:
        if self._closed:
            return
        try:
            super().close()
        finally:
            self._adapter = None


def make_qwen35_solospec_text_provider(
    *, target_generator: Any, config: SpeculativeProviderConfig
):
    return Qwen35SoloSpecTextProvider(target_generator, config)


register_speculative_provider(
    SpeculativeProviderKey(
        provider="solospec",
        target_model="qwen3_5_gguf",
        backend="hip_gfx1151",
        quant="gguf_q4_k_m",
    ),
    make_qwen35_solospec_text_provider,
    # Root + 7 masked rows. The adapter was trained on 32, but the verifier's
    # row-tiled kernels take eight rows at a time and accepted length stays near
    # five: widths 8/16 gave 19.4/11.2 tok/s on gfx1151 (AR about 12).
    candidate_budget=8,
)


__all__ = [
    "QWEN35_SOLOSPEC_EXECUTION_PATH",
    "Qwen35SoloSpecTextProvider",
    "make_qwen35_solospec_text_provider",
]
