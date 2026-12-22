"""Qwen3.5/3.8 GGUF DFlash2 speculative provider.

Attachment is capability-gated on the drafter's declared geometry (hidden size,
vocabulary, tap layers), never on names, paths or hashes. Greedy, one request:
sampled acceptance and prompt-prefix reuse are not implemented.
"""
from __future__ import annotations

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

QWEN35_DFLASH2_EXECUTION_PATH = "qwen35_gguf_dflash2_block_greedy"


class Qwen35DFlash2TextProvider(FeatureDraftTextProvider):
    """DFlash2 owner for one Qwen3.5/3.8 GGUF target generator."""

    provider_name = "dflash2"
    execution_path = QWEN35_DFLASH2_EXECUTION_PATH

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
        self.last_load_seconds: float | None = None
        self.last_decode_seconds: float | None = None
        self._init_request_owner()

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        from hipengine.loading.dflash import validate_dflash_drafter_metadata
        from hipengine.loading.safetensors import load_weight_index
        from hipengine.speculative.dflash2_drafter import load_dflash2_numpy_weights

        started = time.perf_counter()
        index = load_weight_index(self.draft_model)
        config = validate_dflash_drafter_metadata(index, raise_on_error=True).config
        if not config.is_dflash2:
            raise ValueError(f"dflash2 provider needs a DFlash2 drafter, got {config.architecture}")
        metadata = self.target.weight_index.metadata
        hidden = int(metadata.get("qwen35.embedding_length", 0) or 0)
        depth = int(metadata.get("qwen35.block_count", 0) or 0)
        if hidden and hidden != int(config.target_hidden_size):
            raise ValueError(
                f"DFlash2 draft target hidden {config.target_hidden_size} does not match target {hidden}")
        if depth and max(config.target_layer_ids) >= depth:
            raise ValueError(f"DFlash2 tap layers {config.target_layer_ids} exceed target depth {depth}")
        if self.candidate_budget > int(config.block_size) - 1:
            raise ValueError(
                f"candidate budget {self.candidate_budget} exceeds trained block capacity "
                f"{int(config.block_size) - 1}")
        self._config = config
        self._weights = load_dflash2_numpy_weights(index)
        self._loaded = True
        self.last_load_seconds = time.perf_counter() - started

    def capabilities(self) -> dict[str, Any]:
        return {
            "provider": self.provider_name,
            "attachment_mode": "independent",
            "supported_modes": ["verify_chain"],
            "tree_supported": False,
            "transaction_mode": "kv_truncate",
            "resource_ownership": "request-private draft state + target-owned pooled session",
            "policy": "explicit_attach",
            "streaming_compatible": True,
            "candidate_budget": self.candidate_budget,
            "exactness_mode": "target_corrected_greedy",
            "execution_path": QWEN35_DFLASH2_EXECUTION_PATH,
            "sampling": "greedy_only",
        }

    def _prepare_request(self, request: GenerationRequest) -> tuple[int, ...]:
        if self._closed:
            raise RuntimeError("DFlash2 provider is closed")
        raise_if_generation_deadline_expired(request)
        if len(request.prompts) != 1:
            raise ValueError("Qwen3.5 DFlash2 serves one prompt per request")
        if request.temperature > 0.0:
            raise NotImplementedError(
                "Qwen3.5 DFlash2 implements greedy (temperature=0); "
                "sampled speculative acceptance is not implemented")
        blockers = []
        if request.grammar is not None:
            blockers.append("grammar-constrained decoding")
        if request.logprobs or request.top_logprobs:
            blockers.append("logprobs")
        if blockers:
            raise NotImplementedError("Qwen3.5 DFlash2 does not implement: " + ", ".join(blockers))
        prompt_ids = request.prompt_token_ids(0, self.target.tokenize)
        if not prompt_ids:
            raise ValueError("the prompt produced no token ids")
        return tuple(int(token) for token in prompt_ids)

    def _workspace_tokens(self) -> int:
        return int(self._config.block_size) + 2

    def _make_native(self, session, max_seq):
        from hipengine.speculative.dflash2_native import DFlash2NativeDrafter

        return DFlash2NativeDrafter(
            self._config, self._weights, runtime=session.runtime, max_context_len=max_seq)

    def _cycle_steps(self, session, native, prompt_ids, request):
        from hipengine.speculative.dflash2_cycle import iter_dflash2_cycle

        return iter_dflash2_cycle(
            session, native, prompt_ids=prompt_ids, max_new_tokens=request.max_tokens,
            runtime=session.runtime, candidate_budget=self.candidate_budget)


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
    "make_qwen35_dflash2_text_provider",
]
