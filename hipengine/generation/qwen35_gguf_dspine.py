"""Qwen3.5/3.8 GGUF DSpine speculative provider (adjacent-injection drafting).

Capability-gated attachment: the draft artifact must declare the DSpine
``dflash_config`` bridge metadata with a hidden size matching the target — no
model-name, path, or hash allowlists. The cycle is target-corrected greedy: the
native GPU DSpine drafter proposes a block, the target verifies it with one
forward, and the accepted prefix plus the corrected token are committed, so the
output is bit-identical to true greedy AR (the lossless gate).

Bring-up scope: greedy (temperature <= 0), one request, chain proposals, a
target-owned pooled resident session and a persistent drafter. Sampled acceptance
and prompt-prefix reuse are not implemented.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from hipengine.generation.deadline import raise_if_generation_deadline_expired
from hipengine.generation.feature_draft import FeatureDraftTextProvider
from hipengine.generation.registry import GenerationRequest
from hipengine.generation.speculative_controls import (
    FINISH_RULE_CONTROLS,
    ControlSupport,
)
from hipengine.speculative.registry import (
    SpeculativeProviderConfig,
    SpeculativeProviderKey,
    register_speculative_provider,
)

QWEN35_DSPINE_EXECUTION_PATH = "qwen35_gguf_dspine_block16_greedy"


class Qwen35DSpineTextProvider(FeatureDraftTextProvider):
    """DSpine owner for one Qwen3.5/3.8 GGUF target generator."""

    provider_name = "dspine"
    controls = ControlSupport(FINISH_RULE_CONTROLS)
    execution_path = QWEN35_DSPINE_EXECUTION_PATH

    def __init__(self, target_generator: Any, config: SpeculativeProviderConfig) -> None:
        if str(config.provider) != self.provider_name:
            raise ValueError("Qwen3.5 DSpine provider config must select dspine")
        self.target = target_generator
        self.config = config
        self.draft_model = Path(config.draft_model).expanduser().resolve()
        self.candidate_budget = int(config.candidate_budget)
        self._loaded = False
        self._closed = False
        self._native = None
        self._config = None
        self.last_load_seconds: float | None = None
        self.last_decode_seconds: float | None = None
        self._init_request_owner()

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        from hipengine.kernels.cpu_reference.dspine import DSpineNumpyDrafter
        from hipengine.speculative.dspine_cycle import load_dspine_weights, load_target_arrays

        started = time.perf_counter()
        config, weights = load_dspine_weights(self.draft_model)
        hidden = int(config["hidden_size"])
        target_hidden = int(self.target.weight_index.metadata.get("qwen35.embedding_length", 0) or 0)
        # Capability check against the target's declared hidden size when present.
        if target_hidden and hidden != target_hidden:
            raise ValueError(f"DSpine draft hidden {hidden} does not match target {target_hidden}")
        if self.candidate_budget > int(config["block_size"]) - 1:
            raise ValueError(
                f"candidate budget {self.candidate_budget} exceeds trained block capacity "
                f"{int(config['block_size']) - 1}"
            )
        self._config = config
        self._weights = weights
        self._nd = DSpineNumpyDrafter(config, weights)
        _, self._token_embd, self._head = load_target_arrays(self.target.model_path)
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
            "execution_path": QWEN35_DSPINE_EXECUTION_PATH,
            "sampling": "greedy_only",
            **self.controls.as_capabilities(),
            "request_limits": self._request_limits(),
        }

    def _prepare_request(self, request: GenerationRequest) -> tuple[int, ...]:
        if self._closed:
            raise RuntimeError("DSpine provider is closed")
        raise_if_generation_deadline_expired(request)
        if len(request.prompts) != 1:
            raise ValueError("Qwen3.5 DSpine serves one prompt per request")
        self.controls.require(request, provider="Qwen3.5 DSpine")
        prompt_ids = request.prompt_token_ids(0, self.target.tokenize)
        if not prompt_ids:
            raise ValueError("the prompt produced no token ids")
        return tuple(int(t) for t in prompt_ids)

    def _drafter_config(self) -> dict[str, Any]:
        """Read the drafter's declared geometry without its weights."""
        if self._config is None:
            self._config = json.loads((self.draft_model / "config.json").read_text())
        return self._config

    def _workspace_tokens(self):
        return int(self._drafter_config()["block_size"]) + 2

    def _make_native(self, session, max_seq):
        from hipengine.runtime.dspine import DSpineNativeDrafter
        return DSpineNativeDrafter(
            self._config, self._weights, runtime=session.runtime, max_context_len=max_seq,
        )

    def _cycle_steps(self, session, native, prompt_ids, request):
        from hipengine.speculative.dspine_cycle import iter_dspine_cycle
        return iter_dspine_cycle(
            session, native, self._nd, self._token_embd, self._head,
            prompt_ids=prompt_ids, max_new_tokens=request.max_tokens,
            runtime=session.runtime, ignore_eos=True, use_gpu_refine=True,
            candidate_budget=self.candidate_budget,
        )


def make_qwen35_dspine_text_provider(*, target_generator: Any, config: SpeculativeProviderConfig):
    return Qwen35DSpineTextProvider(target_generator, config)


register_speculative_provider(
    SpeculativeProviderKey(
        provider="dspine",
        target_model="qwen3_5_gguf",
        backend="hip_gfx1151",
        quant="gguf_q4_k_m",
    ),
    make_qwen35_dspine_text_provider,
    # Measured prefix-verify optimum on the full mtpbench suite (gfx1151): draft
    # the full 16-row block, verify the first n drafts. n 1/2/3/4/5/6 ->
    # 6.92/8.53/10.10/10.60/10.81/10.24 tok/s; peaks at n=5 (0.95x AR). The budget
    # truncates the verify prefix, not the drafter input (worklog 20261109 prefix-
    # verify sweep; the earlier input-block sweep was invalid).
    candidate_budget=5,
)


__all__ = [
    "QWEN35_DSPINE_EXECUTION_PATH",
    "Qwen35DSpineTextProvider",
    "make_qwen35_dspine_text_provider",
]