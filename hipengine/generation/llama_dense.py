"""Public generation for dense Llama-family safetensors checkpoints.

The path is prefill-then-decode on resident BF16 weights: one prompt pass fills
the KV cache, then each step appends a token and reads the context back. The
cache stays from one request to the next, and a prompt goes on where it agrees.
:class:`~hipengine.generation.session_text.SessionTextGenerator` does the rest.

Requests this path cannot serve are refused with a named reason rather than
quietly ignored, and the refusal names the capability instead of the model.
"""

from __future__ import annotations

import time
from contextlib import ExitStack
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from hipengine.generation.registry import GenerationRequest, register_text_generator
from hipengine.generation.session_text import SessionTextGenerator, TextSession
from hipengine.kernels.backends import resolve_backend
from hipengine.kvcache.prompt_parts import KVRows
from hipengine.loading.llama_safetensors import (
    LlamaLoadedModel,
    load_llama_spec,
    materialize_llama_weights,
)
from hipengine.loading.safetensors import WeightIndex
from hipengine.models.llama import LlamaCapabilityMiss
from hipengine.runtime.llama_dense import (
    LlamaDenseRunner,
    default_dense_context_length,
    max_dense_prefill_tokens,
)
from hipengine.tokenization.llama_dense import LlamaDenseTokenizer

_LLAMA_DENSE_QUANT = "bf16"
_LLAMA_DENSE_RESIDENT_PATH = "llama_dense_prefill_then_decode"


class LlamaSession(TextSession):
    """The cache of the runner, with the tokens that it holds."""

    stays = True
    prefill_rows = 256

    def __init__(self, runner: LlamaDenseRunner):
        self.runner, self.runtime = runner, runner.runtime
        self._tokens: list[int] = []

    @property
    def position(self) -> int:
        return len(self._tokens)

    @property
    def held_tokens(self) -> tuple[np.ndarray, None]:
        return np.asarray(self._tokens, np.int64), None

    def kv_rows(self) -> list[KVRows]:
        return self.runner.cache.rows()

    def resume(self, tokens: Sequence[int], tags: Any = None) -> None:
        self._tokens = [int(token) for token in tokens]
        self.runner.cache.set_context_len(len(self._tokens))

    def prefill_chunk(self, ids: Sequence[int], *, logits: bool, check: Any = None) -> np.ndarray | None:
        found = self.runner.prefill(ids, start=self.position, logits="last" if logits else "none")
        self._tokens += ids
        return None if found is None else np.asarray(found[0], dtype=np.float32)

    def step(self, token: int) -> np.ndarray:
        logits = self.runner.decode_step(token, position=self.position)
        self._tokens.append(token)
        return logits


class LlamaDenseGenerator(SessionTextGenerator):
    """Dense Llama decoder with a resident weight set and a resident KV cache.

    ``execution_profile`` is an explicitly requested arithmetic profile. ``strict`` selects
    the exact block attention; anything else, including the default, takes the tiled kernel
    with the exact one as its fallback.
    """

    family = "The dense Llama path"
    supports_speculative_mtp = False
    supports_resident_session_kv = False
    supports_thinking_budget = False
    chat_template_family = "chatml"
    execution_path = _LLAMA_DENSE_RESIDENT_PATH

    def __init__(self, model_path: str | Path, weight_index: WeightIndex, model_plugin: Any,
                 backend: str = "hip_gfx1151", context_length: int | None = None,
                 execution_profile: str | None = None) -> None:
        self.weight_index, self.model_plugin = weight_index, model_plugin
        self.model_path = Path(weight_index.model_path).expanduser().resolve()
        self.backend = resolve_backend(backend)
        self.spec = load_llama_spec(weight_index)
        self.execution_profile = self._validate_execution_profile(execution_profile)
        super().__init__(
            self._build_tokenizer(),
            # The default is what this machine can serve: the checkpoint's
            # positions, capped by the cache that fits beside the resident
            # weights. Both attention passes tile keys, so no kernel bound is
            # tighter than that -- only memory is.
            default_dense_context_length(self.spec, weight_index)
            if context_length is None
            else self._validate_context(context_length),
        )
        self._loaded: LlamaLoadedModel | None = None
        self._runner: LlamaDenseRunner | None = None
        self._session: LlamaSession | None = None
        self._load_seconds: float | None = None

    @property
    def vocab_size(self) -> int:
        return self.spec.vocab_size

    @property
    def context_length(self) -> int:
        return self.max_sequence_length

    @property
    def max_prompt_tokens(self) -> int:
        return min(max_dense_prefill_tokens(self.spec, strict=self.strict_arithmetic), self.context_length)

    # -- construction ------------------------------------------------------
    @staticmethod
    def _validate_execution_profile(value: str | None) -> str | None:
        if value is None:
            return None
        from hipengine.execution_profiles import resolve_requested_execution_profile

        # Unknown selectors raise here rather than being silently ignored.
        return resolve_requested_execution_profile(value).value

    @property
    def strict_arithmetic(self) -> bool:
        return self.execution_profile == "strict"

    def _validate_context(self, tokens: int) -> int:
        context = int(tokens)
        if context <= 0:
            raise ValueError("context_length must be positive")
        if context > self.spec.max_position_embeddings:
            raise ValueError(
                f"context_length {context} exceeds the checkpoint's "
                f"{self.spec.max_position_embeddings} positions"
            )
        return context

    def _build_tokenizer(self) -> LlamaDenseTokenizer:
        config = self.weight_index.config
        eos_token_id = config.get("eos_token_id")
        if eos_token_id is None:
            raise LlamaCapabilityMiss(
                "checkpoint declares no eos_token_id, so generation has no stop token"
            )
        bos_token_id = config.get("bos_token_id")
        try:
            return LlamaDenseTokenizer.from_model_path(
                self.model_path,
                model_vocab_size=self.spec.vocab_size,
                eos_token_id=int(eos_token_id),
                bos_token_id=None if bos_token_id is None else int(bos_token_id),
            )
        except (FileNotFoundError, ValueError, NotImplementedError) as exc:
            raise LlamaCapabilityMiss(f"tokenizer cannot serve this checkpoint: {exc}") from exc

    # -- serving hooks -----------------------------------------------------
    def declare_max_sequence_length(self, tokens: int) -> None:
        """Pin the context before weights load; the cache is sized from it."""

        requested = self._validate_context(tokens)
        if self._runner is not None:
            if requested != self.context_length:
                raise RuntimeError(
                    "the dense Llama context cannot change after the resident cache exists"
                )
            return
        self.max_sequence_length = self.reuse.context = requested

    def declare_serving_capacity(self, capacity: int | None) -> None:
        """This path serves one request at a time; a wider width is refused."""

        if capacity is not None and int(capacity) > 1:
            raise NotImplementedError(
                f"the dense Llama path serves 1 resident request, not {int(capacity)}; "
                "batched decode needs the paged attention path"
            )

    # -- text --------------------------------------------------------------
    def tokenize_chat(
        self,
        user: str,
        *,
        system: str | None = None,
        enable_thinking: bool = True,
    ) -> tuple[int, ...]:
        return self.tokenizer.encode_chat(
            str(user), system=system, enable_thinking=enable_thinking
        )

    def count_tokens(self, text: str) -> int:
        return len(self.tokenize(text))

    decode = SessionTextGenerator.detokenize

    # -- lifecycle ---------------------------------------------------------
    def _ensure_runner(self) -> LlamaDenseRunner:
        if self._runner is not None:
            return self._runner
        started = time.perf_counter()
        loaded = materialize_llama_weights(self.weight_index, self.spec)
        try:
            runner = LlamaDenseRunner(
                loaded, max_context=self.context_length, strict=self.strict_arithmetic
            )
        except Exception:
            loaded.free()
            raise
        self._loaded = loaded
        self._runner, self._session = runner, LlamaSession(runner)
        self._load_seconds = time.perf_counter() - started
        return runner

    def prepare(self, *, max_sequence_length: int | None = None, sampling_params: Any = None) -> int:
        with self._lock:
            if self._closed:
                raise RuntimeError("dense Llama generator is closed")
            if max_sequence_length is not None:
                self.declare_max_sequence_length(max_sequence_length)
            self._ensure_runner()
            return self.max_sequence_length

    def _make_session(self, needed: int, prompt_length: int) -> LlamaSession:
        return self._session

    def close(self) -> None:
        with self._lock, ExitStack() as steps:  # Last to first, and one that fails does not keep the others from running.
            if self._loaded is not None:
                steps.callback(self._loaded.free)
            if self._runner is not None:
                steps.callback(self._runner.close)
            steps.callback(super().close)
            self._loaded = self._runner = self._session = None

    # -- refusals ----------------------------------------------------------
    def validate_length(self, prompt_tokens: int, max_tokens: int) -> None:
        if prompt_tokens > self.max_prompt_tokens:
            raise ValueError(
                f"prompt of {prompt_tokens} tokens exceeds the {self.max_prompt_tokens}-token "
                "prompt bound of the selected dense causal prefill attention and serving context"
            )
        attention_limit = max_dense_prefill_tokens(self.spec, strict=self.strict_arithmetic)
        if attention_limit < self.context_length and prompt_tokens + max(0, max_tokens - 1) > attention_limit:
            raise ValueError(
                f"request needs more than {attention_limit} cached positions; "
                "the selected exact attention kernel exceeds its shared-memory capacity"
            )
        super().validate_length(prompt_tokens, max_tokens)

    def validate_request(self, request: GenerationRequest) -> None:
        super().validate_request(request)
        if request.speculative_mtp_static_eligibility is not None or request.speculative_mtp_automatic:
            raise NotImplementedError(f"{self.family} does not implement speculative MTP")
        if request.kv_storage not in {"auto", "bf16"}:
            raise NotImplementedError(f"{self.family} stores BF16 K/V, not kv_storage={request.kv_storage!r}")


def _make_generator(
    *,
    model_path: str | Path,
    weight_index: WeightIndex,
    model_plugin: Any,
    backend: str,
    max_sequence_length: int | None = None,
    execution_profile: str | None = None,
) -> LlamaDenseGenerator:
    generator = LlamaDenseGenerator(
        model_path=model_path,
        weight_index=weight_index,
        model_plugin=model_plugin,
        backend=backend,
        execution_profile=execution_profile,
    )
    if max_sequence_length is not None:
        generator.declare_max_sequence_length(int(max_sequence_length))
    return generator


def make_llama_dense_generator_gfx1100(**kwargs: Any) -> LlamaDenseGenerator:
    return _make_generator(backend="hip_gfx1100", **kwargs)


def make_llama_dense_generator_gfx1151(**kwargs: Any) -> LlamaDenseGenerator:
    return _make_generator(backend="hip_gfx1151", **kwargs)


register_text_generator(
    model="llama_dense",
    backend="hip_gfx1100",
    quant=_LLAMA_DENSE_QUANT,
    factory=make_llama_dense_generator_gfx1100,
)
register_text_generator(
    model="llama_dense",
    backend="hip_gfx1151",
    quant=_LLAMA_DENSE_QUANT,
    factory=make_llama_dense_generator_gfx1151,
)


__all__ = [
    "LlamaDenseGenerator",
    "make_llama_dense_generator_gfx1100",
    "make_llama_dense_generator_gfx1151",
]
