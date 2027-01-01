"""Top-level user API scaffolding.

The public API stays torch-free. Model-specific generation implementations are resolved
through a registry at call time so backend/quant choices do not become engine branches.
"""

from __future__ import annotations

import os
import inspect
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from numbers import Integral
from pathlib import Path
from typing import Any

from hipengine.kvcache.dms_config import DMSConfig
from hipengine.speculative.candidate_budget import resolve_explicit_candidate_budget_env
from hipengine.speculative.registry import (
    resolve_speculative_provider_candidate_budget,
    speculative_provider_registered,
)
from hipengine.speculative.serving import SpeculativeMTPStaticEligibility

AUTO_QUANT = "auto"
_MTP_HOT_VOCAB_UNSET = object()


def _declare_serving_context(generator: Any, max_sequence_length: int | None) -> None:
    """Publish the serving context this LLM was constructed with.

    ``max_sequence_length`` is a declaration about the resident session, and
    resident sizing reads the generator's own pin. Without this the declaration
    was dropped on the floor: the session was sized by automatic selection, which
    takes the largest context that fits, and the caller's stated bound was
    silently replaced by something larger. Generators without the hook are
    unaffected.
    """

    if max_sequence_length is None:
        return
    declare = getattr(generator, "declare_max_sequence_length", None)
    if callable(declare):
        declare(int(max_sequence_length))


def _declare_serving_capacity(generator: Any, max_active_requests: int | None) -> None:
    """Publish the resident request width before the generator loads weights.

    ``None`` means the capacity will be chosen automatically. Generators use
    the bound to skip weight layouts that only a wider batch would read.
    Generators without the hook are unaffected.
    """

    declare = getattr(generator, "declare_serving_capacity", None)
    if callable(declare):
        declare(None if max_active_requests is None else int(max_active_requests))


def _candidate_budget_owner(generator: Any) -> Any:
    """Return the loaded generator that consumes the candidate depth.

    ``LLM`` holds a service wrapper whose ``inner`` chain ends at the resident
    generator. Reads forward through that chain, but a write to the wrapper
    would leave the consumer reading its own fallback.
    """

    owner = generator
    seen: set[int] = set()
    while id(owner) not in seen:
        seen.add(id(owner))
        inner = getattr(owner, "inner", None)
        if inner is None or inner is owner:
            break
        if not (hasattr(inner, "generate") or hasattr(inner, "inner")):
            break
        owner = inner
    return owner


def _factory_capacity_kwargs(factory, *, max_sequence_length, resident_capacity, vision_max_scratch_bytes=None, prefill_max_scratch_bytes=None, vision_max_seconds=None, **settings):
    """Forward configured limits only to factories that explicitly declare them."""
    try:
        parameters = inspect.signature(factory).parameters
    except (TypeError, ValueError):
        return {}
    return {
        name: value for name,value in (
            ("max_sequence_length",max_sequence_length),("resident_capacity",resident_capacity),
            ("vision_max_scratch_bytes",vision_max_scratch_bytes),
            ("prefill_max_scratch_bytes",prefill_max_scratch_bytes),
            ("vision_max_seconds",vision_max_seconds),*settings.items())
        if value is not None and name in parameters and parameters[name].kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,inspect.Parameter.KEYWORD_ONLY)
    }

_ENGINE_LOOP_GENERATOR_DEFAULT_ENVS = {
    "prefill_decode_policy": "HIPENGINE_PREFILL_DECODE_POLICY",
    "max_prefill_chunk_tokens": "HIPENGINE_MAX_PREFILL_CHUNK_TOKENS",
    "fair_prefill_burst_chunks": "HIPENGINE_FAIR_PREFILL_BURST_CHUNKS",
    "round_prefill_token_budget": "HIPENGINE_ROUND_PREFILL_TOKEN_BUDGET",
    "decode_prefill_token_budget": "HIPENGINE_DECODE_PREFILL_TOKEN_BUDGET",
    "round_decode_row_budget": "HIPENGINE_ROUND_DECODE_ROW_BUDGET",
}

_ENGINE_COMMAND_TIMEOUT_ENV = "HIPENGINE_ENGINE_COMMAND_TIMEOUT_SECONDS"


def _engine_command_timeout_seconds(environ: Mapping[str, str] | None = None) -> float:
    """Resolve the engine-service command budget, environment override first.

    A control command waits behind whatever the single driver thread is already
    doing, so this budget guards liveness rather than bounding engine work.
    """

    from hipengine.generation.engine_service import DEFAULT_COMMAND_TIMEOUT_SECONDS

    env = os.environ if environ is None else environ
    raw = str(env.get(_ENGINE_COMMAND_TIMEOUT_ENV, "")).strip()
    if not raw:
        return DEFAULT_COMMAND_TIMEOUT_SECONDS
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{_ENGINE_COMMAND_TIMEOUT_ENV} must be a number") from exc
    if not value > 0:
        raise ValueError(f"{_ENGINE_COMMAND_TIMEOUT_ENV} must be positive")
    return value


def _server_plain_ar_capacity(
    generator: Any,
    *,
    max_sequence_length: int | None,
) -> int | None:
    """Resolve registry-owned plain-AR residency for one serving context."""

    raw_default = getattr(generator, "server_plain_ar_max_active_requests", None)
    default = None if raw_default is None else int(raw_default)
    if default is not None and default < 1:
        raise ValueError("server_plain_ar_max_active_requests must be positive")
    raw_limits = getattr(
        generator,
        "server_plain_ar_max_active_requests_by_max_sequence_length",
        None,
    )
    if not raw_limits or max_sequence_length is None:
        return default
    if not isinstance(raw_limits, Mapping):
        raise TypeError(
            "server_plain_ar_max_active_requests_by_max_sequence_length must be a mapping"
        )
    requested = int(max_sequence_length)
    if requested <= 0:
        raise ValueError("max_sequence_length must be positive when set")
    limits: list[tuple[int, int]] = []
    for raw_context, raw_capacity in raw_limits.items():
        context = int(raw_context)
        capacity = int(raw_capacity)
        if context <= 0 or capacity <= 0:
            raise ValueError("plain-AR context limits and capacities must be positive")
        limits.append((context, capacity))
    for context, capacity in sorted(limits):
        if requested <= context:
            return capacity
    return default


def _apply_single_request_prefill_chunk_default(
    config: Any,
    generator: Any,
    *,
    resident_capacity: int | None,
    environ: Mapping[str, str] | None = None,
):
    """Use a generator's single-request chunk size when no peer is resident."""

    if resident_capacity != 1:
        return config
    value = getattr(generator, "single_request_max_prefill_chunk_tokens", None)
    if value is None or int(value) <= 0:
        return config
    env = os.environ if environ is None else environ
    if str(env.get("HIPENGINE_MAX_PREFILL_CHUNK_TOKENS", "")).strip():
        return config
    return replace(config, max_prefill_chunk_tokens=int(value))


def _engine_loop_config_with_generator_defaults(
    config: Any,
    generator: Any,
    *,
    environ: Mapping[str, str] | None = None,
):
    """Apply registry-selected defaults without overriding explicit env knobs."""

    defaults = getattr(generator, "engine_loop_config_defaults", None)
    if not defaults:
        return config
    if not isinstance(defaults, Mapping):
        raise TypeError("engine_loop_config_defaults must be a mapping")
    unknown = set(defaults) - set(_ENGINE_LOOP_GENERATOR_DEFAULT_ENVS)
    if unknown:
        raise ValueError(f"unsupported generator engine-loop defaults: {sorted(unknown)!r}")
    env = os.environ if environ is None else environ
    overrides = {
        name: value
        for name, value in defaults.items()
        if not str(env.get(_ENGINE_LOOP_GENERATOR_DEFAULT_ENVS[name], "")).strip()
    }
    # An explicit round budget controls active and idle prefill unless the
    # operator separately selects a decode-active bound. Do not silently layer
    # a model default over that existing control.
    if str(env.get("HIPENGINE_ROUND_PREFILL_TOKEN_BUDGET", "")).strip():
        overrides.pop("decode_prefill_token_budget", None)
    return config if not overrides else replace(config, **overrides)


@dataclass(frozen=True)
class SamplingParams:
    """Sampling parameter container for the public API surface."""

    max_tokens: int = 16
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    logit_bias: Any = ()
    suppress_token_ids: tuple[int, ...] = ()
    min_tokens: int = 0
    eos_token_id: int | None = None
    stop_token_ids: tuple[int, ...] = ()
    stop_token_sequences: tuple[tuple[int, ...], ...] = ()
    forced_tokens_pending: tuple[int, ...] = ()
    forced_token_reason: str | None = None
    post_thinking_forced_tokens_pending: tuple[int, ...] = ()
    post_thinking_forced_token_reason: str | None = None
    force_sequence_completion_token_sequences: tuple[tuple[int, ...], ...] = ()
    force_sequence_completion_reason: str | None = None
    json_object_close_forcing: bool = False
    tool_call_constraint: Any | None = None
    grammar: Mapping[str, Any] | None = None
    thinking_close_token_ids: tuple[int, ...] = ()
    thinking_hard_token_cap: int | None = None
    thinking_soft_close_window: int = 0
    ignore_eos: bool = False
    kv_storage: str = "auto"
    kv_scale_dtype: str = "fp16"
    kv_scale_granularity: str = "per_token_head"
    seed: int | None = None
    row_seeds: tuple[int, ...] = ()
    deadline_at: float | None = None
    cancellation_token: Any | None = field(default=None, compare=False, repr=False)
    resident_session_key: str | None = field(default=None, compare=False, repr=False)
    resident_session_cache_action: str | None = field(
        default=None,
        compare=False,
        repr=False,
    )
    # User-facing explicit request (M7): when true, generate() takes the
    # model-owned speculative MTP route instead of plain autoregressive
    # decoding, and an unsupported model fails rather than downgrading.
    speculative_mtp: bool = False
    speculative_mtp_static_eligibility: SpeculativeMTPStaticEligibility | None = None
    # True when the server chose MTP for this request on its own (``auto``)
    # rather than because the request asked for it. A runner may then return
    # the request to plain decoding when that is faster, for example when
    # other requests arrive; an explicit request keeps its route.
    speculative_mtp_automatic: bool = False
    logprobs: bool = False
    top_logprobs: int = 0

    def __post_init__(self) -> None:
        from hipengine.generation.sampling import normalize_logit_bias_pairs, normalize_stop_token_sequences, validate_sampling_params

        object.__setattr__(self, "max_tokens", int(self.max_tokens))
        object.__setattr__(self, "temperature", float(self.temperature))
        object.__setattr__(self, "top_p", float(self.top_p))
        object.__setattr__(self, "top_k", int(self.top_k))
        object.__setattr__(self, "min_p", float(self.min_p))
        object.__setattr__(self, "repetition_penalty", float(self.repetition_penalty))
        object.__setattr__(self, "presence_penalty", float(self.presence_penalty))
        object.__setattr__(self, "frequency_penalty", float(self.frequency_penalty))
        object.__setattr__(self, "logit_bias", normalize_logit_bias_pairs(self.logit_bias))
        object.__setattr__(self, "suppress_token_ids", tuple(int(token) for token in self.suppress_token_ids))
        object.__setattr__(self, "min_tokens", int(self.min_tokens))
        object.__setattr__(self, "eos_token_id", None if self.eos_token_id is None else int(self.eos_token_id))
        object.__setattr__(self, "stop_token_ids", tuple(int(token) for token in self.stop_token_ids))
        object.__setattr__(self, "stop_token_sequences", normalize_stop_token_sequences(self.stop_token_sequences))
        object.__setattr__(self, "forced_tokens_pending", tuple(int(token) for token in self.forced_tokens_pending))
        object.__setattr__(self, "forced_token_reason", None if self.forced_token_reason is None else str(self.forced_token_reason))
        object.__setattr__(
            self,
            "post_thinking_forced_tokens_pending",
            tuple(int(token) for token in self.post_thinking_forced_tokens_pending),
        )
        object.__setattr__(
            self,
            "post_thinking_forced_token_reason",
            None if self.post_thinking_forced_token_reason is None else str(self.post_thinking_forced_token_reason),
        )
        object.__setattr__(
            self,
            "force_sequence_completion_token_sequences",
            normalize_stop_token_sequences(self.force_sequence_completion_token_sequences),
        )
        object.__setattr__(
            self,
            "force_sequence_completion_reason",
            None if self.force_sequence_completion_reason is None else str(self.force_sequence_completion_reason),
        )
        object.__setattr__(self, "json_object_close_forcing", bool(self.json_object_close_forcing))
        if self.tool_call_constraint is not None:
            from hipengine.generation.constraints import ToolCallConstraintSpec

            constraint = self.tool_call_constraint
            if not isinstance(constraint, ToolCallConstraintSpec):
                if not isinstance(constraint, Mapping):
                    raise TypeError("tool_call_constraint must be ToolCallConstraintSpec or a mapping")
                constraint = ToolCallConstraintSpec(**constraint)
            object.__setattr__(self, "tool_call_constraint", constraint)
        object.__setattr__(
            self,
            "thinking_close_token_ids",
            tuple(int(token) for token in self.thinking_close_token_ids),
        )
        object.__setattr__(
            self,
            "thinking_hard_token_cap",
            None if self.thinking_hard_token_cap is None else int(self.thinking_hard_token_cap),
        )
        object.__setattr__(self, "thinking_soft_close_window", int(self.thinking_soft_close_window))
        object.__setattr__(self, "ignore_eos", bool(self.ignore_eos))
        object.__setattr__(self, "kv_storage", str(self.kv_storage))
        object.__setattr__(self, "kv_scale_dtype", str(self.kv_scale_dtype))
        object.__setattr__(self, "kv_scale_granularity", str(self.kv_scale_granularity))
        object.__setattr__(self, "seed", None if self.seed is None else int(self.seed))
        object.__setattr__(self, "row_seeds", tuple(int(seed) for seed in self.row_seeds))
        object.__setattr__(self, "deadline_at", None if self.deadline_at is None else float(self.deadline_at))
        object.__setattr__(self, "cancellation_token", self.cancellation_token)
        object.__setattr__(
            self,
            "resident_session_key",
            None if self.resident_session_key is None else str(self.resident_session_key),
        )
        object.__setattr__(
            self,
            "resident_session_cache_action",
            None
            if self.resident_session_cache_action is None
            else str(self.resident_session_cache_action),
        )
        if self.speculative_mtp_static_eligibility is not None and not isinstance(
            self.speculative_mtp_static_eligibility,
            SpeculativeMTPStaticEligibility,
        ):
            raise TypeError(
                "speculative_mtp_static_eligibility must be "
                "SpeculativeMTPStaticEligibility or None"
            )
        object.__setattr__(self, "logprobs", bool(self.logprobs))
        object.__setattr__(self, "top_logprobs", int(self.top_logprobs))
        validate_sampling_params(self)


class ResidentPreparationError(RuntimeError):
    """The resident session/KV cache cannot be prepared for this configuration.

    Raised when the generator refuses the requested context, resident slot
    count, or KV policy. It is an operator-level refusal, so the message must
    name the setting that was refused; the server turns it into a structured
    error instead of an opaque 500.
    """


class LLM:
    """Minimal public LLM API.

    Phase-0 generation currently resolves to narrow bring-up implementations registered by
    model/backend/quant. The default ``backend="auto"`` is resolved once to a concrete
    backend before registry lookup; unsupported keys fail explicitly instead of adding
    engine-level backend or quant conditionals.
    """

    def __init__(
        self,
        model: str,
        *,
        backend: str = "auto",
        quant: str = AUTO_QUANT,
        execution_profile: str | None = None,
        ar_packed_decode: bool | None = None,
        ar_stream_decode: bool | None = None,
        max_active_requests: int | None = None,
        max_sequence_length: int | None = None,
        vision_max_scratch_bytes: int | None = None,
        prefill_max_scratch_bytes: int | None = None,
        vision_max_seconds: float | None = None,
        prefix_cache: str | None = None,
        speculative_mtp_serving: str | None = None,
        speculative_provider: str | None = None,
        draft_model: str | None = None,
        speculative_candidate_budget: int | None = None,
        speculative_adaptive_depth: bool | None = None,
        mtp_hot_vocab: str | None = _MTP_HOT_VOCAB_UNSET,
        kv_storage: str | None = None,
        kv_scale_dtype: str | None = None,
        kv_scale_granularity: str | None = None,
        dms_metadata_path: str | None = None,
        vision_model: str | None = None,
        vae_model: str | None = None,
        dms: "DMSConfig | None" = None,
        engine_command_timeout_seconds: float | None = None,
    ) -> None:
        from hipengine.kvcache.dms_serving import resolve_dms_serving_options

        dms_metadata_path, max_active_requests, prefix_cache = resolve_dms_serving_options(
            dms_metadata_path, max_active_requests, prefix_cache, dms=dms
        )
        self.dms_metadata_path = dms_metadata_path
        if dms is not None:
            if not isinstance(dms, DMSConfig):
                raise TypeError("dms must be a DMSConfig")
            if max_active_requests not in (None, 1):
                raise ValueError("DMS compact serving requires max_active_requests=1")
            if kv_storage not in (None, "auto", "bf16", "int8_per_token_head"):
                raise ValueError("DMS compact storage must be bf16 or int8_per_token_head")
            if prefix_cache not in (None, "off"):
                raise ValueError("DMS compact KV has no radix prefix-cache adapter")
            if speculative_mtp_serving not in (None, "off") or speculative_provider is not None:
                raise ValueError("DMS compact KV has no speculative serving adapter")
            max_active_requests = 1
            kv_storage = "bf16" if kv_storage in (None, "auto") else kv_storage
            prefix_cache, speculative_mtp_serving = "off", "off"
        self.dms = dms
        if max_active_requests is not None and int(max_active_requests) <= 0:
            raise ValueError("max_active_requests must be positive when set")
        if max_sequence_length is not None and int(max_sequence_length) <= 0:
            raise ValueError("max_sequence_length must be positive when set")
        if vision_max_scratch_bytes is not None and int(vision_max_scratch_bytes) <= 0:
            raise ValueError("vision_max_scratch_bytes must be positive when set")
        if prefill_max_scratch_bytes is not None and int(prefill_max_scratch_bytes) <= 0:
            raise ValueError("prefill_max_scratch_bytes must be positive when set")
        if vision_max_seconds is not None and not float(vision_max_seconds) > 0:
            raise ValueError("vision_max_seconds must be positive when set")
        provider = (
            None
            if speculative_provider is None
            else str(speculative_provider).strip()
        )
        drafter = None if draft_model is None else str(draft_model).strip()
        if provider == "":
            raise ValueError("speculative_provider must be non-empty when set")
        if drafter == "":
            raise ValueError("draft_model must be non-empty when set")
        # A draft model without a provider is resolved at load time from the
        # model plugin's declared MTP provider (see ``_get_text_generator``).
        if provider is not None and drafter is None:
            raise ValueError("speculative_provider requires draft_model")
        if speculative_candidate_budget is None:
            # The canonical environment setting (or its deprecated alias) is
            # an explicit operator intent, not a fallback for automatic
            # evidence to replace. The server CLI passes the same value as a
            # constructor argument; direct LLM callers that set only the
            # environment reach the same branch here.
            candidate_budget = resolve_explicit_candidate_budget_env()
        else:
            candidate_budget = int(speculative_candidate_budget)
            if candidate_budget <= 0:
                raise ValueError("speculative_candidate_budget must be positive")
        from hipengine.execution_profiles import resolve_requested_execution_profile

        requested_profile = resolve_requested_execution_profile(execution_profile)
        self.model = model
        self.backend = backend
        if ar_packed_decode is not None and not isinstance(ar_packed_decode, bool):
            raise ValueError("ar_packed_decode must be None or a bool")
        self.ar_packed_decode = ar_packed_decode
        if ar_stream_decode is not None and not isinstance(ar_stream_decode, bool):
            raise ValueError("ar_stream_decode must be None or a bool")
        self.ar_stream_decode = ar_stream_decode
        self.quant = quant
        self.execution_profile = (
            None if requested_profile is None else requested_profile.value
        )
        self.max_active_requests = (
            None if max_active_requests is None else int(max_active_requests)
        )
        self.max_sequence_length = (
            None if max_sequence_length is None else int(max_sequence_length)
        )
        self.vision_max_scratch_bytes = (
            None
            if vision_max_scratch_bytes is None
            else int(vision_max_scratch_bytes)
        )
        self.prefill_max_scratch_bytes = (
            None
            if prefill_max_scratch_bytes is None
            else int(prefill_max_scratch_bytes)
        )
        self.vision_max_seconds = (
            None if vision_max_seconds is None else float(vision_max_seconds)
        )
        self.speculative_provider = provider
        self.draft_model = drafter
        self.mtp_hot_vocab = mtp_hot_vocab
        self.speculative_candidate_budget = candidate_budget
        self.speculative_adaptive_depth = speculative_adaptive_depth
        # Set when a speculative head found beside the target was not attached
        # because the registry holds no provider for the loaded layout. Plain
        # decoding is unaffected; an explicit request still fails by name.
        self.speculative_auto_attach: dict[str, Any] | None = None
        self._attached_provider: str | None = None
        # An omitted budget resolves from capability data when the resident
        # generator loads; ``requested`` keeps the caller's intent for reporting.
        self.speculative_candidate_budget_requested = candidate_budget
        self.speculative_candidate_budget_source = (
            "explicit" if candidate_budget is not None else "pending"
        )
        self.kv_storage = None if kv_storage is None else str(kv_storage)
        self.kv_scale_dtype = None if kv_scale_dtype is None else str(kv_scale_dtype)
        self.kv_scale_granularity = (
            None if kv_scale_granularity is None else str(kv_scale_granularity)
        )
        self.vision_model = (
            None if vision_model is None else str(vision_model).strip()
        )
        if self.vision_model == "":
            raise ValueError("vision_model must be non-empty when set")
        self.vae_model = (
            None if vae_model is None else str(vae_model).strip()
        )
        if self.vae_model == "":
            raise ValueError("vae_model must be non-empty when set")
        if engine_command_timeout_seconds is None:
            self.engine_command_timeout_seconds = _engine_command_timeout_seconds()
        else:
            budget = float(engine_command_timeout_seconds)
            if not budget > 0:
                raise ValueError("engine_command_timeout_seconds must be positive when set")
            self.engine_command_timeout_seconds = budget
        if prefix_cache is None:
            self.prefix_cache = None
        else:
            from hipengine.kvcache import resolve_prefix_cache_mode

            self.prefix_cache = resolve_prefix_cache_mode(prefix_cache)
        # P4 (roadmap F2): the MTP serving policy must reach
        # configure_engine_loop, where the packed KV plane lease is skipped
        # only when no plane consumer (MTP verifier included) can appear.
        self.speculative_mtp_serving = (
            None
            if speculative_mtp_serving is None
            else str(speculative_mtp_serving).strip().lower().replace("-", "_")
        )
        self._resolved_backend: str | None = None
        self._resolved_quant: str | None = None
        self._resolved_execution_profile: Any | None = None
        self._weight_index: Any | None = None
        self._model_plugin: Any | None = None
        self._text_generator: Any | None = None

    def generate(
        self,
        prompts: Any,
        sampling_params: SamplingParams | None = None,
    ) -> list[str]:
        prompt_tuple = _normalize_prompts(prompts)
        if not prompt_tuple:
            return []
        return [output.text for output in self.generate_detailed(prompt_tuple, sampling_params)]

    def generate_detailed(
        self,
        prompts: Any,
        sampling_params: SamplingParams | None = None,
    ):
        """Return generated text plus optional per-token metadata."""

        from hipengine.generation import GenerationOutput

        prompt_tuple = _normalize_prompts(prompts)
        if not prompt_tuple:
            return []
        if sampling_params is not None and bool(getattr(sampling_params, "speculative_mtp", False)):
            # An explicit request runs the MTP route or raises naming the
            # capability; it is never folded back into plain autoregressive
            # decoding, which would give the caller a silently different
            # result from the one it asked for.
            return self.generate_speculative_mtp_detailed(prompt_tuple, sampling_params)
        generator = self._get_text_generator()
        request = _generation_request(prompt_tuple, sampling_params or SamplingParams())
        detailed = getattr(generator, "generate_detailed", None)
        if callable(detailed):
            outputs = list(detailed(request))
        else:
            outputs = [GenerationOutput(text=str(item)) for item in generator.generate(request)]
        if len(outputs) != len(prompt_tuple):
            raise RuntimeError(f"generator returned {len(outputs)} outputs for {len(prompt_tuple)} prompts")
        return [output if isinstance(output, GenerationOutput) else GenerationOutput(text=str(output)) for output in outputs]

    def submit_independent_batches_detailed(
        self,
        batches: Sequence[tuple[Sequence[Any], SamplingParams]],
    ) -> tuple[tuple[Any, ...], ...]:
        """Submit ready default-AR batches atomically and return per-child handles.

        This internal serving seam preserves independent child completion while
        ensuring every ready request reaches the resident driver before its next
        model poll. Non-service generators deliberately do not emulate it.
        """

        requests = tuple(
            _generation_request(
                _normalize_prompts(prompts),
                sampling,
            )
            for prompts, sampling in batches
        )
        if any(not request.prompts for request in requests):
            raise ValueError("independent submission batches must contain prompts")
        generator = self._get_text_generator()
        submit = getattr(generator, "submit_request_batches", None)
        if not callable(submit):
            raise NotImplementedError(
                "independent batch submission requires EngineService ownership"
            )
        return tuple(tuple(handles) for handles in submit(requests))

    def count_multimodal_tokens(self, prompt: str, image: Any) -> int | None:
        """Return the model's expanded image-prompt count, or None if unavailable."""

        counter = getattr(self._get_text_generator(), 'count_multimodal_tokens', None)
        return int(counter(prompt, image)) if callable(counter) else None

    def generate_multimodal_detailed(
        self,
        prompt: str,
        image: Any,
        sampling_params: SamplingParams | None = None,
    ):
        """Generate one basic image+text request through a model-owned vision path."""

        from hipengine.generation import GenerationOutput

        generator = self._get_text_generator()
        params = sampling_params or SamplingParams()
        image_prompt = getattr(generator, "image_prompt", None)
        if callable(image_prompt):  # Images are part of its prompts, so this is a request like any other.
            prepared = image_prompt(prompt, image)
            output = self.generate_detailed([prepared], params)[0]
            # The caller has only the text before its images took their tokens.
            return output if output.prompt_tokens is not None else replace(output, prompt_tokens=len(prepared))
        hook = "generate_multimodal_speculative_mtp_detailed" if params.speculative_mtp else "generate_multimodal_detailed"
        detailed = getattr(generator, hook, None)
        if not callable(detailed):
            if params.speculative_mtp:
                raise NotImplementedError("multimodal speculative MTP generation is not implemented")
            raise NotImplementedError("multimodal generation is not supported")
        request = _generation_request((str(prompt),), params)
        output = detailed(prompt, image, request)
        return output if isinstance(output, GenerationOutput) else GenerationOutput(text=str(output))

    def transcribe(self, audio, *, sample_rate=24000, context="", max_new_tokens=256, seed=20260914):
        """Transcribe mono PCM through a model-owned audio generator.

        Returns raw text, validated segments (or None), token IDs and finish
        reason. Context supplies hotwords or other transcription guidance.
        """
        generator = self._get_text_generator()
        transcribe = getattr(generator, "transcribe", None)
        if not callable(transcribe):
            raise NotImplementedError("audio transcription is not supported")
        return transcribe(audio, sample_rate=sample_rate, context=context,
                          max_new_tokens=max_new_tokens, seed=seed)

    def synthesize(self, script, speaker_references, *, sample_rate=24000,
                   max_new_tokens=None, seed=None, cfg_scale=None, cancel=None):
        """Speak ``script`` in the voices of ``speaker_references``.

        ``speaker_references`` is one mono float waveform per speaker in script
        order. Returns PCM, the sample rate and the completion status (``eos``,
        ``length``, ``cancelled`` or ``error``); a cancelled or failed request
        carries the audio produced so far and is not a completed synthesis.
        """
        generator = self._get_text_generator()
        synthesize = getattr(generator, "synthesize", None)
        if not callable(synthesize):
            raise NotImplementedError("speech synthesis is not supported")
        kwargs = {"sample_rate": sample_rate, "max_new_tokens": max_new_tokens,
                  "seed": seed, "cancel": cancel}
        if cfg_scale is not None:
            kwargs["cfg_scale"] = cfg_scale
        return synthesize(script, speaker_references, **kwargs)

    def generate_song(
        self,
        style: str | None = None,
        lyrics: str | None = None,
        *,
        request: Any = None,
        cot: str | None = None,
        seed: int | None = None,
        abc: str | None = None,
        cfg_scale: float | None = None,
        request_id: str | None = None,
        steps: int | None = None,
        context: int | None = None,
        tiled: bool = True,
        cancelled: Callable[[], bool] | None = None,
        on_token: Callable[[str, int], None] | None = None,
        abc_sampling: Any = None,
        semantic_sampling: Any = None,
    ):
        """Generate one song from lyrics and a style prompt through a model-owned path.

        ``style`` and ``lyrics`` are the request; ``cot`` selects the mode (``off``,
        ``melody`` or ``full``), and ``abc`` supplies an external score in the
        symbolic modes. Pass ``request`` instead to send a model-owned request
        object or a mapping of its fields. ``steps`` overrides the product's ODE
        step count, and ``cancelled`` is polled between stages so a disconnected
        client stops the pipeline.

        Returns the model-owned result: ``audio`` is ``[channels, samples]`` FP32
        at ``sample_rate``, alongside the plan, the raw semantic codes, the
        latents, the effective settings, and the checkpoint identities.
        """

        generator = self._get_text_generator()
        generate = getattr(generator, "generate_song", None)
        if not callable(generate):
            raise NotImplementedError("song generation is not supported by this model")
        return generate(
            request,
            style=style,
            lyrics=lyrics,
            cot=cot,
            seed=seed,
            abc=abc,
            cfg_scale=cfg_scale,
            request_id=request_id,
            steps=steps,
            context=context,
            tiled=tiled,
            cancelled=cancelled,
            on_token=on_token,
            abc_sampling=abc_sampling,
            semantic_sampling=semantic_sampling,
        )

    def song_generator(self) -> Any:
        """Return the model-owned song generator for staged use.

        The generator carries the same pipeline one stage at a time
        (``plan``, ``generate_semantic``, ``synthesize``, ``decode``) over one
        resident session, which is what a caller needs to reuse a plan or to
        re-decode saved latents.
        """

        generator = self._get_text_generator()
        if not callable(getattr(generator, "generate_song", None)):
            raise NotImplementedError("song generation is not supported by this model")
        return generator

    def reset(self) -> None:
        """Return a loaded engine to its initial state.

        KV caches, streaming state and the random stream -- everything a request
        leaves behind. Weights stay resident, so this is what makes one engine able
        to serve request after request. A no-op on an engine whose generator has no
        state to reset; unlike the request paths this does not load the model.
        """
        generator = self._text_generator
        if generator is None:
            return
        reset = getattr(generator, "reset", None)
        if not callable(reset):
            raise NotImplementedError("this engine has no resettable state")
        return reset()

    @property
    def generation_surfaces(self) -> tuple[str, ...]:
        """Return the generation surfaces this model declares.

        A surface names what the model produces -- ``text`` for prompt-to-text,
        ``song`` for lyrics-to-audio. Reading the model plugin's declaration is
        what lets a caller route to an implemented path and refuse an unimplemented
        one without matching on the model's name or artifact.
        """

        from hipengine.models import generation_surfaces

        _weight_index, model_plugin = self._load_model_metadata()
        return generation_surfaces(model_plugin)

    @property
    def supports_song_generation(self) -> bool:
        """Whether this model declares the song generation surface."""

        return "song" in self.generation_surfaces

    @property
    def reuses_prompts(self) -> bool | None:
        """Whether the loaded model can go on from a stored prompt. None before it is loaded."""

        return getattr(self._text_generator, "reuses_prompts", None)

    @property
    def supports_vision(self) -> bool:
        generator = self._text_generator
        return bool(generator is not None and getattr(generator, "supports_vision", False))

    def _generator_vision_declaration(self, name: str) -> Any:
        """Read a vision declaration off the wrapped generator.

        ``LLM`` is the object a serving front end holds, but the declarations
        live on the generator it wraps, so a front end that reads them off
        ``LLM`` gets ``None`` and silently falls back to a default it was not
        meant to use.

        An undeclared attribute raises ``AttributeError`` rather than returning
        ``None``, so ``getattr(engine, name, default)`` in a caller still sees
        the absence and applies its own default. That distinction matters:
        Qwen4Exp declares no vision bounds and must keep the caller's default,
        while Surya declares them and must override it.
        """

        generator = self._text_generator
        if generator is None:
            raise AttributeError(name)
        return getattr(generator, name)

    @property
    def vision_max_pixels(self) -> int:
        """Decoded-image ceiling the wrapped generator admits."""

        return self._generator_vision_declaration("vision_max_pixels")

    @property
    def vision_media_input(self) -> str:
        """Media form the wrapped generator accepts (``"items"`` / ``"image_array"``)."""

        return self._generator_vision_declaration("vision_media_input")

    @property
    def vision_uses_chat_template(self) -> bool:
        """Whether image HTTP requests use the model's chat and sampling policy."""

        return self._generator_vision_declaration("vision_uses_chat_template")

    @property
    def vision_prompt_marker(self) -> str:
        """Prompt text the wrapped generator wants where its media sits."""

        return self._generator_vision_declaration("vision_prompt_marker")

    @property
    def vision_video_prompt_marker(self) -> str:
        """Prompt text the wrapped generator wants where its video frames sit."""

        return self._generator_vision_declaration("vision_video_prompt_marker")

    @property
    def vision_default_prompt(self) -> str:
        """Prompt the wrapped generator wants for an image-only request."""

        return self._generator_vision_declaration("vision_default_prompt")

    def generate_speculative_mtp_detailed(
        self,
        prompts: Any,
        sampling_params: SamplingParams | None = None,
    ):
        """Return generated text through a model-owned speculative MTP route."""

        from hipengine.generation import GenerationOutput

        prompt_tuple = _normalize_prompts(prompts)
        if not prompt_tuple:
            return []
        generator = self._get_text_generator()
        supports = getattr(generator, "supports_speculative_mtp", None)
        if supports is not None and not bool(supports):
            raise NotImplementedError("speculative MTP generation is not supported by this generator")
        detailed = getattr(generator, "generate_speculative_mtp_detailed", None)
        if not callable(detailed):
            raise NotImplementedError("speculative MTP generation is not supported by this generator")
        params = self._mtp_sampling_params(
            sampling_params or SamplingParams(), realized_group_rows=len(prompt_tuple),
        )
        request = _generation_request(prompt_tuple, params)
        outputs = list(detailed(request))
        if len(outputs) != len(prompt_tuple):
            raise RuntimeError(f"generator returned {len(outputs)} MTP outputs for {len(prompt_tuple)} prompts")
        return [output if isinstance(output, GenerationOutput) else GenerationOutput(text=str(output)) for output in outputs]

    def stream_speculative_mtp_detailed(
        self,
        prompts: Any,
        sampling_params: SamplingParams | None = None,
    ):
        """Stream committed speculative output through the EngineService path."""

        prompt_tuple = _normalize_prompts(prompts)
        if len(prompt_tuple) != 1:
            raise ValueError("speculative streaming requires exactly one prompt")
        generator = self._get_text_generator()
        stream = getattr(generator, "stream_speculative_mtp_detailed", None)
        if not callable(stream):
            raise NotImplementedError("speculative streaming is not supported by this generator")
        params = self._mtp_sampling_params(
            sampling_params or SamplingParams(), realized_group_rows=len(prompt_tuple),
        )
        request = _generation_request(prompt_tuple, params)
        yield from stream(request)

    def _mtp_sampling_params(
        self, params: SamplingParams, *, realized_group_rows: int,
    ) -> SamplingParams:
        """Resolve request intent for direct callers as the HTTP layer does."""

        if params.speculative_mtp_static_eligibility is not None:
            return params
        from hipengine.generation.sampling import speculative_serving_sampling_mode

        decision = self.resolve_speculative_mtp_serving_plan(
            realized_group_rows=realized_group_rows,
            sampling_mode=speculative_serving_sampling_mode(params),
            kv_storage=str(params.kv_storage),
            memory_fit=True,
            request_mode="explicit",
        )
        if decision is None:
            return params
        eligibility = getattr(decision, "static_eligibility", None)
        if isinstance(decision, Mapping):
            eligibility = decision.get("static_eligibility")
        if isinstance(eligibility, Mapping):
            eligibility = SpeculativeMTPStaticEligibility.from_mapping(eligibility)
        if eligibility is None:
            return params
        if not eligibility.eligible:
            raise NotImplementedError(
                f"requested speculative MTP cannot execute: {eligibility.reason}"
            )
        return replace(params, speculative_mtp_static_eligibility=eligibility)

    @property
    def supports_speculative_mtp(self) -> bool:
        """Whether the resolved generator exposes public speculative MTP generation."""

        generator = self._text_generator
        if generator is None:
            return False
        supports = getattr(generator, "supports_speculative_mtp", None)
        if supports is not None and not bool(supports):
            return False
        return callable(getattr(generator, "generate_speculative_mtp_detailed", None))

    def _resident_capacity(self, generator: Any) -> int:
        """Return the capacity the resident serving cell is sized for."""

        return int(
            getattr(
                generator,
                "resident_capacity",
                self.max_active_requests if self.max_active_requests is not None else 32,
            )
        )

    def _resolve_candidate_budget(
        self,
        generator: Any,
        *,
        target_model: str | None = None,
        backend: str | None = None,
        quant: str | None = None,
    ) -> tuple[int | None, str]:
        """Resolve an omitted candidate budget from capability data.

        An explicit caller value is used unchanged. An omitted one comes from
        the resident artifact's own serving evidence (the deepest depth it
        qualifies for the default physical cell), from an attached speculative
        provider's declared default, or from the generator's own dense-MTP
        default. Registry axes select a provider declaration; they do not become
        backend-specific branches.
        """

        requested = self.speculative_candidate_budget_requested
        if requested is not None:
            return int(requested), "explicit"
        if self.speculative_provider is not None:
            return (
                resolve_speculative_provider_candidate_budget(
                    self.speculative_provider,
                    target_model=target_model,
                    backend=backend,
                    quant=quant,
                ),
                "provider_default",
            )
        evidence_resolver = getattr(
            generator, "max_qualified_speculative_candidate_budget", None
        )
        if callable(evidence_resolver):
            depth = evidence_resolver(
                realized_group_rows=1,
                resident_capacity=self._resident_capacity(generator),
                sampling_mode="greedy_fast",
                kv_storage=str(self.kv_storage or "auto"),
                memory_fit=True,
            )
            if depth is not None:
                return int(depth), "model_plugin_evidence"
        default_resolver = getattr(
            generator, "speculative_candidate_budget_default", None
        )
        if callable(default_resolver):
            return int(default_resolver()), "generator_default"
        return None, "unresolved"

    def _publish_candidate_budget(
        self,
        generator: Any | None = None,
        *,
        target_model: str | None = None,
        backend: str | None = None,
        quant: str | None = None,
    ) -> None:
        """Publish the resolved candidate depth on the loaded owner.

        Evidence describes a physical cell, so an evidence lookup waits until
        the owner declares the capacity it will actually serve: a generator that
        is constructed but not yet prepared has no resident runner and only a
        fallback capacity. A provider default and a generator's own declared
        default do not depend on that, so they publish as soon as the owner is
        constructed. Registry axes are passed when the construction path already
        knows them, so a provider that declares different depths per target or
        quantization resolves its own declaration instead of failing as
        ambiguous.
        """

        owner = generator if generator is not None else self._get_text_generator()
        target = _candidate_budget_owner(owner)
        target.speculative_candidate_budget_is_default = (
            self.speculative_candidate_budget_requested is None
        )
        if self.speculative_candidate_budget_requested is not None:
            target.speculative_candidate_budget = int(
                self.speculative_candidate_budget_requested
            )
            return
        if self.speculative_candidate_budget is not None:
            target.speculative_candidate_budget = int(self.speculative_candidate_budget)
            return
        if self.speculative_provider is None and callable(
            getattr(owner, "max_qualified_speculative_candidate_budget", None)
        ):
            if getattr(owner, "resident_capacity", None) is None:
                return
        budget, source = self._resolve_candidate_budget(
            owner,
            target_model=target_model,
            backend=backend,
            quant=quant,
        )
        self.speculative_candidate_budget = budget
        self.speculative_candidate_budget_source = source
        if budget is not None:
            target.speculative_candidate_budget = int(budget)

    @property
    def speculative_candidate_budget_resolution(self) -> dict[str, Any]:
        """Report the requested and effective candidate depth for operators."""

        return {
            "requested_candidate_budget": self.speculative_candidate_budget_requested,
            "candidate_budget": self.speculative_candidate_budget,
            "candidate_budget_source": self.speculative_candidate_budget_source,
        }

    def resolve_speculative_mtp_serving_plan(
        self,
        *,
        realized_group_rows: int,
        sampling_mode: str,
        kv_storage: str = "auto",
        memory_fit: bool = True,
        request_mode: str = "automatic",
    ):
        """Resolve one model-plugin serving plan before request mutation."""

        generator = self._get_text_generator()
        resolver = getattr(generator, "resolve_speculative_mtp_serving_plan", None)
        if not callable(resolver):
            return None
        # The resident owner is prepared by now, so an omitted depth resolves
        # against the real physical capacity rather than a pre-load fallback.
        self._publish_candidate_budget(generator)
        if self.speculative_candidate_budget is None:
            # No evidence qualified a depth for this cell and the owner declares
            # no default, so there is no typed plan to resolve.
            return None
        resident_capacity = self._resident_capacity(generator)
        return resolver(
            realized_group_rows=int(realized_group_rows),
            resident_capacity=resident_capacity,
            candidate_budget=int(self.speculative_candidate_budget),
            sampling_mode=str(sampling_mode),
            kv_storage=str(kv_storage or "auto"),
            memory_fit=bool(memory_fit),
            request_mode=str(request_mode),
        )

    @property
    def speculative_mtp_sampling_modes(self) -> tuple[str, ...]:
        """Return implemented sampling modes admitted by the serving resolver.

        Evidence may describe additional scopes, but its absence must not hide
        a mode the model plugin declares. Resolve each candidate against the
        loaded engine before advertising it; declarations do not bypass the
        request's backend, storage, depth or resource checks.
        """

        _weight_index, model_plugin = self._load_model_metadata()
        evidence = tuple(
            getattr(model_plugin, "speculative_mtp_serving_evidence", ()) or ()
        )
        scopes = [
            (row.sampling_modes, int(row.realized_group_rows), str(row.kv_storage))
            for row in evidence
        ]
        scopes.extend(
            (declaration.sampling_modes, 1, str(self.kv_storage or declaration.kv_storage))
            for declaration in tuple(
                getattr(model_plugin, "speculative_mtp_serving_implementations", ()) or ()
            )
        )
        admitted: list[str] = []
        for modes, group_rows, storage in scopes:
            for mode in modes:
                mode = str(mode)
                if mode in admitted:
                    continue
                decision = self.resolve_speculative_mtp_serving_plan(
                    realized_group_rows=group_rows,
                    sampling_mode=mode,
                    kv_storage=storage,
                    memory_fit=True,
                )
                if decision is not None and bool(getattr(decision, "admitted", False)):
                    admitted.append(mode)
        return tuple(admitted)

    @property
    def speculative_mtp_serving_capability(self):
        """Resolve the loaded artifact against its model-plugin serving scope.

        Retained evidence is consulted first. A plugin that declares executable
        implementations but keeps no evidence rows is answered from that
        declaration, so the capability banner and the ``enabled`` default route
        read the same capability answer the per-request resolver gives. This is
        the same fallback ``speculative_mtp_sampling_modes`` already applies.
        """

        _weight_index, model_plugin = self._load_model_metadata()
        evidence = tuple(
            getattr(model_plugin, "speculative_mtp_serving_evidence", ()) or ()
        )
        if not evidence:
            declarations = tuple(
                getattr(
                    model_plugin, "speculative_mtp_serving_implementations", ()
                )
                or ()
            )
            for declaration in declarations:
                decision = self.resolve_speculative_mtp_serving_plan(
                    realized_group_rows=1,
                    sampling_mode=str(declaration.sampling_modes[0]),
                    kv_storage=str(self.kv_storage or declaration.kv_storage),
                    memory_fit=True,
                )
                if decision is not None:
                    return decision
            return None
        first_decision = None
        for row in evidence:
            decision = self.resolve_speculative_mtp_serving_plan(
                realized_group_rows=int(row.realized_group_rows),
                sampling_mode=str(row.sampling_modes[0]),
                kv_storage=str(row.kv_storage),
                memory_fit=True,
            )
            if decision is None:
                continue
            if first_decision is None:
                first_decision = decision
            if bool(getattr(decision, "admitted", False)):
                return decision
        return first_decision

    def generate_speculative_detailed(
        self,
        prompts: Any,
        sampling_params: SamplingParams | None = None,
    ):
        """Return output through the explicitly configured speculative provider."""

        from hipengine.generation import GenerationOutput

        prompt_tuple = _normalize_prompts(prompts)
        if not prompt_tuple:
            return []
        generator = self._get_text_generator()
        supports = getattr(generator, "supports_speculative", None)
        detailed = getattr(generator, "generate_speculative_detailed", None)
        if supports is not None and not bool(supports):
            raise NotImplementedError(
                "speculative generation is not supported by this generator"
            )
        if not callable(detailed):
            raise NotImplementedError(
                "speculative generation is not supported by this generator"
            )
        request = _generation_request(
            prompt_tuple,
            sampling_params or SamplingParams(),
        )
        outputs = list(detailed(request))
        if len(outputs) != len(prompt_tuple):
            raise RuntimeError(
                f"generator returned {len(outputs)} speculative outputs for "
                f"{len(prompt_tuple)} prompts"
            )
        return [
            output
            if isinstance(output, GenerationOutput)
            else GenerationOutput(text=str(output))
            for output in outputs
        ]

    def stream_speculative_detailed(
        self,
        prompt: Any,
        sampling_params: SamplingParams | None = None,
    ):
        """Yield chunks through the explicitly configured speculative provider."""

        from hipengine.generation import GenerationStreamChunk
        from hipengine.generation.registry import normalize_prompt_input

        generator = self._get_text_generator()
        supports = getattr(generator, "supports_speculative", None)
        streamer = getattr(generator, "stream_speculative_detailed", None)
        if supports is not None and not bool(supports):
            raise NotImplementedError(
                "speculative streaming is not supported by this generator"
            )
        if not callable(streamer):
            raise NotImplementedError(
                "speculative streaming is not supported by this generator"
            )
        request = _generation_request(
            (normalize_prompt_input(prompt),),
            sampling_params or SamplingParams(),
        )
        stream = iter(streamer(request))
        try:
            for chunk in stream:
                yield GenerationStreamChunk.from_value(chunk)
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                close()

    @property
    def independent_speculative_provider(self) -> str | None:
        """The drafter behind ``speculative`` requests: the one named, or one found beside the model.

        A drafter found for a model with an MTP route serves that route instead.
        """

        if self.speculative_provider is not None:
            return self.speculative_provider
        return None if self.supports_speculative_mtp else self._attached_provider

    @property
    def supports_speculative(self) -> bool:
        """Whether a public speculative provider is attached."""

        if self.independent_speculative_provider is None:
            return False
        generator = self._get_text_generator()
        supports = getattr(generator, "supports_speculative", None)
        if supports is not None and not bool(supports):
            return False
        return callable(getattr(generator, "generate_speculative_detailed", None))

    @property
    def speculative_capabilities(self) -> dict[str, Any]:
        """Return truthful provider metadata without loading model weights."""

        if self.independent_speculative_provider is None:
            return {}
        generator = self._get_text_generator()
        capabilities = getattr(generator, "speculative_capabilities", None)
        if not callable(capabilities):
            return {}
        payload = capabilities()
        if not isinstance(payload, Mapping):
            raise TypeError("speculative_capabilities must return a mapping")
        return dict(payload)

    @property
    def speculative_mtp_verifier_capabilities(self) -> dict[str, Any]:
        """Return the loaded generator's MTP verifier metadata, or ``{}``.

        Unlike ``speculative_capabilities`` this also covers a head the
        generator attached itself (no ``speculative_provider`` named), and it
        never loads weights: before the generator exists it reports nothing.
        """

        generator = self._text_generator
        capabilities = getattr(generator, "speculative_capabilities", None)
        if generator is None or not callable(capabilities):
            return {}
        payload = capabilities()
        if not isinstance(payload, Mapping):
            raise TypeError("speculative_capabilities must return a mapping")
        return dict(payload)

    def stream(
        self,
        prompt: Any,
        sampling_params: SamplingParams | None = None,
    ) -> Iterator[str]:
        """Yield generated text chunks for a single prompt when supported."""

        for chunk in self.stream_detailed(prompt, sampling_params):
            yield str(chunk)

    def stream_detailed(
        self,
        prompt: Any,
        sampling_params: SamplingParams | None = None,
    ):
        """Yield generated text chunks plus optional backend telemetry."""

        generator = self._get_text_generator()
        from hipengine.generation.registry import normalize_prompt_input

        request = _generation_request((normalize_prompt_input(prompt),), sampling_params or SamplingParams())
        from hipengine.generation import GenerationStreamChunk

        detailed_streamer = getattr(generator, "stream_detailed", None)
        if callable(detailed_streamer):
            for chunk in detailed_streamer(request):
                yield GenerationStreamChunk.from_value(chunk)
            return
        streamer = getattr(generator, "stream", None)
        if callable(streamer):
            for chunk in streamer(request):
                yield GenerationStreamChunk.from_value(chunk)
            return

        for text in generator.generate(request):
            yield GenerationStreamChunk(text=str(text))

    def live_loop_snapshot(self) -> dict[str, object] | None:
        """Return live resident-loop observability without forcing model load."""

        generator = self._text_generator
        if generator is None:
            return None
        snapshot = getattr(generator, "live_loop_snapshot", None)
        if not callable(snapshot):
            return None
        payload = snapshot()
        return dict(payload) if isinstance(payload, dict) else None

    def engine_service_health(self) -> dict[str, object] | None:
        """Report resident engine service health without forcing model load.

        Returns None when the configured generator is not served by a shared
        engine service, so a readiness probe can distinguish "no resident
        service" from "resident service stopped serving".
        """

        generator = self._text_generator
        if generator is None:
            return None
        health = getattr(generator, "health", None)
        if not callable(health):
            return None
        try:
            payload = health()
        except Exception:
            return None
        return dict(payload) if isinstance(payload, dict) else None

    def drain_generation_cancellations(self) -> int:
        """Acknowledge queued resident cancellations without forcing model load."""

        generator = self._text_generator
        drainer = None if generator is None else getattr(generator, "drain_cancellations", None)
        if not callable(drainer):
            return 0
        return int(drainer())

    @property
    def server_plain_ar_max_active_requests(self) -> int | None:
        """Return the registry-selected plain-AR HTTP grouping capability."""

        generator = self._text_generator
        if generator is None:
            return None
        return _server_plain_ar_capacity(
            generator,
            max_sequence_length=self.max_sequence_length,
        )

    @property
    def server_mtp_batch_max_active_requests(self) -> int | None:
        """Return the adapter-owned explicit-MTP HTTP grouping width bound."""

        generator = self._text_generator
        if generator is None:
            return None
        value = getattr(generator, "server_mtp_batch_max_active_requests", None)
        if value is None:
            return None
        value = int(value)
        if value < 1:
            raise ValueError("server_mtp_batch_max_active_requests must be positive")
        return value

    @property
    def supports_independent_generation(self) -> bool:
        """Whether one sole model service owns independently completing children."""

        generator = self._text_generator
        return bool(
            generator is not None
            and getattr(generator, "supports_independent_generation", False)
        )

    @property
    def supports_controlled_streaming(self) -> bool:
        """Whether streaming is driven by the shared submit/poll model loop."""

        generator = self._text_generator
        return bool(
            generator is not None
            and getattr(generator, "supports_controlled_streaming", False)
        )

    @property
    def supports_stream_many(self) -> bool:
        """Whether the resolved generator advertises public multi-row streaming."""

        generator = self._text_generator
        if generator is None:
            return False
        return bool(
            getattr(generator, "supports_stream_many", False)
            or getattr(generator, "supports_stream_many_detailed", False)
        )

    def stream_many_detailed(
        self,
        prompts: Any,
        sampling_params: SamplingParams | None = None,
    ):
        """Yield row-indexed stream chunks for multiple prompts when supported."""

        prompt_tuple = _normalize_prompts(prompts)
        if not prompt_tuple:
            return
        generator = self._get_text_generator()
        detailed_streamer = getattr(generator, "stream_many_detailed", None)
        if not callable(detailed_streamer):
            raise NotImplementedError("multi-row streaming is not supported by this generator")
        request = _generation_request(prompt_tuple, sampling_params or SamplingParams())
        from hipengine.generation import GenerationStreamChunk

        for chunk in detailed_streamer(request):
            yield GenerationStreamChunk.from_value(chunk)

    def close(self) -> None:
        """Release the resolved generator's long-lived model resources."""

        generator = self._text_generator
        closer = None if generator is None else getattr(generator, "close", None)
        if callable(closer):
            closer()

    def prepare(
        self,
        *,
        max_sequence_length: int | None = None,
        sampling_params: SamplingParams | None = None,
    ) -> int | None:
        """Eagerly prepare a resident session when the generator supports it.

        Passing ``max_sequence_length=None`` lets generators choose the largest
        context they can preallocate for the selected model/KV policy.
        """

        requested = (
            self.max_sequence_length
            if max_sequence_length is None
            else int(max_sequence_length)
        )
        if requested is not None and requested <= 0:
            raise ValueError("max_sequence_length must be positive when set")
        if self.max_sequence_length is not None and (
            requested is not None and requested > self.max_sequence_length
        ):
            raise ValueError(
                "prepare max_sequence_length exceeds the configured serving context"
            )
        if (
            self.max_sequence_length is None
            and self._text_generator is None
            and requested is not None
        ):
            self.max_sequence_length = requested
        generator = self._get_text_generator()
        preparer = getattr(generator, "prepare", None)
        if not callable(preparer):
            return None
        prepared = preparer(
            max_sequence_length=requested,
            sampling_params=sampling_params or SamplingParams(),
        )
        # The resident runner now exists, so evidence can resolve an omitted
        # candidate depth against the capacity admission will actually use.
        self._publish_candidate_budget(generator)
        return prepared

    def prepare_request_scratch(
        self,
        *,
        max_prompt_tokens: int,
        max_new_tokens: int = 0,
        sampling_params: SamplingParams | None = None,
        max_batch_size: int = 1,
        release_after_probe: bool = True,
    ) -> dict[str, Any] | None:
        """Ask the backend to allocate serving scratch for an admitted request shape.

        Backends that keep lazy prompt/decode workspaces may implement this hook
        so server startup can prove the selected resident context has enough
        transient headroom without decoding to the output limit. Set
        ``sampling_params.speculative_mtp`` to include implemented MTP warmup;
        this probe intent does not change later generation requests.
        """

        generator = self._get_text_generator()
        preparer = getattr(generator, "prepare_request_scratch", None)
        if not callable(preparer):
            return None
        return preparer(
            max_prompt_tokens=max_prompt_tokens,
            max_new_tokens=max_new_tokens,
            sampling_params=sampling_params or SamplingParams(),
            max_batch_size=max_batch_size,
            release_after_probe=release_after_probe,
        )

    def scratch_probe_capacity_estimate(self, *, max_prompt_tokens: int) -> Any | None:
        """Price one temporary scratch-probe session when the backend supports it."""
        generator = self._get_text_generator()
        estimator = getattr(generator, "scratch_probe_capacity_estimate", None)
        if not callable(estimator):
            return None
        return estimator(max_prompt_tokens=max_prompt_tokens)

    def resident_capacity_estimate(
        self,
        *,
        max_batch_size: int = 1,
        requested_context_tokens: int | None = None,
    ) -> Any | None:
        """Price one resident session against current free HIP memory.

        Server startup multiplies this per-session price by the width it is about to
        allocate, so a probe that needs several resident sessions can be reduced
        before it allocates them. Backends without a resident capacity model return
        ``None``, which leaves the caller's width unchanged.
        """

        generator = self._get_text_generator()
        estimator = getattr(generator, "resident_capacity_estimate", None)
        if not callable(estimator):
            return None
        return estimator(
            max_batch_size=max_batch_size,
            requested_context_tokens=requested_context_tokens,
        )

    def dms_output_token_cap(self, prompt_tokens: int) -> int | None:
        """Output tokens a compact DMS request with this prompt can keep.

        ``None`` when the generator does not clamp outputs.
        """

        generator = self._get_text_generator()
        cap = getattr(generator, "dms_output_token_cap", None)
        return cap(int(prompt_tokens)) if callable(cap) else None

    def count_tokens(self, text: str) -> int:
        """Return tokenizer token count when the resolved generator exposes one."""
        precomputed = getattr(text, "token_ids", None)
        if precomputed is not None:
            return len(precomputed)
        generator = self._get_text_generator()
        counter = getattr(generator, "count_tokens", None)
        if not callable(counter):
            raise NotImplementedError("token counting is not supported by this generator")
        return int(counter(str(text)))

    def tokenize(self, text: str) -> tuple[int, ...]:
        """Return tokenizer token ids when the resolved generator exposes them."""
        precomputed = getattr(text, "token_ids", None)
        if precomputed is not None:
            return tuple(int(token) for token in precomputed)
        generator = self._get_text_generator()
        tokenizer = getattr(generator, "tokenize", None)
        if not callable(tokenizer):
            raise NotImplementedError("tokenization is not supported by this generator")
        return tuple(int(token) for token in tokenizer(str(text)))

    def detokenize(self, token_ids: Iterable[int], *, skip_special: bool = False) -> str:
        """Return text for token ids when the resolved generator exposes decoding."""

        ids = tuple(int(token) for token in token_ids)
        generator = self._get_text_generator()
        detokenizer = getattr(generator, "detokenize", None)
        if callable(detokenizer):
            try:
                return str(detokenizer(ids, skip_special=bool(skip_special)))
            except TypeError:
                return str(detokenizer(ids))
        tokenizer = getattr(generator, "tokenizer", None)
        decode = getattr(tokenizer, "decode", None)
        if callable(decode):
            try:
                return str(decode(ids, skip_special=bool(skip_special)))
            except TypeError:
                return str(decode(ids))
        raise NotImplementedError("detokenization is not supported by this generator")

    def _get_text_generator(self) -> Any:
        if self._text_generator is not None:
            return self._text_generator

        from hipengine.generation.construction import ConstructionOwner

        with ConstructionOwner() as ownership:
            generator = self._construct_text_generator(ownership)
            self._text_generator = generator
            ownership.release()
        return self._text_generator

    def _construct_text_generator(self, ownership: Any) -> Any:
        """Build the service while keeping each unpublished owner reachable."""

        from hipengine.generation import (
            EngineService,
            SubmitPollTextGenerator,
            engine_loop_config_from_env,
            register_builtin_generators,
            resolve_text_generator,
        )

        register_builtin_generators()
        weight_index, model_plugin = self._load_model_metadata()
        backend = self._resolve_backend()
        quant = self._resolve_quant(model_plugin)
        factory = resolve_text_generator(
            model=model_plugin.name,
            backend=backend,
            quant=quant,
        )
        profile_resolution = self._resolve_execution_profile(
            model_plugin=model_plugin,
            backend=backend,
            quant=quant,
        )
        base_loop_config = engine_loop_config_from_env()
        factory_kwargs = {
            "model_path": self.model,
            "weight_index": weight_index,
            "model_plugin": model_plugin,
        }
        if self.vision_model is not None:
            factory_kwargs["vision_model_path"] = self.vision_model
        if self.vae_model is not None:
            # The companion decoder checkpoint. YuE2 needs it to turn latents into
            # audio, so it is a model input rather than a server-only setting.
            factory_kwargs["vae_model_path"] = self.vae_model
        effective_factory = factory if profile_resolution is None else (profile_resolution.factory or factory)
        effective_provider, effective_draft_model = _resolve_speculative_owner(
            provider=self.speculative_provider,
            draft_model=self.draft_model,
            model_plugin=model_plugin,
            model=self.model,
            speculative_mtp_serving=self.speculative_mtp_serving,
            backend=backend,
        )
        factory_kwargs.update(_factory_capacity_kwargs(
            effective_factory,kv_storage=self.kv_storage,
            draft_model=effective_draft_model,
            draft_required=self.draft_model is not None or self.speculative_provider is not None,
            max_sequence_length=self.max_sequence_length,
            vision_max_scratch_bytes=self.vision_max_scratch_bytes,
            prefill_max_scratch_bytes=self.prefill_max_scratch_bytes,
            vision_max_seconds=self.vision_max_seconds,
            resident_capacity=(self.max_active_requests if self.max_active_requests is not None
                               else base_loop_config.max_active_requests)))
        try:
            if self.mtp_hot_vocab is not _MTP_HOT_VOCAB_UNSET:
                factory_kwargs["mtp_hot_vocab"] = self.mtp_hot_vocab
            generator = (
                factory(**factory_kwargs)
                if profile_resolution is None
                else profile_resolution.construct_generator(factory, **factory_kwargs)
            )
            ownership.take(generator)
            if self.ar_packed_decode is not None:
                if not hasattr(generator, "ar_packed_decode"):
                    raise NotImplementedError(
                        "the selected generator has no explicit packed AR decode control"
                    )
                generator.ar_packed_decode = self.ar_packed_decode
            if self.ar_stream_decode is not None:
                if not hasattr(generator, "ar_stream_decode"):
                    raise NotImplementedError(
                        "the selected generator has no explicit stream AR decode control"
                    )
                generator.ar_stream_decode = self.ar_stream_decode
            _declare_serving_capacity(generator, self.max_active_requests)
            if self.dms_metadata_path is not None:
                configure_metadata_dms = getattr(generator, "configure_dms", None)
                if not callable(configure_metadata_dms):
                    raise NotImplementedError(
                        "the selected model generator has no DMS sidecar implementation"
                    )
                configure_metadata_dms(self.dms_metadata_path)
            _declare_serving_context(generator, self.max_sequence_length)
        except Exception as exc:
            # Generator construction sizes the resident session, so its
            # refusals are configuration errors, not request faults. Naming the
            # type here keeps every caller (capability probes included) from
            # reporting them as an unhandled failure.
            raise ResidentPreparationError(str(exc)) from exc
        # The loaded resident model owns staged MTP candidate depth. Publish the
        # public LLM setting on that owner before its cold adapter is resolved;
        # model-plugin evidence still decides whether the resulting key admits.
        if self.dms is not None:
            configure_dms = getattr(generator, "configure_dms", None)
            if not callable(configure_dms):
                raise ValueError("this model generator has no compact DMS serving adapter")
            configure_dms(self.dms)
        self._publish_candidate_budget(
            generator,
            target_model=model_plugin.name,
            backend=backend,
            quant=quant,
        )
        if effective_provider is not None:
            requested = (
                self.speculative_provider is not None
                or self.draft_model is not None
                or self.speculative_candidate_budget_requested is not None
            )
            declined = _automatic_provider_decline_reason(
                requested=requested,
                provider=effective_provider,
                target_model=model_plugin.name,
                backend=backend,
                quant=quant,
            )
            if declined is None:
                declined = getattr(generator, "speculative_decline_reason", None)
                if declined is not None and requested:
                    raise ResidentPreparationError(f"cannot draft with {effective_provider}: {declined}")
            if declined is not None:
                self.speculative_auto_attach = {
                    "provider": effective_provider,
                    "draft_model": effective_draft_model,
                    "declined": declined,
                }
                effective_provider = None
        if effective_provider is not None:
            provider_budget = self.speculative_candidate_budget
            if provider_budget is None:
                provider_budget = resolve_speculative_provider_candidate_budget(
                    effective_provider,
                    target_model=model_plugin.name,
                    backend=backend,
                    quant=quant,
                )
            self.speculative_candidate_budget = provider_budget
            from hipengine.speculative.registry import (
                SpeculativeProviderConfig,
                register_builtin_speculative_providers,
                resolve_speculative_provider,
            )

            register_builtin_speculative_providers()
            provider_factory = resolve_speculative_provider(
                provider=effective_provider,
                target_model=model_plugin.name,
                backend=backend,
                quant=quant,
            )
            from hipengine.generation.construction import ConstructionOwner

            with ConstructionOwner() as provider_ownership:
                provider = provider_ownership.take(provider_factory(
                    target_generator=generator,
                    config=SpeculativeProviderConfig(
                        provider=effective_provider,
                        draft_model=effective_draft_model or "",
                        candidate_budget=provider_budget,
                        adaptive_depth=(
                            True if self.speculative_adaptive_depth is None
                            else bool(self.speculative_adaptive_depth)
                        ),
                    ),
                ))
                attach = getattr(generator, "attach_speculative_provider", None)
                if not callable(attach):
                    raise TypeError(
                        "registered target generator cannot attach a speculative provider"
                    )
                attach(provider)
                # Successful attachment makes the target the provider's owner.
                provider_ownership.release()
        self._attached_provider = effective_provider
        loop_config = _engine_loop_config_with_generator_defaults(
            engine_loop_config_from_env(),
            generator,
        )
        if self.kv_storage is not None:
            # Publish the server-configured KV policy so the eager model-load
            # prepare locks it instead of auto-resolving BF16 (which would
            # reject the explicit per-request policy at startup).
            generator.request_kv_policy_hint = (
                self.kv_storage,
                self.kv_scale_dtype or "fp16",
                self.kv_scale_granularity or "per_token_head",
            )
        resident_capacity = self.max_active_requests
        registered_plain_ar_capacity = _server_plain_ar_capacity(
            generator,
            max_sequence_length=self.max_sequence_length,
        )
        has_resident_runner = callable(
            getattr(generator, "create_resident_model_runner", None)
        )
        if registered_plain_ar_capacity is not None and not has_resident_runner:
            # Non-resident compatibility generators still execute one static
            # call. Native resident services separate logical residency from
            # their registered physical kernel widths.
            resident_capacity = (
                registered_plain_ar_capacity
                if resident_capacity is None
                else min(resident_capacity, registered_plain_ar_capacity)
            )
        if self.prefix_cache is not None:
            loop_config = replace(loop_config, prefix_cache=self.prefix_cache)
        if self.speculative_mtp_serving is not None:
            loop_config = replace(
                loop_config,
                speculative_mtp_serving=self.speculative_mtp_serving,
            )
        if resident_capacity is None and has_resident_runner:
            # Unpinned capacity is sized against this GPU's memory: every slot
            # pins state that competes with context on a small card.
            automatic = getattr(generator, "automatic_serving_capacity", None)
            if callable(automatic):
                resident_capacity = automatic(
                    loop_config,
                    max_sequence_length=self.max_sequence_length,
                )
        if resident_capacity is not None:
            loop_config = replace(
                loop_config,
                max_active_requests=resident_capacity,
            )
        loop_config = _apply_single_request_prefill_chunk_default(
            loop_config,
            generator,
            resident_capacity=resident_capacity,
        )
        resident_driver = SubmitPollTextGenerator(
            generator,
            config=loop_config,
        )
        ownership.take(resident_driver)
        service = (
            EngineService(
                resident_driver,
                idle_wait_seconds=0.0,
                command_timeout_seconds=self.engine_command_timeout_seconds,
            )
            if resident_driver.supports_controlled_streaming
            else resident_driver
        )
        return ownership.take(service)

    def _resolve_backend(self) -> str:
        if self._resolved_backend is not None:
            return self._resolved_backend

        from hipengine.kernels.backends import (
            require_backend_device_compatibility,
            resolve_backend,
        )

        resolved = resolve_backend(self.backend, execution_device=True)
        # Refuse an explicit backend the selected device cannot execute before
        # any model load or kernel launch, so a mismatch fails with a named
        # capability error instead of a HIP segmentation fault at first launch.
        # Automatic selection above already used the same device identity.
        require_backend_device_compatibility(resolved)
        self._resolved_backend = resolved
        return self._resolved_backend

    @property
    def resolved_backend(self) -> str:
        """Return the concrete backend key selected for this process."""

        return self._resolve_backend()

    def _resolve_quant(self, model_plugin: Any) -> str:
        if self._resolved_quant is not None:
            return self._resolved_quant
        requested = str(self.quant or AUTO_QUANT).strip() or AUTO_QUANT
        if requested != AUTO_QUANT:
            self._resolved_quant = requested
            return requested
        resolver = getattr(model_plugin, "resolve_default_quant", None)
        default_value = (
            resolver(self._weight_index, model_path=self.model)
            if callable(resolver)
            else getattr(model_plugin, "default_quant", "")
        )
        default_quant = str(default_value or "").strip()
        if not default_quant or default_quant == AUTO_QUANT:
            raise RuntimeError(
                f"model plugin {getattr(model_plugin, 'name', '<unknown>')!r} does not "
                "declare a concrete default_quant; pass quant= explicitly"
            )
        self._resolved_quant = default_quant
        return default_quant

    @property
    def resolved_quant(self) -> str:
        """Return the concrete quant key selected for this model."""

        if self._resolved_quant is None:
            _weight_index, model_plugin = self._load_model_metadata()
            self._resolve_quant(model_plugin)
        assert self._resolved_quant is not None
        return self._resolved_quant

    def _resolve_execution_profile(
        self,
        *,
        model_plugin: Any | None = None,
        backend: str | None = None,
        quant: str | None = None,
    ) -> Any | None:
        if self._resolved_execution_profile is not None:
            return self._resolved_execution_profile
        if model_plugin is None:
            _weight_index, model_plugin = self._load_model_metadata()
        concrete_backend = self._resolve_backend() if backend is None else backend
        concrete_quant = self._resolve_quant(model_plugin) if quant is None else quant
        # Server construction reads this property while it builds the app, before
        # the first generation constructs a generator. Plan registration belongs
        # to the generation path, so refresh the idempotent builtin plans here:
        # pre-load resolution must see the same registry first generation uses.
        # Registration constructs no generator and allocates no device storage.
        from hipengine.generation import register_builtin_generators

        register_builtin_generators()
        from hipengine.execution_profiles import (
            resolve_default_execution_profile,
            resolve_runtime_profile,
        )

        requested = self.execution_profile
        if requested is None:
            # Shipped default: a combination with a certified production plan
            # runs it without the caller naming a profile. A combination with no
            # registered plan keeps the migration path, which is not a profile.
            requested = resolve_default_execution_profile(
                model=model_plugin.name,
                backend=concrete_backend,
                quant=concrete_quant,
            )
            if requested is None:
                return None
        self._resolved_execution_profile = resolve_runtime_profile(
            model=model_plugin.name,
            backend=concrete_backend,
            quant=concrete_quant,
            profile=requested,
        )
        return self._resolved_execution_profile

    @property
    def resolved_execution_profile(self) -> str | None:
        """Return the resolved profile, or ``None`` on the migration path.

        A combination with a certified production plan resolves to
        ``production`` when no profile was requested; a combination with no
        registered plan returns ``None``.
        """

        resolution = self._resolve_execution_profile()
        return None if resolution is None else resolution.profile.value

    @property
    def execution_profile_manifest(self) -> dict[str, Any] | None:
        """Return a plain copy of the immutable resolved variant manifest."""

        resolution = self._resolve_execution_profile()
        if resolution is None:
            return None
        from hipengine.execution_profiles import validate_variant_manifest

        return validate_variant_manifest(resolution.manifest)

    @property
    def execution_profile_manifest_sha256(self) -> str | None:
        """Return the resolved manifest hash without constructing a generator."""

        resolution = self._resolve_execution_profile()
        return None if resolution is None else resolution.manifest_sha256

    @property
    def execution_profile_strict_manifest_sha256(self) -> str | None:
        """Return the strict manifest hash for the resolved profile.

        Direct and server paths report both the selected and the strict
        immutable manifest hashes so provenance can distinguish a candidate
        route from its strict fallback baseline even after resolution.
        """

        resolution = self._resolve_execution_profile()
        return None if resolution is None else resolution.strict_manifest_sha256

    @property
    def execution_profile_fell_back_to_strict(self) -> bool | None:
        """Report whether any selected scope came from the strict plan."""

        resolution = self._resolve_execution_profile()
        return None if resolution is None else bool(resolution.fell_back_to_strict)

    @property
    def execution_profile_qualification_failure(self) -> str | None:
        """Return the failed-plan evidence reason when an explicit plan fell back."""

        resolution = self._resolve_execution_profile()
        return None if resolution is None else resolution.qualification_failure

    def _load_model_metadata(self) -> tuple[Any, Any]:
        if self._weight_index is not None and self._model_plugin is not None:
            return self._weight_index, self._model_plugin

        index, plugin, resolved_path = _resolve_model_metadata(self.model)
        # Store resolved filesystem path so downstream code (tokenizer, runner) gets a
        # real directory instead of an HF model ID string.
        self.model = resolved_path
        self._weight_index = index
        self._model_plugin = plugin
        return index, plugin



def _automatic_provider_decline_reason(
    *,
    requested: bool,
    provider: str,
    target_model: str,
    backend: str,
    quant: str,
) -> str | None:
    """Return why an automatically discovered provider is not attached, or ``None``.

    A head found beside the target is not a request. When the registry holds no
    provider for the target's model, backend, and quantization, plain decoding
    stays available. A requested provider keeps failing by name through the
    resolver instead of being downgraded.
    """

    if requested:
        return None
    if speculative_provider_registered(
        provider=provider, target_model=target_model, backend=backend, quant=quant,
    ):
        return None
    return "no speculative provider registered for this model, backend, and quantization"


def _resolve_speculative_owner(
    *,
    provider: str | None,
    draft_model: str | None,
    model_plugin: Any,
    model: str,
    speculative_mtp_serving: str | None,
    backend: str | None = None,
) -> tuple[str | None, str | None]:
    """Resolve the speculative provider and draft artifact a load attaches.

    An explicit pair is used as given. A draft model alone takes the model
    plugin's declared MTP provider, and a plugin that declares none refuses it
    by name. With neither, a plugin that declares a provider may discover the
    head shipped beside the target artifact, unless MTP serving is ``off``. A
    plugin with a block drafter may name that one when there is no head, or first
    where it says that the block drafter is the faster one on this backend.
    """

    declared_provider = getattr(model_plugin, "speculative_mtp_provider", None)
    if provider is None and draft_model is not None:
        if not declared_provider:
            raise ValueError(
                "draft_model requires speculative_provider: model plugin "
                f"{getattr(model_plugin, 'name', model_plugin)!r} declares no "
                "MTP provider"
            )
        provider_for = getattr(model_plugin, "speculative_provider_for", None)
        if callable(provider_for):
            declared_provider = provider_for(draft_model)
        return str(declared_provider), draft_model
    if provider is not None or draft_model is not None:
        return provider, draft_model
    if speculative_mtp_serving == "off" or not declared_provider:
        return None, None

    def head():
        discover = getattr(model_plugin, "resolve_speculative_mtp_draft_model", None)
        found = discover(model) if callable(discover) else None
        return None if found is None else (str(declared_provider), str(found))

    def block():
        discover = getattr(model_plugin, "resolve_block_draft", None)
        found = discover(model, backend=str(backend)) if callable(discover) else None
        return None if found is None else (str(model_plugin.speculative_provider_for(str(found))), str(found))

    prefers_block = getattr(model_plugin, "prefers_block_draft", None)
    order = (block, head) if callable(prefers_block) and prefers_block(str(backend)) else (head, block)
    return next((found for find in order if (found := find()) is not None), (None, None))


def _generation_request(prompt_tuple: tuple[Any, ...], params: SamplingParams):
    from hipengine.generation import GenerationRequest

    return GenerationRequest(
        prompts=prompt_tuple,
        max_tokens=params.max_tokens,
        temperature=params.temperature,
        top_p=params.top_p,
        top_k=params.top_k,
        min_p=params.min_p,
        repetition_penalty=params.repetition_penalty,
        presence_penalty=params.presence_penalty,
        frequency_penalty=params.frequency_penalty,
        logit_bias=params.logit_bias,
        suppress_token_ids=params.suppress_token_ids,
        min_tokens=params.min_tokens,
        eos_token_id=params.eos_token_id,
        stop_token_ids=params.stop_token_ids,
        stop_token_sequences=params.stop_token_sequences,
        forced_tokens_pending=params.forced_tokens_pending,
        forced_token_reason=params.forced_token_reason,
        post_thinking_forced_tokens_pending=params.post_thinking_forced_tokens_pending,
        post_thinking_forced_token_reason=params.post_thinking_forced_token_reason,
        force_sequence_completion_token_sequences=params.force_sequence_completion_token_sequences,
        force_sequence_completion_reason=params.force_sequence_completion_reason,
        json_object_close_forcing=params.json_object_close_forcing,
        tool_call_constraint=params.tool_call_constraint,
        grammar=params.grammar,
        thinking_close_token_ids=params.thinking_close_token_ids,
        thinking_hard_token_cap=params.thinking_hard_token_cap,
        thinking_soft_close_window=params.thinking_soft_close_window,
        ignore_eos=params.ignore_eos,
        kv_storage=params.kv_storage,
        kv_scale_dtype=params.kv_scale_dtype,
        kv_scale_granularity=params.kv_scale_granularity,
        seed=params.seed,
        row_seeds=params.row_seeds,
        deadline_at=params.deadline_at,
        cancellation_token=params.cancellation_token,
        resident_session_key=params.resident_session_key,
        resident_session_cache_action=params.resident_session_cache_action,
        speculative_mtp_static_eligibility=params.speculative_mtp_static_eligibility,
        speculative_mtp_automatic=bool(params.speculative_mtp_automatic),
        logprobs=params.logprobs,
        top_logprobs=params.top_logprobs,
    )


def _looks_like_gguf_path(path: Path) -> bool:
    if path.is_file():
        return path.suffix.lower() == ".gguf"
    if path.is_dir():
        return any(path.glob("*.gguf"))
    return path.suffix.lower() == ".gguf"


def _resolve_model_metadata(model: str) -> tuple[Any, Any, str]:
    """Resolve ``(weight index, model plugin, model path)`` for a model reference.

    Metadata only: this reads a checkpoint's config and index and never loads
    weights, so a caller that needs to know what a model declares can ask without
    paying for residency.
    """

    from hipengine.loading import (
        discover_gguf_files,
        load_gguf_index,
        load_weight_index,
        resolve_model_path,
    )
    from hipengine.models import resolve_model

    model_path = resolve_model_path(model)
    if _looks_like_gguf_path(model_path):
        gguf_files = discover_gguf_files(model_path)
        # A folder may also hold the model's vision tower, whose architecture is "clip".
        indexes = (load_gguf_index(path) for path in gguf_files)
        index = next((index for index in indexes if index.architecture != "clip"), None)
        if index is None:
            index = load_gguf_index(gguf_files[0])
        plugin = resolve_model(index.architecture or "")
        return index, plugin, str(model_path if len(gguf_files) > 1 else index.path)
    index = load_weight_index(model)
    plugin = resolve_model(_primary_architecture(index.config))
    return index, plugin, str(index.model_path)


def resolve_generation_surfaces(model: str) -> tuple[str, ...]:
    """Return the generation surfaces a model declares, without loading it.

    A server uses this to route a request to an implemented path before any
    weights are resident, which is what keeps the refusal cheap and named rather
    than a failure discovered mid-generation.
    """

    from hipengine.models import generation_surfaces

    _index, plugin, _path = _resolve_model_metadata(model)
    return generation_surfaces(plugin)


def _normalize_prompts(prompts: Any) -> tuple[Any, ...]:
    from hipengine.generation.registry import PreparedPromptInput, normalize_prompt_input

    if isinstance(prompts, (str, PreparedPromptInput)):  # The latter is a sequence of its tokens, but has more to it.
        return (prompts,)
    values = tuple(prompts)
    if values and all(isinstance(token, Integral) and not isinstance(token, bool) for token in values):
        return (normalize_prompt_input(values),)
    return tuple(normalize_prompt_input(prompt) for prompt in values)


def _primary_architecture(config: dict[str, Any]) -> str:
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    architectures = config.get("architectures") or text.get("architectures") or ()
    if architectures:
        return str(architectures[0])
    model_type = str(text.get("model_type", config.get("model_type", "")))
    raise ValueError(f"checkpoint config for model_type {model_type!r} does not declare an architecture")
