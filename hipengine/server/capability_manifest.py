"""The manifest served at ``/v1/hipengine/capabilities``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hipengine.generation import NATIVE_GPU_SAMPLER_UNSUPPORTED_CAPABILITIES
from hipengine.server.admission import _engine_supports_stream_logprobs
from hipengine.server.capability_report import (
    _admission_capability,
    _choice_telemetry_capability,
    _decode_capability_summary,
    _grammar_capability,
    _known_unsupported_fields,
    _multimodal_capability,
    _parallelism_capability,
    _reasoning_controls_capability,
    _session_commit_policy_capability,
    _session_continuation_capability,
    _session_metadata_capability,
    _structured_outputs_capability,
    _tools_capability,
)
from hipengine.server.config import (
    ServerConfig,
    _env_flag,
    _model_chat_protocol_target,
    _server_execution_profile,
    _server_model_identity,
)
from hipengine.server.engine_probes import _engine_supports_stream_many, _kv_capability_provenance
from hipengine.server.error_payloads import _error_taxonomy_manifest
from hipengine.server.prompt_tokens import _tokenizer_capability_flags
from hipengine.server.request_log import _effective_hipengine_env
from hipengine.server.request_vocabulary import (
    _LOGPROB_OMISSION_REASON,
    _PROMPT_LOGPROB_OMISSION_REASON,
    _SESSION_CONTEXT_OVERFLOW_POLICIES,
)
from hipengine.server.resident_context import ResidentContext
from hipengine.server.songs import _song_generation_capability
from hipengine.server.speculation_report import _speculative_mtp_capability, _speculative_provider_capability


def capabilities_payload(
    config: ServerConfig, state: Any, context: ResidentContext,
) -> dict[str, Any]:
    engine = getattr(state, "hipengine_llm", None)
    model_identity = _server_model_identity(config, engine)
    tokenizer_caps = _tokenizer_capability_flags(engine)
    chat_protocol_target = _model_chat_protocol_target(engine)
    chat_template_family = str(
        getattr(chat_protocol_target, "chat_template_family", "qwen")
    )
    reasoning_parser_name = str(
        getattr(chat_protocol_target, "reasoning_parser_name", "qwen_tags")
    )
    chat_tool_parser = getattr(chat_protocol_target, "chat_tool_parser", None)
    stream_logprobs = _engine_supports_stream_logprobs(engine)
    configured_context = context.configured_max_tokens()
    cached_context = getattr(state, "hipengine_effective_max_context_tokens", None)
    effective_context = configured_context if configured_context is not None else cached_context
    gguf_native_candidate = Path(str(config.model)).suffix.lower() == ".gguf"
    native_gpu_capability = {
        "enabled": _env_flag(
            "HIPENGINE_QWEN35_NATIVE_SAMPLER",
            default=True,
        ),
        "env": "HIPENGINE_QWEN35_NATIVE_SAMPLER",
        "disable_env": "HIPENGINE_QWEN35_NATIVE_SAMPLER=0",
        "scope": "paro_c1_and_serial_per_slot_c_gt_1",
        "c_gt_1": "serial_per_slot_when_all_rows_supported",
        "true_batched_c_gt_1": False,
        "default_path": True,
        "top_k_max": 64,
        "top_p_min_p": "exact_full_vocab_top_k_0_and_bounded_top_k",
        "selected_logprobs": True,
        "top_logprobs": {
            "full_vocab_top_k_0": True,
            "bounded_top_k": True,
            "max": 64,
            "constraint": "top_k=0 or top_logprobs <= top_k <= 64",
        },
        "processors": [
            "logit_bias",
            "repetition_penalty",
            "presence_penalty",
            "frequency_penalty",
            "suppress_token_ids",
            "min_tokens",
        ],
        "post_selection_controls": [
            "stop_token_ids",
            "stop_token_sequences",
        ],
        "unsupported": list(NATIVE_GPU_SAMPLER_UNSUPPORTED_CAPABILITIES),
    }
    if gguf_native_candidate:
        native_gpu_capability.update(
            {
                "enable_env": "HIPENGINE_QWEN35_NATIVE_SAMPLER=1",
                "scope": "gguf_resident_c1_and_dense_compatible_c_gt_1",
                "c_gt_1": (
                    "single_batched_launch_when_compatible_else_native_rows"
                ),
                "true_batched_c_gt_1": True,
                "default_path": True,
                "unsupported": [
                    capability
                    for capability in NATIVE_GPU_SAMPLER_UNSUPPORTED_CAPABILITIES
                    if capability not in {"true_batched_c_gt_1", "gguf"}
                ],
            }
        )
    return {
        "object": "hipengine.capabilities",
        "effective_env": _effective_hipengine_env(),
        "model": {
            "id": model_identity["id"],
            "path": config.model,
            "backend": model_identity["backend"],
            "quant": model_identity["quant"],
            "kv_capability": _kv_capability_provenance(engine),
            "execution_profile": _server_execution_profile(config, engine),
        },
        "context": {
            "configured_max_context_tokens": configured_context,
            "effective_max_context_tokens": None if effective_context is None else int(effective_context),
            "chat_default_max_tokens": config.chat_default_max_tokens,
            "chat_default_mode": "auto" if config.chat_default_max_tokens is None else "bounded",
            "overflow_policy_field": "session.context_overflow_policy",
            "default_overflow_policy": "reject",
            "overflow_policies": list(_SESSION_CONTEXT_OVERFLOW_POLICIES),
        },
        "tokenizer": {
            "tokenize": tokenizer_caps["tokenize"],
            "detokenize": tokenizer_caps["detokenize"],
            "count_tokens": tokenizer_caps["count_tokens"],
            "name": None if engine is None else type(engine).__name__,
        },
        "chat_template": {
            "family": chat_template_family,
            "reasoning_parser": reasoning_parser_name,
            "reasoning_tags": True,
            "tool_call_tags": True,
        },
        "features": {
            "completions": True,
            "chat_completions": True,
            "streaming": True,
            "stream_options": {
                "include_usage": True,
                "include_hipengine": True,
            },
            "stream_metadata": {
                "metadata_version": 1,
                "events": ["role", "delta", "tool_call", "done", "usage", "error"],
                "timing": [
                    "elapsed_ms",
                    "ttft_ms",
                    "decode_elapsed_ms",
                    "decode_tokens_per_second",
                    "backend_*",
                ],
                "server_wall_timing": True,
                "backend_prefill_timing": "GenerationTelemetry.timing_when_available",
                "choice_phase": True,
                "choice_finish_details": True,
                "choice_generated_token_ids": (
                    "done_event_when_backend_supplies_exact_ids"
                ),
                "choice_token_accounting": tokenizer_caps["count_tokens"],
                "choice_token_accounting_scopes": (
                    ["live_delta", "buffered_delta", "final_choice"]
                    if tokenizer_caps["count_tokens"]
                    else []
                ),
                "choice_decode_state": tokenizer_caps["count_tokens"],
                "choice_decode_state_scopes": (
                    ["live_delta", "buffered_delta", "final_choice"]
                    if tokenizer_caps["count_tokens"]
                    else []
                ),
                "backend_telemetry_scopes": [
                    "live_chunk",
                    "buffered_delta_safe_decode_state",
                    "buffered_done",
                ],
                "live_many_chunks": {
                    "available": _engine_supports_stream_many(engine),
                    "source": "engine.stream_many_detailed",
                    "capability": "engine.supports_stream_many",
                    "requires_row_index": "GenerationTelemetry.decode_state.row_index",
                    "public_surfaces": [
                        "chat_answer_delta",
                        "chat_reasoning_delta",
                    ],
                    "safe_request_shape": {
                        "chat_n_gt_1": True,
                        "tools": False,
                        "structured_outputs": False,
                        "logprobs": False,
                        "stop": False,
                        "continuation": False,
                    },
                    "fallback": "buffered_scheduler_chunks_or_buffered_choice",
                },
                "buffered_scheduler_chunks": {
                    "source": "engine_or_wrapped_generator.last_batch_generation.scheduler_token_chunks",
                    "requires_single_http_request_batch": True,
                    "text_must_reconstruct_public_choice": True,
                    "public_surfaces": [
                        "completion_delta",
                        "chat_answer_delta",
                        "chat_reasoning_delta_without_logprobs",
                        "chat_reasoning_delta_with_private_logprobs",
                        "chat_content_logprob_delta",
                        "chat_structured_delta_validated",
                        "chat_tool_argument_delta_validated",
                    ],
                    "fallback_surfaces": [
                        "coalesced_multi_request_batch",
                        "raw_text_mismatch",
                        "invalid_tool_call",
                        "unmappable_tool_arguments",
                        "structured_validation_failure",
                        "unmappable_logprobs",
                    ],
                    "fallback_diagnostics": [
                        "choices[].hipengine.withheld_scheduler_tool_chunks",
                        "choices[].hipengine.withheld_scheduler_logprob_chunks",
                    ],
                },
                "routing": "stream_options.include_hipengine",
                "kv_pool": "done_and_usage_events_when_engine_exposes_kv_pool_stats",
            },
            "choice_telemetry": _choice_telemetry_capability(),
            "generation_shape": {
                "non_streaming": True,
                "response_path": "hipengine.generation_shape",
                "schema_version": 1,
                "route_cap_scope": "queue_requests",
                "separates": [
                    "automatic_route_decision",
                    "route_cap",
                    "queue_group_requests",
                    "queue_group_prompt_rows",
                    "backend_group_rows",
                    "verifier_rows",
                ],
                "streaming": False,
            },
            "exact_token_prompts": {
                "completions": True,
                "request_forms": ["token_ids", "token_id_rows"],
                "direct_api": "LLM.generate_detailed/stream_detailed(token_id_rows, sampling_params)",
                "streaming": True,
                "streaming_mode": {
                    "single_row": "live",
                    "multiple_rows": "buffered",
                },
                "echo": False,
                "response_identity": "hipengine.prompt_token_accounting",
                "generated_id_oracle": "hipengine.token_accounting.choice_generated_token_ids",
            },
            "structured_outputs": _structured_outputs_capability(
                tokenizer_backed=(
                    tokenizer_caps["tokenize"] and tokenizer_caps["detokenize"]
                ),engine=engine
            ),
            "grammars": _grammar_capability(engine),
            "finish_details": True,
            "token_diagnostics": {
                "tokenize": tokenizer_caps["tokenize"],
                "detokenize": tokenizer_caps["detokenize"],
                "count_tokens": tokenizer_caps["count_tokens"],
                "fit_context": tokenizer_caps["count_tokens"],
                "session_aware_chat": tokenizer_caps["count_tokens"],
            },
            "tools": _tools_capability(
                tokenizer_backed=tokenizer_caps["tokenize"],
                strict_decoding_backed=(
                    tokenizer_caps["tokenize"] and tokenizer_caps["detokenize"]
                ),
                tool_parser=chat_tool_parser,
            ),
            "multimodal": _multimodal_capability(config, engine=engine),
            "reasoning_controls": _reasoning_controls_capability(
                tokenizer_backed=tokenizer_caps["tokenize"],
                engine=engine,
                include_diagnostics=True,
            ),
            "logprobs": {
                "completions": True,
                "chat": True,
                "top_logprobs_max": 20,
                "streaming": "live_chunk_metadata" if stream_logprobs else "buffered",
                "live_chunk_metadata": stream_logprobs,
                "live_chunk_metadata_capability": "engine.supports_stream_logprobs",
                "chat_reasoning_private_stream_metadata": "choices[].hipengine.reasoning_logprobs",
                "requires_backend_token_metadata": True,
                "omission_reasons": [_LOGPROB_OMISSION_REASON, _PROMPT_LOGPROB_OMISSION_REASON],
                "missing_backend_metadata_error": {
                    "code": "unsupported_feature",
                    "status_code": 501,
                    "param": "logprobs",
                },
            },
            "request_timeouts": {
                "timeout_ms": True,
                "default_timeout_ms": config.request_timeout_ms,
                "client_disconnect": True,
                "cooperative_backend_deadline": True,
                "cooperative_backend_cancel": True,
                "preemptive_decode_cancel": False,
            },
        },
        "sampling": {
            "modes": ["greedy", "temperature"],
            "execution_modes": [
                "greedy_fast",
                "processed_argmax",
                "host_logits_sample",
                "gpu_sample",
            ],
            "parameters": [
                "temperature",
                "top_p",
                "top_k",
                "min_p",
                "repetition_penalty",
                "presence_penalty",
                "frequency_penalty",
                "logit_bias",
                "suppress_token_ids",
                "min_tokens",
                "eos_token_id",
                "json_object_close_forcing",
                "seed",
                "n",
                "stop",
            ],
            "native_gpu": native_gpu_capability,
            "speculative_mtp": _speculative_mtp_capability(config, engine=engine),
            "speculative": _speculative_provider_capability(config, engine=engine),
        },
        "cache": {
            "prefix_cache": ("unsupported" if getattr(engine, "reuses_prompts", None) is False
                             else state.hipengine_prefix_cache_mode),
            "kv_storage": config.kv_storage,
            "kv_scale_dtype": config.kv_scale_dtype,
            "kv_scale_granularity": config.kv_scale_granularity,
        },
        "sessions": {
            "resident_context": True,
            "commit_policy": _session_commit_policy_capability(engine=engine),
            "continuations": _session_continuation_capability(),
            "metadata": _session_metadata_capability(config.max_chat_sessions),
        },
        "admission": _admission_capability(config, engine=engine),
        "song_generation": _song_generation_capability(config, engine=engine),
        "routing": {
            "loaded_model_count": 0 if engine is None else 1,
            "multiple_models": False,
        },
        "parallelism": _parallelism_capability(),
        "decode": _decode_capability_summary(engine),
        "errors": _error_taxonomy_manifest(),
        "unsupported_fields": _known_unsupported_fields(engine),
    }
