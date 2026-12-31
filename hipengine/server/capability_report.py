"""What the capabilities endpoint says about the loaded model and engine."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from hipengine.server.config import (
    ServerConfig,
    _CONTINUATION_TTL_SECONDS,
    _LOGGER,
    _model_chat_protocol_target,
    _resolved_generation_surfaces,
    _thinking_close_marker,
)
from hipengine.server.engine_probes import _engine_supports_controlled_streaming
from hipengine.server.json_schema import _JSON_SCHEMA_ANNOTATION_KEYWORDS
from hipengine.server.multimodal import CHAT_IMAGE_FORMATS, chat_image_limits, reads_chat_images
from hipengine.server.request_vocabulary import (
    _CONTINUATION_INELIGIBLE_WHEN,
    _CONTINUATION_UNSUPPORTED_RESUME_FIELDS,
    _GENERATION_SCHEDULER_FAIRNESS_POLICY,
    _GUIDED_CHOICE_FIELD,
    _GUIDED_JSON_FIELD,
    _GUIDED_PATCH_FENCED_POLICIES,
    _GUIDED_PATCH_FENCE_LABELS,
    _GUIDED_PATCH_FIELDS,
    _GUIDED_PATCH_FORMATS,
    _GUIDED_REGEX_FIELD,
    _INVALID_TOOL_CALL_ERROR_MODES,
    _SESSION_COMMIT_MODES,
    _SESSION_CONTEXT_OVERFLOW_POLICIES,
    _SESSION_CONTEXT_OVERFLOW_POLICY_ALIASES,
    _SESSION_STATEFUL_DEFAULT_COMMIT,
    _SESSION_UNSAFE_VISIBLE_REASONS,
    _STRUCTURED_OUTPUT_RESULT_VALIDATION_FAILURE_REASONS,
    _THINKING_EFFORT_DEFAULTS,
    _TOOL_RESULT_VALIDATION_FAILURE_REASONS,
    _UNSUPPORTED_GRAMMAR_FIELDS,
)
from hipengine.server.session_snapshots import CHAT_SESSION_SNAPSHOT_SCHEMA
from hipengine.server.speculation_report import (
    _speculative_mtp_capability,
    _speculative_provider_capability,
)
from hipengine.server.stream_events import TOOL_CALL_ARGUMENT_STREAM_CHARS
from hipengine.server.thinking import _reasoning_control_spec_for_target


def _reasoning_control_fields() -> list[str]:
    return [
        "reasoning_effort",
        "enable_thinking",
        "max_think_tokens",
        "min_answer_tokens",
        "hard_think_cap",
        "soft_close_window",
        "hard_close_message",
        "hard_close_sequence",
        "thinking_token_budget",
        "thinking.allow_unbounded",
        "reasoning.allow_unbounded",
        "chat_template_kwargs",
        "thinking",
        "reasoning",
    ]


def _thinking_effort_defaults_capability() -> dict[str, dict[str, int]]:
    return {name: dict(values) for name, values in _THINKING_EFFORT_DEFAULTS.items()}


def _reasoning_controls_capability(
    *,
    tokenizer_backed: bool,
    engine: Any | None,
    include_diagnostics: bool = False,
) -> dict[str, Any]:
    target = _model_chat_protocol_target(engine)
    spec = _reasoning_control_spec_for_target(target)
    # A model without thinking-budget support refuses budget fields (400) and
    # gets no effort defaults, so nothing below is enforced for it.
    budget = tokenizer_backed and bool(getattr(target, "supports_thinking_budget", True))
    payload: dict[str, Any] = {
        "enabled": True,
        "fields": _reasoning_control_fields(),
        "budget_policy": (
            "prompt_hint_plus_tokenized_soft_and_hard_close" if budget else "prompt_hint_only"
        ),
        "token_budget": budget,
        "token_budget_enforced": budget,
        "effort_defaults": _thinking_effort_defaults_capability() if budget else {},
        "effort_default_clamp": "request_max_tokens_chat_default_or_remaining_context",
        "hard_close_validation": True,
        "hard_close_token_forcing": budget,
        "soft_close_bias": budget,
        "eos_suppression": budget,
    }
    if include_diagnostics:
        payload.update(
            {
                "hard_close_marker": _thinking_close_marker(target),
                "diagnostic_close_token_lowering": budget,
                "diagnostic_initial_state": budget,
            }
        )
    if spec is not None:
        model = spec.capabilities()
        model["supports_thinking_budget"] = bool(
            getattr(target, "supports_thinking_budget", True)
        )
        model["chat_template_family"] = str(
            getattr(target, "chat_template_family", "qwen")
        )
        # How off is enforced. A model whose native off value is only a hint
        # declares reasoning_off_suppress_markers; the engine then also
        # suppresses those tokens, and the native value alone is not trusted.
        suppress = tuple(getattr(target, "reasoning_off_suppress_markers", ()) or ())
        if not spec.supports_off:
            model["off_mechanism"] = None
            model["native_off_guaranteed"] = None
        elif suppress:
            model["off_mechanism"] = "template_and_token_suppression"
            model["native_off_guaranteed"] = False
            model["off_suppressed_markers"] = list(suppress)
        else:
            model["off_mechanism"] = "template"
            model["native_off_guaranteed"] = True
        payload["model"] = model
    return payload


def _tool_schema_subset() -> list[str]:
    return [
        "type",
        "enum",
        "const",
        "references.local_ref",
        "references.$defs",
        "references.definitions",
        "composition.allOf",
        "composition.anyOf",
        "composition.oneOf",
        "composition.not",
        "conditional.if",
        "conditional.then",
        "conditional.else",
        "object.properties",
        "object.patternProperties",
        "object.propertyNames",
        "object.required",
        "object.dependentRequired",
        "object.dependentSchemas",
        "object.additionalProperties=false",
        "object.additionalProperties=schema",
        "object.minProperties",
        "object.maxProperties",
        "array.items",
        "array.contains",
        "array.minItems",
        "array.maxItems",
        "array.minContains",
        "array.maxContains",
        "array.uniqueItems",
        "string.minLength",
        "string.maxLength",
        "string.pattern",
        "number.minimum",
        "number.maximum",
        "number.exclusiveMinimum",
        "number.exclusiveMaximum",
        "number.multipleOf",
    ]


def _tools_capability(
    *,
    tokenizer_backed: bool,
    strict_decoding_backed: bool | None = None,
    tool_parser: Any | None = None,
) -> dict[str, Any]:
    strict_backed = (
        bool(tokenizer_backed)
        if strict_decoding_backed is None
        else bool(strict_decoding_backed)
    )
    capability = {
        "enabled": True,
        "strict_decoding": strict_backed,
        "strict_decoding_scope": (
            "tokenizer_aware_xml_function_envelope"
            if strict_backed
            else "none"
        ),
        "strict_result_validation": True,
        "result_validation_failure_reasons": list(_TOOL_RESULT_VALIDATION_FAILURE_REASONS),
        "invalid_tool_call_error_mode_field": "invalid_tool_call_error_mode",
        "invalid_tool_call_error_modes": list(_INVALID_TOOL_CALL_ERROR_MODES),
        "default_invalid_tool_call_error_mode": "finish_details",
        "hard_error_surfaces": ["http", "sse"],
        "schema_validation": "function_strict",
        "schema_subset": _tool_schema_subset(),
        "unsupported_schema_keywords_rejected": True,
        "annotation_keywords_ignored": list(_JSON_SCHEMA_ANNOTATION_KEYWORDS),
        "format": "qwen_tool_call_xml_with_json_fallback",
        "compatibility_parser_repairs": [
            "qwen35_family_xml_function_envelope",
            "legacy_json_tool_call_body",
            "duplicated_tool_call_start",
            "incomplete_duplicate_tool_prefix_control_residue",
            "outer_qwen_template_control_residue",
        ],
        "malformed_json_compatibility": "invalid_tool_call_when_tools_enabled",
        "strict_malformed_blocks_rejected": True,
        "declared_tool_name_validation": True,
        "transcript_validation": {
            "role_specific_fields": True,
            "assistant_tool_call_ids_unique": True,
            "tool_results_reference_prior_call_ids": True,
            "tool_results_must_resolve_pending_calls_before_non_tool_messages": True,
            "allows_pending_tool_calls_at_transcript_end": True,
            "applies_to_session_snapshots": True,
        },
        "parallel_tool_calls_requires_opt_in": False,
        "parallel_tool_calls": True,
        "streaming_argument_chunks": True,
        "streaming_argument_chunk_chars": TOOL_CALL_ARGUMENT_STREAM_CHARS,
        "no_tool_start_suppression": tokenizer_backed,
        "required_tool_start_forcing": tokenizer_backed,
        "required_tool_start_forcing_scope": (
            "initial_or_after_tokenized_thinking_close" if tokenizer_backed else "none"
        ),
        "specific_tool_name_prefix_forcing": tokenizer_backed,
        "specific_tool_name_prefix_forcing_scope": (
            "atomic_xml_function_header" if tokenizer_backed else "none"
        ),
        "strict_tool_schema_prefix_anchor": False,
        "strict_tool_schema_prefix_anchor_scope": "none",
        "tool_call_close_repair": strict_backed,
        "tool_call_close_repair_scope": (
            "xml_parameter_boundary_suffix_exact_remaining_budget" if strict_backed else "none"
        ),
    }
    parser_capability = getattr(tool_parser, "capabilities", None)
    if isinstance(parser_capability, Mapping):
        capability.update(dict(parser_capability))
    return capability


def _structured_outputs_capability(*, tokenizer_backed: bool, engine=None) -> dict[str, Any]:
    grammar_backed = bool(getattr(_model_chat_protocol_target(engine),"supports_grammar",False))
    return {
        "response_format": True,
        "json_object": True,
        "json_schema": True,
        "guided_json": True,
        "guided_json_modes": ["json_object", "json_schema"],
        "guided_regex": True,
        "guided_regex_match": "fullmatch_after_strip",
        "guided_choice": True,
        "guided_patch": True,
        "guided_diff": True,
        "guided_patch_formats": list(_GUIDED_PATCH_FORMATS),
        "guided_diff_formats": list(_GUIDED_PATCH_FORMATS),
        "guided_patch_fenced_policies": list(_GUIDED_PATCH_FENCED_POLICIES),
        "guided_diff_fenced_policies": list(_GUIDED_PATCH_FENCED_POLICIES),
        "guided_patch_default_fenced_policy": "optional",
        "guided_diff_default_fenced_policy": "optional",
        "guided_patch_fence_labels": list(_GUIDED_PATCH_FENCE_LABELS),
        "guided_diff_fence_labels": list(_GUIDED_PATCH_FENCE_LABELS),
        "strict_decoding": grammar_backed or tokenizer_backed,
        "strict_decoding_scope": ("json_schema_regex_choice_grammar" if grammar_backed
                                 else "root_object_json_syntax" if tokenizer_backed else "none"),
        "strict_result_validation": True,
        "decode_time_close_forcing": (
            "host_json_object_parse_validated_suffix" if tokenizer_backed else "none"
        ),
        "length_finish_structural_validation": "root_object_json_prefix",
        "result_validation_failure_reasons": list(
            _STRUCTURED_OUTPUT_RESULT_VALIDATION_FAILURE_REASONS
        ),
        "schema_validation": "json_schema_subset",
        "schema_subset": _tool_schema_subset(),
        "unsupported_schema_keywords_rejected": True,
        "annotation_keywords_ignored": list(_JSON_SCHEMA_ANNOTATION_KEYWORDS),
    }


def _grammar_capability(engine=None) -> dict[str, Any]:
    enabled = bool(getattr(_model_chat_protocol_target(engine),"supports_grammar",False))
    return {
        "enabled": enabled,
        "strict_decoding": enabled,
        "supported": (["json_object","json_schema","guided_json","guided_regex","guided_choice","model_tool_grammar","grammar","guided_grammar"]
                      if enabled else []),
        "unsupported_fields": (["guided_decoding_backend"] if enabled else list(_UNSUPPORTED_GRAMMAR_FIELDS)),
        "result_validation_only": list(_GUIDED_PATCH_FIELDS) if enabled else [
            "json_object",
            "json_schema",
            _GUIDED_JSON_FIELD,
            _GUIDED_REGEX_FIELD,
            _GUIDED_CHOICE_FIELD,
            *_GUIDED_PATCH_FIELDS,
        ],
    }


def _probe_decode_telemetry(engine: Any | None) -> dict[str, Any]:
    """Read the live decode path without building or warming anything.

    ``/v1/hipengine/decode`` and the capabilities payload both call this so the
    two surfaces cannot disagree about the route the engine is running. A hook
    that raises or returns a non-mapping is reported as unavailable with a
    fixed reason: the hook runs on the decode thread and its message can carry
    device pointers or paths.
    """

    for target in (getattr(engine, "_text_generator", None), engine):
        if target is None:
            continue
        probe = getattr(target, "decode_telemetry", None)
        if not callable(probe):
            continue
        try:
            payload = probe()
        except Exception as exc:
            _LOGGER.warning("decode telemetry hook failed: %s", exc, exc_info=True)
            return {"available": False, "reason": "decode_telemetry_unavailable"}
        if not isinstance(payload, Mapping):
            # A hook that returns a list, string, or None is a bug in the
            # engine, not evidence of a decode path. Fail closed instead of
            # reporting available:true with a fabricated path.
            _LOGGER.warning(
                "decode telemetry hook returned %s, expected a mapping",
                type(payload).__name__,
            )
            return {"available": False, "reason": "decode_telemetry_malformed"}
        return {"available": True, "decode": dict(payload)}
    return {"available": False, "reason": "engine_has_no_decode_telemetry"}


def _decode_capability_summary(engine: Any | None) -> dict[str, Any]:
    """Describe the decode route and its physical-width envelope.

    The envelope is the build's qualification bound, so it is reported even
    before the first request selects a path. The live width comes from the same
    probe the decode endpoint uses. ``ar_batch`` is reported only for an engine
    whose telemetry carries that key, so a provider without the opt-in batch
    path never inherits its envelope.
    """

    probe = _probe_decode_telemetry(engine)
    summary: dict[str, Any] = {
        "telemetry_url": "/v1/hipengine/decode",
        "available": bool(probe["available"]),
        "ar_batch": None,
    }
    if not probe["available"]:
        summary["reason"] = probe["reason"]
        return summary
    decode = probe["decode"]
    summary["path"] = decode.get("decode_path")
    if "ar_batch" not in decode:
        return summary

    # Imported here so the server module keeps no import-time dependency on the
    # provider's batch implementation.
    from hipengine.generation.qwen4_exp_ar_batch import QWEN4_EXP_MAX_BATCH_ROWS

    active = decode.get("ar_batch")
    summary["ar_batch"] = {
        "enabled": True,
        "max_rows": QWEN4_EXP_MAX_BATCH_ROWS,
        "request_capacity": decode.get("request_capacity"),
        "staging_runners": decode.get("staging_runners"),
        "mtp_rows_join_batch": False,
        "active": active,
        "scope": (
            "plain AR rows share one decode step and one paged KV block pool; "
            "MTP rows and requests longer than a batch slot decode on a c1 "
            "staging runner; an automatic MTP row rejoins the batch when other "
            "requests arrive"
        ),
    }
    return summary


def _parallelism_capability() -> dict[str, Any]:
    return {
        "tensor_parallel": {
            "enabled": False,
            "topology": {
                "mode": "single_process",
                "world_size": 1,
                "local_world_size": 1,
                "rank": 0,
                "local_rank": 0,
            },
            "collectives": {
                "available": False,
                "backend": None,
            },
            "unsupported_features": [
                "world_size_gt_1",
                "weight_sharding",
                "kv_cache_sharding",
                "collective_reduce_scatter_all_gather",
                "multi_gpu_graph_capture",
                "cross_rank_session_snapshots",
            ],
        },
    }


def _known_unsupported_fields(engine=None) -> list[str]:
    return _grammar_capability(engine)["unsupported_fields"]


def _admission_capability(config: ServerConfig, *, engine: Any | None = None) -> dict[str, Any]:
    controlled_streaming = _engine_supports_controlled_streaming(engine)
    return {
        "queue": {
            "max_queued_requests": config.max_queued_requests,
            "retry_after_seconds": int(config.queue_retry_after_seconds),
            "rejects_when_full": config.max_queued_requests is not None,
        },
        "active_requests": {
            "max_active_requests": config.max_active_requests,
            "limits_backend_batch_width": config.max_active_requests is not None,
        },
        "chat_sessions": {
            "max_active": config.max_chat_sessions,
            "rejects_new_sessions_when_full": config.max_chat_sessions is not None,
        },
        "streaming": {
            "controlled_model_loop": controlled_streaming,
            "queue_max_chunks": int(config.stream_queue_max_chunks),
            "backpressure_scope": "per_request",
            "shutdown_grace_seconds": float(config.shutdown_grace_seconds),
        },
        "scheduler_fairness": _scheduler_fairness_capability(
            continuous_decode=controlled_streaming
        ),
    }


def _scheduler_fairness_capability(*, continuous_decode: bool = False) -> dict[str, Any]:
    return {
        "policy": _GENERATION_SCHEDULER_FAIRNESS_POLICY,
        "compatible_sampling_coalescing": True,
        "continuous_decode": bool(continuous_decode),
        "preemptive_fairness": False,
    }


def _multimodal_capability(config: "ServerConfig", *, engine: Any | None = None) -> dict[str, Any]:
    """Publish the image scope the route actually enforces.

    The bounds here are the ones the request path applies, so a client can learn
    the accepted transport and the refusals without discovering them by trying.
    """

    attached = bool(
        config.vision_model is not None
        or (engine is not None and getattr(engine, "supports_vision", False))
    )
    target = _model_chat_protocol_target(engine)
    if reads_chat_images(target):
        max_pixels, max_bytes = chat_image_limits(config)
        videos, drafts = (bool(getattr(target, name, False)) for name in ("reads_video_frames", "drafts_image_prompts"))
        return {
            "available": True,
            "transport": "data_url",
            "endpoint": "chat_completions",
            "content_parts": ["text", "image_url", *(["video_frames"] if videos else [])],
            "image_formats": [f"image/{name.lower()}" for name in CHAT_IMAGE_FORMATS],
            "bounds": {
                "max_bytes": max_bytes,
                "max_pixels": max_pixels,
                "require_base64_data_url": True,
                "single_user_message": False,
            },
            "unsupported": ["continuation", *([] if drafts else ["speculative_decoding"]), "remote_url",
                            *([] if videos else ["video_frames"])],
            "reports": {"finish_details": True, "reasoning_content": True},
        }
    return {
        "available": attached,
        "transport": "png_data_url",
        "endpoint": "chat_completions",
        "content_parts": ["text", "image_url", "video_frames"],
        "image_formats": ["image/png"],
        "video_formats": ["image/png frame sequence"],
        "bounds": {
            "max_bytes": 8 * 1024 * 1024,
            "max_side": 1024,
            "require_base64_data_url": True,
            "request_token_limit": 1024,
            "single_user_message": True,
        },
        "unsupported": [
            "stream",
            "n_gt_1",
            "tools",
            "continuation",
            "session",
            "grammar",
            "logprobs",
            "remote_url",
            "jpeg",
        ],
        "reports": {
            "finish_details": True,
            "reasoning_content": True,
            "generated_token_ids": "hipengine.generated_token_ids",
        },
    }


def _session_commit_policy_capability(*, engine: Any | None = None) -> dict[str, Any]:
    target = _model_chat_protocol_target(engine)
    resident_kv = bool(getattr(target, "supports_resident_session_kv", False))
    return {
        "supported": True,
        "stateful": True,
        "resident_state_reuse": resident_kv,
        "storage": (
            "app_local_transcript_plus_single_resident_kv"
            if resident_kv
            else "app_local_transcript"
        ),
        "default": "append_none",
        "stateful_default": _SESSION_STATEFUL_DEFAULT_COMMIT,
        "modes": list(_SESSION_COMMIT_MODES),
        "supported_endpoints": ["chat_completions"],
        "supported_streaming": True,
        "resident_kv_commit": resident_kv,
        **({"resident_kv_capacity": 1} if resident_kv else {}),
        "visible_only_reprefill": False,
        "visible_only_replay": "rerender_app_local_transcript",
        "downgrade_visible_only_on": sorted(_SESSION_UNSAFE_VISIBLE_REASONS),
        "context_overflow_policy": {
            "field": "session.context_overflow_policy",
            "default": "reject",
            "modes": list(_SESSION_CONTEXT_OVERFLOW_POLICIES),
            "aliases": dict(_SESSION_CONTEXT_OVERFLOW_POLICY_ALIASES),
            "auto_clear_transient": {
                "scope": "transient_session_segments",
                "drops_committed_visible_turns": False,
                "drops_request_content": False,
                "current_transient_segment_count": 0,
                "metadata": ["clear_policy", "would_clear_transient", "transient_message_count"],
            },
            "new_session": {
                "scope": "app_local_chat_transcript_prefix",
                "drops_request_content": False,
                "requires_request_only_fit": True,
                "metadata": ["clear_policy", "would_reset_session", "would_drop", "kept_segments"],
            },
            "truncate_oldest_visible": {
                "scope": "app_local_chat_transcript_prefix",
                "drops_request_content": False,
                "requires_valid_rendered_suffix": True,
                "commit": "replace_stored_prefix_on_success",
                "metadata": ["clear_policy", "would_truncate", "would_drop", "kept_segments"],
            },
        },
    }


def _session_continuation_capability() -> dict[str, Any]:
    return {
        "supported": True,
        "stateful": False,
        "resident_state_reuse": False,
        "single_use": True,
        "ttl_seconds": _CONTINUATION_TTL_SECONDS,
        "scoped_to": ["served_model", "endpoint", "tokenizer", "auth_principal", "session_id"],
        "supported_endpoints": ["completions", "chat_completions"],
        "supported_finishes": ["length"],
        "supported_streaming": False,
        "supported_sampling": "deterministic_buffered_only",
        "ineligible_when": list(_CONTINUATION_INELIGIBLE_WHEN),
        "unsupported_resume_fields": list(_CONTINUATION_UNSUPPORTED_RESUME_FIELDS),
    }


def _session_metadata_capability(max_active: int | None = None) -> dict[str, Any]:
    return {
        "supported": True,
        "storage": "app_local_transcript",
        "resident_state_reuse": False,
        "includes_transcript": False,
        "transcript_message_copy": "json_deep_copy",
        "max_active": None if max_active is None else int(max_active),
        "list_endpoint": "/v1/hipengine/sessions",
        "delete_endpoint": "/v1/hipengine/sessions/{session_id}",
        "fork_endpoint": "/v1/hipengine/sessions/{session_id}/fork",
        "fork_resident_state_reuse": False,
        "fork_deep_copies_transcript": True,
        "rollback_endpoint": "/v1/hipengine/sessions/{session_id}/rollback",
        "rollback_target": "message_count",
        "rollback_resident_state_reuse": False,
        "rollback_deep_copies_retained_transcript": True,
        "snapshot_schema": CHAT_SESSION_SNAPSHOT_SCHEMA,
        "snapshot_export_endpoint": "/v1/hipengine/sessions/{session_id}/snapshot",
        "snapshot_restore_endpoint": "/v1/hipengine/sessions/{session_id}/snapshot",
        "snapshot_includes_transcript": True,
        "snapshot_resident_state_reuse": False,
        "snapshot_export_deep_copies_transcript": True,
        "snapshot_includes_tokenizer_metadata": True,
        "snapshot_tokenizer_validation": "when_model_loaded",
    }


def _model_capability_summary(config: ServerConfig | None = None, *, engine: Any | None = None) -> dict[str, Any]:
    surfaces = _resolved_generation_surfaces(engine)
    text_surface = "text" in surfaces
    song_surface = "song" in surfaces
    return {
        "surfaces": list(surfaces),
        "completions": text_surface,
        "chat_completions": text_surface,
        "streaming": text_surface,
        "tools": text_surface,
        "reasoning_controls": text_surface,
        "structured_outputs": text_surface,
        "continuations": text_surface,
        "sessions": text_surface,
        "grammars": False,
        "song_generation": song_surface,
        "speculative_mtp": (
            False
            if config is None
            else bool(_speculative_mtp_capability(config, engine=engine)["serving_route"])
        ),
        "speculative": (
            False
            if config is None
            else bool(_speculative_provider_capability(config, engine=engine)["serving_route"])
        ),
        "tensor_parallel": False,
        "multiple_models": False,
    }


def _choice_telemetry_capability() -> dict[str, Any]:
    return {
        "non_streaming": True,
        "streaming": "stream_options.include_hipengine",
        "decode_state": True,
        "decode_state_fields": [
            "row_index",
            "step_index",
            "prompt_tokens",
            "generated_tokens",
            "phase",
            "continuation_eligible",
            "request_id",
            "reasoning_tokens",
            "answer_tokens",
            "tool_call_tokens",
            "structured_tokens",
            "stop_suffix_state",
            "forced_tokens_pending",
            "forced_token_id",
            "forced_token_reason",
            "forced_tokens_remaining",
            "post_thinking_forced_tokens_pending",
            "post_thinking_forced_token_reason",
            "force_sequence_completion_token_sequences",
            "force_sequence_completion_reason",
            "active_processors",
            "sampler_fast_path_blockers",
            "sampler_fallback_reason",
            "budget_pressure",
            "sampler_mode",
            "full_vocab_logits_d2h",
            "logits_d2h_bytes",
            "execution_path",
            "native_compact_prefill",
            "native_caware_decode",
            "serial_decode_fallback",
            "native_sampler_rows",
        ],
        "timing": "backend_generation_telemetry_when_available",
        "usage": "backend_generation_telemetry_when_available",
        "diagnostics": "backend_generation_telemetry_when_available",
        "source": "backend_generation_telemetry_when_available",
    }
