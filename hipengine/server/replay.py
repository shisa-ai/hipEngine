"""Redacted replay artifacts written for failed requests."""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from fastapi import Request

from hipengine.server.capability_report import (
    _admission_capability,
    _choice_telemetry_capability,
    _grammar_capability,
    _known_unsupported_fields,
    _parallelism_capability,
    _reasoning_controls_capability,
    _session_commit_policy_capability,
    _session_continuation_capability,
    _session_metadata_capability,
    _structured_outputs_capability,
    _tools_capability,
)
from hipengine.server.chat_prompt import _render_chat_prompt_for_request
from hipengine.server.config import (
    ServerConfig,
    _LOGGER,
    _model_chat_protocol_target,
    _server_model_identity,
)
from hipengine.server.error_payloads import _error_payload
from hipengine.server.prompt_tokens import _count_tokens_strict, _tokenizer_capability_flags
from hipengine.server.request_log import _request_target
from hipengine.server.request_vocabulary import _AGENTIC_REPLAY_FAILURE_REASONS
from hipengine.server.schemas import ChatCompletionRequest
from hipengine.server.speculation_report import (
    _speculative_mtp_capability,
    _speculative_provider_capability,
)


async def _maybe_write_replay_artifact(
    config: ServerConfig,
    request: Request,
    error_payload: Mapping[str, Any] | None,
    *,
    engine: Any | None = None,
    result_payload: Mapping[str, Any] | None = None,
) -> None:
    if not config.replay_dir:
        return
    try:
        body_bytes = await request.body()
        artifact = _build_replay_artifact(
            config,
            request,
            error_payload,
            body_bytes,
            engine=engine,
            result_payload=result_payload,
        )
        _write_replay_artifact(Path(config.replay_dir), artifact)
    except Exception as exc:  # pragma: no cover - best-effort diagnostic path
        _LOGGER.warning("failed to write replay artifact: %s", exc)


async def _maybe_write_agentic_result_replay_artifact(
    config: ServerConfig,
    request: Request,
    response_payload: Mapping[str, Any],
    *,
    engine: Any | None = None,
) -> None:
    if not config.replay_dir:
        return
    result_payload = _agentic_result_replay_payload(response_payload)
    if result_payload is None:
        return
    await _maybe_write_replay_artifact(
        config,
        request,
        None,
        engine=engine,
        result_payload=result_payload,
    )


async def _maybe_write_stream_error_replay_artifact(
    config: ServerConfig,
    request: Request,
    *,
    message: str,
    status_code: int,
    code: str | None,
    param: str | None = None,
    error_type: str = "server_error",
    finish_details: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
    engine: Any | None = None,
    generated_text_chunks: Sequence[str] | None = None,
) -> None:
    if not config.replay_dir:
        return
    result_payload = None
    if generated_text_chunks is not None:
        result_payload = {
            "type": "stream_error_output",
            "generated_text_chunks": _redact_replay_value(
                list(generated_text_chunks),
                redaction=_replay_redaction_mode(config.replay_redaction),
            ),
        }
    await _maybe_write_replay_artifact(
        config,
        request,
        _error_payload(
            message=message,
            error_type=error_type,
            code=code,
            param=param,
            status_code=status_code,
            finish_details=finish_details,
            extra=extra,
        ),
        engine=engine,
        result_payload=result_payload,
    )


def _agentic_result_replay_payload(response_payload: Mapping[str, Any]) -> dict[str, Any] | None:
    choices = response_payload.get("choices")
    if not isinstance(choices, Sequence) or isinstance(choices, (str, bytes, bytearray)):
        return None
    failed_choices: list[dict[str, Any]] = []
    first_details: dict[str, Any] | None = None
    for choice in choices:
        if not isinstance(choice, Mapping):
            continue
        finish_details = choice.get("finish_details")
        if not isinstance(finish_details, Mapping):
            continue
        reason = finish_details.get("reason")
        if reason not in _AGENTIC_REPLAY_FAILURE_REASONS:
            continue
        details = dict(finish_details)
        if first_details is None:
            first_details = details
        failed_choices.append(
            {
                "index": choice.get("index"),
                "finish_reason": choice.get("finish_reason"),
                "finish_details": details,
            }
        )
    if not failed_choices or first_details is None:
        return None
    return {
        "type": "agentic_result_validation",
        "finish_details": first_details,
        "choices": failed_choices,
    }


def _build_replay_artifact(
    config: ServerConfig,
    request: Request,
    error_payload: Mapping[str, Any] | None,
    body_bytes: bytes,
    *,
    engine: Any | None = None,
    result_payload: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    body_json = _decode_replay_body(body_bytes)
    redaction = _replay_redaction_mode(config.replay_redaction)
    finish_details = None
    if error_payload is not None:
        finish_details = error_payload.get("finish_details")
    if result_payload is not None and result_payload.get("finish_details") is not None:
        finish_details = result_payload.get("finish_details")
    artifact = {
        "schema": "hipengine.replay.v1",
        "created": int(time.time()),
        "redaction": {
            "mode": redaction,
            "hash": "sha256" if redaction == "hash" else None,
        },
        "request": {
            "method": request.method,
            "path": _request_target(request),
            "body_sha256": _sha256_text(body_bytes.decode("utf-8", errors="replace")),
            "json": _redact_replay_value(body_json, redaction=redaction),
            "prompt_hashes": _collect_prompt_hashes(body_json),
        },
        "model": _server_model_identity(config, engine),
        "sampling": _replay_sampling_payload(body_json, redaction=redaction),
        "seeds": _replay_seed_payload(body_json),
        "token_counts": _replay_token_counts(body_json, engine, config),
        "finish_details": finish_details,
        "error": (
            None
            if error_payload is None
            else {
                "type": error_payload.get("type"),
                "code": error_payload.get("code"),
                "param": error_payload.get("param"),
                "hipengine": error_payload.get("hipengine"),
            }
        ),
        "capabilities": _replay_capability_snapshot(config, engine=engine),
    }
    if result_payload is not None:
        artifact["result"] = dict(result_payload)
    return artifact


def _write_replay_artifact(directory: Path, artifact: Mapping[str, Any]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    filename = f"{int(time.time() * 1000)}-{uuid.uuid4().hex}.json"
    destination = directory / filename
    payload = json.dumps(artifact, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(payload + "\n", encoding="utf-8")
    temporary.replace(destination)
    return destination


def _decode_replay_body(body: bytes) -> Any:
    if not body:
        return None
    try:
        return json.loads(body.decode("utf-8"))
    except Exception:
        return {"_non_json_body_sha256": _sha256_text(body.decode("utf-8", errors="replace"))}


def _replay_redaction_mode(raw: str | None) -> str:
    mode = "hash" if raw is None or str(raw).strip() == "" else str(raw).strip().lower()
    if mode not in {"hash", "none"}:
        raise ValueError("replay_redaction must be one of: hash, none")
    return mode


def _redact_replay_value(value: Any, *, redaction: str) -> Any:
    if isinstance(value, str):
        if redaction == "none":
            return value
        return {"redacted": "sha256", "sha256": _sha256_text(value), "length": len(value)}
    if isinstance(value, list):
        return [_redact_replay_value(item, redaction=redaction) for item in value]
    if isinstance(value, dict):
        return {
            str(key): _redact_replay_value(item, redaction=redaction)
            for key, item in value.items()
        }
    return value


def _collect_prompt_hashes(value: Any, path: str = "$") -> list[dict[str, Any]]:
    hashes: list[dict[str, Any]] = []
    if isinstance(value, dict):
        for key, item in value.items():
            child_path = f"{path}.{key}"
            if key in {"prompt", "content", "arguments"} and isinstance(item, str):
                hashes.append(_prompt_hash(child_path, item))
            hashes.extend(_collect_prompt_hashes(item, child_path))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            hashes.extend(_collect_prompt_hashes(item, f"{path}[{index}]"))
    elif path.startswith("$.prompt[") and isinstance(value, str):
        hashes.append(_prompt_hash(path, value))
    return hashes


def _prompt_hash(path: str, text: str) -> dict[str, Any]:
    return {
        "path": path,
        "sha256": _sha256_text(text),
        "length": len(text),
    }


def _replay_token_counts(body_json: Any, engine: Any | None, config: ServerConfig) -> dict[str, Any]:
    unavailable = {
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
        "available": False,
    }
    if engine is None:
        return {**unavailable, "unavailable_reason": "engine_not_loaded"}
    count_entries = _replay_completion_prompt_texts(body_json)
    source = "completion_prompt"
    if count_entries is None:
        chat_prompt = _replay_chat_prompt_text(body_json, engine, config)
        if chat_prompt is not None:
            count_entries = [("$.messages", chat_prompt)]
            source = "chat_prompt"
    if count_entries is None:
        return {**unavailable, "unavailable_reason": "unsupported_request_shape"}
    try:
        entries = [
            {"path": path, "token_count": _count_tokens_strict(engine, text)}
            for path, text in count_entries
        ]
    except Exception:
        return {**unavailable, "unavailable_reason": "token_count_failed"}
    prompt_tokens = sum(int(item["token_count"]) for item in entries)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": None,
        "total_tokens": None,
        "available": True,
        "source": source,
        "entries": entries,
    }


def _replay_completion_prompt_texts(body_json: Any) -> list[tuple[str, str]] | None:
    if not isinstance(body_json, Mapping) or "prompt" not in body_json:
        return None
    prompt = body_json.get("prompt")
    if isinstance(prompt, str):
        return [("$.prompt", prompt)]
    if isinstance(prompt, list) and all(isinstance(item, str) for item in prompt):
        return [(f"$.prompt[{index}]", item) for index, item in enumerate(prompt)]
    return None


def _replay_chat_prompt_text(body_json: Any, engine: Any, config: ServerConfig) -> str | None:
    if not isinstance(body_json, Mapping) or "messages" not in body_json:
        return None
    try:
        request = ChatCompletionRequest(**dict(body_json))
        prompt, _thinking = _render_chat_prompt_for_request(
            request,
            chat_default_max_tokens=config.chat_default_max_tokens,
            engine=engine,
            max_context_tokens=config.max_context_tokens,
        )
    except Exception:
        return None
    return prompt


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _replay_sampling_payload(body_json: Any, *, redaction: str) -> dict[str, Any]:
    if not isinstance(body_json, dict):
        return {}
    keys = (
        "max_tokens",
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
        "n",
        "stream",
        "timeout_ms",
        "stop",
        "ignore_eos",
        "reasoning_effort",
        "enable_thinking",
        "max_think_tokens",
        "min_answer_tokens",
        "hard_think_cap",
        "soft_close_window",
        "hard_close_message",
        "hard_close_sequence",
        "chat_template_kwargs",
        "thinking",
        "reasoning",
        "tool_choice",
        "parallel_tool_calls",
        "logprobs",
        "top_logprobs",
        "response_format",
        "guided_json",
        "guided_regex",
        "guided_choice",
        "guided_patch",
        "guided_diff",
        "thinking_token_budget",
    )
    payload = {key: body_json[key] for key in keys if key in body_json}
    return _redact_replay_value(payload, redaction=redaction)


def _replay_seed_payload(body_json: Any) -> dict[str, Any]:
    if not isinstance(body_json, dict):
        return {"seed": None, "row_seeds": []}
    return {"seed": body_json.get("seed"), "row_seeds": []}


def _replay_capability_snapshot(config: ServerConfig, *, engine: Any | None = None) -> dict[str, Any]:
    tokenizer_caps = _tokenizer_capability_flags(engine)
    tokenizer_backed = tokenizer_caps["tokenize"]
    strict_decoding_backed = tokenizer_backed and tokenizer_caps["detokenize"]
    return {
        "model": _server_model_identity(config, engine),
        "context": {
            "configured_max_context_tokens": config.max_context_tokens,
            "chat_default_max_tokens": config.chat_default_max_tokens,
            "chat_default_mode": "auto" if config.chat_default_max_tokens is None else "bounded",
        },
        "features": {
            "chat_completions": True,
            "completions": True,
            "streaming": True,
            "choice_telemetry": _choice_telemetry_capability(),
            "structured_outputs": _structured_outputs_capability(
                tokenizer_backed=strict_decoding_backed,engine=engine
            ),
            "grammars": _grammar_capability(engine),
            "tools": _tools_capability(
                tokenizer_backed=tokenizer_backed,
                strict_decoding_backed=strict_decoding_backed,
                tool_parser=getattr(_model_chat_protocol_target(engine),"chat_tool_parser",None),
            ),
            "reasoning_controls": _reasoning_controls_capability(
                tokenizer_backed=tokenizer_backed,
                engine=engine,
            ),
            "request_timeouts": {
                "timeout_ms": True,
                "cooperative_backend_deadline": True,
                "cooperative_backend_cancel": True,
                "preemptive_decode_cancel": False,
            },
        },
        "sampling": {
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
            "speculative_mtp": _speculative_mtp_capability(config, engine=engine),
            "speculative": _speculative_provider_capability(config, engine=engine),
        },
        "cache": {
            "prefix_cache": config.prefix_cache,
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
        "parallelism": _parallelism_capability(),
        "unsupported_fields": _known_unsupported_fields(engine),
    }
