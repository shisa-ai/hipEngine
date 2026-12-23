"""Calls into the engine, and its outputs in one shape whatever the engine returned."""

from __future__ import annotations

import contextlib
import uuid
from collections.abc import AsyncIterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
from typing import Any

from starlette.concurrency import run_in_threadpool

from hipengine import SamplingParams
from hipengine.generation import (
    DecodeState,
    GenerationOutput,
    GenerationStreamChunk,
    GenerationTelemetry,
    PromptInput,
    TokenLogprob,
    derive_row_seed,
)
from hipengine.server.engine_probes import (
    _engine_speculative_callable,
    _engine_speculative_mtp_callable,
    _engine_speculative_stream_callable,
    _engine_stream_many_callable,
)
from hipengine.server.errors import OpenAIHTTPError
from hipengine.server.request_control import _STREAM_BRIDGE_POOL
from hipengine.server.speculation_routing import (
    _SPECULATIVE_MTP_BATCH_ROUTE,
    _SPECULATIVE_MTP_DEFAULT_ROUTE,
    _SPECULATIVE_PROVIDER_ROUTE,
)


async def _stream_engine_text(
    engine: Any,
    prompt: PromptInput,
    sampling: SamplingParams,
    *,
    route: str = _SPECULATIVE_MTP_DEFAULT_ROUTE,
) -> AsyncIterator[Any]:
    if str(route) == _SPECULATIVE_PROVIDER_ROUTE:
        detailed_streamer = _engine_speculative_stream_callable(engine)
        if detailed_streamer is None:
            raise NotImplementedError(
                "speculative provider streaming is not supported by this engine"
            )
    elif str(route) == _SPECULATIVE_MTP_BATCH_ROUTE:
        detailed_streamer = getattr(
            engine,
            "stream_speculative_mtp_detailed",
            None,
        )
        if not callable(detailed_streamer):
            raise NotImplementedError(
                "speculative MTP streaming is not supported by this engine"
            )
    else:
        detailed_streamer = getattr(engine, "stream_detailed", None)
    if callable(detailed_streamer):
        async with contextlib.aclosing(
            _STREAM_BRIDGE_POOL.stream(lambda: iter(detailed_streamer(prompt, sampling)))
        ) as stream:
            async for item in stream:
                yield _coerce_generation_stream_chunk(item)
        return
    streamer = getattr(engine, "stream", None)
    if not callable(streamer):
        for output in await run_in_threadpool(engine.generate, (prompt,), sampling):
            yield _coerce_generation_stream_chunk(output)
        return
    async with contextlib.aclosing(
        _STREAM_BRIDGE_POOL.stream(lambda: iter(streamer(prompt, sampling)))
    ) as stream:
        async for item in stream:
            yield _coerce_generation_stream_chunk(item)


async def _stream_engine_many(
    engine: Any,
    prompts: Sequence[PromptInput],
    sampling: SamplingParams,
) -> AsyncIterator[GenerationStreamChunk]:
    streamer = _engine_stream_many_callable(engine)
    if streamer is None:
        raise NotImplementedError("multi-row streaming is not supported by this generator")
    async with contextlib.aclosing(
        _STREAM_BRIDGE_POOL.stream(lambda: iter(streamer(tuple(prompts), sampling)))
    ) as stream:
        async for item in stream:
            yield _coerce_generation_stream_chunk(item)


async def _generate_detailed(
    engine: Any,
    prompts: tuple[PromptInput, ...],
    sampling: SamplingParams,
) -> list[Any]:
    detailed = getattr(engine, "generate_detailed", None)
    if callable(detailed):
        return list(await run_in_threadpool(detailed, prompts, sampling))
    return [_coerce_generation_output(item) for item in await run_in_threadpool(engine.generate, prompts, sampling)]


async def _generate_speculative_detailed(
    engine: Any,
    prompts: tuple[PromptInput, ...],
    sampling: SamplingParams,
) -> list[Any]:
    runner = _engine_speculative_callable(engine)
    if runner is None:
        raise NotImplementedError(
            "speculative provider serving is not supported by this engine"
        )
    return list(await run_in_threadpool(runner, prompts, sampling))


async def _generate_speculative_mtp_detailed(
    engine: Any,
    prompts: tuple[PromptInput, ...],
    sampling: SamplingParams,
) -> list[Any]:
    runner = _engine_speculative_mtp_callable(engine)
    if runner is None:
        raise NotImplementedError("speculative MTP serving is not supported by this engine")
    return list(await run_in_threadpool(runner, prompts, sampling))


def _coerce_generation_output(value: Any) -> GenerationOutput:
    if isinstance(value, GenerationOutput):
        return value
    token_logprobs = getattr(value, "token_logprobs", None)
    finish_details = getattr(value, "finish_details", None)
    telemetry = getattr(value, "telemetry", None)
    generated_token_ids = getattr(value, "generated_token_ids", None)
    # A plugin that knows its exact prompt length keeps that count through
    # coercion; dropping it would silently hand the request to the text fallback.
    prompt_tokens = getattr(value, "prompt_tokens", None)
    if (
        token_logprobs is not None
        or finish_details is not None
        or telemetry is not None
        or generated_token_ids is not None
        or prompt_tokens is not None
    ):
        return GenerationOutput(
            text=str(getattr(value, "text", value)),
            token_logprobs=_coerce_token_logprobs(token_logprobs),
            finish_details=finish_details,
            telemetry=telemetry,
            generated_token_ids=generated_token_ids,
            prompt_tokens=prompt_tokens,
        )
    return GenerationOutput(text=str(value))


def _coerce_token_logprobs(value: Any) -> tuple[TokenLogprob, ...]:
    if not value:
        return ()
    tokens: list[TokenLogprob] = []
    for item in value:
        if isinstance(item, TokenLogprob):
            tokens.append(item)
            continue
        if isinstance(item, Mapping):
            raw_top = item.get("top_logprobs", ()) or ()
            top_logprobs = tuple(
                (
                    int(top.get("token_id")),
                    str(top.get("token_text", top.get("token", ""))),
                    float(top.get("logprob")),
                )
                if isinstance(top, Mapping)
                else (int(top[0]), str(top[1]), float(top[2]))
                for top in raw_top
            )
            tokens.append(
                TokenLogprob(
                    token_id=int(item.get("token_id")),
                    token_text=str(item.get("token_text", item.get("token", ""))),
                    logprob=(None if item.get("logprob") is None else float(item.get("logprob"))),
                    top_logprobs=top_logprobs,
                    token_bytes=item.get("token_bytes"),
                    top_token_bytes=item.get("top_token_bytes", ()) or (),
                )
            )
            continue
        tokens.append(
            TokenLogprob(
                token_id=int(getattr(item, "token_id")),
                token_text=str(getattr(item, "token_text", getattr(item, "token", ""))),
                logprob=getattr(item, "logprob", None),
                top_logprobs=tuple(getattr(item, "top_logprobs", ()) or ()),
                token_bytes=getattr(item, "token_bytes", None),
                top_token_bytes=tuple(getattr(item, "top_token_bytes", ()) or ()),
            )
        )
    return tuple(tokens)


def _coerce_generation_stream_chunk(value: Any) -> GenerationStreamChunk:
    if isinstance(value, GenerationStreamChunk):
        return value
    token_logprobs = getattr(value, "token_logprobs", None)
    finish_details = getattr(value, "finish_details", None)
    telemetry = getattr(value, "telemetry", None)
    generated_token_ids = getattr(value, "generated_token_ids", None)
    if (
        token_logprobs is not None
        or finish_details is not None
        or telemetry is not None
        or generated_token_ids is not None
    ):
        return GenerationStreamChunk(
            text=str(getattr(value, "text", value)),
            token_logprobs=_coerce_token_logprobs(token_logprobs),
            finish_details=finish_details,
            telemetry=telemetry,
            generated_token_ids=generated_token_ids,
        )
    if isinstance(value, Mapping) and any(
        key in value
        for key in (
            "text",
            "token_logprobs",
            "finish_details",
            "telemetry",
            "generated_token_ids",
        )
    ):
        return GenerationStreamChunk(
            text=str(value.get("text", "")),
            token_logprobs=_coerce_token_logprobs(value.get("token_logprobs", ())),
            finish_details=value.get("finish_details"),
            telemetry=value.get("telemetry"),
            generated_token_ids=value.get("generated_token_ids"),
        )
    return GenerationStreamChunk(text=str(value))


def _stream_chunk_from_detail(text: str, detail: GenerationOutput | None) -> GenerationStreamChunk | None:
    if detail is None or (
        detail.finish_details is None
        and detail.telemetry is None
        and detail.generated_token_ids is None
    ):
        return None
    return GenerationStreamChunk(
        text=str(text),
        finish_details=detail.finish_details,
        telemetry=detail.telemetry,
        generated_token_ids=detail.generated_token_ids,
    )


def _output_from_stream_chunk(chunk: GenerationStreamChunk | None, text: str) -> GenerationOutput | None:
    if chunk is None or (
        chunk.finish_details is None
        and chunk.telemetry is None
        and chunk.generated_token_ids is None
    ):
        return None
    return GenerationOutput(
        text=str(text),
        finish_details=chunk.finish_details,
        telemetry=chunk.telemetry,
        generated_token_ids=chunk.generated_token_ids,
    )


def _backend_generation_targets(engine: Any) -> tuple[Any, ...]:
    targets: list[Any] = [engine]
    generator = getattr(engine, "_text_generator", None)
    if generator is not None:
        targets.append(generator)
        inner = getattr(generator, "inner", None)
        if inner is not None:
            targets.append(inner)
    return tuple(targets)


def _backend_last_batch_generation(engine: Any) -> Mapping[str, Any] | None:
    for target in _backend_generation_targets(engine):
        batch_generation = getattr(target, "last_batch_generation", None)
        if isinstance(batch_generation, Mapping):
            return batch_generation
    return None


def _backend_scheduler_token_chunks(engine: Any) -> list[dict[str, Any]] | None:
    for target in _backend_generation_targets(engine):
        batch_generation = getattr(target, "last_batch_generation", None)
        if not isinstance(batch_generation, Mapping):
            continue
        raw_chunks = batch_generation.get("scheduler_token_chunks")
        if isinstance(raw_chunks, Sequence) and not isinstance(raw_chunks, (str, bytes, bytearray)):
            chunks = [
                deepcopy(dict(raw_chunk))
                for raw_chunk in raw_chunks
                if isinstance(raw_chunk, Mapping)
            ]
            if chunks:
                return chunks
    return None


def _shape_int(value: Any, *, minimum: int = 0) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= minimum else None


def _backend_actual_group_rows(
    batch_generation: Mapping[str, Any] | None,
    *,
    input_rows: int,
) -> list[int]:
    if batch_generation is not None:
        candidates = batch_generation.get("actual_backend_group_rows")
        if candidates is None:
            candidates = batch_generation.get("group_widths")
        if isinstance(candidates, Sequence) and not isinstance(
            candidates,
            (str, bytes, bytearray),
        ):
            widths = [
                width
                for raw in candidates
                if (width := _shape_int(raw, minimum=1)) is not None
            ]
            if widths and sum(widths) == int(input_rows):
                return widths
        groups = batch_generation.get("groups")
        if isinstance(groups, Sequence) and not isinstance(groups, (str, bytes, bytearray)):
            widths = [
                width
                for group in groups
                if isinstance(group, Mapping)
                and (width := _shape_int(group.get("width"), minimum=1)) is not None
            ]
            if widths and sum(widths) == int(input_rows):
                return widths
    return [int(input_rows)]


def _backend_verifier_rows(batch_generation: Mapping[str, Any] | None) -> int:
    if batch_generation is None:
        return 0
    for key in ("verifier_rows", "target_verify_rows"):
        value = _shape_int(batch_generation.get(key))
        if value is not None:
            return value
    speculative = batch_generation.get("speculative_mtp")
    if isinstance(speculative, Mapping):
        for key in ("verifier_rows", "target_verify_rows", "linear_state_captured_rows"):
            value = _shape_int(speculative.get(key))
            if value is not None:
                return value
    batch_timing = batch_generation.get("batch_timing")
    if isinstance(batch_timing, Mapping):
        value = _shape_int(batch_timing.get("mtp_target_verify_rows"))
        if value is not None:
            return value
    return 0


def _backend_generation_group_shape(engine: Any, *, input_rows: int) -> dict[str, Any]:
    rows = max(1, int(input_rows))
    batch_generation = _backend_last_batch_generation(engine)
    batch_id = None if batch_generation is None else batch_generation.get("batch_id")
    group_id = str(batch_id).strip() if batch_id is not None else ""
    if not group_id:
        group_id = f"backend-{uuid.uuid4().hex}"
    actual_group_rows = _backend_actual_group_rows(batch_generation, input_rows=rows)
    verifier_rows = _backend_verifier_rows(batch_generation)
    return {
        "id": group_id,
        "call_index": 0,
        "prompt_offset": 0,
        "input_rows": rows,
        "actual_group_rows": actual_group_rows,
        "max_actual_group_rows": max(actual_group_rows),
        "verifier_rows": verifier_rows,
    }


def _copy_scheduler_token_chunks(chunks: Sequence[Mapping[str, Any]] | None) -> list[dict[str, Any]] | None:
    if not chunks:
        return None
    copied = [deepcopy(dict(chunk)) for chunk in chunks if isinstance(chunk, Mapping)]
    return copied or None


def _buffered_delta_stream_chunk(
    text: str,
    final_chunk: GenerationStreamChunk | None,
    *,
    phase: str,
    tokens: Mapping[str, int] | None,
) -> GenerationStreamChunk | None:
    telemetry = None if final_chunk is None else final_chunk.telemetry
    if telemetry is None or tokens is None:
        return None
    backend_state = telemetry.decode_state
    token_state = DecodeState.from_stream_tokens(
        phase=phase,
        tokens=tokens,
        row_index=backend_state.row_index,
    )
    return GenerationStreamChunk(
        text=str(text),
        telemetry=GenerationTelemetry(
            decode_state=DecodeState(
                request_id=backend_state.request_id,
                row_index=backend_state.row_index,
                step_index=token_state.step_index,
                prompt_tokens=token_state.prompt_tokens,
                generated_tokens=token_state.generated_tokens,
                phase=token_state.phase,
                reasoning_tokens=token_state.reasoning_tokens,
                answer_tokens=token_state.answer_tokens,
                tool_call_tokens=token_state.tool_call_tokens,
                structured_tokens=token_state.structured_tokens,
                active_processors=backend_state.active_processors,
                sampler_fast_path_blockers=backend_state.sampler_fast_path_blockers,
                sampler_fallback_reason=backend_state.sampler_fallback_reason,
                sampler_mode=backend_state.sampler_mode,
                full_vocab_logits_d2h=backend_state.full_vocab_logits_d2h,
                logits_d2h_bytes=backend_state.logits_d2h_bytes,
                execution_path=backend_state.execution_path,
                native_compact_prefill=backend_state.native_compact_prefill,
                native_caware_decode=backend_state.native_caware_decode,
                serial_decode_fallback=backend_state.serial_decode_fallback,
                native_sampler_rows=backend_state.native_sampler_rows,
                continuation_eligible=token_state.continuation_eligible,
            )
        ),
        generated_token_ids=(
            None if final_chunk is None else final_chunk.generated_token_ids
        ),
    )


def _validate_logprob_details(details: Sequence[GenerationOutput], outputs: Sequence[str]) -> None:
    for output, text in zip(details, outputs, strict=True):
        if text and not output.token_logprobs:
            raise OpenAIHTTPError(
                501,
                "logprobs are not supported by this backend response path",
                error_type="server_error",
                code="unsupported_feature",
                param="logprobs",
            )


def _row_seeds_for_request(seed: int | None, row_count: int) -> tuple[int, ...]:
    return tuple(derive_row_seed(seed, index) for index in range(int(row_count)))


def _coalesce_stream_logprobs(
    chunk: GenerationStreamChunk, pending: list[TokenLogprob],
) -> GenerationStreamChunk:
    """Attach withheld UTF-8 fragment records to the next decoded text delta."""
    pending.extend(chunk.token_logprobs)
    if not chunk.text:
        return chunk
    result = replace(chunk, token_logprobs=tuple(pending))
    pending.clear()
    return result


def _safe_count(counter: Any, text: str) -> int:
    try:
        return max(0, int(counter(text)))
    except Exception:
        return 0
