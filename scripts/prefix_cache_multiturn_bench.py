#!/usr/bin/env python3
"""Measure GGUF prefix caching on realistic multi-turn serving workloads.

Prefix reuse only pays when a request's prompt contains an earlier request's
prompt verbatim.  The two transcript styles real clients use behave
differently:

* ``cumulative`` - the client resends the whole transcript, including the
  assistant text the model itself produced (chat APIs, ShareGPT lanes).
* ``fixture`` - the client rebuilds the transcript with its own normalized
  assistant/tool-call text (agentic coding clients, the frozen A2 packet).

Lanes:

* ``sharegpt`` - pinned real ShareGPT conversations from
  ``benchmarks/prompts/qwen38-sharegpt-soak-v1.json``, run cumulatively.
* ``code_fixture`` - the checked-in synthetic repository workloads
  (``benchmarks/prompts/agentic-coding-v1.json``) driven exactly as the A2
  packet drives them: the transcript is rebuilt from the fixture each turn.
* ``code_cumulative`` - the same long repository prompts with the model's own
  output carried forward, which is what a normal coding client sends.
* ``session_replay`` - a recorded real agent session (see
  ``scripts/session_replay_convert.py``) resent cumulative request by
  request: every turn re-sends the whole transcript, which grows by one
  assistant round plus its tool results, or by one user message.

Every turn is a full ``generate_detailed`` call through the production resident
loop, rendered with the server's own chat renderer, so the prompt text is what
the OpenAI route would send.  Per-turn evidence: prompt/output token counts,
engine-attributed prefill and decode wall, and the runner's per-request prefix
telemetry (hit, matched/reused tokens, source, fallback reason).

This harness runs in process.  It measures the resident loop and scheduler, not
an HTTP socket.

One arm is one prefix-cache mode at one repetition.  A run that needs more
than one engine load - a second mode, or (on the server transport) a second
repetition - executes each arm in its own subprocess and merges the artifacts
through the same path as ``--merge``: a second prefix-cache engine in one
process faulted the GPU (see ``docs/REFACTOR.md``), so this harness never tears
an engine down to load another one in the same process.  In-process repetitions
of a single mode stay in one process, because they reuse one loaded engine.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import hipengine  # noqa: E402

if Path(hipengine.__file__).resolve().parents[1] != REPO_ROOT:
    raise RuntimeError("prefix_cache_multiturn_bench imported hipengine from another checkout")

from hipengine import LLM, SamplingParams  # noqa: E402
from hipengine.benchmark.agentic import load_agentic_workload_suite  # noqa: E402
from hipengine.benchmark.agentic_live import (  # noqa: E402
    build_canonical_turn_messages,
    build_openai_tools,
    render_workload_prefix,
)
from hipengine.benchmark.provenance import collect_artifact_provenance  # noqa: E402
from hipengine.benchmark.session_replay import (  # noqa: E402
    build_session_replay_tools,
    build_session_replay_turn_messages,
    load_session_replay_fixture,
    session_replay_turn_count,
)
from hipengine.server import ServerConfig, create_app  # noqa: E402
from hipengine.server.chat_prompt import _render_prepared_chat_prompt_for_request  # noqa: E402
from hipengine.server.schemas import ChatCompletionRequest  # noqa: E402

DEFAULT_MODEL = Path("/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf")
DEFAULT_SHAREGPT = REPO_ROOT / "benchmarks/prompts/qwen38-sharegpt-soak-v1.json"
DEFAULT_AGENTIC = REPO_ROOT / "benchmarks/prompts/agentic-coding-v1.json"
DEFAULT_SESSION_REPLAY = REPO_ROOT / "benchmarks/prompts/agentic-session-replay-v1.json"
_HARDWARE_LABELS = {
    "hip_gfx1100": "AMD Radeon Pro W7900 (gfx1100)",
    "hip_gfx1151": "AMD Radeon 8060S (gfx1151)",
}


@dataclass(frozen=True)
class LaneTurn:
    """One request: the messages to render and the output budget."""

    lane_id: str
    lane_kind: str
    turn_index: int
    messages: tuple[dict[str, Any], ...]
    max_tokens: int


@dataclass
class LaneResult:
    lane_id: str
    lane_kind: str
    turns: list[dict[str, Any]] = field(default_factory=list)


def _distribution(values: Sequence[float]) -> dict[str, Any]:
    samples = [float(value) for value in values]
    if not samples:
        return {"samples": [], "count": 0}
    return {
        "samples": samples,
        "count": len(samples),
        "median": float(statistics.median(samples)),
        "min": float(min(samples)),
        "max": float(max(samples)),
        "stdev": float(statistics.pstdev(samples)) if len(samples) > 1 else 0.0,
    }


def _sum(values: Sequence[float]) -> float:
    return float(sum(float(value) for value in values))


# ---------------------------------------------------------------------------
# Lane construction
# ---------------------------------------------------------------------------


def _sharegpt_lanes(path: Path, *, long_lane_response_tokens: int) -> dict[str, dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    lanes: dict[str, dict[str, Any]] = {}
    for lane in payload["lanes"]:
        lane_id = f"sharegpt-{int(lane['lane'])}"
        user_turns = [str(turn) for turn in lane["user_turns"]]
        # A real mix: most chat replies are short, the two longest lanes ask
        # for a long answer so the workload is not uniformly small.
        long_lane = lane_id in {"sharegpt-4", "sharegpt-7"}
        lanes[lane_id] = {
            "kind": "sharegpt",
            "user_turns": user_turns,
            "max_tokens": long_lane_response_tokens if long_lane else 96,
            "system": "You are a helpful assistant. Answer the user's question directly.",
        }
    return lanes


def _agentic_lanes(
    path: Path,
    *,
    tokenize: Any,
    detokenize: Any,
    workload_ids: Sequence[str],
    max_tokens: int,
) -> dict[str, dict[str, Any]]:
    suite = load_agentic_workload_suite(path)
    tools = build_openai_tools(suite)
    lanes: dict[str, dict[str, Any]] = {}
    for workload_id in workload_ids:
        if workload_id not in suite.workloads:
            raise ValueError(f"unknown agentic workload {workload_id!r}")
        prefix = render_workload_prefix(
            suite,
            workload_id,
            tokenize=tokenize,
            detokenize=detokenize,
        )
        lanes[f"fixture-{workload_id}"] = {
            "kind": "code_fixture",
            "suite": suite,
            "workload_id": workload_id,
            "prefix_text": prefix.text,
            "prefix_tokens": prefix.target_tokens,
            "tools": tools,
            "max_tokens": max_tokens,
        }
        lanes[f"cumulative-{workload_id}"] = {
            "kind": "code_cumulative",
            "suite": suite,
            "workload_id": workload_id,
            "prefix_text": prefix.text,
            "prefix_tokens": prefix.target_tokens,
            "tools": tools,
            "max_tokens": max_tokens,
        }
    return lanes


def _session_replay_lanes(
    path: Path,
    *,
    workload_ids: Sequence[str],
    max_tokens: int,
) -> dict[str, dict[str, Any]]:
    """Lanes that resend a real agent-session transcript turn by turn.

    Every request re-sends the whole cumulative transcript, so the prompt of
    request k+1 contains the prompt of request k verbatim plus one assistant
    round and its tool results (or one user message). This is the resend
    pattern of a real coding-agent client, built from a recorded session.
    """

    fixture = load_session_replay_fixture(path)
    tools = build_session_replay_tools(fixture)
    ids = list(workload_ids) if workload_ids else list(fixture.workloads)
    lanes: dict[str, dict[str, Any]] = {}
    for workload_id in ids:
        if workload_id not in fixture.workloads:
            raise ValueError(f"unknown session-replay workload {workload_id!r}")
        lanes[f"session-{workload_id}"] = {
            "kind": "session_replay",
            "fixture": fixture,
            "workload_id": workload_id,
            "tools": tools,
            "max_tokens": max_tokens,
        }
    return lanes


def _agentic_turn_count(suite: Any, workload_id: str) -> int:
    return len(list(suite.workloads[workload_id]["turns"]))


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _render_messages(
    messages: Sequence[Mapping[str, Any]],
    *,
    engine: Any,
    tools: Sequence[Mapping[str, Any]] | None,
    max_tokens: int,
) -> str:
    request = ChatCompletionRequest(
        model=None,
        messages=[dict(message) for message in messages],
        max_tokens=int(max_tokens),
        temperature=0.0,
        top_p=1.0,
        tools=None if not tools else [dict(tool) for tool in tools],
    )
    prompt, _thinking, _prepared = _render_prepared_chat_prompt_for_request(
        request,
        chat_default_max_tokens=None,
        engine=engine,
    )
    return str(prompt)


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------


def _prefix_block(output: Any) -> dict[str, Any]:
    telemetry = getattr(output, "telemetry", None)
    diagnostics = None
    if telemetry is not None:
        diagnostics = getattr(telemetry, "diagnostics", None)
    if isinstance(diagnostics, Mapping):
        block = diagnostics.get("prefix_cache")
        if isinstance(block, Mapping):
            return dict(block)
    return {}


def _timing_block(output: Any) -> dict[str, float]:
    telemetry = getattr(output, "telemetry", None)
    timing = None if telemetry is None else getattr(telemetry, "timing", None)
    if not isinstance(timing, Mapping):
        return {}
    return {str(key): float(value) for key, value in timing.items()}


def _gtt_used_bytes() -> int | None:
    """Unified-memory (GTT) bytes held by the GPU on this host, when visible."""

    for path in sorted(Path("/sys/class/drm").glob("card*/device/mem_info_gtt_used")):
        try:
            return int(path.read_text().strip())
        except (OSError, ValueError):
            continue
    return None


def _run_turn(
    llm: LLM,
    *,
    engine: Any,
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None,
    max_tokens: int,
) -> dict[str, Any]:
    render_started = time.perf_counter()
    prompt = _render_messages(
        messages,
        engine=engine,
        tools=tools,
        max_tokens=max_tokens,
    )
    render_ms = (time.perf_counter() - render_started) * 1000.0
    sampling = SamplingParams(
        max_tokens=int(max_tokens),
        temperature=0.0,
        top_p=1.0,
        ignore_eos=True,
    )
    prompt_tokens = None
    counter = getattr(llm, "count_tokens", None)
    if callable(counter):
        try:
            prompt_tokens = int(counter(prompt))
        except Exception:  # pragma: no cover - tokenizer diagnostic only
            prompt_tokens = None
    started = time.perf_counter()
    gtt_before = _gtt_used_bytes()
    output = llm.generate_detailed([prompt], sampling)[0]
    wall_ms = (time.perf_counter() - started) * 1000.0
    gtt_after = _gtt_used_bytes()
    generated = output.generated_token_ids or ()
    timing = _timing_block(output)
    prefix = _prefix_block(output)
    return {
        "render_ms": render_ms,
        "wall_ms": wall_ms,
        "prefill_ms": float(timing.get("prefill_ms", 0.0)),
        "decode_ms": float(timing.get("decode_ms", 0.0)),
        "prompt_tokens": int(
            prompt_tokens
            if prompt_tokens is not None
            else (output.prompt_tokens or 0)
        ),
        "generator_prompt_tokens": (
            None if output.prompt_tokens is None else int(output.prompt_tokens)
        ),
        "output_tokens": len(generated),
        "gtt_bytes_before": gtt_before,
        "gtt_bytes_after": gtt_after,
        "text": str(output.text),
        "prefix": prefix,
    }


def _common_prefix_len(left: Sequence[int], right: Sequence[int]) -> int:
    """Length of the longest common token prefix of two token id sequences."""

    limit = min(len(left), len(right))
    shared = 0
    while shared < limit and left[shared] == right[shared]:
        shared += 1
    return shared


def _run_lane(
    llm: LLM,
    *,
    engine: Any,
    lane_id: str,
    lane: Mapping[str, Any],
    turn_limit: int | None,
    run_turn: Callable[..., dict[str, Any]] | None = None,
) -> LaneResult:
    kind = str(lane["kind"])
    result = LaneResult(lane_id=lane_id, lane_kind=kind)
    if run_turn is None:
        def run_turn(**kwargs: Any) -> dict[str, Any]:
            return _run_turn(llm, engine=engine, **kwargs)

    previous_prompt_tokens: tuple[int, ...] | None = None

    def observe_prompt(
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None,
        max_tokens: int,
        record: dict[str, Any],
    ) -> None:
        """Record how much of the previous prompt this turn resends verbatim.

        A cumulative client re-sends the whole transcript, so the longest
        common token prefix with the previous turn is the most a prefix cache
        could reuse. Comparing it with what the cache actually matched
        separates a structural divergence (the transcript re-renders to
        different tokens) from a policy or retention limit (the tokens match
        but no usable entry exists).
        """

        nonlocal previous_prompt_tokens
        prompt = _render_messages(
            messages, engine=engine, tools=tools, max_tokens=max_tokens
        )
        tokenize = getattr(llm, "tokenize", None)
        if not callable(tokenize):
            return
        try:
            current = tuple(int(token) for token in tokenize(prompt))
        except Exception:  # pragma: no cover - tokenizer diagnostic only
            return
        record["prompt_tokens_local"] = len(current)
        if previous_prompt_tokens is not None:
            shared = _common_prefix_len(previous_prompt_tokens, current)
            record["prompt_lcp_tokens"] = shared
            record["prompt_lcp_reusable_tokens"] = (shared // 256) * 256
            record["previous_prompt_tokens"] = len(previous_prompt_tokens)
        previous_prompt_tokens = current

    if kind == "sharegpt":
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": str(lane["system"])}
        ]
        user_turns = list(lane["user_turns"])
        if turn_limit is not None:
            user_turns = user_turns[: int(turn_limit)]
        for index, user_text in enumerate(user_turns):
            messages.append({"role": "user", "content": user_text})
            record = run_turn(
                messages=messages,
                tools=None,
                max_tokens=int(lane["max_tokens"]),
            )
            record.update(
                {"lane_id": lane_id, "lane_kind": kind, "turn_index": index}
            )
            observe_prompt(messages, None, int(lane["max_tokens"]), record)
            result.turns.append(record)
            messages.append({"role": "assistant", "content": record["text"]})
        return result

    if kind == "session_replay":
        fixture = lane["fixture"]
        session_workload_id = str(lane["workload_id"])
        total_turns = session_replay_turn_count(fixture, session_workload_id)
        if turn_limit is not None:
            total_turns = min(total_turns, int(turn_limit))
        for index in range(total_turns):
            messages = build_session_replay_turn_messages(
                fixture, session_workload_id, turn_index=index
            )
            record = run_turn(
                messages=messages,
                tools=lane["tools"],
                max_tokens=int(lane["max_tokens"]),
            )
            record.update(
                {"lane_id": lane_id, "lane_kind": kind, "turn_index": index}
            )
            observe_prompt(
                messages, lane["tools"], int(lane["max_tokens"]), record
            )
            result.turns.append(record)
        return result

    suite = lane["suite"]
    workload_id = str(lane["workload_id"])
    prefix_text = str(lane["prefix_text"])
    tools = lane["tools"]
    total_turns = _agentic_turn_count(suite, workload_id)
    if turn_limit is not None:
        total_turns = min(total_turns, int(turn_limit))
    if kind == "code_fixture":
        for index in range(total_turns):
            messages = build_canonical_turn_messages(
                suite,
                workload_id,
                turn_index=index,
                agent_id=f"bench-{workload_id}",
                prefix_text=prefix_text,
            )
            record = run_turn(
                messages=messages,
                tools=tools,
                max_tokens=int(lane["max_tokens"]),
            )
            record.update(
                {"lane_id": lane_id, "lane_kind": kind, "turn_index": index}
            )
            observe_prompt(messages, tools, int(lane["max_tokens"]), record)
            result.turns.append(record)
        return result

    # code_cumulative: a plain multi-turn coding conversation over the same
    # long repository prompt, with the model's own reply carried forward.
    workload_turns = list(suite.workloads[workload_id]["turns"])
    messages = [
        {
            "role": "system",
            "content": f"You are a coding assistant for the repository below.\n{prefix_text}",
        }
    ]
    for index in range(total_turns):
        messages.append({"role": "user", "content": str(workload_turns[index]["user"])})
        record = run_turn(
            messages=messages,
            tools=None,
            max_tokens=int(lane["max_tokens"]),
        )
        record.update({"lane_id": lane_id, "lane_kind": kind, "turn_index": index})
        observe_prompt(messages, None, int(lane["max_tokens"]), record)
        result.turns.append(record)
        messages.append({"role": "assistant", "content": record["text"]})
    return result


def _server_prefix_counters(client: Any) -> dict[str, Any]:
    """Read the server's prefix-cache observability block from ``/ready``.

    ``/health`` is a minimal liveness probe; the full readiness payload is what
    carries ``prefix_cache``.
    """

    try:
        payload = client.get("/ready").json()
    except Exception:  # pragma: no cover - transport diagnostic only
        return {}
    block = payload.get("prefix_cache") if isinstance(payload, Mapping) else None
    return dict(block) if isinstance(block, Mapping) else {}


# Prefix-cache fields that are gauges (a level, not a running total). Differencing
# them across a turn reports 0 whenever the level is unchanged, which reads as
# "no snapshots" instead of "one snapshot". They are copied from the
# after-turn snapshot instead.
_PREFIX_GAUGE_FIELDS = frozenset(
    {
        "block_size_tokens",
        "snapshot_entries",
        "snapshot_limit",
        "retained_snapshot_entries",
        "snapshot_bytes",
        "retained_kv_pages",
        "retained_kv_bytes",
        "resident_bytes",
        "resident_limit_bytes",
    }
)


def _prefix_counter_delta(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    *,
    gauges: frozenset[str] = _PREFIX_GAUGE_FIELDS,
) -> dict[str, Any]:
    """Per-turn prefix telemetry as the difference of two aggregate snapshots.

    The API exposes prefix-cache counters in aggregate, not per request, so one
    sequential turn is attributed by differencing the counters around it. Nested
    counters (the radix trie's hit/miss statistics) are differenced per key.
    Gauge fields are copied from ``after`` because a level is not a total.
    """

    delta: dict[str, Any] = {}
    for key, value in after.items():
        previous = before.get(key)
        if key in gauges:
            delta[key] = value
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            delta[key] = value - previous if isinstance(previous, (int, float)) else value
        elif isinstance(value, Mapping):
            prior = previous if isinstance(previous, Mapping) else {}
            delta[key] = _prefix_counter_delta(prior, value, gauges=gauges)
        else:
            delta[key] = value
    return delta


def _run_turn_server(
    client: Any,
    *,
    llm: LLM,
    engine: Any,
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None,
    max_tokens: int,
    sse_sink: list[str] | None = None,
) -> dict[str, Any]:
    """Drive one turn through the live OpenAI-compatible chat endpoint."""

    render_started = time.perf_counter()
    prompt = _render_messages(
        messages,
        engine=engine,
        tools=tools,
        max_tokens=max_tokens,
    )
    render_ms = (time.perf_counter() - render_started) * 1000.0
    prompt_tokens = None
    counter = getattr(llm, "count_tokens", None)
    if callable(counter):
        try:
            prompt_tokens = int(counter(prompt))
        except Exception:  # pragma: no cover - tokenizer diagnostic only
            prompt_tokens = None
    prefix_before = _server_prefix_counters(client)
    gtt_before = _gtt_used_bytes()
    request: dict[str, Any] = {
        "messages": [dict(message) for message in messages],
        "max_tokens": int(max_tokens),
        "temperature": 0.0,
        "top_p": 1.0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_hipengine": True, "include_usage": True},
    }
    if tools:
        request["tools"] = [dict(tool) for tool in tools]
    started = time.perf_counter()
    first_delta_at: float | None = None
    server_ttft_ms: float | None = None
    server_elapsed_ms: float | None = None
    chunks: list[str] = []
    reasoning_chunks: list[str] = []
    tool_call_chunks: list[int] = []
    usage: dict[str, Any] = {}
    decode_state: dict[str, Any] = {}
    finish_reason: str | None = None
    finish_details: dict[str, Any] = {}
    error: str | None = None
    status_code = 0
    with client.stream("POST", "/v1/chat/completions", json=request) as response:
        status_code = int(response.status_code)
        if status_code != 200:
            error = response.read().decode("utf-8", errors="replace")[:2000]
        else:
            for raw_line in response.iter_lines():
                line = raw_line.decode("utf-8", errors="replace") if isinstance(raw_line, bytes) else str(raw_line)
                if sse_sink is not None:
                    sse_sink.append(line)
                if not line.startswith("data: "):
                    continue
                body = line[len("data: "):].strip()
                if body == "[DONE]":
                    continue
                try:
                    payload = json.loads(body)
                except json.JSONDecodeError:
                    continue
                if not isinstance(payload, Mapping):
                    continue
                # Stream-level telemetry hangs off the chunk, not the choice:
                # ``_attach_stream_hipengine`` writes ``payload["hipengine"]``
                # with ``timing`` (including the server's own ``ttft_ms``),
                # ``usage``, and ``routing``.
                stream_block = payload.get("hipengine")
                if isinstance(stream_block, Mapping):
                    if isinstance(stream_block.get("usage"), Mapping):
                        usage = dict(stream_block["usage"])
                    timing = stream_block.get("timing")
                    if isinstance(timing, Mapping):
                        value = timing.get("ttft_ms")
                        if value is not None:
                            server_ttft_ms = float(value)
                        elapsed = timing.get("elapsed_ms")
                        if elapsed is not None:
                            server_elapsed_ms = float(elapsed)
                if isinstance(payload.get("usage"), Mapping):
                    usage = dict(payload["usage"])
                choices = payload.get("choices")
                if not isinstance(choices, list) or not choices:
                    continue
                choice = choices[0]
                if not isinstance(choice, Mapping):
                    continue
                hipengine_block = choice.get("hipengine")
                if isinstance(hipengine_block, Mapping):
                    state = hipengine_block.get("decode_state")
                    if isinstance(state, Mapping):
                        decode_state = dict(state)
                    timing = hipengine_block.get("timing")
                    if isinstance(timing, Mapping):
                        value = timing.get("ttft_ms")
                        if value is not None:
                            server_ttft_ms = float(value)
                        elapsed = timing.get("elapsed_ms")
                        if elapsed is not None:
                            server_elapsed_ms = float(elapsed)
                if choice.get("finish_reason") is not None:
                    finish_reason = str(choice["finish_reason"])
                    details = choice.get("finish_details")
                    if isinstance(details, Mapping):
                        finish_details = dict(details)
                    continue
                delta = choice.get("delta")
                content = delta.get("content") if isinstance(delta, Mapping) else None
                reasoning = (
                    delta.get("reasoning_content") if isinstance(delta, Mapping) else None
                )
                tool_calls = delta.get("tool_calls") if isinstance(delta, Mapping) else None
                if content is None and reasoning is None and isinstance(delta, Mapping):
                    legacy = choice.get("text")
                    content = legacy if legacy else None
                # A tool-call chunk is a token event too: agentic lanes answer
                # with tool calls, not with content, and must still report TTFT.
                if content is None and reasoning is None and not tool_calls:
                    continue
                # TTFT is the first token of any kind: a reasoning model may
                # spend its whole budget in the reasoning channel.
                if first_delta_at is None:
                    first_delta_at = time.perf_counter()
                if content:
                    chunks.append(str(content))
                if reasoning:
                    reasoning_chunks.append(str(reasoning))
                if tool_calls:
                    tool_call_chunks.append(1)
    wall_ms = (time.perf_counter() - started) * 1000.0
    gtt_after = _gtt_used_bytes()
    prefix_after = _server_prefix_counters(client)
    delta = _prefix_counter_delta(prefix_before, prefix_after)
    stats = delta.get("stats") if isinstance(delta.get("stats"), Mapping) else {}
    hits = int(stats.get("hits", 0) or 0)
    misses = int(stats.get("misses", 0) or 0)
    admission_fallbacks = int(delta.get("admission_fallbacks", 0) or 0)
    block_size_tokens = int(prefix_after.get("block_size_tokens", 256) or 256)
    resolved_prompt_tokens = int(usage.get("prompt_tokens", 0) or 0) or int(
        prompt_tokens or 0
    )
    if admission_fallbacks > 0:
        fallback_reason: str | None = "admission_fallback"
    elif hits > 0:
        fallback_reason = None
    elif str(prefix_after.get("mode", "off")) == "off":
        # No cache is configured, so there is no fallback to report.
        fallback_reason = None
    elif misses > 0:
        fallback_reason = "miss"
    elif resolved_prompt_tokens < block_size_tokens:
        fallback_reason = "prompt_too_short"
    else:
        fallback_reason = "no_lookup"
    # The engine counts why each row declined reuse. When it reports one, that
    # reason is exact; the derived value above is only a fallback for counters
    # that carry no per-row reason.
    engine_reasons = delta.get("fallback_reasons")
    engine_reason: str | None = None
    if isinstance(engine_reasons, Mapping) and engine_reasons:
        engine_reason = max(
            engine_reasons.items(),
            key=lambda item: (int(item[1]), str(item[0])),
        )[0]
        fallback_reason = str(engine_reason)
    prefix = {
        **delta,
        "mode": str(prefix_after.get("mode", "off")),
        "block_size_tokens": block_size_tokens,
        "lookup": bool(hits or misses),
        "hit": bool(hits),
        "matched_tokens": int(delta.get("reused_tokens", 0) or 0),
        "reused_tokens": int(delta.get("reused_tokens", 0) or 0),
        "snapshot_entries": int(prefix_after.get("snapshot_entries", 0) or 0),
        "snapshot_bytes": int(prefix_after.get("snapshot_bytes", 0) or 0),
        "cache_resident_entries": int(prefix_after.get("snapshot_entries", 0) or 0),
        "cache_resident_bytes": int(prefix_after.get("resident_bytes", 0) or 0),
        "fallback_reason": fallback_reason,
        "engine_fallback_reasons": (
            dict(engine_reasons) if isinstance(engine_reasons, Mapping) else {}
        ),
    }
    generated = int(usage.get("completion_tokens", 0) or 0)
    if not generated and decode_state:
        generated = int(decode_state.get("generated_tokens", 0) or 0)
    return {
        "render_ms": render_ms,
        "wall_ms": wall_ms,
        "ttft_ms": server_ttft_ms,
        "ttft_source": "server",
        "server_elapsed_ms": server_elapsed_ms,
        "client_observed_ttft_ms": (
            None if first_delta_at is None else (first_delta_at - started) * 1000.0
        ),
        "prefill_ms": float(decode_state.get("prefill_ms", 0.0) or 0.0),
        "decode_ms": 0.0,
        "prompt_tokens": resolved_prompt_tokens,
        "local_prompt_tokens": prompt_tokens,
        "generator_prompt_tokens": (
            None if not usage.get("prompt_tokens") else int(usage["prompt_tokens"])
        ),
        "output_tokens": int(generated),
        "gtt_bytes_before": gtt_before,
        "gtt_bytes_after": gtt_after,
        "http_status": status_code,
        "finish_reason": finish_reason,
        "finish_details": finish_details,
        "error": error,
        "transport": "server",
        "reasoning_tokens": (
            None
            if not decode_state
            else int(decode_state.get("reasoning_tokens", 0) or 0)
        ),
        "answer_tokens": (
            None if not decode_state else int(decode_state.get("answer_tokens", 0) or 0)
        ),
        "reasoning_chars": sum(len(chunk) for chunk in reasoning_chunks),
        "tool_call_chunks": len(tool_call_chunks),
        "text": "".join(chunks),
        "prefix": prefix,
    }


def _summarize_mode(results: Sequence[LaneResult]) -> dict[str, Any]:
    turns = [turn for lane in results for turn in lane.turns]
    hits = [turn for turn in turns if bool(turn["prefix"].get("hit"))]
    lookups = [turn for turn in turns if bool(turn["prefix"].get("lookup"))]
    fallbacks: dict[str, int] = {}
    for turn in turns:
        reason = turn["prefix"].get("fallback_reason")
        if reason:
            fallbacks[str(reason)] = fallbacks.get(str(reason), 0) + 1
    output_tokens = _sum([turn["output_tokens"] for turn in turns])
    wall_ms = _sum([turn["wall_ms"] for turn in turns])
    by_kind: dict[str, dict[str, Any]] = {}
    for lane in results:
        bucket = by_kind.setdefault(
            lane.lane_kind,
            {"turns": 0, "hits": 0, "lookups": 0, "wall_ms": 0.0, "output_tokens": 0},
        )
        for turn in lane.turns:
            bucket["turns"] += 1
            bucket["hits"] += 1 if bool(turn["prefix"].get("hit")) else 0
            bucket["lookups"] += 1 if bool(turn["prefix"].get("lookup")) else 0
            bucket["wall_ms"] += float(turn["wall_ms"])
            bucket["output_tokens"] += int(turn["output_tokens"])
    for bucket in by_kind.values():
        bucket["output_tokens_per_second"] = (
            bucket["output_tokens"] / (bucket["wall_ms"] / 1000.0)
            if bucket["wall_ms"] > 0
            else 0.0
        )
    return {
        "turns": len(turns),
        "hits": len(hits),
        "lookups": len(lookups),
        "hit_rate_of_lookups": (
            float(len(hits)) / float(len(lookups)) if lookups else 0.0
        ),
        "reused_tokens": _sum(
            [int(turn["prefix"].get("reused_tokens", 0)) for turn in turns]
        ),
        "prompt_tokens": _sum([int(turn["prompt_tokens"]) for turn in turns]),
        "output_tokens": output_tokens,
        "wall_ms": wall_ms,
        "output_tokens_per_second": (
            output_tokens / (wall_ms / 1000.0) if wall_ms > 0 else 0.0
        ),
        "prefill_ms": _distribution([turn["prefill_ms"] for turn in turns]),
        "wall_ms_distribution": _distribution([turn["wall_ms"] for turn in turns]),
        "ttft_ms": _distribution(
            [
                float(turn["ttft_ms"])
                for turn in turns
                if turn.get("ttft_ms") is not None
            ]
        ),
        "fallback_reasons": fallbacks,
        "by_kind": by_kind,
    }


def _repo_state() -> dict[str, Any]:
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    return {"revision": revision, "tracked_status": status}


def _build_lanes(args: argparse.Namespace, llm: LLM) -> dict[str, dict[str, Any]]:
    lanes = _sharegpt_lanes(
        Path(args.sharegpt),
        long_lane_response_tokens=int(args.sharegpt_long_tokens),
    )
    lanes.update(
        _agentic_lanes(
            Path(args.agentic),
            tokenize=lambda text: llm.tokenize(text),
            detokenize=lambda ids: llm.detokenize(ids),
            workload_ids=list(args.agentic_workloads),
            max_tokens=int(args.code_tokens),
        )
    )
    if getattr(args, "session_replay", None) is not None:
        lanes.update(
            _session_replay_lanes(
                Path(args.session_replay),
                workload_ids=list(args.session_replay_workloads or []),
                max_tokens=int(args.code_tokens),
            )
        )
    if args.lane_kinds == "sharegpt":
        lanes = {k: v for k, v in lanes.items() if v["kind"] == "sharegpt"}
    elif args.lane_kinds == "code":
        lanes = {k: v for k, v in lanes.items() if v["kind"] != "sharegpt"}
    elif args.lane_kinds == "session":
        lanes = {k: v for k, v in lanes.items() if v["kind"] == "session_replay"}
    return lanes


def _lane_order(lane_ids: Sequence[str], repetition: int) -> list[str]:
    return list(lane_ids) if repetition % 2 == 0 else list(reversed(lane_ids))


def _repetition_record(
    repetition: int,
    ordered: Sequence[str],
    results: Sequence[LaneResult],
) -> dict[str, Any]:
    return {
        "repetition": repetition,
        "lane_order": list(ordered),
        "summary": _summarize_mode(results),
        "lanes": [
            {
                "lane_id": lane.lane_id,
                "lane_kind": lane.lane_kind,
                "turns": [
                    {key: value for key, value in turn.items() if key != "text"}
                    for turn in lane.turns
                ],
            }
            for lane in results
        ],
    }


_WARMUP_CONVERSATION: tuple[str, ...] = (
    "Summarize the purpose of a build cache in two sentences.",
    "Now list three risks of an unbounded build cache.",
    "Recommend one eviction policy and justify it briefly.",
)


def _run_warmup(
    run_turn: Callable[..., dict[str, Any]],
    *,
    turns: int,
) -> list[dict[str, Any]]:
    """Prime graphs, allocator, and (for radix) the trie with unmeasured work.

    The warmup conversation is deliberately unrelated to the measured lanes so a
    radix arm does not enter a measured lane already holding its prefix.
    """

    records: list[dict[str, Any]] = []
    if int(turns) <= 0:
        return records
    records.append(
        run_turn(
            messages=[{"role": "user", "content": "Reply with the single word: ready"}],
            tools=None,
            max_tokens=8,
        )
    )
    messages: list[dict[str, Any]] = []
    for index, user_text in enumerate(_WARMUP_CONVERSATION[: int(turns)]):
        messages.append({"role": "user", "content": user_text})
        record = run_turn(messages=messages, tools=None, max_tokens=64)
        record.update({"lane_id": "warmup", "lane_kind": "warmup", "turn_index": index})
        records.append(record)
        messages.append({"role": "assistant", "content": record["text"]})
    return records


def _arm_plan(
    modes: Sequence[str],
    *,
    repetitions: int,
    arm_order: str,
) -> list[tuple[int, str]]:
    """Order the (repetition, mode) arms, alternating the mode order."""

    arms: list[tuple[int, str]] = []
    for repetition in range(int(repetitions)):
        order = list(modes)
        if arm_order == "alternating" and repetition % 2 == 1:
            order = list(reversed(order))
        arms.extend((repetition, mode) for mode in order)
    return arms


def _run_server_arm(
    args: argparse.Namespace,
    *,
    output: dict[str, Any],
    model_path: Path,
    quant: str,
    mode: str,
    repetition: int,
) -> None:
    """Measure one arm through the live OpenAI-compatible server.

    The arm owns its engine: the model is loaded, driven over HTTP, then torn
    down. It is the only engine this process loads, because a second
    prefix-cache engine in one process faulted the GPU on 2026-09-18
    (``docs/REFACTOR.md``); ``run`` sends every larger arm plan to
    :func:`_run_arm_subprocesses` instead.
    """

    from fastapi.testclient import TestClient

    dump_path = Path(args.dump_sse) if args.dump_sse else None
    if dump_path is not None:
        dump_path.parent.mkdir(parents=True, exist_ok=True)
        dump_path.write_text("", encoding="utf-8")

    output["protocol"]["arms"] = [{"repetition": repetition, "mode": mode}]
    output["protocol"]["warmup_turns"] = int(args.warmup_turns)
    output["protocol"]["arm_order"] = str(args.arm_order)

    print(
        f"=== arm r{repetition} mode={mode}: loading {model_path.name}",
        flush=True,
    )
    gtt_before_load = _gtt_used_bytes()
    llm = LLM(
        str(model_path),
        backend=str(args.backend),
        quant=quant,
        prefix_cache=mode,
        max_active_requests=int(args.max_active_requests),
        max_sequence_length=int(args.max_sequence_length),
    )
    engine = llm
    lanes = _build_lanes(args, llm)
    lane_ids = sorted(lanes)
    app = create_app(
        ServerConfig(
            model=str(model_path),
            backend=str(args.backend),
            quant=quant,
            served_model_name=model_path.name,
            eager_load=False,
            max_context_tokens=int(args.max_sequence_length),
            max_active_requests=int(args.max_active_requests),
            prefix_cache=mode,
            stream_queue_max_chunks=int(args.code_tokens) + 8,
        ),
        llm=llm,
    )

    def server_turn(
        *,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None,
        max_tokens: int,
    ) -> dict[str, Any]:
        sink: list[str] | None = [] if dump_path is not None else None
        record = _run_turn_server(
            client,
            llm=llm,
            engine=engine,
            messages=messages,
            tools=tools,
            max_tokens=max_tokens,
            sse_sink=sink,
        )
        if dump_path is not None and sink is not None:
            with dump_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    "### turn prompt_tokens=%s status=%s ttft_ms=%s\n"
                    % (
                        record["prompt_tokens"],
                        record["http_status"],
                        record["ttft_ms"],
                    )
                )
                handle.write("\n".join(sink) + "\n")
        return record

    arm: dict[str, Any] = {
        "repetition": repetition,
        "mode": mode,
        "gtt_bytes_before_load": gtt_before_load,
    }
    with TestClient(app) as client:
        health = client.get("/health")
        arm["health_status"] = int(health.status_code)
        arm["prefix_cache_mode_reported"] = _server_prefix_counters(client).get(
            "mode"
        )
        warmup = _run_warmup(server_turn, turns=int(args.warmup_turns))
        arm["warmup"] = {
            "turns": [
                {key: value for key, value in record.items() if key != "text"}
                for record in warmup
            ],
            "summary": _summarize_mode(
                [LaneResult(lane_id="warmup", lane_kind="warmup", turns=warmup)]
            )
            if warmup
            else {},
        }
        ordered = _lane_order(lane_ids, repetition)
        results: list[LaneResult] = []
        for lane_id in ordered:
            print(
                f"    [server {mode} r{repetition}] lane {lane_id}",
                flush=True,
            )
            results.append(
                _run_lane(
                    llm,
                    engine=engine,
                    lane_id=lane_id,
                    lane=lanes[lane_id],
                    turn_limit=args.turn_limit,
                    run_turn=server_turn,
                )
            )
        arm["live_loop_snapshot"] = llm.live_loop_snapshot()
        arm.update(_repetition_record(repetition, ordered, results))
    llm.close()
    del llm
    gc.collect()
    arm["gtt_bytes_after_teardown"] = _gtt_used_bytes()
    mode_entry = output["modes"].setdefault(mode, {"repetitions": []})
    mode_entry["repetitions"].append(arm)


def _merge_arm_artifacts(
    paths: Sequence[Path],
    *,
    output: dict[str, Any],
) -> dict[str, Any]:
    """Combine one-arm-per-process artifacts into a single A/B artifact.

    Each source artifact holds one arm (one mode, one repetition). Arms keep the
    order in which the sources are listed, and each mode's ``repetition`` index
    becomes its position in that order, so ``_compare`` pairs the two modes by
    sequence position: both first arms together, then both second arms. That is
    what makes a mirrored run (off, radix, radix, off) drift-cancelling.
    """

    sources: list[dict[str, Any]] = []
    modes: dict[str, dict[str, Any]] = {}
    output.setdefault("protocol", {})
    first = True
    for path in paths:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        sources.append(
            {
                "path": str(path),
                "created_at": payload.get("created_at"),
                "repo_revision": payload.get("repo", {}).get("revision"),
                "transport": payload.get("protocol", {}).get("transport"),
                "modes": sorted(payload.get("modes", {})),
            }
        )
        if first:
            first = False
            # The merged artifact describes the measured protocol, not the merge
            # invocation, so identity comes from the first arm.
            output["hardware"] = payload.get("hardware", {})
            output["model"] = payload.get("model", {})
            output["repo"] = payload.get("repo", {})
            output["protocol"] = dict(payload.get("protocol", {}))
        for mode, mode_payload in payload.get("modes", {}).items():
            entry = modes.setdefault(str(mode), {"repetitions": []})
            for arm in mode_payload.get("repetitions", []):
                record = dict(arm)
                record["source_artifact"] = str(path)
                record["repetition"] = len(entry["repetitions"])
                entry["repetitions"].append(record)
    output["modes"] = modes
    output["protocol"]["merged_from"] = sources
    output["protocol"]["arm_order"] = "as-listed"
    output["protocol"]["modes"] = sorted(modes)
    output["protocol"]["repetitions"] = max(
        (len(entry["repetitions"]) for entry in modes.values()), default=0
    )
    output["comparison"] = _compare(modes)
    return output


# Options the parent owns: an arm always gets one mode, one repetition, its own
# artifact, and no merge/baseline. The parent rebuilds the A/B after merging.
_CHILD_OWNED_DESTS = frozenset(
    {
        "modes",
        "repetitions",
        "arm_order",
        "arm_repetition",
        "json",
        "merge",
        "baseline_artifact",
        "dump_sse",
    }
)

_SCRIPT_PATH = Path(__file__).resolve()


def _arm_artifact_path(output_json: Path, *, index: int, mode: str) -> Path:
    """Per-arm artifact beside the merged one, so ``merged_from`` stays valid."""

    base = Path(output_json)
    safe_mode = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(mode)).strip("_.") or "arm"
    return base.parent / f"{base.stem}-arms" / f"arm{index:02d}-{safe_mode}.json"


def _arm_dump_path(output_json: Path, *, index: int, mode: str) -> Path:
    return _arm_artifact_path(output_json, index=index, mode=mode).with_suffix(".sse")


def _arm_child_command(
    args: argparse.Namespace,
    *,
    mode: str,
    repetition: int,
    artifact_path: Path,
    dump_path: Path | None = None,
) -> list[str]:
    """Build the command line for one arm's child process.

    Every measured option is forwarded, so the child measures the protocol the
    parent was asked for. Only arm selection changes: one mode, one repetition,
    its plan slot (which selects the lane order), its own artifact, no merge and
    no baseline (the parent compares after merging), and no arm order (the
    parent owns the plan). ``--dump-sse`` is redirected per arm and concatenated
    by the parent, because each child truncates the dump file it is given.
    """

    command = [sys.executable, str(_SCRIPT_PATH)]
    for action in build_parser()._actions:
        if not action.option_strings or action.dest in _CHILD_OWNED_DESTS:
            continue
        value = getattr(args, action.dest, None)
        if value is None:
            continue
        if action.nargs == 0:
            if bool(value):
                command.append(action.option_strings[0])
            continue
        if isinstance(value, (list, tuple)):
            if not value:
                continue
            command.append(action.option_strings[0])
            command.extend(str(item) for item in value)
            continue
        command.extend([action.option_strings[0], str(value)])
    command.extend(
        [
            "--modes",
            str(mode),
            "--repetitions",
            "1",
            "--arm-order",
            "sequential",
            "--arm-repetition",
            str(repetition),
            "--json",
            str(artifact_path),
        ]
    )
    if dump_path is not None:
        command.extend(["--dump-sse", str(dump_path)])
    return command


def _spawn_arm(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
    """Run one arm to completion, streaming its output to this process.

    The child inherits this process's working directory, so every relative path
    the parent forwarded (model, fixtures, ``--json``, ``--dump-sse``) resolves
    exactly as it did for the parent.
    """

    return subprocess.run(
        list(command),
        text=True,
        check=False,
    )


def _invalidate_owned_artifact(path: Path) -> None:
    """Remove an artifact this run is about to write.

    Per-arm paths are deterministic so ``merged_from`` stays readable across
    runs. A stale file from an earlier run would otherwise satisfy the
    post-child ``exists()`` check and merge output this run never produced.
    """

    try:
        path.unlink()
    except FileNotFoundError:
        pass


def _needs_isolated_arms(
    *,
    transport: str,
    arms: Sequence[tuple[int, str]],
    modes: Sequence[str],
) -> bool:
    """Whether the requested run needs one subprocess per arm.

    The server transport loads a fresh engine for every arm, so each repetition
    is another load; the in-process transport loads once per mode and repeats
    inside that load, so only a second mode needs its own process.
    """

    if len(modes) > 1:
        return True
    return transport == "server" and len(arms) > 1


def _plan_repetitions(args: argparse.Namespace) -> list[int]:
    """Repetition indices this process runs; one arm per process pins one."""

    if args.arm_repetition is not None:
        return [int(args.arm_repetition)]
    return list(range(int(args.repetitions)))


def _require_output_path(args: argparse.Namespace) -> Path:
    if args.json is None:
        raise SystemExit(
            "a multi-arm run needs --json: each arm writes its own artifact "
            "beside it and the merged A/B artifact goes there too"
        )
    return Path(args.json)


def _run_arm_subprocesses(
    args: argparse.Namespace,
    *,
    output: dict[str, Any],
    arms: Sequence[tuple[int, str]],
) -> dict[str, Any]:
    """Measure every arm in its own process, then merge the artifacts.

    Loading a second prefix-cache engine in one process faulted the GPU on
    2026-09-18 (``docs/REFACTOR.md``), so arms are never measured back to back
    in this process. Arms run in plan order, which keeps a mirrored
    ``alternating`` run drift-cancelling, and the merge renumbers each mode's
    repetitions by position exactly as ``--merge`` does.
    """

    output_json = _require_output_path(args)
    if not arms:
        raise SystemExit("no arms to run: --repetitions must be at least 1")
    dump_path = Path(args.dump_sse) if args.dump_sse else None
    if dump_path is not None:
        dump_path.parent.mkdir(parents=True, exist_ok=True)
        dump_path.write_text("", encoding="utf-8")

    artifacts: list[Path] = []
    print(
        f"=== {len(arms)} arm(s), one subprocess each: "
        + ", ".join(f"r{repetition}:{mode}" for repetition, mode in arms),
        flush=True,
    )
    for index, (repetition, mode) in enumerate(arms):
        artifact_path = _arm_artifact_path(output_json, index=index, mode=mode)
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        child_dump = (
            None
            if dump_path is None
            else _arm_dump_path(output_json, index=index, mode=mode)
        )
        command = _arm_child_command(
            args,
            mode=mode,
            repetition=repetition,
            artifact_path=artifact_path,
            dump_path=child_dump,
        )
        print(
            f"=== arm {index + 1}/{len(arms)} mode={mode} r{repetition}: "
            f"subprocess -> {artifact_path}",
            flush=True,
        )
        # This run owns these paths; a leftover from an earlier run must not be
        # mistaken for this arm's output.
        _invalidate_owned_artifact(artifact_path)
        if child_dump is not None:
            _invalidate_owned_artifact(child_dump)
        try:
            completed = _spawn_arm(command)
        except OSError as error:
            raise SystemExit(
                f"could not start arm {index + 1}/{len(arms)} mode={mode}: {error}"
            ) from error
        if child_dump is not None and child_dump.exists():
            with dump_path.open("a", encoding="utf-8") as handle:
                handle.write(f"### arm r{repetition} mode={mode}\n")
                handle.write(child_dump.read_text(encoding="utf-8"))
        if completed.returncode != 0:
            print(
                f"arm {index + 1}/{len(arms)} mode={mode} r{repetition} failed "
                f"with exit status {completed.returncode}; stopping before the "
                f"merge (arm artifacts in {artifact_path.parent})",
                file=sys.stderr,
                flush=True,
            )
            raise SystemExit(
                completed.returncode if completed.returncode > 0 else 1
            )
        if not artifact_path.exists():
            raise SystemExit(
                f"arm {index + 1}/{len(arms)} mode={mode} r{repetition} exited "
                f"0 but wrote no artifact at {artifact_path}; refusing to merge "
                "an incomplete run"
            )
        artifacts.append(artifact_path)

    merged = _merge_arm_artifacts(artifacts, output=output)
    # The child that ran last may hold a stale baseline; the parent owns the
    # comparison it was asked for.
    merged["comparison"] = _compare(
        merged["modes"], baseline_artifact=args.baseline_artifact
    )
    merged["protocol"]["arms"] = [
        {"repetition": repetition, "mode": mode} for repetition, mode in arms
    ]
    merged["protocol"]["arm_isolation"] = "one subprocess per arm"
    print(
        f"merged {len(artifacts)} arm artifacts from {artifacts[0].parent}",
        flush=True,
    )
    return merged


def run(args: argparse.Namespace) -> dict[str, Any]:
    model_path = Path(args.model)
    if not model_path.exists():
        raise SystemExit(f"model not found: {model_path}")
    quant = str(args.quant)
    modes = [str(mode) for mode in args.modes]
    transport = str(args.transport)
    if not modes:
        raise SystemExit("--modes needs at least one mode to measure")
    if int(args.repetitions) < 1:
        raise SystemExit(
            "--repetitions must be at least 1: one arm is one repetition, so "
            "zero would measure nothing"
        )
    if args.arm_repetition is not None and int(args.arm_repetition) < 0:
        raise SystemExit("--arm-repetition must be zero or greater")
    if str(args.arm_order) == "alternating" and len(modes) < 2:
        raise SystemExit("--arm-order alternating needs two modes to alternate")
    arms = _arm_plan(
        modes,
        repetitions=int(args.repetitions),
        arm_order=str(args.arm_order),
    )
    # A merge run owns its own --json error below.
    isolated = (
        _needs_isolated_arms(transport=transport, arms=arms, modes=modes)
        and not args.merge
    )
    if isolated:
        # Fail before loading anything if the arms have nowhere to land.
        _require_output_path(args)
    output: dict[str, Any] = {
        "schema": 1,
        "kind": "gguf_prefix_cache_multiturn_bench",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "hardware": {
            "label": args.hardware_label
            or _HARDWARE_LABELS.get(str(args.backend), str(args.backend)),
            "backend": str(args.backend),
            "hostname": platform.node(),
        },
        "model": {"path": str(model_path), "quant": quant},
        "protocol": {
            "scope": (
                "live OpenAI-compatible server via TestClient; "
                "greedy ignore_eos, per-turn prefix counters differenced from /ready"
                if transport == "server"
                else "in-process resident loop; server chat renderer; greedy ignore_eos"
            ),
            "transport": transport,
            "lanes": args.lane_kinds,
            "turn_limit": args.turn_limit,
            "modes": modes,
            "repetitions": int(args.repetitions),
            "arm_order": str(args.arm_order),
            "warmup_turns": int(args.warmup_turns),
            "max_tokens": {
                "sharegpt_short": int(args.sharegpt_tokens),
                "sharegpt_long": int(args.sharegpt_long_tokens),
                "code": int(args.code_tokens),
            },
            "agentic_workloads": list(args.agentic_workloads),
            "session_replay": (
                None
                if getattr(args, "session_replay", None) is None
                else {
                    "path": str(args.session_replay),
                    "workloads": list(args.session_replay_workloads or []),
                    "identity": load_session_replay_fixture(
                        args.session_replay
                    ).identity(),
                }
            ),
        },
        "repo": _repo_state(),
        "modes": {},
        "notes": [],
    }
    provenance = collect_artifact_provenance(
        repo_root=REPO_ROOT,
        configured_backend=str(args.backend),
        model_path=str(model_path),
        quant=quant,
        command=list(sys.argv),
        warmups=int(args.warmup_turns),
        repetitions=int(args.repetitions),
        timing_protocol=(
            "live server multi-turn HTTP streaming, greedy ignore_eos, "
            "client-observed TTFT and per-turn prefix counter deltas"
            if transport == "server"
            else "in-process multi-turn, greedy ignore_eos, engine-attributed prefill/decode"
        ),
    )
    if provenance:
        output["provenance"] = provenance

    if args.merge:
        if args.json is None:
            raise SystemExit("--merge needs --json to say where the A/B artifact goes")
        merged = _merge_arm_artifacts(list(args.merge), output=output)
        print("merged " + ", ".join(str(path) for path in args.merge), flush=True)
        return merged

    if isolated:
        return _run_arm_subprocesses(args, output=output, arms=arms)

    if transport == "server":
        repetition = (
            int(args.arm_repetition)
            if args.arm_repetition is not None
            else arms[0][0]
        )
        mode = arms[0][1]
        _run_server_arm(
            args,
            output=output,
            model_path=model_path,
            quant=quant,
            mode=mode,
            repetition=repetition,
        )
        output["comparison"] = _compare(
            output["modes"],
            baseline_artifact=args.baseline_artifact,
        )
        return output

    # Only reachable with a single mode: every larger plan takes the subprocess
    # path above, so this process loads at most one engine.
    for mode in modes:
        print(f"=== mode {mode}: loading {model_path.name}", flush=True)
        llm = LLM(
            str(model_path),
            backend=str(args.backend),
            quant=quant,
            prefix_cache=mode,
            max_active_requests=int(args.max_active_requests),
            max_sequence_length=int(args.max_sequence_length),
        )
        engine = llm
        # Warm up the model + a short prefix so the first lane is not paying
        # graph capture and allocator growth.
        def inprocess_turn(
            *,
            messages: Sequence[Mapping[str, Any]],
            tools: Sequence[Mapping[str, Any]] | None,
            max_tokens: int,
        ) -> dict[str, Any]:
            return _run_turn(
                llm,
                engine=engine,
                messages=messages,
                tools=tools,
                max_tokens=max_tokens,
            )

        warmup = _run_warmup(inprocess_turn, turns=int(args.warmup_turns))
        lanes = _build_lanes(args, llm)
        lane_ids = sorted(lanes)
        repetitions: list[dict[str, Any]] = []
        for repetition in _plan_repetitions(args):
            ordered = _lane_order(lane_ids, repetition)
            results: list[LaneResult] = []
            for lane_id in ordered:
                print(f"    [{mode} r{repetition}] lane {lane_id}", flush=True)
                results.append(
                    _run_lane(
                        llm,
                        engine=engine,
                        lane_id=lane_id,
                        lane=lanes[lane_id],
                        turn_limit=args.turn_limit,
                    )
                )
            repetitions.append(_repetition_record(repetition, ordered, results))
        output["modes"][mode] = {
            "repetitions": repetitions,
            "warmup": {
                "turns": [
                    {key: value for key, value in record.items() if key != "text"}
                    for record in warmup
                ]
            },
            "live_loop_snapshot": llm.live_loop_snapshot(),
        }
        llm.close()
        del llm

    output["comparison"] = _compare(
        output["modes"],
        baseline_artifact=args.baseline_artifact,
    )
    return output


def _compare(
    modes: Mapping[str, Any],
    *,
    baseline_artifact: Path | None = None,
) -> dict[str, Any]:
    if "off" in modes and "radix" in modes:
        off_payload = modes["off"]
        radix_payload = modes["radix"]
    elif baseline_artifact is not None and "radix" in modes:
        baseline = json.loads(Path(baseline_artifact).read_text(encoding="utf-8"))
        off_payload = baseline["modes"]["off"]
        radix_payload = modes["radix"]
    elif baseline_artifact is not None and "off" in modes:
        baseline = json.loads(Path(baseline_artifact).read_text(encoding="utf-8"))
        off_payload = modes["off"]
        radix_payload = baseline["modes"]["radix"]
    else:
        return {}
    comparison: dict[str, Any] = {
        "baseline_artifact": (
            None if baseline_artifact is None else str(baseline_artifact)
        ),
        "baseline_repo_revision": None,
    }
    if baseline_artifact is not None:
        baseline = json.loads(Path(baseline_artifact).read_text(encoding="utf-8"))
        comparison["baseline_repo_revision"] = baseline.get("repo", {}).get(
            "revision"
        )
    off_reps = list(off_payload["repetitions"])
    radix_reps = list(radix_payload["repetitions"])
    pairs = min(len(off_reps), len(radix_reps))
    for index in range(pairs):
        off = off_reps[index]["summary"]
        radix = radix_reps[index]["summary"]
        comparison[f"repetition_{index}"] = {
            "off_wall_ms": off["wall_ms"],
            "radix_wall_ms": radix["wall_ms"],
            "wall_delta_percent": (
                100.0 * (radix["wall_ms"] - off["wall_ms"]) / off["wall_ms"]
                if off["wall_ms"]
                else 0.0
            ),
            "off_output_tokens_per_second": off["output_tokens_per_second"],
            "radix_output_tokens_per_second": radix["output_tokens_per_second"],
            "off_hits": off["hits"],
            "radix_hits": radix["hits"],
            "radix_lookups": radix["lookups"],
            "radix_reused_tokens": radix["reused_tokens"],
            "radix_fallback_reasons": radix["fallback_reasons"],
            "off_ttft_ms": off.get("ttft_ms", {}),
            "radix_ttft_ms": radix.get("ttft_ms", {}),
            "ttft_median_delta_percent": _median_delta_percent(
                off.get("ttft_ms", {}), radix.get("ttft_ms", {})
            ),
            "off_by_kind": off["by_kind"],
            "radix_by_kind": radix["by_kind"],
        }
    return comparison


def _median_delta_percent(
    baseline: Mapping[str, Any], candidate: Mapping[str, Any]
) -> float | None:
    base_median = baseline.get("median") if isinstance(baseline, Mapping) else None
    candidate_median = (
        candidate.get("median") if isinstance(candidate, Mapping) else None
    )
    if not base_median or candidate_median is None:
        return None
    return 100.0 * (float(candidate_median) - float(base_median)) / float(base_median)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--backend", default="hip_gfx1151")
    parser.add_argument("--quant", default="gguf_q4_k_m")
    parser.add_argument("--sharegpt", type=Path, default=DEFAULT_SHAREGPT)
    parser.add_argument("--agentic", type=Path, default=DEFAULT_AGENTIC)
    parser.add_argument(
        "--session-replay",
        type=Path,
        default=None,
        help=(
            "optional session-replay fixture (e.g. "
            f"{DEFAULT_SESSION_REPLAY.name}): lanes that resend a recorded "
            "agent-session transcript cumulative turn by turn"
        ),
    )
    parser.add_argument(
        "--session-replay-workloads",
        nargs="*",
        default=None,
        help="workload ids inside the session-replay fixture (default: all)",
    )
    parser.add_argument(
        "--agentic-workloads",
        nargs="*",
        default=["small_repo", "growing_history"],
    )
    parser.add_argument(
        "--lane-kinds",
        choices=("all", "sharegpt", "code", "session"),
        default="all",
    )
    parser.add_argument(
        "--modes",
        nargs="*",
        default=["off"],
        help=(
            "prefix-cache modes to measure. One arm is one mode at one "
            "repetition; a run that needs more than one engine load executes "
            "each arm in its own subprocess and merges the artifacts, because "
            "a second prefix-cache engine in one process faults the GPU"
        ),
    )
    parser.add_argument(
        "--baseline-artifact",
        type=Path,
        default=None,
        help="artifact from the other mode; adds a paired comparison block",
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=1,
        help=(
            "measured repetitions per mode (at least 1). On the server "
            "transport each repetition is another engine load, so a multi-arm "
            "plan runs one repetition per subprocess"
        ),
    )
    parser.add_argument(
        "--transport",
        choices=("inprocess", "server"),
        default="inprocess",
        help=(
            "inprocess drives the engine directly; server drives the live "
            "OpenAI-compatible chat endpoint over an in-process ASGI client"
        ),
    )
    parser.add_argument(
        "--arm-order",
        choices=("sequential", "alternating"),
        default="sequential",
        help=(
            "alternating reverses the mode order on odd repetitions so host "
            "drift cannot favor one side of the A/B"
        ),
    )
    parser.add_argument(
        "--arm-repetition",
        type=int,
        default=None,
        help=(
            "internal: the plan repetition this process measures, so an arm "
            "keeps the lane order its position in the plan calls for. The "
            "multi-arm orchestrator pairs it with --repetitions 1; on its own "
            "it runs just that repetition"
        ),
    )
    parser.add_argument(
        "--warmup-turns",
        type=int,
        default=1,
        help=(
            "unmeasured turns driven before each arm's lanes (a short ready "
            "turn plus turns of an unrelated warmup conversation)"
        ),
    )
    parser.add_argument(
        "--merge",
        type=Path,
        nargs="*",
        default=None,
        help=(
            "merge one-arm-per-process artifacts into a single A/B artifact, "
            "in the listed order (--json names the output path)"
        ),
    )
    parser.add_argument(
        "--dump-sse",
        type=Path,
        default=None,
        help=(
            "server transport: append every raw SSE line to this file, for "
            "diagnosing which chunk carries which telemetry"
        ),
    )
    parser.add_argument("--turn-limit", type=int, default=None)
    parser.add_argument("--sharegpt-tokens", type=int, default=96)
    parser.add_argument("--sharegpt-long-tokens", type=int, default=384)
    parser.add_argument("--code-tokens", type=int, default=192)
    parser.add_argument("--max-active-requests", type=int, default=1)
    parser.add_argument("--max-sequence-length", type=int, default=16384)
    parser.add_argument("--hardware-label")
    parser.add_argument("--json", type=Path)
    return parser


_RETIRED_FLAGS: dict[str, str] = {
    "--allow-multi-mode": (
        "note: --allow-multi-mode is retired and ignored; a run with more than "
        "one arm now executes one subprocess per arm and merges the artifacts"
    ),
}


def _strip_retired_flags(argv: Sequence[str]) -> list[str]:
    """Drop retired flags with a note, so old commands keep working safely."""

    kept: list[str] = []
    for token in argv:
        message = _RETIRED_FLAGS.get(token)
        if message is None:
            kept.append(token)
        else:
            print(message, file=sys.stderr, flush=True)
    return kept


def main(argv: Sequence[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(_strip_retired_flags(raw))
    output = run(args)
    text = json.dumps(output, indent=1, default=str)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.json}")
    summary = {
        mode: payload["repetitions"][0]["summary"]
        for mode, payload in output["modes"].items()
        if payload.get("repetitions")
    }
    print(json.dumps({"summary": summary, "comparison": output["comparison"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
