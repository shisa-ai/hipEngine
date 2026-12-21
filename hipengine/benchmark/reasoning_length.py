"""Reasoning-length (overthinking) diagnostics for quant quality probes.

A low-bit quant can answer correctly while spending far more reasoning tokens,
and under greedy decoding it can loop without answering.  Fixed-text KL and
perplexity do not see free-running chain-of-thought length.  This module owns
the torch-free analysis: split reasoning/answer text, count completion tokens
and ``Wait`` self-corrections, check answers, and compare builds by median
completion-token inflation and effective speed.

Live generation is deliberately outside this module.  Callers supply outputs
from ``LLM.generate_detailed()`` or saved records; the helper never imports a
GPU runtime.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from statistics import median
from typing import Any
import re

KIND = "hipengine_reasoning_length_probe"
SCHEMA_VERSION = 1

_THINK_OPEN_TAGS = ("<think>", "<|channel>thought\n")
_THINK_CLOSE_TAGS = ("</think>", "<channel|>")
_WAIT_RE = re.compile(r"\bWait\b")
_NUMBER_RE = re.compile(
    r"(?<![\w.])-?(?:\d+\s*/\s*\d+|\d+(?:\.\d+)?)(?!\w)"
)
_FRAC_RE = re.compile(r"\\(?:d|t)?frac\s*\{\s*(-?\d+(?:\.\d+)?)\s*\}\s*\{\s*(-?\d+(?:\.\d+)?)\s*\}")


def _get(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def split_reasoning(text: Any, *, initially_open: bool = False) -> tuple[str, str]:
    """Return ``(reasoning, answer)`` from raw generated text.

    Handles Qwen ``<think>...</think>`` and channel-style thought tags.  When
    ``initially_open`` is true (the prompt ended inside an open thought block),
    text without a close tag is all reasoning.
    """

    raw = str(text or "")
    open_at = min(
        (raw.find(tag) for tag in _THINK_OPEN_TAGS if raw.find(tag) >= 0),
        default=-1,
    )
    close_at = min(
        (raw.find(tag) for tag in _THINK_CLOSE_TAGS if raw.find(tag) >= 0),
        default=-1,
    )
    if open_at >= 0 and (close_at < 0 or open_at < close_at):
        open_tag = next(tag for tag in _THINK_OPEN_TAGS if raw.startswith(tag, open_at))
        body_start = open_at + len(open_tag)
        if close_at >= 0:
            close_tag = next(tag for tag in _THINK_CLOSE_TAGS if raw.startswith(tag, close_at))
            return raw[body_start:close_at].strip(), raw[close_at + len(close_tag):].strip()
        return raw[body_start:].strip(), ""
    if close_at >= 0:
        close_tag = next(tag for tag in _THINK_CLOSE_TAGS if raw.startswith(tag, close_at))
        return raw[:close_at].strip(), raw[close_at + len(close_tag):].strip()
    if initially_open:
        return raw.strip(), ""
    return "", raw.strip()


def count_wait(text: Any) -> int:
    """Count case-sensitive ``Wait`` self-correction tokens."""

    return len(_WAIT_RE.findall(str(text or "")))


def _parse_number(token: str) -> float | None:
    value = token.replace(",", "").strip()
    try:
        if "/" in value:
            numerator, denominator = value.split("/", 1)
            denominator_value = float(denominator)
            if denominator_value == 0:
                return None
            return float(numerator) / denominator_value
        return float(value)
    except (TypeError, ValueError):
        return None


def _clean_answer(text: str) -> str:
    cleaned = _FRAC_RE.sub(lambda match: f"{match.group(1)}/{match.group(2)}", text)
    cleaned = cleaned.replace("\\boxed{", " ").replace("\\text{", " ")
    cleaned = cleaned.replace("}", " ").replace("{", " ")
    cleaned = cleaned.replace(",", "")
    cleaned = cleaned.replace("$", " ")
    cleaned = cleaned.replace("**", " ")
    cleaned = cleaned.replace("`", " ")
    return re.sub(r"\s+", " ", cleaned).strip().lower()


def answer_matches(answer: Any, expected_answer: Any) -> bool:
    """Check an answer against a string or numeric/fraction expectation.

    Numeric expectations match any numeric or fraction candidate in the answer
    (including LaTeX ``\\frac``); string expectations use a normalized
    case-insensitive substring match.  Empty expectations are rejected.
    """

    expected = str(expected_answer or "").strip()
    if not expected:
        raise ValueError("expected_answer must be non-empty")
    answer_text = _clean_answer(str(answer or ""))
    expected_clean = _clean_answer(expected)
    expected_number = _parse_number(expected_clean)
    if expected_number is not None and _NUMBER_RE.fullmatch(expected_clean.replace(" ", "")):
        for match in _NUMBER_RE.finditer(answer_text):
            candidate = _parse_number(match.group(0).replace(" ", ""))
            if candidate is not None:
                tolerance = max(1e-6, abs(expected_number) * 1e-6)
                if abs(candidate - expected_number) <= tolerance:
                    return True
        return False
    return bool(expected_clean) and expected_clean in answer_text


def completion_token_count(output: Any) -> int | None:
    """Exact completion-token count from IDs or finish accounting, else None."""

    ids = _get(output, "generated_token_ids")
    if ids is not None:
        return len(tuple(ids))
    finish = _get(output, "finish_details")
    if finish is None:
        return None
    fields = ("reasoning_tokens", "answer_tokens", "tool_call_tokens", "structured_tokens")
    total = sum(max(0, int(_get(finish, field, 0) or 0)) for field in fields)
    return total if total > 0 else None


def _reasoning_token_count(
    output: Any,
    *,
    close_token_ids: Sequence[int],
    initially_open: bool,
) -> int | None:
    finish = _get(output, "finish_details")
    finish_reasoning = int(_get(finish, "reasoning_tokens", 0) or 0) if finish is not None else 0
    if finish_reasoning > 0:
        return finish_reasoning
    ids = _get(output, "generated_token_ids")
    if ids is not None:
        tokens = tuple(int(token) for token in ids)
        close = set(int(token) for token in close_token_ids)
        if close:
            for index, token in enumerate(tokens):
                if token in close:
                    return index
            return len(tokens) if initially_open else 0
    return None


def analyze_run(
    output: Any,
    *,
    expected_answer: Any,
    close_token_ids: Sequence[int] = (),
    initially_open: bool = False,
) -> dict[str, Any]:
    """Analyze one generation output into reasoning-length probe fields."""

    text = str(_get(output, "text", "") or "")
    reasoning, answer = split_reasoning(text, initially_open=initially_open)
    finish = _get(output, "finish_details")
    finish_reason = None if finish is None else str(_get(finish, "reason", "") or "")
    completion_tokens = completion_token_count(output)
    reasoning_tokens = _reasoning_token_count(
        output,
        close_token_ids=close_token_ids,
        initially_open=initially_open,
    )
    truncated = finish_reason in {"length", "deadline", "cancelled"} or bool(
        _get(finish, "deadline_exceeded", False) or _get(finish, "cancelled", False)
    )
    return {
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "answer_tokens": (
            None
            if completion_tokens is None or reasoning_tokens is None
            else max(0, completion_tokens - reasoning_tokens)
        ),
        "reasoning_chars": len(reasoning),
        "answer_chars": len(answer),
        "wait_count": count_wait(text),
        "correct": answer_matches(answer, expected_answer),
        "finish_reason": finish_reason,
        "truncated": truncated,
        "reasoning_text": reasoning,
        "answer_text": answer,
    }


def _median_or_none(values: Sequence[int | float | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    return float(median(present)) if present else None


def _validate_records(records: Sequence[Mapping[str, Any]]) -> None:
    if not records:
        raise ValueError("records must be non-empty")
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"record {index} must be a mapping")
        for field in ("build", "prompt_id"):
            if not str(record.get(field, "")).strip():
                raise ValueError(f"record {index} needs a non-empty {field}")
        if "completion_tokens" not in record:
            raise ValueError(f"record {index} needs analyzed completion_tokens")


def _summarize_group(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    correct_values = [bool(record.get("correct")) for record in records]
    elapsed_values = [
        float(record["elapsed_seconds"])
        for record in records
        if record.get("elapsed_seconds") is not None
    ]
    observed_tok_s = None
    if len(elapsed_values) == len(records) and sum(elapsed_values) > 0:
        total_tokens = sum(
            int(record.get("completion_tokens") or 0) for record in records
        )
        observed_tok_s = total_tokens / sum(elapsed_values)
    return {
        "n_runs": len(records),
        "median_completion_tokens": _median_or_none(
            [record.get("completion_tokens") for record in records]
        ),
        "median_reasoning_tokens": _median_or_none(
            [record.get("reasoning_tokens") for record in records]
        ),
        "median_wait_count": _median_or_none(
            [record.get("wait_count") for record in records]
        ),
        "median_reasoning_chars": _median_or_none(
            [record.get("reasoning_chars") for record in records]
        ),
        "median_elapsed_seconds": _median_or_none(elapsed_values),
        "observed_total_tok_s": observed_tok_s,
        "correct_count": sum(1 for value in correct_values if value),
        "correct_rate": sum(1 for value in correct_values if value) / len(records),
        "truncated_count": sum(1 for record in records if record.get("truncated")),
    }


def summarize_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Group analyzed records by build and prompt into medians and rates."""

    _validate_records(records)
    builds: dict[str, dict[str, list[Mapping[str, Any]]]] = {}
    for record in records:
        build = str(record["build"])
        prompt_id = str(record["prompt_id"])
        builds.setdefault(build, {}).setdefault(prompt_id, []).append(record)
    summary: dict[str, Any] = {}
    for build, prompts in builds.items():
        all_records = [record for group in prompts.values() for record in group]
        summary[build] = {
            "rows": {
                prompt_id: _summarize_group(group)
                for prompt_id, group in sorted(prompts.items())
            },
            "overall": _summarize_group(all_records),
        }
    return summary


def effective_speed(decode_tok_s: float, token_inflation: float) -> float:
    """Useful decode speed after paying for reasoning-token inflation."""

    speed = float(decode_tok_s)
    inflation = float(token_inflation)
    if speed <= 0 or not speed == speed:
        raise ValueError("decode_tok_s must be positive and finite")
    if inflation <= 0 or not inflation == inflation:
        raise ValueError("token_inflation must be positive and finite")
    return speed / inflation


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return float(numerator) / float(denominator)


def compare_builds(
    summary: Mapping[str, Any],
    *,
    baseline: str,
    candidates: Sequence[str],
    decode_tok_s: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Compare candidate builds to a baseline by token inflation and Wait cost."""

    if baseline not in summary:
        raise ValueError(f"baseline build {baseline!r} is not in summary")
    base = summary[baseline]
    base_rows = base["rows"]
    base_overall = base["overall"]
    result: dict[str, Any] = {}
    for candidate in candidates:
        if candidate not in summary:
            raise ValueError(f"candidate build {candidate!r} is not in summary")
        cand = summary[candidate]
        row_inflation = {}
        for prompt_id, base_row in base_rows.items():
            cand_row = cand["rows"].get(prompt_id)
            if cand_row is None:
                continue
            row_inflation[prompt_id] = _ratio(
                cand_row.get("median_completion_tokens"),
                base_row.get("median_completion_tokens"),
            )
        overall_inflation = _ratio(
            cand["overall"].get("median_completion_tokens"),
            base_overall.get("median_completion_tokens"),
        )
        effective = None
        if decode_tok_s and candidate in decode_tok_s and overall_inflation is not None:
            effective = effective_speed(decode_tok_s[candidate], overall_inflation)
        result[candidate] = {
            "row_token_inflation": row_inflation,
            "overall_token_inflation": overall_inflation,
            "median_wait_delta": (
                None
                if cand["overall"].get("median_wait_count") is None
                or base_overall.get("median_wait_count") is None
                else float(cand["overall"]["median_wait_count"])
                - float(base_overall["median_wait_count"])
            ),
            "correct_rate_delta": float(cand["overall"]["correct_rate"])
            - float(base_overall["correct_rate"]),
            "truncated_delta": int(cand["overall"]["truncated_count"])
            - int(base_overall["truncated_count"]),
            "effective_decode_tok_s": effective,
            "decode_tok_s": None if not decode_tok_s else decode_tok_s.get(candidate),
        }
    return {
        "baseline": baseline,
        "candidates": result,
    }


def run_probe(
    run_fn: Any,
    *,
    prompts: Sequence[Mapping[str, Any]],
    builds: Sequence[str],
    seeds: Sequence[int],
    close_token_ids: Sequence[int] = (),
    initially_open: bool = False,
) -> dict[str, Any]:
    """Run caller-supplied generations and return records, summary, comparison.

    ``run_fn(build, prompt_text, seed)`` must return a ``GenerationOutput`` or
    a mapping with ``text`` and optional ``generated_token_ids``/
    ``finish_details``.  The first build is the baseline.
    """

    if not prompts:
        raise ValueError("prompts must be non-empty")
    if not builds:
        raise ValueError("builds must be non-empty")
    if not seeds:
        raise ValueError("seeds must be non-empty")
    for index, row in enumerate(prompts):
        if not isinstance(row, Mapping):
            raise ValueError(f"prompt {index} must be a mapping")
        for field in ("id", "prompt", "expected_answer"):
            if not str(row.get(field, "")).strip():
                raise ValueError(f"prompt {index} needs a non-empty {field}")
    records: list[dict[str, Any]] = []
    for build in builds:
        for row in prompts:
            for seed in seeds:
                output = run_fn(str(build), str(row["prompt"]), int(seed))
                analysis = analyze_run(
                    output,
                    expected_answer=row["expected_answer"],
                    close_token_ids=close_token_ids,
                    initially_open=initially_open,
                )
                records.append(
                    {
                        "build": str(build),
                        "prompt_id": str(row["id"]),
                        "seed": int(seed),
                        **analysis,
                    }
                )
    summary = summarize_records(records)
    comparison = compare_builds(
        summary,
        baseline=str(builds[0]),
        candidates=[str(build) for build in builds[1:]],
    )
    return {
        "kind": KIND,
        "schema_version": SCHEMA_VERSION,
        "records": records,
        "summary": summary,
        "comparison": comparison,
    }
