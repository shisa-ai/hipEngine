"""Deterministic, judge-free model-eval scoring and paired comparison.

Generation is deliberately not implemented here. The CLI in
``scripts/model_evals.py`` sends every model request through hipEngine's
OpenAI-compatible chat endpoint. This module owns only dataset subsetting,
answer extraction, official-verifier result normalization, summaries and
matched-request comparisons.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import Decimal, InvalidOperation
import hashlib
import json
import random
import re
from typing import Any

from hipengine.benchmark.paired_task_eval import compare_task_eval

KIND = "hipengine_model_evals"
SCHEMA_VERSION = 1
EVAL_NAMES = ("gpqa-diamond", "ifbench", "evalplus", "gsm8k", "shisa-jp-ifeval")
_LETTERS = "ABCD"
_NUMBER_PATTERN = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
_NUMBER_RE = re.compile(f"^{_NUMBER_PATTERN}$")
_GPQA_LINE_RE = re.compile(r"^(?:answer\s*:?\s*)?\(?([A-D])\)?\s*\.?$", re.IGNORECASE)
_GSM8K_LINE_RE = re.compile(
    f"^(?:####|answer\\s*:?)\\s*({_NUMBER_PATTERN})$", re.IGNORECASE
)


def _identifier(row: Mapping[str, Any]) -> str:
    identifier = str(row.get("id", "")).strip()
    if not identifier:
        raise ValueError("every eval row needs a non-empty id")
    return identifier


def select_subset(rows: Sequence[Mapping[str, Any]], limit: int, seed: int) -> list[Mapping[str, Any]]:
    """Select a fixed seeded subset; ``limit=0`` means the full dataset."""

    if not rows:
        raise ValueError("eval dataset must be non-empty")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError("limit must be a non-negative integer; zero means all rows")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    seen: set[str] = set()
    for row in rows:
        identifier = _identifier(row)
        if identifier in seen:
            raise ValueError(f"duplicate eval row id {identifier!r}")
        seen.add(identifier)
    if limit == 0 or limit >= len(rows):
        return list(rows)
    indices = sorted(random.Random(seed).sample(range(len(rows)), limit))
    return [rows[index] for index in indices]


def dataset_sha256(rows: Sequence[Mapping[str, Any]]) -> str:
    """Fingerprint the full dataset, independently of the selected subset."""

    canonical = json.dumps(
        list(rows), sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def prepare_gpqa_item(
    row: Mapping[str, Any], *, item_id: str, seed: int
) -> dict[str, Any]:
    """Build four options and a fixed per-item shuffle for GPQA Diamond."""

    question = str(row.get("question", "")).strip()
    correct = str(row.get("correct_answer", "")).strip()
    incorrect = row.get("incorrect_answers")
    if not question or not correct or not isinstance(incorrect, Sequence) or len(incorrect) != 3:
        raise ValueError("GPQA row needs a question, correct answer and three incorrect answers")
    options = [correct, *(str(value).strip() for value in incorrect)]
    if any(not option for option in options) or len(set(options)) != 4:
        raise ValueError("GPQA options must be non-empty and distinct")
    if not item_id.strip():
        raise ValueError("GPQA item id must be non-empty")
    digest = hashlib.sha256(f"{seed}:{item_id}".encode("utf-8")).digest()
    shuffled = list(options)
    random.Random(int.from_bytes(digest[:8], "big")).shuffle(shuffled)
    correct_letter = _LETTERS[shuffled.index(correct)]
    option_text = "\n".join(
        f"{letter}. {option}" for letter, option in zip(_LETTERS, shuffled)
    )
    prompt = (
        f"{question}\n\n{option_text}\n\n"
        "Reason about the question, then put only the final option letter on the last line "
        "as `Answer: X`."
    )
    return {
        "id": item_id,
        "category": "science",
        "question": question,
        "prompt": prompt,
        "options": shuffled,
        "correct_answer": correct,
        "correct_letter": correct_letter,
    }


def score_gpqa_response(item: Mapping[str, Any], response: str) -> dict[str, Any]:
    """Extract the last standalone option-letter line, without an LLM judge."""

    extracted = None
    for line in response.splitlines():
        match = _GPQA_LINE_RE.fullmatch(line.replace("*", "").strip())
        if match:
            extracted = match.group(1).upper()
    return {
        "pass": extracted == item["correct_letter"],
        "extracted": extracted,
    }


def _number(text: str) -> Decimal | None:
    stripped = text.strip()
    if stripped and stripped[0] in "$€£¥":
        stripped = stripped[1:].strip()
    if not _NUMBER_RE.fullmatch(stripped):
        return None
    try:
        return Decimal(stripped.replace(",", ""))
    except InvalidOperation:
        return None


def gsm8k_gold_answer(answer: str) -> Decimal:
    """Read the numeric value after the last GSM8K ``####`` marker."""

    marker = answer.rfind("####")
    if marker < 0:
        raise ValueError("GSM8K gold answer has no #### marker")
    value = _number(answer[marker + 4 :])
    if value is None:
        raise ValueError("GSM8K gold answer is not one numeric value")
    return value


def score_gsm8k_response(gold_answer: str | Decimal, response: str) -> dict[str, Any]:
    """Compare a final marked numeric answer using exact decimal equality."""

    gold = gsm8k_gold_answer(gold_answer) if isinstance(gold_answer, str) else gold_answer
    if not isinstance(gold, Decimal):
        raise ValueError("gold answer must be a GSM8K string or Decimal")
    extracted = None
    extracted_value = None
    for line in response.splitlines():
        match = _GSM8K_LINE_RE.fullmatch(line.replace("*", "").strip())
        if match:
            value = _number(match.group(1))
            if value is not None:
                extracted = match.group(1)
                extracted_value = value
    return {
        "pass": extracted_value is not None and extracted_value == gold,
        "extracted": extracted,
    }


def _ifbench_instruction_results(
    row: Mapping[str, Any], response: str, registry: Mapping[str, Any], *, loose: bool
) -> list[bool]:
    instructions = row.get("instruction_id_list")
    kwargs = row.get("kwargs")
    if not isinstance(instructions, Sequence) or not instructions or not isinstance(kwargs, Sequence) or len(instructions) != len(kwargs):
        raise ValueError("IFBench row needs matching, non-empty instruction and kwargs lists")
    results: list[bool] = []
    for instruction_id, raw_kwargs in zip(instructions, kwargs):
        if instruction_id not in registry or not isinstance(raw_kwargs, Mapping):
            raise ValueError(f"unknown IFBench instruction or malformed kwargs: {instruction_id!r}")
        checker = registry[instruction_id](instruction_id)
        values = dict(raw_kwargs)
        if not loose:
            values = {key: value for key, value in values.items() if value is not None}
        checker.build_description(**values)
        args = checker.get_instruction_args()
        if args and "prompt" in args:
            checker.build_description(prompt=row["prompt"])
        if not loose:
            results.append(bool(response.strip()) and bool(checker.check_following(response)))
            continue
        lines = response.split("\n")
        remove_first = "\n".join(lines[1:]).strip()
        remove_last = "\n".join(lines[:-1]).strip()
        remove_both = "\n".join(lines[1:-1]).strip()
        revised = response.replace("*", "")
        transformations = (
            response,
            revised,
            remove_first,
            remove_last,
            remove_both,
            remove_first.replace("*", ""),
            remove_last.replace("*", ""),
            remove_both.replace("*", ""),
        )
        results.append(
            any(
                bool(candidate.strip()) and bool(checker.check_following(candidate))
                for candidate in transformations
            )
        )
    return results


def score_ifbench_response(
    row: Mapping[str, Any], response: str, registry: Mapping[str, Any]
) -> dict[str, Any]:
    """Apply the official IFBench registry with strict and loose transformations."""

    strict = _ifbench_instruction_results(row, response, registry, loose=False)
    loose = _ifbench_instruction_results(row, response, registry, loose=True)
    return {
        "pass": all(loose),
        "pass_strict": all(strict),
        "pass_loose": all(loose),
        "strict_instructions": strict,
        "loose_instructions": loose,
    }


def normalize_evalplus_result(result: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize official EvalPlus base/plus statuses into one pass@1 row."""

    statuses = {"pass", "fail", "timeout"}
    base = result.get("base_status")
    plus = result.get("plus_status")
    if base not in statuses or plus not in statuses:
        raise ValueError("EvalPlus result needs base_status and plus_status in pass/fail/timeout")
    timeout = base == "timeout" or plus == "timeout"
    return {
        "pass": base == "pass" and plus == "pass",
        "base_pass": base == "pass",
        "plus_pass": plus == "pass",
        "base_status": base,
        "plus_status": plus,
        "timeout": timeout,
    }


def normalize_shisa_status(status: str) -> dict[str, Any]:
    """Keep Shisa PASS/FAIL/UNRESOLVED/ERROR and its pass-rate bounds distinct."""

    if status not in {"PASS", "FAIL", "UNRESOLVED", "ERROR"}:
        raise ValueError(f"unknown Shisa judge status: {status!r}")
    return {
        "status": status,
        "pass": status == "PASS",
        "pass_lower": status == "PASS",
        "pass_upper": status in {"PASS", "UNRESOLVED"},
        "unresolved": status == "UNRESOLVED",
        "error": "Shisa judge ERROR" if status == "ERROR" else None,
    }


def _metric_value(row: Mapping[str, Any], metric: str) -> bool:
    if metric not in row or not isinstance(row[metric], bool):
        raise ValueError(f"row {row.get('id')!r} needs boolean metric {metric!r}")
    return row[metric]


def summarize_records(
    records: Sequence[Mapping[str, Any]], *, eval_name: str, model: str, metric: str = "pass"
) -> dict[str, Any]:
    """Summarize one model run; operational errors make it incomplete."""

    if not records:
        raise ValueError("eval records must be non-empty")
    if not eval_name.strip() or not model.strip() or not metric.strip():
        raise ValueError("eval name, model and metric must be non-empty")
    total = len(records)
    passed = 0
    timeouts = 0
    errors = 0
    unresolved = 0
    seconds = 0.0
    completion_tokens = 0
    prompt_tokens = 0
    categories: dict[str, dict[str, int]] = {}
    for row in records:
        passed += int(_metric_value(row, metric))
        timeout = row.get("timeout", False)
        if not isinstance(timeout, bool):
            raise ValueError("timeout must be boolean")
        timeouts += int(timeout)
        error = row.get("error")
        errors += int(error is not None)
        unresolved += int(row.get("status") == "UNRESOLVED")
        seconds += float(row.get("seconds", 0.0))
        completion_tokens += int(row.get("completion_tokens", 0))
        prompt_tokens += int(row.get("prompt_tokens", 0))
        category = str(row.get("category", "")).strip()
        if not category:
            raise ValueError("every eval record needs a non-empty category")
        bucket = categories.setdefault(category, {"total": 0, "passed": 0, "timeouts": 0, "errors": 0})
        bucket["total"] += 1
        bucket["passed"] += int(_metric_value(row, metric))
        bucket["timeouts"] += int(timeout)
        bucket["errors"] += int(error is not None)
    denominator = total - errors
    answered = total - errors - timeouts
    by_category = {
        category: {
            **bucket,
            "pass_rate": bucket["passed"] / (bucket["total"] - bucket["errors"])
            if bucket["total"] > bucket["errors"]
            else None,
        }
        for category, bucket in sorted(categories.items())
    }
    return {
        "kind": KIND,
        "schema_version": SCHEMA_VERSION,
        "eval": eval_name,
        "model": model,
        "metric": metric,
        "total": total,
        "passed": passed,
        "timeouts": timeouts,
        "errors": errors,
        "unresolved": unresolved,
        "complete": errors == 0,
        "pass_rate": passed / denominator if denominator else None,
        "answered": answered,
        "answered_pass_rate": passed / answered if answered else None,
        "seconds": seconds,
        "completion_tokens": completion_tokens,
        "prompt_tokens": prompt_tokens,
        "by_category": by_category,
    }


def _records_by_id(records: Sequence[Mapping[str, Any]], label: str) -> dict[str, Mapping[str, Any]]:
    result: dict[str, Mapping[str, Any]] = {}
    for row in records:
        identifier = _identifier(row)
        if identifier in result:
            raise ValueError(f"{label} has duplicate row id {identifier!r}")
        result[identifier] = row
    return result


def compare_records(
    candidate: Sequence[Mapping[str, Any]],
    reference: Sequence[Mapping[str, Any]],
    candidate_label: str,
    reference_label: str,
    *, metric: str = "pass",
) -> dict[str, Any]:
    """Compare identical requests pairwise; mismatches and errors fail loudly."""

    if not candidate or not reference:
        raise ValueError("both model eval record sets must be non-empty")
    candidate_rows = _records_by_id(candidate, "candidate")
    reference_rows = _records_by_id(reference, "reference")
    if set(candidate_rows) != set(reference_rows):
        raise ValueError("candidate and reference evals cover different row ids")
    paired_rows: list[dict[str, Any]] = []
    dataset = None
    eval_name = None
    for identifier in candidate_rows:
        left = candidate_rows[identifier]
        right = reference_rows[identifier]
        for row in (left, right):
            if row.get("error") is not None:
                raise ValueError(f"row {identifier!r} has an operational error; comparison is incomplete")
            _metric_value(row, metric)
        for field in ("prompt_sha256", "max_tokens", "temperature", "top_p", "speculative_mtp"):
            if left.get(field) != right.get(field):
                raise ValueError(f"row {identifier!r} has mismatched request field {field!r}")
        row_dataset = left.get("dataset_sha256")
        row_eval = left.get("eval")
        if right.get("dataset_sha256") != row_dataset or right.get("eval") != row_eval:
            raise ValueError(f"row {identifier!r} has mismatched dataset or eval identity")
        if dataset is None:
            dataset = row_dataset
            eval_name = row_eval
        elif dataset != row_dataset or eval_name != row_eval:
            raise ValueError("records mix dataset or eval identities")
        paired_rows.append(
            {
                "id": identifier,
                "category": left.get("category"),
                "candidate_pass": _metric_value(left, metric),
                "reference_pass": _metric_value(right, metric),
                "candidate_timeout": left.get("timeout", False),
                "reference_timeout": right.get("timeout", False),
                "candidate_tokens": left.get("completion_tokens"),
                "reference_tokens": right.get("completion_tokens"),
                "candidate_seconds": left.get("seconds"),
                "reference_seconds": right.get("seconds"),
            }
        )
    report = compare_task_eval(
        paired_rows, candidate_label=candidate_label, reference_label=reference_label
    )
    report.update(
        {
            "eval": eval_name,
            "dataset_sha256": dataset,
            "metric": metric,
            "request_match": "prompt, output cap, temperature, top_p and speculative_mtp",
        }
    )
    return report


__all__ = [
    "EVAL_NAMES",
    "KIND",
    "SCHEMA_VERSION",
    "compare_records",
    "dataset_sha256",
    "gsm8k_gold_answer",
    "normalize_evalplus_result",
    "normalize_shisa_status",
    "prepare_gpqa_item",
    "score_gpqa_response",
    "score_gsm8k_response",
    "score_ifbench_response",
    "select_subset",
    "summarize_records",
]
