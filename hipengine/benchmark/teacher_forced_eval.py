"""Teacher-forced NLL/top-1 eval through the live generation API.

The server-side eval endpoint and offline callers use this module so quality
numbers come from the same ``LLM.generate_detailed()`` path and loaded engine
configuration that serves traffic.  Gold tokens are forced with
``forced_tokens_pending`` while ``logprobs=True`` records the model's actual
probability for each gold token; no private runner state is touched.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any
import math

KIND = "hipengine_teacher_forced_eval"
SCHEMA_VERSION = 1


def _validate_ids(values: Any, *, field: str, item_id: str, allow_empty: bool = False) -> list[int]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError(f"item {item_id!r} {field} must be a list of token ids")
    ids = list(values)
    if not ids and not allow_empty:
        raise ValueError(f"item {item_id!r} {field} must be non-empty")
    for token in ids:
        if type(token) is not int or token < 0:
            raise ValueError(f"item {item_id!r} {field} must contain non-negative integers")
    return ids


def score_teacher_forced_output(
    item_id: str,
    output: Any,
    gold_ids: Sequence[int],
    *,
    prompt_tokens: int = 0,
    top_logprobs: int = 1,
) -> dict[str, Any]:
    """Score one forced-token generation output against its gold token ids."""

    identifier = str(item_id or "").strip()
    if not identifier:
        raise ValueError("eval item id must be non-empty")
    gold = _validate_ids(gold_ids, field="gold_ids", item_id=identifier)
    if int(top_logprobs) < 1:
        raise ValueError("top_logprobs must be at least 1")
    generated = getattr(output, "generated_token_ids", None)
    if generated is None:
        raise ValueError(f"item {identifier!r} eval output has no generated_token_ids")
    generated_ids = tuple(int(token) for token in generated)
    if generated_ids != tuple(gold):
        raise ValueError(
            f"item {identifier!r} forced generation returned {generated_ids!r}, expected {tuple(gold)!r}"
        )
    logprobs = tuple(getattr(output, "token_logprobs", ()) or ())
    if len(logprobs) != len(gold):
        raise ValueError(
            f"item {identifier!r} returned {len(logprobs)} token logprobs for {len(gold)} gold tokens"
        )
    per_token_nll: list[float] = []
    top1_matches = 0
    top1_available = 0
    for index, (logprob_row, gold_token) in enumerate(zip(logprobs, gold, strict=True)):
        token_id = int(getattr(logprob_row, "token_id", -1))
        if token_id != gold_token:
            raise ValueError(
                f"item {identifier!r} token {index} logprob id {token_id} != gold {gold_token}"
            )
        logprob = getattr(logprob_row, "logprob", None)
        if logprob is None:
            raise ValueError(f"item {identifier!r} token {index} has no logprob")
        logprob_value = float(logprob)
        if not math.isfinite(logprob_value):
            raise ValueError(f"item {identifier!r} token {index} logprob is non-finite")
        per_token_nll.append(-logprob_value)
        candidates = tuple(getattr(logprob_row, "top_logprobs", ()) or ())
        if candidates:
            best = max(candidates, key=lambda row: float(row[2]))
            top1_available += 1
            if int(best[0]) == gold_token:
                top1_matches += 1
    nll_mean = sum(per_token_nll) / len(per_token_nll)
    return {
        "id": identifier,
        "prompt_tokens": int(prompt_tokens),
        "gold_tokens": len(gold),
        "nll_mean": nll_mean,
        "per_token_nll": per_token_nll,
        "top1_matches": top1_matches,
        "top1_agreement": (
            top1_matches / top1_available if top1_available == len(gold) else None
        ),
        "finite": all(math.isfinite(value) for value in per_token_nll),
    }


def evaluate_teacher_forced(
    llm: Any,
    items: Sequence[Mapping[str, Any]],
    *,
    top_logprobs: int = 1,
) -> dict[str, Any]:
    """Run teacher-forced eval items through ``llm.generate_detailed()``.

    Each item needs a unique ``id``, non-empty ``prompt_ids`` and ``gold_ids``.
    The response carries per-token NLL and aggregate NLL/perplexity/top-1.
    """

    from hipengine import SamplingParams

    if not items:
        raise ValueError("eval items must be non-empty")
    if int(top_logprobs) < 1:
        raise ValueError("top_logprobs must be at least 1")
    seen: set[str] = set()
    normalized: list[tuple[str, list[int], list[int]]] = []
    for raw in items:
        if not isinstance(raw, Mapping):
            raise ValueError("each eval item must be an object")
        identifier = str(raw.get("id", "")).strip()
        if not identifier:
            raise ValueError("eval item id must be non-empty")
        if identifier in seen:
            raise ValueError(f"duplicate eval item id {identifier!r}")
        seen.add(identifier)
        prompt_ids = _validate_ids(raw.get("prompt_ids"), field="prompt_ids", item_id=identifier)
        gold_ids = _validate_ids(raw.get("gold_ids"), field="gold_ids", item_id=identifier)
        normalized.append((identifier, prompt_ids, gold_ids))
    scored: list[dict[str, Any]] = []
    for identifier, prompt_ids, gold_ids in normalized:
        sampling = SamplingParams(
            max_tokens=len(gold_ids),
            temperature=0.0,
            top_p=1.0,
            ignore_eos=True,
            forced_tokens_pending=tuple(gold_ids),
            forced_token_reason="server_eval",
            logprobs=True,
            top_logprobs=int(top_logprobs),
        )
        outputs = llm.generate_detailed([list(prompt_ids)], sampling)
        if len(outputs) != 1:
            raise ValueError(
                f"item {identifier!r} eval expected one output, got {len(outputs)}"
            )
        scored.append(
            score_teacher_forced_output(
                identifier,
                outputs[0],
                gold_ids,
                prompt_tokens=len(prompt_ids),
                top_logprobs=int(top_logprobs),
            )
        )
    total_tokens = sum(item["gold_tokens"] for item in scored)
    total_nll = sum(sum(item["per_token_nll"]) for item in scored)
    nll_mean = total_nll / total_tokens
    top1_available = sum(
        1 for item in scored if item["top1_agreement"] is not None
    )
    top1_matches = sum(item["top1_matches"] for item in scored)
    return {
        "kind": KIND,
        "schema_version": SCHEMA_VERSION,
        "top_logprobs": int(top_logprobs),
        "items": scored,
        "summary": {
            "items": len(scored),
            "gold_tokens": total_tokens,
            "nll_mean": nll_mean,
            "perplexity": math.exp(nll_mean) if math.isfinite(nll_mean) and nll_mean < 700 else None,
            "top1_matches": top1_matches if top1_available == len(scored) else None,
            "top1_agreement": (
                top1_matches / total_tokens if top1_available == len(scored) else None
            ),
            "finite": all(item["finite"] for item in scored),
        },
    }
