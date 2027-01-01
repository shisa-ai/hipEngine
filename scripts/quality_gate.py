#!/usr/bin/env python3
"""Model-quality gate: gold-text NLL and retrieval, candidate profile vs strict.

This is the clearing command for the model-quality gate in
docs/EXECUTION-PROFILES.md section 4.2. Both arms are teacher-forced through
committed gold text, and the gate compares the gold tokens' log-probabilities:

* Gold-text likelihood: mean ΔNLL (candidate - reference) <= 0.005 nats/token
  over all gold tokens, and <= 0.02 in every category. Gold files after the
  first add texts to their categories. The overall mean keeps the weights of
  the first file, so that more texts in one category do not dilute the others.
* Retrieval: on the long retrieval suite, an answer counts as correct when the
  arm's argmax reproduces every token of its number. The candidate must answer
  at least as many as the reference.
* Determinism and finiteness: the candidate's repeats produce bit-identical
  logits, and every logit row is finite. Repeats run the first gold file and
  the retrieval suite; further texts are scored once.

Beside each mean stands a 95% margin from how much the texts of the category
differ, and a reading of it. Rounding pushes the scores of different texts both
ways. A real change keeps pushing one way:

* ``worse`` / ``better``: the whole interval is on one side of zero.
  ``slightly_worse`` if the mean is within its limit.
* ``rounding``: zero is inside, and a loss above the category limit is not.
* ``unclear``: too few texts, or texts too different, to tell the two apart.

The reading does not decide. It says what to do about a failure: look for the
cause if it is ``worse``, add texts written before scoring if it is ``unclear``.

Strict-relative top-1 agreement is reported as a diagnostic, never decided on.
The ownership checks and the rest of the task battery are not covered here;
the report lists them under ``not_covered``.

The arms are built the way ``hipengine.LLM`` builds them (same quant and
profile resolution), and teacher forcing drives the generator's single-request
runner: ``reset()``, ``prefill(ids)`` and ``step(token)``, each returning a
result with full-vocabulary ``logits``. Inkling GGUF uses a fresh text session
per item and its profile's prompt block width instead. Muse Glimmer reuses its
resident session and budgets graph creation by the remaining decode steps. Qwen
hybrid GGUF acquires a session and prefills through the call serving makes.
Gemma 4 uses its session interface over the selected profile's target runner.

Example (gfx1151, about 10 minutes for both arms on a 35B-A3B MoE)::

    uv run python scripts/quality_gate.py \\
        --model /models/gguf/unsloth-Qwen4-35B-A3B-UD-Q4_K_XL/UD-Q4_K_XL \\
        --output /tmp/qwen4-35b-quality-gate.json

Exit status: 0 pass, 1 fail, 2 usage or capability error, 3 incomplete screen.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import multiprocessing
import platform
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

KIND = "hipengine_model_quality_gate"
SCHEMA_VERSION = 3
MIN_REPEATS = 3
EXIT_STATUS = {"passed": 0, "failed": 1, "screen": 3}
DEFAULT_GOLD = tuple(ROOT / "benchmarks" / "prompts" / f"quality-gate-{name}.jsonl"
                     for name in ("gold-v1", "mixed-extra-v1", "general-extra-v1"))
DEFAULT_RETRIEVAL = ROOT / "benchmarks" / "prompts" / "qwen4exp-long-retrieval-v1.jsonl"
#: Binding limits from docs/EXECUTION-PROFILES.md section 4.2.
MAX_MEAN_DELTA_NLL = 0.005
MAX_CATEGORY_DELTA_NLL = 0.02
#: Two-sided 95% quantiles of Student's t for 1, 2, ... degrees of freedom; the last one serves for more.
T95 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
       2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042)
READINGS = {"worse": "a real loss, above the limit", "slightly_worse": "a small loss beyond rounding, within the limit",
            "better": "better, beyond rounding", "rounding": "no more than rounding",
            "unclear": "unclear, needs more texts"}
RETRIEVAL_CATEGORY = "long_retrieval"
NOT_COVERED = (
    "ownership (EXECUTION-PROFILES section 3 surfaces under dynamic scenarios)",
    "task battery beyond long retrieval (scripts/model_evals.py: tool calls, code, math, instructions)",
)


class GateError(RuntimeError):
    """A usage or capability error: the gate could not be evaluated."""


# --------------------------------------------------------------------------- corpus


@dataclass(frozen=True)
class GoldItem:
    """One teacher-forced sequence: a chat prompt followed by gold text."""

    id: str
    category: str
    messages: tuple[Mapping[str, Any], ...]
    gold_text: str | None = None
    answers: tuple[int, ...] = ()
    #: Counts for its category, but not for the weight of the category in the overall mean.
    extra: bool = False

    @property
    def is_retrieval(self) -> bool:
        return bool(self.answers)


def load_gold(*paths: Path) -> list[GoldItem]:
    """Rows with ``id``, ``category``, ``messages`` and a non-empty ``gold``; ``extra`` from the second file on."""

    items = []
    for path in paths:
        for row in _jsonl(path):
            gold = row.get("gold")
            if not isinstance(gold, str) or not gold.strip():
                raise GateError(f"{path}: row {row.get('id')!r} has no gold text")
            items.append(GoldItem(id=str(row["id"]), category=str(row["category"]),
                                  messages=tuple(row["messages"]), gold_text=gold, extra=path != paths[0]))
    if len({item.id for item in items}) != len(items):
        raise GateError(f"{', '.join(map(str, paths))}: duplicate ids")
    return items


def load_retrieval(path: Path) -> list[GoldItem]:
    """Rows with ``id``, ``messages`` and integer ``answers``."""

    items = []
    for row in _jsonl(path):
        answers = tuple(int(a) for a in row.get("answers") or ())
        if not answers:
            raise GateError(f"{path}: row {row.get('id')!r} has no answers")
        items.append(GoldItem(id=str(row["id"]), category=RETRIEVAL_CATEGORY,
                              messages=tuple(row["messages"]), answers=answers))
    return items


def _jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    ids = [str(row.get("id")) for row in rows]
    if len(set(ids)) != len(ids):
        raise GateError(f"{path}: duplicate ids")
    return rows


def retrieval_gold_tokens(encode: Callable[[str], Sequence[int]],
                          answers: Sequence[int]) -> tuple[list[int], list[list[int]]]:
    """Gold text ``1: <n>\\n2: <n>...`` and the token indices of each number."""

    ids: list[int] = []
    spans: list[list[int]] = []
    for index, answer in enumerate(answers, start=1):
        ids.extend(int(t) for t in encode(f"{index}: " if index == 1 else f"\n{index}: "))
        number = [int(t) for t in encode(str(int(answer)))]
        spans.append(list(range(len(ids), len(ids) + len(number))))
        ids.extend(number)
    return ids, spans


# --------------------------------------------------------------------------- scoring


def log_softmax(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    values = values - values.max()
    return values - math.log(float(np.exp(values).sum()))


@dataclass
class Trajectory:
    """Per gold token: its NLL, the arm's argmax, and the logit row's hash."""

    nll: list[float] = field(default_factory=list)
    argmax: list[int] = field(default_factory=list)
    row_sha256: list[str] = field(default_factory=list)
    finite: bool = True

    def add(self, logits: Any, gold_token: int) -> None:
        row = np.ascontiguousarray(np.asarray(logits, dtype=np.float32).reshape(-1))
        if not np.isfinite(row).all():
            self.finite = False
        self.row_sha256.append(hashlib.sha256(row.tobytes()).hexdigest())
        self.argmax.append(int(np.argmax(row)))
        self.nll.append(-float(log_softmax(row)[int(gold_token)]))


def teacher_force(runner: Any, prompt_ids: Sequence[int], gold_ids: Sequence[int]) -> Trajectory:
    """Row ``i`` comes from the logits that predict ``gold_ids[i]``.

    Prefill's logits predict the first gold token. Each step then feeds the
    previous gold token, so the last gold token is never fed.
    """

    if not gold_ids:
        raise GateError("empty gold sequence")
    trajectory = Trajectory()
    runner.reset()
    ids = [int(t) for t in prompt_ids]
    # Request-sized sessions must select the same route as generation. Only
    # the number of future steps is known to the runner, not the gold tokens.
    sized_prefill = getattr(runner, 'prefill_for_scoring', None)
    result = (sized_prefill(ids, steps=len(gold_ids) - 1) if callable(sized_prefill)
              else runner.prefill(ids))
    trajectory.add(result.logits, gold_ids[0])
    for previous, target in zip(gold_ids[:-1], gold_ids[1:]):
        result = runner.step(int(previous))
        trajectory.add(result.logits, target)
    return trajectory


def retrieval_correct(argmax: Sequence[int], gold_ids: Sequence[int],
                      spans: Sequence[Sequence[int]]) -> list[bool]:
    return [all(int(argmax[i]) == int(gold_ids[i]) for i in span) for span in spans]


# --------------------------------------------------------------------------- verdict


def mean_and_margin(values: Sequence[float], weights: Sequence[float]) -> tuple[float, float | None]:
    """Weighted mean of one value per text, and the half width of its 95% interval over texts."""

    x, w = np.asarray(values, dtype=np.float64), np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    mean, n = float(w @ x), len(x)
    if n < 2:
        return mean, None
    error = math.sqrt(n / (n - 1) * float(np.sum((w * (x - mean)) ** 2)))
    return mean, T95[min(n - 1, len(T95)) - 1] * error


def read_change(mean: float, margin: float | None, limit: float) -> str:
    """One of ``READINGS``: whether rounding alone explains this mean."""

    if margin is None:
        return "unclear"
    if mean - margin > 0:
        return "worse" if mean > limit else "slightly_worse"
    if mean + margin < 0:
        return "better"
    return "rounding" if mean + margin <= limit else "unclear"


def evaluate(items: Sequence[Mapping[str, Any]], *, retrieval_spans: Mapping[str, Any],
             candidate_repeats: Sequence[Mapping[str, Trajectory]],
             reference: Mapping[str, Trajectory], limited: bool = False) -> dict[str, Any]:
    """Compare the candidate's first repeat with the reference on every item.

    ``items`` carry ``id``, ``category``, ``gold_ids`` and optionally ``extra``. The verdict follows
    EXECUTION-PROFILES section 4.2; ``top1_agreement`` is a diagnostic.
    """

    if not candidate_repeats:
        raise GateError("no candidate run")
    candidate = candidate_repeats[0]
    lengths = {str(item['id']): len(item['gold_ids']) for item in items}
    required = {str(item['id']) for item in items if not item.get('extra')}
    if not required or len(lengths) != len(items) or not all(lengths.values()):
        raise GateError('invalid item coverage: need unique IDs and nonempty gold and repeat sets')
    for index, run in enumerate((reference, *candidate_repeats)):
        expected = lengths.keys() if index < 2 else required
        if not expected <= run.keys() <= lengths.keys():
            raise GateError(f'arm {index}: incomplete or unexpected item coverage')
        for pid, t in run.items():
            if not (len(t.nll) == len(t.argmax) == len(t.row_sha256) == lengths[pid]):
                raise GateError(f'arm {index}, {pid}: incomplete token coverage')
    per_item = []
    by_category: dict[str, list[tuple[float, int, bool]]] = {}  # Mean, tokens and extra of each text.
    agree = rows = 0
    retrieval = {"reference_correct": 0, "candidate_correct": 0, "items": []}
    for item in items:
        pid = str(item["id"])
        ref, cand = reference[pid], candidate[pid]
        delta = [c - r for c, r in zip(cand.nll, ref.nll)]
        by_category.setdefault(str(item["category"]), []).append((_mean(delta), len(delta), bool(item.get("extra"))))
        agree += sum(int(a == b) for a, b in zip(ref.argmax, cand.argmax))
        rows += len(delta)
        entry = {
            "id": pid, "category": str(item["category"]), "tokens": len(delta),
            "reference_nll_mean": _mean(ref.nll), "candidate_nll_mean": _mean(cand.nll),
            "delta_nll_mean": _mean(delta),
        }
        spans = retrieval_spans.get(pid)
        if spans is not None:
            gold_ids = item["gold_ids"]
            ref_ok = retrieval_correct(ref.argmax, gold_ids, spans)
            cand_ok = retrieval_correct(cand.argmax, gold_ids, spans)
            entry["reference_correct"], entry["candidate_correct"] = ref_ok, cand_ok
            retrieval["reference_correct"] += sum(ref_ok)
            retrieval["candidate_correct"] += sum(cand_ok)
            retrieval["items"].append(pid)
        per_item.append(entry)

    from hipengine.benchmark.position_buckets import bucketize_position_rows

    position_rows = []
    for item in items:
        pid = str(item["id"])
        ref, cand = reference[pid], candidate[pid]
        delta = [c - r for c, r in zip(cand.nll, ref.nll)]
        for index, value in enumerate(delta):
            position_rows.append(
                {
                    "sequence_id": pid,
                    "category": str(item["category"]),
                    "position": index,
                    "nll": cand.nll[index],
                    "reference_nll": ref.nll[index],
                    "nll_delta": value,
                    "top1_equal": ref.argmax[index] == cand.argmax[index],
                }
            )
    position_summary = bucketize_position_rows(position_rows)
    mismatched = []
    for index, repeat in enumerate(candidate_repeats[1:], start=1):
        for pid, trajectory in repeat.items():
            if trajectory.row_sha256 != candidate[pid].row_sha256:
                mismatched.append({"repeat": index, "id": pid})
    finite = all(t.finite for run in (reference, *candidate_repeats) for t in run.values())

    def describe(means: Sequence[float], weights: Sequence[float], tokens: int, limit: float) -> dict[str, Any]:
        mean, margin = mean_and_margin(means, weights)
        return {"delta_nll_mean": mean, "margin": margin, "reading": read_change(mean, margin, limit),
                "texts": len(means), "tokens": tokens}

    details, means, weights = {}, [], []
    for name, texts in sorted(by_category.items()):
        tokens = sum(n for _, n, _ in texts)
        share = sum(n for _, n, extra in texts if not extra) or tokens
        details[name] = describe([m for m, _, _ in texts], [n for _, n, _ in texts], tokens, MAX_CATEGORY_DELTA_NLL)
        means += [m for m, _, _ in texts]
        weights += [n * share / tokens for _, n, _ in texts]
    overall = describe(means, weights, rows, MAX_MEAN_DELTA_NLL)
    mean_delta = overall["delta_nll_mean"]
    categories = {name: detail["delta_nll_mean"] for name, detail in details.items()}
    failing_categories = sorted(
        name for name, value in categories.items() if value > MAX_CATEGORY_DELTA_NLL)
    checks = {
        "gold_nll_mean": mean_delta <= MAX_MEAN_DELTA_NLL,
        "gold_nll_categories": not failing_categories,
        "retrieval": retrieval["candidate_correct"] >= retrieval["reference_correct"],
        "determinism": False if mismatched else (True if len(candidate_repeats) >= MIN_REPEATS else None),
        "finite": finite,
    }
    status = 'passed'
    if any(value is False for value in checks.values()):
        status = 'failed'
    elif limited or checks['determinism'] is None:
        status = 'screen'
    return {
        "status": status,
        "passed": status == 'passed',
        "checks": checks,
        "limits": {"mean_delta_nll_max": MAX_MEAN_DELTA_NLL,
                   "category_delta_nll_max": MAX_CATEGORY_DELTA_NLL},
        "delta_nll_mean": mean_delta,
        "perplexity_ratio": math.exp(mean_delta),
        "delta_nll_by_category": categories,
        "overall": overall,
        "categories": details,
        "failing_categories": failing_categories,
        "retrieval": retrieval,
        "determinism": {"repeats": len(candidate_repeats), "texts": len(required), "mismatches": mismatched},
        "gold_tokens": rows,
        "diagnostics": {"top1_agreement": agree / rows if rows else None},
        "position_buckets": position_summary["buckets"],
        "position_buckets_by_category": position_summary["by_domain"],
        "position_buckets_overall": position_summary["overall"],
        "position_buckets_definition": position_summary["buckets_definition"],
        "position_buckets_bootstrap": position_summary["bootstrap"],
        "items": per_item,
        "not_covered": list(NOT_COVERED),
    }


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return float(np.mean(values)) if values else 0.0


# --------------------------------------------------------------------------- arms


def build_arm(model: str, *, backend: str, quant: str, profile: str,
              max_sequence_length: int, kv_storage: str | None = None) -> tuple[Any, dict[str, Any]]:
    """Construct one generator the way ``hipengine.LLM`` resolves it."""

    from hipengine import LLM
    from hipengine.generation import register_builtin_generators, resolve_text_generator
    from hipengine.generation.qwen35_gguf import Qwen35GGUFBringupGenerator
    from hipengine.llm import _factory_capacity_kwargs

    register_builtin_generators()
    llm = LLM(model, backend=backend, quant=quant, execution_profile=profile,
              max_sequence_length=max_sequence_length, kv_storage=kv_storage)
    weight_index, plugin = llm._load_model_metadata()
    concrete_backend = llm._resolve_backend()
    concrete_quant = llm._resolve_quant(plugin)
    resolution = llm._resolve_execution_profile(
        model_plugin=plugin, backend=concrete_backend, quant=concrete_quant)
    if resolution is None:
        raise GateError(
            f"no execution-profile plans are registered for ({plugin.name}, "
            f"{concrete_backend}, {concrete_quant}); there is nothing to compare")
    factory = resolve_text_generator(model=plugin.name, backend=concrete_backend,
                                     quant=concrete_quant)
    kwargs: dict[str, Any] = {"model_path": model, "weight_index": weight_index,
                              "model_plugin": plugin}
    kwargs.update(_factory_capacity_kwargs(
        resolution.factory or factory, max_sequence_length=max_sequence_length,
        resident_capacity=1, kv_storage=kv_storage))
    loaded = getattr(resolution.factory or factory, "__name__", "generator factory")
    generator = resolution.construct_generator(factory, **kwargs)
    effective_kv = getattr(generator, "kv_storage", None)
    if isinstance(generator, Qwen35GGUFBringupGenerator):
        # Qwen takes its K/V format as LLM passes it: a policy bound before the session.
        if kv_storage is not None:
            generator.request_kv_policy_hint = (
                kv_storage, "fp16", "per_token_head")
        generator._prepare_kv_policy(None)
        effective_kv = "/".join(generator._prepared_kv_signature)
    elif kv_storage is not None and "kv_storage" not in kwargs:
        _close(generator)
        raise GateError(f"{loaded} takes no K/V storage; the gate cannot compare it")
    identity = {
        "requested_profile": profile,
        "profile": resolution.profile.value,
        "source_profile": resolution.source_profile.value,
        "fell_back_to_strict": bool(resolution.fell_back_to_strict),
        "manifest_sha256": resolution.manifest_sha256,
        "strict_manifest_sha256": resolution.strict_manifest_sha256,
        "model": plugin.name,
        "backend": concrete_backend,
        "quant": concrete_quant,
        "kv_storage": effective_kv,
    }
    return generator, identity


class _MuseForcingRunner:
    """Score through the resident AR session with the same budget as generation."""

    def __init__(self, generator):
        self.session = generator._ensure_session()

    def reset(self):
        self.session.reset()

    def prefill_for_scoring(self, ids, *, steps):
        self.remaining = steps
        return SimpleNamespace(logits=self.session.prefill(ids))

    def step(self, token):
        logits = self.session.decode_step(token, remaining_steps=self.remaining)
        self.remaining -= 1
        return SimpleNamespace(logits=logits)


class _Qwen35ForcingRunner:
    """Score a Qwen hybrid GGUF generator through the prefill call serving makes.

    ``session.prefill`` is the scalar route; ``prefill_batch_native`` chooses
    the attention kernel the way a served request does.
    """

    def __init__(self, generator):
        self.session, _key, _reused = generator._acquire_shared_session(
            generator._get_shared_runner(), pool_name="quality_gate")

    def reset(self):
        self.session.reset()

    def prefill(self, ids):
        (result,) = self.session.prefill_batch_native(
            [ids], sessions=[self.session], full_prompt_lengths=[len(ids)],
            return_logits=True, require_logits=True)
        return result

    def step(self, token):
        return self.session.step(token, return_logits=True)


def forcing_runner(generator: Any) -> Any:
    from hipengine.generation.gemma4_gguf import Gemma4GGUFGenerator
    from hipengine.generation.muse_glimmer_gguf import MuseGlimmerGGUFGenerator
    from hipengine.generation.qwen35_gguf import Qwen35GGUFBringupGenerator

    if isinstance(generator, Gemma4GGUFGenerator):
        from hipengine.runtime.gemma4_session import Gemma4ResidentSession

        return Gemma4ResidentSession(
            generator._ensure_runner(), backend=generator.backend, target_arch=generator.target_arch,
        )
    if isinstance(generator, MuseGlimmerGGUFGenerator):
        return _MuseForcingRunner(generator)
    if isinstance(generator, Qwen35GGUFBringupGenerator):
        return _Qwen35ForcingRunner(generator)
    runner = getattr(generator, "runner", None)
    missing = [name for name in ("reset", "prefill", "step")
               if not callable(getattr(runner, name, None))]
    if missing:
        raise GateError(
            f"{type(generator).__name__} exposes no single-request runner with "
            f"{', '.join(missing)}; teacher forcing needs reset(), prefill(ids) and "
            "step(token) returning full-vocabulary logits")
    return runner


def _inkling_session_api(generator: Any) -> bool:
    from hipengine.generation.inkling2_gguf import Inkling2GGUFGenerator

    return isinstance(generator, Inkling2GGUFGenerator)


def _inkling_prompt(messages: Sequence[Mapping[str, Any]]) -> str:
    from scripts.inkling2_gguf_task_check import _PREFIX, _SUFFIX

    if (len(messages) != 1 or messages[0].get('role') != 'user'
            or not isinstance(messages[0].get('content'), str)):
        raise GateError('Inkling quality prompts require a single user text message')
    return _PREFIX + messages[0]['content'] + _SUFFIX


def _force_session(generator: Any, prompt: Sequence[int], gold: Sequence[int]) -> Trajectory:
    if not prompt or not gold:
        raise GateError('empty prompt or gold sequence')
    length = len(prompt) + len(gold)
    if length > generator.max_sequence_length:
        raise GateError(f'prompt and gold need {length} tokens, exceeding context {generator.max_sequence_length}')
    trajectory = Trajectory()
    width = generator.prefill_block_width
    with closing(generator.model.session(length - 1)) as session:
        for start in range(0, len(prompt), width):
            block = prompt[start:start + width]
            final = start + len(block) == len(prompt)
            if len(block) == 1:
                scores = session.step(block[0], logits=final)
            else:
                scores = session.prefill_block(block, logits=final)
        trajectory.add(scores, gold[0])
        if len(gold) > 1 and hasattr(generator, 'prepare_decode'):
            generator.prepare_decode(session)
        for previous, target in zip(gold[:-1], gold[1:]):
            trajectory.add(session.step(previous), target)
    return trajectory


def encode_items(generator: Any, gold: Sequence[GoldItem], retrieval: Sequence[GoldItem]
                 ) -> tuple[list[dict[str, Any]], dict[str, list[list[int]]]]:
    from hipengine.generation.muse_glimmer_gguf import MuseGlimmerGGUFGenerator

    # Muse has no reasoning-off mode. Use the lowest supported effort for
    # both arms, without changing how a caller's explicit off request behaves.
    controls = ({'reasoning_strength': 'low'} if isinstance(generator, MuseGlimmerGGUFGenerator)
                else {'enable_thinking': False})
    inkling = _inkling_session_api(generator)
    if not inkling and not callable(getattr(generator, 'render_chat_prompt', None)):
        raise GateError(f"{type(generator).__name__} has no render_chat_prompt")
    tokenize = generator.tokenize if inkling else generator.tokenizer.encode

    def encode(text: str) -> list[int]:
        return [int(t) for t in tokenize(text)]

    encoded, spans = [], {}
    for item in (*gold, *retrieval):
        text = (_inkling_prompt(item.messages) if inkling else
                generator.render_chat_prompt(list(item.messages), **controls))
        prompt = encode(text)
        if item.is_retrieval:
            gold_ids, spans[item.id] = retrieval_gold_tokens(encode, item.answers)
        else:
            gold_ids = encode(item.gold_text or "")
        encoded.append({"id": item.id, "category": item.category,
                        "prompt_ids": prompt, "gold_ids": gold_ids, "extra": item.extra})
    return encoded, spans


def run_arm(generator: Any, items: Sequence[Mapping[str, Any]], *, label: str
            ) -> dict[str, Trajectory]:
    runner = None if _inkling_session_api(generator) else forcing_runner(generator)
    out = {}
    for item in items:
        started = time.perf_counter()
        prompt, gold = item['prompt_ids'], item['gold_ids']
        out[item['id']] = (_force_session(generator, prompt, gold) if runner is None else
                           teacher_force(runner, prompt, gold))
        print(f"[{label}] {item['id']}: {len(item['prompt_ids'])} prompt + "
              f"{len(item['gold_ids'])} gold tokens, "
              f"nll {_mean(out[item['id']].nll):.4f} ({time.perf_counter() - started:.1f}s)",
              flush=True)
    return out


def repeated_items(items: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """What a determinism repeat runs: the extra texts are there for the margins only."""

    return [item for item in items if not item["extra"]]


def _close(generator: Any) -> None:
    close = getattr(generator, "close", None)
    if callable(close):
        close()


# --------------------------------------------------------------------------- main


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True,
                              text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def isolated_arm(worker: Callable[..., Any], *args: Any) -> Any:
    """Do not inherit HIP state or leak a binder's settings into the next arm."""
    try:
        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context('spawn')) as pool:
            return pool.submit(worker, *args).result()
    except BrokenProcessPool as exc:
        raise GateError(f'{worker.__name__} exited without a complete capture') from exc


@contextmanager
def iq_pin_probe(scope, identity, *, candidate):
    """In an isolated worker only, test removal of a legacy dense-IQ slot override."""
    if not scope:
        yield
        return
    from collections import Counter
    from unittest.mock import patch
    from hipengine.runtime import gguf_linear as gl
    from hipengine.runtime.qwen35_gguf_runner import Qwen35GGUFResidentSession as Session

    decode = scope == 'decode'
    method = '_iq_dense_decode_strict_slots' if decode else '_iq_dense_mmq_strict_slots'
    quant = 'gguf_iq3_s' if decode else 'gguf_q3_k'
    slots = getattr(Session, method)
    record = gl._record_gguf_linear_dispatch
    pins, owners = set(), Counter()

    def select(session):
        current = slots(session)
        pins.update(current)
        return () if candidate else current

    def observe(**kw):
        if kw['quant'] == quant and (kw['rows'] == 1 if decode else kw['rows'] >= 8):
            owners[kw['variant']] += 1
        return record(**kw)

    with patch.object(Session, method, select), patch.object(gl, '_record_gguf_linear_dispatch', observe):
        yield
    expected = ('local32_gemv_bf16_bf16_out' if decode else
                'dense_wmma_w4a16_prefill_coop_bf16_bf16_out')
    if not pins or not owners or (candidate and expected not in owners):
        raise GateError(f'no {scope} pin or {quant} launch witness: {dict(owners)}')
    identity['iq_pin_probe'] = dict(scope=scope, unpin=candidate, pins=sorted(pins), owners=dict(owners))


def _reference_arm(args, gold, retrieval):
    generator, reference_identity = build_arm(
        args.model, backend=args.backend, quant=args.quant, profile=args.reference,
        max_sequence_length=args.max_sequence_length)
    try:
        items, spans = encode_items(generator, gold, retrieval)
        with iq_pin_probe(args.probe_iq_unpin, reference_identity, candidate=False):
            reference = run_arm(generator, items, label=args.reference)
        return reference_identity, items, spans, reference
    finally:
        _close(generator)


def _candidate_arm(args, items):
    generator, candidate_identity = build_arm(
        args.model, backend=args.backend, quant=args.quant, profile=args.candidate,
        max_sequence_length=args.max_sequence_length, kv_storage=args.candidate_kv_storage)
    try:
        with iq_pin_probe(args.probe_iq_unpin, candidate_identity, candidate=True):
            candidate_repeats = [
                run_arm(generator, repeated_items(items) if index else items, label=f"{args.candidate} #{index + 1}")
                for index in range(args.repeats)
            ]
        return candidate_identity, candidate_repeats
    finally:
        _close(generator)


def run(args: argparse.Namespace) -> dict[str, Any]:
    gold = load_gold(*args.gold)[:args.limit]
    retrieval = [] if args.no_retrieval else load_retrieval(args.retrieval)[:args.limit]
    started = time.time()
    reference_identity, items, spans, reference = isolated_arm(_reference_arm, args, gold, retrieval)
    candidate_identity, candidate_repeats = isolated_arm(_candidate_arm, args, items)
    if args.probe_iq_unpin:
        before, after = (arm['iq_pin_probe'] for arm in (reference_identity, candidate_identity))
        if before['pins'] != after['pins'] or before['owners'].keys() == after['owners'].keys():
            raise GateError('unpin needs matching original slots and distinct observed owners')
    verdict = evaluate(items, retrieval_spans=spans, candidate_repeats=candidate_repeats,
                       reference=reference, limited=args.limit is not None or bool(args.probe_iq_unpin))
    return {
        "kind": KIND,
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "command": [Path(sys.argv[0]).name, *sys.argv[1:]],
        "source": {"head": _git("rev-parse", "HEAD"),
                   "tracked_clean": _git("status", "--porcelain", "--untracked-files=no") == ""},
        "host": {"hostname": platform.node(), "kernel": platform.release()},
        "model_path": str(args.model),
        "corpora": {
            str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path): _sha256(path)
            for path in ([*args.gold] + ([] if args.no_retrieval else [args.retrieval]))
        },
        "reference": reference_identity,
        "candidate": candidate_identity,
        'candidate_iq_override': args.probe_iq_unpin,
        'identical_plans': not args.probe_iq_unpin and (
            reference_identity['manifest_sha256'] == candidate_identity['manifest_sha256']),
        "elapsed_seconds": round(time.time() - started, 1),
        # A --limit run is a smoke test of the harness, never a gate result.
        "limit": args.limit,
        **verdict,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True, help="model path (GGUF file or directory)")
    parser.add_argument("--backend", default="auto")
    parser.add_argument("--quant", default="auto")
    parser.add_argument("--candidate", default="production",
                        help="profile under test (default: production)")
    parser.add_argument("--reference", default="strict",
                        help="reference profile (default: strict)")
    parser.add_argument('--probe-iq-unpin', choices=('decode', 'prefill'),
                        help='diagnostic only: remove legacy dense-IQ slots in the candidate worker; never qualifies')
    parser.add_argument("--candidate-kv-storage", default=None,
                        help="K/V storage of the candidate, for a model that offers more than one")
    parser.add_argument("--gold", type=Path, nargs="+", default=DEFAULT_GOLD,
                        help="gold files; those after the first add texts to their categories")
    parser.add_argument("--retrieval", type=Path, default=DEFAULT_RETRIEVAL)
    parser.add_argument("--no-retrieval", action="store_true",
                        help="skip the long retrieval suite (models without long context)")
    parser.add_argument("--repeats", type=int, default=3,
                        help="candidate repeats (default: 3; fewer only screen, exit 3 if clean)")
    parser.add_argument("--max-sequence-length", type=int, default=20480)
    parser.add_argument("--limit", type=int, default=None,
                        help="first N items of each corpus (smoke runs; not a gate result)")
    parser.add_argument("--output", type=Path, default=None, help="write the JSON report here")
    args = parser.parse_args(argv)
    if args.probe_iq_unpin and (args.candidate != 'production' or args.candidate_kv_storage
                               or args.reference not in ('strict', 'production')):
        parser.error('--probe-iq-unpin compares a production base with strict or production at unchanged KV')
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be at least 1')
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    return args


def change_lines(report: Mapping[str, Any]) -> list[str]:
    """A line for the whole corpus and for each category, with its margin and what that says."""

    lines = []
    for name, d in (("overall", report["overall"]), *report["categories"].items()):
        margin = "" if d["margin"] is None else f" ± {d['margin']:.5f}"
        lines.append(f"  {name:>16}: ΔNLL {d['delta_nll_mean']:+.5f}{margin} over {d['texts']} texts: "
                     f"{READINGS[d['reading']]}")
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report = run(args)
    except GateError as error:
        print(f"quality gate could not run: {error}", file=sys.stderr)
        return 2
    text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    labels = {True: 'ok', False: 'FAIL', None: 'not established'}
    checks = ", ".join(f"{name}={labels[ok]}" for name, ok in report["checks"].items())
    print(f"{report['status'].upper()}: ΔNLL {report['delta_nll_mean']:+.5f} "
          f"nats/token over {report['gold_tokens']} tokens "
          f"(ppl x{report['perplexity_ratio']:.4f}); {checks}")
    print("\n".join(change_lines(report)))
    for label, bucket in report.get("position_buckets", {}).items():
        if bucket.get("rows"):
            print(
                f"  bucket {label:>7}: rows={bucket['rows']} "
                f"ΔNLL {bucket['mean_nll_delta']:+.5f} "
                f"top1 {bucket['top1_agreement_pct']:.4f}"
            )
    print(f"  retrieval correct: reference {report['retrieval']['reference_correct']}, "
          f"candidate {report['retrieval']['candidate_correct']}; "
          f"top-1 agreement {report['diagnostics']['top1_agreement']:.4f} (diagnostic)")
    if args.probe_iq_unpin:
        print(f'  candidate {args.probe_iq_unpin} slots overridden; not a production result')
    if report["identical_plans"]:
        print("  note: candidate and reference resolved to the same plan")
    if args.limit is not None:
        print("  note: --limit run; not a gate result")
    return EXIT_STATUS[report['status']]


if __name__ == "__main__":
    raise SystemExit(main())
