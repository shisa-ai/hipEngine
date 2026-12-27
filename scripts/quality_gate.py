#!/usr/bin/env python3
"""Model-quality gate: gold-text NLL and retrieval, candidate profile vs strict.

This is the clearing command for the model-quality gate in
docs/EXECUTION-PROFILES.md section 4.2. Both arms are teacher-forced through
committed gold text, and the gate compares the gold tokens' log-probabilities:

* Gold-text likelihood: mean ΔNLL (candidate - reference) <= 0.005 nats/token
  over all gold tokens, and <= 0.02 in every category.
* Retrieval: on the long retrieval suite, an answer counts as correct when the
  arm's argmax reproduces every token of its number. The candidate must answer
  at least as many as the reference.
* Determinism and finiteness: the candidate's repeats produce bit-identical
  logits, and every logit row is finite.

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

Example (gfx1151, about 10 minutes for both arms on a 35B-A3B MoE)::

    uv run python scripts/quality_gate.py \\
        --model /models/gguf/unsloth-Qwen4-35B-A3B-UD-Q4_K_XL/UD-Q4_K_XL \\
        --output /tmp/qwen4-35b-quality-gate.json

Exit status: 0 pass, 1 fail, 2 usage or capability error.
"""

from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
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
SCHEMA_VERSION = 1
DEFAULT_GOLD = ROOT / "benchmarks" / "prompts" / "quality-gate-gold-v1.jsonl"
DEFAULT_RETRIEVAL = ROOT / "benchmarks" / "prompts" / "qwen4exp-long-retrieval-v1.jsonl"
#: Binding limits from docs/EXECUTION-PROFILES.md section 4.2.
MAX_MEAN_DELTA_NLL = 0.005
MAX_CATEGORY_DELTA_NLL = 0.02
RETRIEVAL_CATEGORY = "long_retrieval"
NOT_COVERED = (
    "ownership (EXECUTION-PROFILES section 3 surfaces under dynamic scenarios)",
    "task battery beyond long retrieval (code execution, structured output, tool schemas)",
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

    @property
    def is_retrieval(self) -> bool:
        return bool(self.answers)


def load_gold(path: Path) -> list[GoldItem]:
    """Rows with ``id``, ``category``, ``messages`` and a non-empty ``gold``."""

    items = []
    for row in _jsonl(path):
        gold = row.get("gold")
        if not isinstance(gold, str) or not gold.strip():
            raise GateError(f"{path}: row {row.get('id')!r} has no gold text")
        items.append(GoldItem(id=str(row["id"]), category=str(row["category"]),
                              messages=tuple(row["messages"]), gold_text=gold))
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


def evaluate(items: Sequence[Mapping[str, Any]], *, retrieval_spans: Mapping[str, Any],
             candidate_repeats: Sequence[Mapping[str, Trajectory]],
             reference: Mapping[str, Trajectory]) -> dict[str, Any]:
    """Compare the candidate's first repeat with the reference on every item.

    ``items`` carry ``id``, ``category`` and ``gold_ids``. The verdict follows
    EXECUTION-PROFILES section 4.2; ``top1_agreement`` is a diagnostic.
    """

    if not candidate_repeats:
        raise GateError("no candidate run")
    candidate = candidate_repeats[0]
    per_item = []
    deltas: list[float] = []
    by_category: dict[str, list[float]] = {}
    agree = rows = 0
    retrieval = {"reference_correct": 0, "candidate_correct": 0, "items": []}
    for item in items:
        pid = str(item["id"])
        ref, cand = reference[pid], candidate[pid]
        if len(ref.nll) != len(cand.nll):
            raise GateError(f"{pid}: arms scored different token counts")
        delta = [c - r for c, r in zip(cand.nll, ref.nll)]
        deltas.extend(delta)
        by_category.setdefault(str(item["category"]), []).extend(delta)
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

    mean_delta = _mean(deltas)
    categories = {name: _mean(values) for name, values in sorted(by_category.items())}
    failing_categories = sorted(
        name for name, value in categories.items() if value > MAX_CATEGORY_DELTA_NLL)
    checks = {
        "gold_nll_mean": mean_delta <= MAX_MEAN_DELTA_NLL,
        "gold_nll_categories": not failing_categories,
        "retrieval": retrieval["candidate_correct"] >= retrieval["reference_correct"],
        "determinism": not mismatched,
        "finite": finite,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "limits": {"mean_delta_nll_max": MAX_MEAN_DELTA_NLL,
                   "category_delta_nll_max": MAX_CATEGORY_DELTA_NLL},
        "delta_nll_mean": mean_delta,
        "perplexity_ratio": math.exp(mean_delta),
        "delta_nll_by_category": categories,
        "failing_categories": failing_categories,
        "retrieval": retrieval,
        "determinism": {"repeats": len(candidate_repeats), "mismatches": mismatched},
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
    if kv_storage is not None and "kv_storage" not in kwargs:
        raise GateError(f"{loaded} takes no K/V storage; the gate cannot compare it")
    generator = resolution.construct_generator(factory, **kwargs)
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
        "kv_storage": getattr(generator, "kv_storage", None),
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
    from hipengine.generation.muse_glimmer_gguf import MuseGlimmerGGUFGenerator
    from hipengine.generation.qwen35_gguf import Qwen35GGUFBringupGenerator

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
    inkling = _inkling_session_api(generator)
    if not inkling and not callable(getattr(generator, 'render_chat_prompt', None)):
        raise GateError(f"{type(generator).__name__} has no render_chat_prompt")
    tokenize = generator.tokenize if inkling else generator.tokenizer.encode

    def encode(text: str) -> list[int]:
        return [int(t) for t in tokenize(text)]

    encoded, spans = [], {}
    for item in (*gold, *retrieval):
        text = (_inkling_prompt(item.messages) if inkling else
                generator.render_chat_prompt(list(item.messages), enable_thinking=False))
        prompt = encode(text)
        if item.is_retrieval:
            gold_ids, spans[item.id] = retrieval_gold_tokens(encode, item.answers)
        else:
            gold_ids = encode(item.gold_text or "")
        encoded.append({"id": item.id, "category": item.category,
                        "prompt_ids": prompt, "gold_ids": gold_ids})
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


def run(args: argparse.Namespace) -> dict[str, Any]:
    gold = load_gold(args.gold)
    retrieval = [] if args.no_retrieval else load_retrieval(args.retrieval)
    if args.limit is not None:
        gold = gold[: args.limit]
        retrieval = retrieval[: args.limit]
    started = time.time()

    generator, reference_identity = build_arm(
        args.model, backend=args.backend, quant=args.quant, profile=args.reference,
        max_sequence_length=args.max_sequence_length)
    try:
        items, spans = encode_items(generator, gold, retrieval)
        reference = run_arm(generator, items, label=args.reference)
    finally:
        _close(generator)

    generator, candidate_identity = build_arm(
        args.model, backend=args.backend, quant=args.quant, profile=args.candidate,
        max_sequence_length=args.max_sequence_length, kv_storage=args.candidate_kv_storage)
    try:
        candidate_repeats = [
            run_arm(generator, items, label=f"{args.candidate} #{index + 1}")
            for index in range(args.repeats)
        ]
    finally:
        _close(generator)

    verdict = evaluate(items, retrieval_spans=spans, candidate_repeats=candidate_repeats,
                       reference=reference)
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
            for path in ([args.gold] + ([] if args.no_retrieval else [args.retrieval]))
        },
        "reference": reference_identity,
        "candidate": candidate_identity,
        "identical_plans": reference_identity["manifest_sha256"]
        == candidate_identity["manifest_sha256"],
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
    parser.add_argument("--candidate-kv-storage", default=None,
                        help="K/V storage of the candidate, for a model that offers more than one")
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    parser.add_argument("--retrieval", type=Path, default=DEFAULT_RETRIEVAL)
    parser.add_argument("--no-retrieval", action="store_true",
                        help="skip the long retrieval suite (models without long context)")
    parser.add_argument("--repeats", type=int, default=3,
                        help="candidate repeats for the determinism check (default: 3)")
    parser.add_argument("--max-sequence-length", type=int, default=20480)
    parser.add_argument("--limit", type=int, default=None,
                        help="first N items of each corpus (smoke runs; not a gate result)")
    parser.add_argument("--output", type=Path, default=None, help="write the JSON report here")
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    return args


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
    checks = ", ".join(f"{name}={'ok' if ok else 'FAIL'}" for name, ok in report["checks"].items())
    print(f"{'PASS' if report['passed'] else 'FAIL'}: ΔNLL {report['delta_nll_mean']:+.5f} "
          f"nats/token over {report['gold_tokens']} tokens "
          f"(ppl x{report['perplexity_ratio']:.4f}); {checks}")
    for name, value in report["delta_nll_by_category"].items():
        print(f"  {name:>16}: ΔNLL {value:+.5f}")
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
    if report["identical_plans"]:
        print("  note: candidate and reference resolved to the same plan")
    if args.limit is not None:
        print("  note: --limit run; not a gate result")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
