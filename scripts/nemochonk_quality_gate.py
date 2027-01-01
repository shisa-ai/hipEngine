#!/usr/bin/env python3
"""NemoChonk production quality gate and structured/tool refusal coverage.

Runs the gold and long-retrieval corpora of ``scripts/quality_gate.py`` through
the default W8 trunk + checkpoint FP8 path and the BF16 ``strict`` reference,
using the same teacher-forcing scoring as ``scripts/quality_gate.py``.  It
also probes the supported structured-output/tool-schema request surfaces and
records the named refusal for the unsupported tool-call constraint path.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import platform
from pathlib import Path
import sys
import time
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.quality_gate import (  # noqa: E402
    DEFAULT_GOLD,
    DEFAULT_RETRIEVAL,
    EXIT_STATUS,
    MIN_REPEATS,
    GateError,
    _close,
    _git,
    _mean,
    _sha256,
    change_lines,
    encode_items,
    evaluate,
    isolated_arm,
    load_gold,
    load_retrieval,
    repeated_items,
)

KIND = "hipengine_nemochonk_quality_gate"
SCHEMA_VERSION = 3


class _LogitsResult:
    __slots__ = ("logits",)

    def __init__(self, logits: Any) -> None:
        self.logits = logits


class _NemochonkForcingRunner:
    """Single-request teacher-forcing adapter over ``NemochonkDeviceRunner``."""

    def __init__(self, generator: Any) -> None:
        self._generator = generator
        self._runner: Any | None = None

    def _ensure(self) -> Any:
        if self._runner is None:
            self._runner = self._generator._ensure_runner()
        return self._runner

    def reset(self) -> None:
        self._ensure().reset()

    def prefill(self, token_ids: Sequence[int]) -> _LogitsResult:
        ids = [int(token) for token in token_ids]
        if not ids:
            raise GateError("empty prompt")
        runner = self._ensure()
        runner.reset()
        chunks = [ids[start : start + 512] for start in range(0, len(ids), 512)]
        for chunk in chunks[:-1]:
            runner.forward_device(chunk, compute_logits=False)
        logits_ptr, _hidden = runner.forward_device(
            chunks[-1], compute_logits=True
        )
        return _LogitsResult(runner.copy_logits_row(logits_ptr, 0, 1))

    def step(self, token_id: int) -> _LogitsResult:
        runner = self._ensure()
        logits_ptr, _hidden = runner.forward_device(
            [int(token_id)], compute_logits=True
        )
        return _LogitsResult(runner.copy_logits_row(logits_ptr, 0, 1))


def _build_generator(
    model: str,
    *,
    backend: str,
    quant: str,
    execution_profile: str,
    max_sequence_length: int,
) -> tuple[Any, dict[str, Any]]:
    from hipengine import LLM
    from hipengine.generation import (
        register_builtin_generators,
        resolve_text_generator,
    )
    from hipengine.llm import _factory_capacity_kwargs

    register_builtin_generators()
    llm = LLM(
        model,
        backend=backend,
        quant=quant,
        execution_profile=None,
        max_sequence_length=max_sequence_length,
    )
    weight_index, plugin = llm._load_model_metadata()
    concrete_backend = llm._resolve_backend()
    concrete_quant = llm._resolve_quant(plugin)
    if plugin.name != "nemochonk":
        raise GateError(f"expected a nemochonk model plugin, got {plugin.name!r}")
    factory = resolve_text_generator(
        model=plugin.name,
        backend=concrete_backend,
        quant=concrete_quant,
    )
    kwargs: dict[str, Any] = {
        "model_path": model,
        "weight_index": weight_index,
        "model_plugin": plugin,
    }
    kwargs.update(
        _factory_capacity_kwargs(
            factory,
            max_sequence_length=max_sequence_length,
            resident_capacity=1,
        )
    )
    generator = factory(**kwargs, execution_profile=execution_profile)
    generator.declare_max_sequence_length(int(max_sequence_length))
    identity = {
        "requested_profile": execution_profile,
        "profile": "strict" if execution_profile == "strict" else "production",
        "source_profile": execution_profile,
        "fell_back_to_strict": False,
        "manifest_sha256": f"nemochonk-{execution_profile}",
        "strict_manifest_sha256": "nemochonk-strict",
        "model": plugin.name,
        "backend": concrete_backend,
        "quant": concrete_quant,
    }
    return generator, identity


def _run_quality_arm(
    generator: Any,
    items: Sequence[dict[str, Any]],
    *,
    label: str,
    repeats: int,
) -> list[dict[str, Any]]:
    from scripts.quality_gate import teacher_force

    runner = _NemochonkForcingRunner(generator)
    runs: list[dict[str, Any]] = []
    for repeat in range(repeats):
        arm_label = label if repeats == 1 else f"{label} #{repeat + 1}"
        out = {}
        for item in repeated_items(items) if repeat else items:
            started = time.perf_counter()
            prompt, gold = item["prompt_ids"], item["gold_ids"]
            out[item["id"]] = teacher_force(runner, prompt, gold)
            print(
                f"[{arm_label}] {item['id']}: {len(prompt)} prompt + "
                f"{len(gold)} gold tokens, "
                f"nll {_mean(out[item['id']].nll):.4f} "
                f"({time.perf_counter() - started:.1f}s)",
                flush=True,
            )
        runs.append(out)
    return runs


def _structured_tool_probes(generator: Any) -> list[dict[str, Any]]:
    from hipengine.generation.constraints import ToolCallConstraintSpec
    from hipengine.generation.nemochonk import render_nemochonk_chat_prompt
    from hipengine.generation.registry import GenerationRequest

    base = {
        "prompts": ((5, 6, 7, 8),),
        "max_tokens": 4,
        "temperature": 0.0,
        "top_p": 1.0,
        "ignore_eos": True,
    }

    def check_json_object() -> str:
        request = GenerationRequest(**base, json_object_close_forcing=True)
        generator._validate_request(request)
        state = generator._row_sampling_state(request, (5, 6, 7, 8), 0)
        if not state.json_object_close_forcing:
            raise RuntimeError("json_object_close_forcing was not wired to sampling state")
        return "json_object close forcing wired to RowSamplingState"

    def check_grammar() -> str:
        request = GenerationRequest(
            **base,
            grammar={
                "format": "json_schema",
                "value": {
                    "type": "object",
                    "properties": {"ok": {"type": "boolean"}},
                    "required": ["ok"],
                },
            },
        )
        generator._validate_request(request)
        session = generator._grammar_session(request)
        if session is None:
            raise RuntimeError("grammar session was not constructed")
        return "GrammarSession constructed for json_schema"

    def check_tool_constraint() -> str:
        request = GenerationRequest(
            **base,
            tool_call_constraint=ToolCallConstraintSpec(
                tool_names=("search",), mode="required"
            ),
        )
        generator._validate_request(request)
        return "tool-call constraint unexpectedly accepted"

    def check_tool_rendering() -> str:
        rendered = render_nemochonk_chat_prompt(
            ({"role": "user", "content": "Use the search tool."},),
            generator.tokenizer,
            tools=(
                {
                    "type": "function",
                    "function": {
                        "name": "search",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "query": {"type": "string"}
                            },
                            "required": ["query"],
                        },
                    },
                },
            ),
        )
        if "[AVAILABLE_TOOLS]" not in rendered or "search" not in rendered:
            raise RuntimeError("tool schema missing from rendered prompt")
        if not getattr(rendered, "token_ids", None):
            raise RuntimeError("rendered tool prompt returned no token ids")
        return "AVAILABLE_TOOLS prompt rendered with tool schema"

    cases = (
        (
            "structured_output_json_object",
            "Return a JSON object with one key.",
            "supported",
            check_json_object,
        ),
        (
            "grammar_constrained_json",
            "Return JSON matching a schema.",
            "supported",
            check_grammar,
        ),
        (
            "tool_call_constraint_required",
            "Call the search tool with query 'hipengine'.",
            "refused",
            check_tool_constraint,
        ),
        (
            "tool_schema_rendering",
            "Use the search tool schema to answer.",
            "supported",
            check_tool_rendering,
        ),
    )
    results = []
    for name, task, expected, call in cases:
        try:
            evidence = call()
        except NotImplementedError as exc:
            results.append(
                {
                    "task": name,
                    "prompt": task,
                    "expected": expected,
                    "passed": expected == "refused"
                    and "tool-call constraints" in str(exc),
                    "refused": True,
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                    "evidence": None,
                }
            )
        except Exception as exc:  # pragma: no cover - diagnostic failure path
            results.append(
                {
                    "task": name,
                    "prompt": task,
                    "expected": expected,
                    "passed": False,
                    "refused": False,
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                    "evidence": None,
                }
            )
        else:
            results.append(
                {
                    "task": name,
                    "prompt": task,
                    "expected": expected,
                    "passed": expected == "supported",
                    "refused": False,
                    "error_type": None,
                    "message": None,
                    "evidence": evidence,
                }
            )
    return results


def _reference_arm(args, gold, retrieval):
    reference_generator, reference_identity = _build_generator(
        args.model,
        backend=args.backend,
        quant=args.quant,
        execution_profile="strict",
        max_sequence_length=args.max_sequence_length,
    )
    try:
        items, spans = encode_items(reference_generator, gold, retrieval)
        reference_runs = _run_quality_arm(
            reference_generator, items, label="strict", repeats=1
        )
        return reference_identity, items, spans, reference_runs[0]
    finally:
        _close(reference_generator)


def _candidate_arm(args, items):
    candidate_generator, candidate_identity = _build_generator(
        args.model,
        backend=args.backend,
        quant=args.quant,
        execution_profile="default",
        max_sequence_length=args.max_sequence_length,
    )
    try:
        candidate_runs = _run_quality_arm(
            candidate_generator, items, label="default", repeats=args.repeats
        )
        return candidate_identity, candidate_runs, _structured_tool_probes(candidate_generator)
    finally:
        _close(candidate_generator)


def run(args: argparse.Namespace) -> dict[str, Any]:
    gold = load_gold(*args.gold)[:args.limit]
    retrieval = [] if args.no_retrieval else load_retrieval(args.retrieval)[:args.limit]
    started = time.time()
    reference_identity, items, spans, reference = isolated_arm(_reference_arm, args, gold, retrieval)
    candidate_identity, candidate_runs, structured_probes = isolated_arm(_candidate_arm, args, items)
    verdict = evaluate(
        items,
        retrieval_spans=spans,
        candidate_repeats=candidate_runs,
        reference=reference,
        limited=args.limit is not None,
    )
    structured_ok = all(probe["passed"] for probe in structured_probes)
    verdict["checks"]["structured_output_tool_schema"] = structured_ok
    if not structured_ok:
        verdict.update(passed=False, status='failed')
    verdict["structured_output_tool_schema"] = {
        "coverage": "supported request/render probes and named refusal probe",
        "all_passed": structured_ok,
        "probes": structured_probes,
    }
    verdict["not_covered"] = [
        *verdict["not_covered"],
        "structured-output and tool-schema generation (request/render wiring only; task battery separate)",
    ]
    return {
        "kind": KIND,
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "command": [Path(sys.argv[0]).name, *sys.argv[1:]],
        "source": {
            "head": _git("rev-parse", "HEAD"),
            "tracked_clean": _git(
                "status", "--porcelain", "--untracked-files=no"
            )
            == "",
        },
        "host": {"hostname": platform.node(), "kernel": platform.release()},
        "model_path": str(args.model),
        "corpora": {
            str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path): _sha256(
                path
            )
            for path in ([*args.gold] + ([] if args.no_retrieval else [args.retrieval]))
        },
        "reference": reference_identity,
        "candidate": candidate_identity,
        "identical_plans": reference_identity["manifest_sha256"]
        == candidate_identity["manifest_sha256"],
        "elapsed_seconds": round(time.time() - started, 1),
        "limit": args.limit,
        **verdict,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True, help="NemoChonk model directory")
    parser.add_argument("--backend", default="auto")
    parser.add_argument("--quant", default="auto")
    parser.add_argument("--gold", type=Path, nargs="+", default=DEFAULT_GOLD)
    parser.add_argument("--retrieval", type=Path, default=DEFAULT_RETRIEVAL)
    parser.add_argument("--no-retrieval", action="store_true")
    parser.add_argument("--repeats", type=int, default=MIN_REPEATS,
                        help="candidate repeats (default: 3; fewer only screen, exit 3 if clean)")
    parser.add_argument("--max-sequence-length", type=int, default=20480)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be at least 1')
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
    labels = {True: 'ok', False: 'FAIL', None: 'not established'}
    checks = ", ".join(
        f"{name}={labels[ok]}"
        for name, ok in report["checks"].items()
    )
    print(
        f"{report['status'].upper()}: "
        f"ΔNLL {report['delta_nll_mean']:+.5f} nats/token over "
        f"{report['gold_tokens']} tokens "
        f"(ppl x{report['perplexity_ratio']:.4f}); {checks}"
    )
    print("\n".join(change_lines(report)))
    print(
        f"  retrieval correct: reference {report['retrieval']['reference_correct']}, "
        f"candidate {report['retrieval']['candidate_correct']}; "
        f"top-1 agreement {report['diagnostics']['top1_agreement']:.4f} "
        "(diagnostic)"
    )
    for probe in report["structured_output_tool_schema"]["probes"]:
        status = "ok" if probe["passed"] else "FAIL"
        detail = probe.get("evidence") or probe.get("message") or probe.get("error_type")
        print(f"  {probe['task']}: {status} ({detail})")
    if args.limit is not None:
        print("  note: --limit run; not a gate result")
    return EXIT_STATUS[report['status']]


if __name__ == "__main__":
    raise SystemExit(main())
