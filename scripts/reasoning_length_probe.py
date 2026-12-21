#!/usr/bin/env python3
"""Analyze reasoning length and token inflation across model builds.

The offline ``summarize`` command consumes JSONL runs with raw outputs.  The
``live`` command loads one model through ``hipengine.LLM``, renders the chat
prompt when the generator supports it, runs prompts over seeds, and writes the
same record shape.  ``combine`` merges live reports into a multi-build
comparison.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
import json
import time

from hipengine.benchmark.reasoning_length import (
    KIND,
    SCHEMA_VERSION,
    analyze_run,
    compare_builds,
    summarize_records,
)


def _load_prompts(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_number}: prompt row must be an object")
        for field in ("id", "prompt", "expected_answer"):
            if not str(row.get(field, "")).strip():
                raise ValueError(f"{path}:{line_number}: prompt row needs {field}")
        rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no prompt rows")
    ids = [str(row["id"]) for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate prompt ids")
    return rows


def _load_runs(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_number}: run row must be an object")
        if "completion_tokens" not in row:
            analysis = analyze_run(
                {
                    "text": row.get("text", ""),
                    "generated_token_ids": row.get("generated_token_ids"),
                    "finish_details": row.get("finish_details"),
                },
                expected_answer=row.get("expected_answer", ""),
                close_token_ids=tuple(row.get("close_token_ids", ()) or ()),
                initially_open=bool(row.get("initially_open", False)),
            )
            row = {**row, **analysis}
        records.append(row)
    if not records:
        raise ValueError(f"{path}: no run rows")
    return records


def _gguf_chat_template(model_path: str) -> str | None:
    from hipengine.loading.gguf import scan_gguf

    path = Path(model_path)
    if path.is_dir():
        candidates = sorted(path.glob("*.gguf"))
        if not candidates:
            return None
        path = candidates[0]
    if not path.is_file() or path.suffix.lower() != ".gguf":
        return None
    template = str(scan_gguf(path).metadata.get("tokenizer.chat_template", "") or "")
    return template or None


def _render_with_template(template: str, messages: list[dict[str, str]], args: argparse.Namespace) -> str:
    from hipengine.chat.qwen4_exp import render_qwen4_exp_chat

    kwargs: dict[str, Any] = {}
    if args.enable_thinking is not None:
        kwargs["enable_thinking"] = bool(args.enable_thinking)
    if args.reasoning_effort is not None:
        kwargs["reasoning_effort"] = args.reasoning_effort
    return str(render_qwen4_exp_chat(template, messages, **kwargs))


def _render_prompt(
    generator: Any,
    row: Mapping[str, Any],
    args: argparse.Namespace,
    *,
    model_path: str | None = None,
) -> str:
    if args.prompt_mode == "raw":
        return str(row["prompt"])
    messages = [{"role": "user", "content": str(row["prompt"])}]
    render = getattr(generator, "render_chat_prompt", None)
    if callable(render) and args.prompt_mode in {"auto", "render-chat"}:
        kwargs: dict[str, Any] = {}
        if args.enable_thinking is not None:
            kwargs["enable_thinking"] = bool(args.enable_thinking)
        if args.reasoning_effort is not None:
            kwargs["reasoning_effort"] = args.reasoning_effort
        try:
            return str(render(messages, **kwargs))
        except TypeError:
            return str(render(messages))
    if args.prompt_mode == "render-chat":
        raise ValueError(
            f"{type(generator).__name__} exposes no render_chat_prompt; "
            "use --prompt-mode gguf-template or raw"
        )
    template = _gguf_chat_template(str(model_path)) if model_path else None
    if template is not None:
        return _render_with_template(template, messages, args)
    if args.prompt_mode == "gguf-template":
        raise ValueError(f"no embedded GGUF chat template found for {model_path!r}")
    return str(row["prompt"])


def live(args: argparse.Namespace) -> int:
    from hipengine import LLM, SamplingParams

    prompts = _load_prompts(Path(args.prompts))
    seeds = [int(part) for part in str(args.seeds).split(",") if part.strip()]
    if not seeds:
        raise ValueError("--seeds needs at least one integer")
    llm = LLM(
        args.model,
        backend=args.backend,
        quant=args.quant,
        execution_profile=args.execution_profile,
        max_sequence_length=args.max_sequence_length,
    )
    generator = llm._get_text_generator()
    close_token_ids = tuple(
        int(part) for part in str(args.close_token_ids).split(",") if part.strip()
    )
    records: list[dict[str, Any]] = []
    for row in prompts:
        rendered = _render_prompt(generator, row, args, model_path=str(args.model))
        for seed in seeds:
            started = time.perf_counter()
            output = llm.generate_detailed(
                [rendered],
                SamplingParams(
                    max_tokens=int(args.max_tokens),
                    temperature=float(args.temperature),
                    top_p=float(args.top_p),
                    seed=int(seed),
                ),
            )[0]
            elapsed = time.perf_counter() - started
            analysis = analyze_run(
                output,
                expected_answer=row["expected_answer"],
                close_token_ids=close_token_ids,
                initially_open=bool(args.initially_open),
            )
            records.append(
                {
                    "build": str(args.label),
                    "prompt_id": str(row["id"]),
                    "seed": int(seed),
                    "expected_answer": row["expected_answer"],
                    "prompt": row["prompt"],
                    "rendered_prompt": rendered,
                    "text": output.text,
                    "generated_token_ids": (
                        None
                        if output.generated_token_ids is None
                        else list(output.generated_token_ids)
                    ),
                    "finish_details": (
                        None
                        if output.finish_details is None
                        else output.finish_details.to_json_dict()
                    ),
                    "elapsed_seconds": elapsed,
                    **analysis,
                }
            )
            print(
                f"[{args.label}] {row['id']} seed={seed}: "
                f"completion={analysis['completion_tokens']} "
                f"reasoning={analysis['reasoning_tokens']} "
                f"wait={analysis['wait_count']} correct={analysis['correct']} "
                f"truncated={analysis['truncated']} elapsed={elapsed:.1f}s",
                flush=True,
            )
    summary = summarize_records(records)
    report = {
        "kind": KIND,
        "schema_version": SCHEMA_VERSION,
        "mode": "live",
        "model_path": str(args.model),
        "backend": args.backend,
        "quant": args.quant,
        "execution_profile": args.execution_profile,
        "label": args.label,
        "temperature": float(args.temperature),
        "top_p": float(args.top_p),
        "max_tokens": int(args.max_tokens),
        "seeds": seeds,
        "enable_thinking": args.enable_thinking,
        "reasoning_effort": args.reasoning_effort,
        "close_token_ids": list(close_token_ids),
        "initially_open": bool(args.initially_open),
        "records": records,
        "summary": summary,
    }
    _write_report(args.output, report)
    return 0


def summarize(args: argparse.Namespace) -> int:
    records = _load_runs(Path(args.input))
    summary = summarize_records(records)
    report: dict[str, Any] = {
        "kind": KIND,
        "schema_version": SCHEMA_VERSION,
        "mode": "offline",
        "records": records,
        "summary": summary,
    }
    if args.baseline:
        candidates = list(args.candidates) if args.candidates else [
            build for build in summary if build != args.baseline
        ]
        report["comparison"] = compare_builds(
            summary,
            baseline=args.baseline,
            candidates=candidates,
            decode_tok_s=_parse_speed_map(args.decode_tok_s),
        )
    _write_report(args.output, report)
    return 0


def combine(args: argparse.Namespace) -> int:
    records: list[dict[str, Any]] = []
    for path in args.inputs:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not isinstance(payload.get("records"), list):
            raise ValueError(f"{path}: not a reasoning-length probe report")
        for row in payload["records"]:
            if isinstance(row, dict) and "completion_tokens" not in row:
                analysis = analyze_run(
                    {
                        "text": row.get("text", ""),
                        "generated_token_ids": row.get("generated_token_ids"),
                        "finish_details": row.get("finish_details"),
                    },
                    expected_answer=row.get("expected_answer", ""),
                    close_token_ids=tuple(row.get("close_token_ids", ()) or ()),
                    initially_open=bool(row.get("initially_open", False)),
                )
                row = {**row, **analysis}
            records.append(row)
    summary = summarize_records(records)
    candidates = list(args.candidates) if args.candidates else [
        build for build in summary if build != args.baseline
    ]
    report = {
        "kind": KIND,
        "schema_version": SCHEMA_VERSION,
        "mode": "combined",
        "inputs": [str(path) for path in args.inputs],
        "records": records,
        "summary": summary,
        "comparison": compare_builds(
            summary,
            baseline=args.baseline,
            candidates=candidates,
            decode_tok_s=_parse_speed_map(args.decode_tok_s),
        ),
    }
    _write_report(args.output, report)
    return 0


def _parse_speed_map(raw: str | None) -> dict[str, float] | None:
    if not raw:
        return None
    result: dict[str, float] = {}
    for item in raw.split(","):
        if not item.strip():
            continue
        label, separator, value = item.partition("=")
        if not separator:
            raise ValueError("--decode-tok-s entries must be label=tok/s")
        result[label.strip()] = float(value)
    return result


def _write_report(path: Path | None, payload: Mapping[str, Any]) -> None:
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    if path is None:
        print(text)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    live_parser = sub.add_parser("live", help="run prompts through one model build")
    live_parser.add_argument("--model", required=True)
    live_parser.add_argument("--backend", default="auto")
    live_parser.add_argument("--quant", default="auto")
    live_parser.add_argument("--execution-profile", default="production")
    live_parser.add_argument("--max-sequence-length", type=int, default=4096)
    live_parser.add_argument("--label", required=True)
    live_parser.add_argument("--prompts", type=Path, required=True)
    live_parser.add_argument("--seeds", default="1,2")
    live_parser.add_argument("--temperature", type=float, default=1.0)
    live_parser.add_argument("--top-p", type=float, default=1.0)
    live_parser.add_argument("--max-tokens", type=int, default=1024)
    live_parser.add_argument("--prompt-mode", choices=("auto", "render-chat", "gguf-template", "raw"), default="auto")
    thinking = live_parser.add_mutually_exclusive_group()
    thinking.add_argument("--enable-thinking", dest="enable_thinking", action="store_true", default=True)
    thinking.add_argument("--disable-thinking", dest="enable_thinking", action="store_false")
    live_parser.add_argument("--reasoning-effort", default=None)
    live_parser.add_argument("--close-token-ids", default="")
    live_parser.add_argument("--initially-open", action="store_true")
    live_parser.add_argument("--output", type=Path, default=None)
    live_parser.set_defaults(func=live)

    summarize_parser = sub.add_parser("summarize", help="analyze saved JSONL runs")
    summarize_parser.add_argument("--input", type=Path, required=True)
    summarize_parser.add_argument("--baseline", default=None)
    summarize_parser.add_argument("--candidates", nargs="*", default=None)
    summarize_parser.add_argument("--decode-tok-s", default=None)
    summarize_parser.add_argument("--output", type=Path, default=None)
    summarize_parser.set_defaults(func=summarize)

    combine_parser = sub.add_parser("combine", help="merge live reports")
    combine_parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    combine_parser.add_argument("--baseline", required=True)
    combine_parser.add_argument("--candidates", nargs="*", default=None)
    combine_parser.add_argument("--decode-tok-s", default=None)
    combine_parser.add_argument("--output", type=Path, default=None)
    combine_parser.set_defaults(func=combine)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
