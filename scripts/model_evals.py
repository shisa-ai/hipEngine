#!/usr/bin/env python3
"""Run judge-free model evals through a live ``hipengine serve`` API.

Every model request is a non-streaming POST to ``/v1/chat/completions`` with
``temperature=0``, ``top_p=1`` and ``speculative_mtp=false``. No direct
``LLM.generate()`` path is used. The default is a seeded 16-item quick run;
``--limit 0`` selects the full dataset. Output caps, prompts and dataset IDs
must match before two models can be compared.

Examples (install the optional official verifiers first)::

    uv run python scripts/model_evals.py run --eval gsm8k \
      --base-url http://127.0.0.1:8000 --model my-model \
      --dataset-path ~/data/gsm8k.jsonl --output-dir ~/eval-runs/gsm8k-model-a

    uv run python scripts/model_evals.py run --eval ifbench \
      --base-url http://127.0.0.1:8000/v1 --model my-model \
      --output-dir ~/eval-runs/ifbench-model-a

    uv run python scripts/model_evals.py run --eval evalplus \
      --base-url http://127.0.0.1:8000 --model my-model \
      --output-dir ~/eval-runs/evalplus-model-a

    uv run python scripts/model_evals.py run --eval shisa-jp-ifeval \
      --base-url http://127.0.0.1:8000 --model my-model \
      --shisa-repo ~/shisa-jp-ifeval --output-dir ~/eval-runs/shisa-model-a

    uv run python scripts/model_evals.py compare \
      --candidate ~/eval-runs/gsm8k-model-a/records.jsonl \
      --reference ~/eval-runs/gsm8k-model-b/records.jsonl \
      --candidate-label model-a --reference-label model-b \
      --output ~/eval-runs/gsm8k-comparison.json

Requirements:
* GPQA Diamond and GSM8K use a local JSONL or CSV snapshot. GPQA CSV accepts
  the official ``Question``, ``Correct Answer`` and ``Incorrect Answer 1..3``
  columns. GSM8K rows need ``question`` and ``answer`` with a ``####`` gold
  marker.
* IFBench uses the pip-installable ``ifbench`` package and its bundled data
  and verifier registry, or a local IFBench JSONL snapshot.
* EvalPlus uses the official package data/sanitizer and executes generated
  code only in the official ``ganler/evalplus:latest`` Docker image. Docker
  must be installed and the image must already be pulled; the runner uses
  ``--pull=never`` and never executes generated code directly on the host.
* Shisa Japanese IFEval uses a local ``shisa-ai/shisa-jp-ifeval`` checkout,
  its pinned manifest and its deterministic judge. The default profile is
  ``revised``; ``--profile original`` is a different benchmark and cannot be
  compared with revised rows. Install that checkout's locked judge
  requirements in the same Python environment.

Operational HTTP/verifier errors make a run incomplete and exit 1. Usage,
missing capabilities and evaluator failures exit 2. Existing output files are
never overwritten. Shisa UNRESOLVED rows remain distinct: compare ``pass``
for the lower bound or ``--metric pass_upper`` for the upper bound.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence
from urllib import error, request
from uuid import uuid4

from hipengine.benchmark.model_evals import (
    EVAL_NAMES,
    compare_records,
    dataset_sha256,
    gsm8k_gold_answer,
    normalize_evalplus_result,
    normalize_shisa_status,
    prepare_gpqa_item,
    score_gpqa_response,
    score_gsm8k_response,
    score_ifbench_response,
    select_subset,
    summarize_records,
)

DEFAULT_MAX_TOKENS = {
    "gpqa-diamond": 4096,
    "ifbench": 2048,
    "evalplus": 768,
    "gsm8k": 2048,
    "shisa-jp-ifeval": 4096,
}
EVALPLUS_PREFIX = (
    "Please provide a self-contained Python script that solves the following "
    "problem in a markdown code block:"
)


class EvalRunnerError(RuntimeError):
    """A usage, missing-capability or evaluator failure."""


class ChatRequestError(RuntimeError):
    """An HTTP failure retained as an incomplete per-item record."""

    def __init__(self, message: str, *, timeout: bool, seconds: float):
        super().__init__(message)
        self.timeout = timeout
        self.seconds = seconds


class OpenAIChatClient:
    """Minimal non-streaming client for hipEngine's OpenAI chat endpoint."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        timeout_seconds: float = 120.0,
        temperature: float = 0.0,
    ):
        if not base_url.strip() or not model.strip():
            raise EvalRunnerError("base URL and served model name must be non-empty")
        if timeout_seconds <= 0 or temperature < 0:
            raise EvalRunnerError("HTTP timeout must be positive and temperature non-negative")
        base = base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            self.url = base
        else:
            if not base.endswith("/v1"):
                base += "/v1"
            self.url = base + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.timeout_seconds = float(timeout_seconds)
        self.temperature = float(temperature)

    def chat(self, prompt: str, *, max_tokens: int) -> dict[str, Any]:
        if not prompt.strip() or max_tokens <= 0:
            raise EvalRunnerError("chat prompt must be non-empty and max_tokens positive")
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": int(max_tokens),
            "temperature": self.temperature,
            "top_p": 1.0,
            "speculative_mtp": False,
            "stream": False,
            "n": 1,
        }
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        req = request.Request(self.url, data=body, headers=headers, method="POST")
        started = time.perf_counter()
        try:
            with request.urlopen(req, timeout=self.timeout_seconds) as response:
                raw = response.read()
        except error.HTTPError as exc:
            seconds = time.perf_counter() - started
            detail = exc.read().decode("utf-8", errors="replace")
            raise ChatRequestError(
                f"HTTP {exc.code}: {detail}", timeout=False, seconds=seconds
            ) from exc
        except (TimeoutError, error.URLError) as exc:
            seconds = time.perf_counter() - started
            is_timeout = isinstance(exc, TimeoutError) or (
                isinstance(exc, error.URLError) and isinstance(exc.reason, TimeoutError)
            )
            raise ChatRequestError(
                f"HTTP request failed: {exc}", timeout=is_timeout, seconds=seconds
            ) from exc
        seconds = time.perf_counter() - started
        try:
            payload = json.loads(raw)
            if not isinstance(payload, dict) or len(payload.get("choices", [])) != 1:
                raise ValueError("response must contain exactly one choice")
            choice = payload["choices"][0]
            message = choice["message"]
            content = message.get("content")
            if not isinstance(content, str):
                raise ValueError("choice message content must be a string")
            reasoning = message.get("reasoning_content", "")
            if not isinstance(reasoning, str):
                raise ValueError("reasoning_content must be a string")
            finish = str(choice.get("finish_reason", ""))
            usage = payload.get("usage", {})
            completion_tokens = int(usage.get("completion_tokens", 0))
            prompt_tokens = int(usage.get("prompt_tokens", 0))
            if completion_tokens < 0 or prompt_tokens < 0:
                raise ValueError("usage token counts must be non-negative")
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ChatRequestError(
                f"malformed OpenAI chat response: {exc}", timeout=False, seconds=seconds
            ) from exc
        return {
            "content": content,
            "reasoning_content": reasoning,
            "finish_reason": finish,
            "completion_tokens": completion_tokens,
            "prompt_tokens": prompt_tokens,
            "seconds": seconds,
        }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise EvalRunnerError(f"{path}:{line_number}: row must be an object")
        rows.append(row)
    if not rows:
        raise EvalRunnerError(f"{path}: dataset is empty")
    return rows


def _read_dataset(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            raise EvalRunnerError(f"{path}: dataset is empty")
        return rows
    return _read_jsonl(path)


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]], *, exclusive: bool = False) -> None:
    mode = "x" if exclusive else "w"
    with path.open(mode, encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_json(path: Path, payload: Mapping[str, Any], *, exclusive: bool = False) -> None:
    mode = "x" if exclusive else "w"
    with path.open(mode, encoding="utf-8") as stream:
        stream.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pick(row: Mapping[str, Any], *names: str) -> Any:
    for name in names:
        if name in row and row[name] is not None:
            return row[name]
    return None


def _max_tokens(args: argparse.Namespace) -> int:
    value = args.max_tokens if args.max_tokens is not None else DEFAULT_MAX_TOKENS[args.eval]
    if value <= 0:
        raise EvalRunnerError("max_tokens must be positive")
    return int(value)


def _prepare_output(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise EvalRunnerError(f"{path} is not empty; choose a new output directory")
    path.mkdir(parents=True, exist_ok=True)


def _generate_record(
    client: OpenAIChatClient,
    item: Mapping[str, Any],
    args: argparse.Namespace,
    dataset_hash: str,
) -> dict[str, Any]:
    max_tokens = _max_tokens(args)
    base = {
        "id": str(item["id"]),
        "eval": args.eval,
        "category": str(item["category"]),
        "dataset_sha256": dataset_hash,
        "prompt_sha256": _text_sha256(str(item["prompt"])),
        "prompt": str(item["prompt"]),
        "max_tokens": max_tokens,
        "temperature": float(args.temperature),
        "top_p": 1.0,
        "speculative_mtp": False,
        "response": "",
        "reasoning_content": "",
        "finish_reason": "error",
        "seconds": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "timeout": False,
        "error": None,
        "pass": False,
    }
    try:
        result = client.chat(str(item["prompt"]), max_tokens=max_tokens)
    except ChatRequestError as exc:
        base.update(
            {
                "error": str(exc),
                "timeout": exc.timeout,
                "seconds": exc.seconds,
            }
        )
        return base
    base.update(
        {
            "response": result["content"],
            "reasoning_content": result["reasoning_content"],
            "finish_reason": result["finish_reason"],
            "seconds": result["seconds"],
            "prompt_tokens": result["prompt_tokens"],
            "completion_tokens": result["completion_tokens"],
        }
    )
    base["timeout"] = result["finish_reason"].strip().lower() == "length"
    return base


def _force_incomplete(record: Mapping[str, Any]) -> None:
    for key in ("pass", "pass_strict", "pass_loose", "pass_lower", "pass_upper"):
        if key in record:
            record[key] = False


def _simple_records(
    items: Sequence[Mapping[str, Any]],
    args: argparse.Namespace,
    client: OpenAIChatClient,
    dataset_hash: str,
    score: Any,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for item in items:
        record = _generate_record(client, item, args, dataset_hash)
        if record["error"] is None and not record["timeout"]:
            try:
                record.update(score(item, record["response"]))
            except Exception as exc:
                record["error"] = f"verifier failed: {type(exc).__name__}: {exc}"
        if record["error"] is not None or record["timeout"]:
            _force_incomplete(record)
        records.append(record)
    return records


def _normal_gpqa_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        question = _pick(row, "question", "Question")
        correct = _pick(row, "correct_answer", "Correct Answer")
        incorrect = _pick(row, "incorrect_answers")
        if incorrect is None:
            incorrect = [
                _pick(row, f"Incorrect Answer {number}", f"incorrect_answer_{number}")
                for number in (1, 2, 3)
            ]
        normalized.append(
            {
                "id": str(_pick(row, "id") or f"gpqa-{index}"),
                "question": str(question or ""),
                "correct_answer": str(correct or ""),
                "incorrect_answers": incorrect,
            }
        )
    return normalized


def _normal_gsm8k_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        normalized.append(
            {
                "id": str(_pick(row, "id") or f"gsm8k-{index}"),
                "question": str(_pick(row, "question", "Question") or ""),
                "answer": str(_pick(row, "answer", "Answer") or ""),
            }
        )
    return normalized


def _normal_ifbench_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        instructions = row.get("instruction_id_list")
        if not isinstance(instructions, Sequence) or not instructions:
            raise EvalRunnerError("IFBench row needs a non-empty instruction_id_list")
        normalized.append(
            {
                "id": str(_pick(row, "id", "key") or f"ifbench-{index}"),
                "category": str(instructions[0]).split(":", 1)[0],
                "prompt": str(row.get("prompt", "")),
                "instruction_id_list": instructions,
                "kwargs": row.get("kwargs"),
            }
        )
    return normalized


def _run_gpqa(args: argparse.Namespace, client: OpenAIChatClient) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if args.dataset_path is None:
        raise EvalRunnerError("GPQA Diamond requires --dataset-path with a local JSONL/CSV snapshot")
    rows = _normal_gpqa_rows(_read_dataset(args.dataset_path))
    dataset_hash = dataset_sha256(rows)
    selected = select_subset(rows, args.limit, args.seed)
    items = [prepare_gpqa_item(row, item_id=row["id"], seed=args.seed) for row in selected]
    records = _simple_records(
        items,
        args,
        client,
        dataset_hash,
        lambda item, response: score_gpqa_response(item, response),
    )
    return records, {"selected_ids": [item["id"] for item in items]}


def _run_gsm8k(args: argparse.Namespace, client: OpenAIChatClient) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if args.dataset_path is None:
        raise EvalRunnerError("GSM8K requires --dataset-path with a local JSONL/CSV snapshot")
    rows = _normal_gsm8k_rows(_read_dataset(args.dataset_path))
    dataset_hash = dataset_sha256(rows)
    selected = select_subset(rows, args.limit, args.seed)
    items: list[dict[str, Any]] = []
    for row in selected:
        gsm8k_gold_answer(row["answer"])
        items.append(
            {
                "id": row["id"],
                "category": "math",
                "prompt": (
                    f"{row['question']}\n\nSolve the problem. Show your reasoning, then put "
                    "only the final numeric answer on the last line as `#### <number>`."
                ),
                "gold_answer": row["answer"],
            }
        )
    records = _simple_records(
        items,
        args,
        client,
        dataset_hash,
        lambda item, response: score_gsm8k_response(item["gold_answer"], response),
    )
    return records, {"selected_ids": [item["id"] for item in items]}


def _run_ifbench(args: argparse.Namespace, client: OpenAIChatClient) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    try:
        from ifbench import data_path, instructions_registry
    except ImportError as exc:
        raise EvalRunnerError("IFBench requires the optional 'ifbench' package") from exc
    path = args.dataset_path or data_path()
    rows = _normal_ifbench_rows(_read_jsonl(path))
    dataset_hash = dataset_sha256(rows) if args.dataset_path else _file_sha256(path)
    selected = select_subset(rows, args.limit, args.seed)
    registry = instructions_registry.INSTRUCTION_DICT
    records = _simple_records(
        selected,
        args,
        client,
        dataset_hash,
        lambda item, response: score_ifbench_response(item, response, registry),
    )
    for record, row in zip(records, selected):
        count = len(row["instruction_id_list"])
        record.setdefault("pass_strict", False)
        record.setdefault("pass_loose", False)
        record.setdefault("strict_instructions", [False] * count)
        record.setdefault("loose_instructions", [False] * count)
    strict_summary = summarize_records(records, eval_name=args.eval, model=args.model, metric="pass_strict")
    scored = [row for row in records if row["error"] is None]
    strict_total = sum(len(row["strict_instructions"]) for row in scored)
    loose_total = sum(len(row["loose_instructions"]) for row in scored)
    strict_correct = sum(sum(row["strict_instructions"]) for row in scored)
    loose_correct = sum(sum(row["loose_instructions"]) for row in scored)
    return records, {
        "selected_ids": [row["id"] for row in selected],
        "ifbench_data_path": str(path),
        "strict_summary": strict_summary,
        "instruction_level": {
            "strict": {"correct": strict_correct, "total": strict_total,
                       "accuracy": strict_correct / strict_total if strict_total else None},
            "loose": {"correct": loose_correct, "total": loose_total,
                      "accuracy": loose_correct / loose_total if loose_total else None},
        },
        "primary_metric": "prompt-level loose accuracy (pass); strict is pass_strict",
    }


def _evalplus_rows(dataset: str) -> tuple[list[dict[str, Any]], Path]:
    try:
        from evalplus.data.utils import get_dataset_metadata, make_cache, stream_jsonl
        if dataset == "humaneval":
            from evalplus.data.humaneval import HUMANEVAL_PLUS_VERSION
            name, version = "HumanEvalPlus", HUMANEVAL_PLUS_VERSION
        else:
            from evalplus.data.mbpp import MBPP_PLUS_VERSION
            name, version = "MbppPlus", MBPP_PLUS_VERSION
    except ImportError as exc:
        raise EvalRunnerError("EvalPlus requires the optional 'evalplus' package") from exc
    url, path = get_dataset_metadata(name, version, False, False)
    make_cache(url, path)
    rows = list(stream_jsonl(path))
    if not rows:
        raise EvalRunnerError("EvalPlus dataset is empty")
    return rows, Path(path)


def _run_evalplus(args: argparse.Namespace, client: OpenAIChatClient) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    dataset = args.evalplus_dataset
    raw_rows, path = _evalplus_rows(dataset)
    rows = [
        {
            "id": str(row["task_id"]),
            "category": dataset,
            "prompt": row["prompt"],
            "problem": row,
        }
        for row in raw_rows
    ]
    dataset_hash = _file_sha256(path)
    selected = select_subset(rows, args.limit, args.seed)
    try:
        from evalplus.sanitize import sanitize
    except ImportError as exc:
        raise EvalRunnerError("EvalPlus requires its official sanitizer") from exc
    records: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []
    for row in selected:
        problem = row["problem"]
        item = {
            "id": row["id"],
            "category": row["category"],
            "prompt": f"{EVALPLUS_PREFIX}\n```python\n{problem['prompt'].strip()}\n```",
        }
        record = _generate_record(client, item, args, dataset_hash)
        solution = ""
        if record["error"] is None and not record["timeout"]:
            try:
                solution = sanitize(record["response"], entrypoint=problem["entry_point"])
                record["pass"] = False
            except Exception as exc:
                record["error"] = f"EvalPlus sanitizer failed: {type(exc).__name__}: {exc}"
        if record["error"] is not None or record["timeout"]:
            _force_incomplete(record)
        record["solution"] = solution
        records.append(record)
        samples.append({"task_id": row["id"], "solution": solution})
    output = args.output_dir
    subset_path = output / "dataset.jsonl"
    samples_path = output / "samples.jsonl"
    _write_jsonl(subset_path, [row["problem"] for row in selected])
    _write_jsonl(samples_path, samples)
    extra = {
        "selected_ids": [row["id"] for row in selected],
        "evalplus_dataset": dataset,
        "evalplus_full_dataset_sha256": dataset_hash,
        "evalplus_subset_sha256": _file_sha256(subset_path),
        "evalplus_data_path": str(path),
    }
    if any(record["error"] is not None for record in records):
        extra["evalplus_evaluation"] = "not run because generation was incomplete"
        return records, extra
    env_name = "HUMANEVAL_OVERRIDE_PATH" if dataset == "humaneval" else "MBPP_OVERRIDE_PATH"
    result_path = output / "evalplus_results.json"
    command = [
        "docker", "run", "--rm", "--pull=never",
        "-v", f"{output}:/app",
        "-e", f"{env_name}=/app/dataset.jsonl",
        "ganler/evalplus:latest",
        "evalplus.evaluate",
        "--dataset", dataset,
        "--samples", "/app/samples.jsonl",
        "--output_file", "/app/evalplus_results.json",
    ]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise EvalRunnerError(f"EvalPlus Docker evaluation failed to run: {exc}") from exc
    if completed.returncode != 0 or not result_path.exists():
        raise EvalRunnerError(
            f"EvalPlus Docker evaluation failed ({completed.returncode}): {completed.stderr}"
        )
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    official = payload.get("eval", {})
    for record in records:
        task_results = official.get(record["id"])
        if not isinstance(task_results, list) or len(task_results) != 1:
            record["error"] = "EvalPlus result missing or ambiguous for task"
            _force_incomplete(record)
            continue
        generation_timeout = record["timeout"]
        record.update(normalize_evalplus_result(task_results[0]))
        if generation_timeout or record["timeout"]:
            _force_incomplete(record)
            record["timeout"] = True
    extra["evalplus_pass_at_k"] = payload.get("pass_at_k")
    extra["evalplus_command"] = command
    return records, extra


def _shisa_rows(repo: Path, profile: str) -> tuple[list[dict[str, Any]], Path, Mapping[str, Any]]:
    filename = "dataset_manifest_revised_v1.json" if profile == "revised" else "dataset_manifest.json"
    path = repo / "data" / filename
    if not path.exists():
        raise EvalRunnerError(f"Shisa manifest is missing: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    tasks = manifest.get("tasks")
    if not isinstance(tasks, Mapping) or not tasks:
        raise EvalRunnerError("Shisa manifest needs a non-empty tasks object")
    rows = [
        {
            "id": str(row["guid"]),
            "category": task,
            "task_type": task,
            "prompt": row["prompt"],
            "guid": row["guid"],
            "manifest_row": row,
        }
        for task, row in tasks.items()
    ]
    return rows, path, manifest


def _run_shisa(args: argparse.Namespace, client: OpenAIChatClient) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if args.shisa_repo is None:
        raise EvalRunnerError("Shisa Japanese IFEval requires --shisa-repo with a local checkout")
    rows, manifest_path, manifest = _shisa_rows(args.shisa_repo, args.profile)
    dataset_hash = _file_sha256(manifest_path)
    selected = select_subset(rows, args.limit, args.seed)
    run_id = str(uuid4())
    records: list[dict[str, Any]] = []
    judge_rows: list[dict[str, Any]] = []
    for row in selected:
        record = _generate_record(client, row, args, dataset_hash)
        response = {
            "status": "error" if record["error"] is not None else "success",
            "output": record["response"] if record["error"] is None else None,
            "error": record["error"],
            "generated_tokens": record["completion_tokens"],
        }
        judge_rows.append(
            {
                "task_type": row["task_type"],
                "guid": row["guid"],
                "prompt": row["prompt"],
                "manifest_row": row["manifest_row"],
                "model": args.model,
                "run_id": run_id,
                "dataset_revision": manifest["dataset_revision"],
                "dataset_profile": args.profile,
                "temperature": float(args.temperature),
                "response": response,
            }
        )
        records.append(record)
    input_path = args.output_dir / "shisa_input.jsonl"
    _write_jsonl(input_path, judge_rows)
    results_dir = args.output_dir / "shisa_results"
    command = [
        sys.executable,
        str(args.shisa_repo / "shisa-jp-ifeval-judge.py"),
        str(input_path),
        "--output-dir", str(results_dir),
        "--profile", args.profile,
    ]
    try:
        completed = subprocess.run(
            command, cwd=args.shisa_repo, capture_output=True, text=True, timeout=600
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise EvalRunnerError(f"Shisa judge failed to run: {exc}") from exc
    scores_path = results_dir / "shisa_input_scores.jsonl"
    if not scores_path.exists():
        raise EvalRunnerError(
            f"Shisa judge produced no scores ({completed.returncode}): {completed.stderr}"
        )
    score_rows = _read_jsonl(scores_path)
    header = score_rows[0]
    official_rows = score_rows[1:]
    by_guid = {str(row.get("guid")): row for row in official_rows}
    for record in records:
        official = by_guid.get(record["id"])
        if official is None:
            record.update(
                {
                    "status": "ERROR",
                    "pass": False,
                    "pass_lower": False,
                    "pass_upper": False,
                    "unresolved": False,
                    "error": "Shisa judge result missing for GUID",
                }
            )
            continue
        status = str(official.get("status", ""))
        record.update(normalize_shisa_status(status))
        record["judge_reason"] = official.get("reason")
        record["answer"] = official.get("answer")
        if status == "ERROR":
            record["error"] = str(official.get("reason") or "Shisa judge ERROR")
        if record["error"] is not None or record["timeout"]:
            _force_incomplete(record)
            if record["error"] is None:
                record["timeout"] = True
    upper_summary = summarize_records(
        records, eval_name=args.eval, model=args.model, metric="pass_upper"
    )
    return records, {
        "selected_ids": [row["id"] for row in selected],
        "shisa_run_id": run_id,
        "shisa_profile": args.profile,
        "shisa_dataset_revision": manifest["dataset_revision"],
        "shisa_manifest_sha256": dataset_hash,
        "shisa_official_summary": header.get("summary", header),
        "upper_bound_summary": upper_summary,
        "shisa_command": command,
        "shisa_judge_exit": completed.returncode,
    }


RUNNERS = {
    "gpqa-diamond": _run_gpqa,
    "ifbench": _run_ifbench,
    "evalplus": _run_evalplus,
    "gsm8k": _run_gsm8k,
    "shisa-jp-ifeval": _run_shisa,
}


def _finish_run(
    args: argparse.Namespace,
    records: list[dict[str, Any]],
    extra: dict[str, Any],
) -> int:
    summary = summarize_records(records, eval_name=args.eval, model=args.model)
    summary.update(
        {
            "base_url": args.base_url,
            "dataset_path": str(args.dataset_path) if args.dataset_path else None,
            "limit": args.limit,
            "seed": args.seed,
            "request": {
                "endpoint": "/v1/chat/completions",
                "max_tokens": _max_tokens(args),
                "temperature": float(args.temperature),
                "top_p": 1.0,
                "speculative_mtp": False,
                "stream": False,
            },
            **extra,
        }
    )
    _write_jsonl(args.output_dir / "records.jsonl", records, exclusive=True)
    _write_json(args.output_dir / "summary.json", summary, exclusive=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["complete"] else 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="generate and score one eval through hipEngine serve")
    run.add_argument("--eval", choices=EVAL_NAMES, required=True)
    run.add_argument("--base-url", required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--dataset-path", type=Path)
    run.add_argument("--shisa-repo", type=Path)
    run.add_argument("--evalplus-dataset", choices=("humaneval", "mbpp"), default="humaneval")
    run.add_argument("--profile", choices=("original", "revised"), default="revised")
    run.add_argument("--limit", type=int, default=16, help="seeded subset size; 0 means full dataset")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--max-tokens", type=int)
    run.add_argument("--temperature", type=float, default=0.0)
    run.add_argument("--timeout", type=float, default=120.0, help="per-request HTTP timeout seconds")
    run.add_argument("--api-key")
    compare = sub.add_parser("compare", help="paired comparison of two completed record files")
    compare.add_argument("--candidate", type=Path, required=True)
    compare.add_argument("--reference", type=Path, required=True)
    compare.add_argument("--candidate-label", default="candidate")
    compare.add_argument("--reference-label", default="reference")
    compare.add_argument("--metric", default="pass")
    compare.add_argument("--output", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "compare":
            candidate = _read_jsonl(args.candidate)
            reference = _read_jsonl(args.reference)
            report = compare_records(
                candidate,
                reference,
                args.candidate_label,
                args.reference_label,
                metric=args.metric,
            )
            if args.output:
                _write_json(args.output, report, exclusive=True)
            else:
                print(json.dumps(report, indent=2, ensure_ascii=False))
            return 0
        _prepare_output(args.output_dir)
        api_key = args.api_key or os.environ.get("OPENAI_API_KEY")
        client = OpenAIChatClient(
            args.base_url,
            args.model,
            api_key=api_key,
            timeout_seconds=args.timeout,
            temperature=args.temperature,
        )
        records, extra = RUNNERS[args.eval](args, client)
        return _finish_run(args, records, extra)
    except (EvalRunnerError, ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"model eval failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
