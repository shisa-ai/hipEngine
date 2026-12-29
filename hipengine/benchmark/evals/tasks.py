"""The task list. To add a task: commit its items, write ``score``, add a line."""

from __future__ import annotations

from pathlib import Path

from hipengine.benchmark.evals import code_answers, instructions, math_answers, pictures, tool_calls
from hipengine.benchmark.evals.types import Task

DATA = Path(__file__).resolve().parents[3] / "benchmarks" / "evals"


def _files(*names: str) -> tuple[Path, ...]:
    return tuple(DATA / f"{name}.jsonl" for name in names)


TASKS = {task.name: task for task in (
    Task("tools", _files("tools-v2", "tools-followup-v1"), tool_calls.score),
    Task("code", _files("code-v1"), code_answers.score, code_answers.preflight),
    Task("math", _files("math-v1", "math-fresh-v1"), math_answers.score),
    Task("instructions", _files("instructions-v1", "instructions-ja-v1"), instructions.score),
    Task("vision", _files("vision-v1"), pictures.score, optional=True),
)}
