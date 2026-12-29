"""Run the function the model wrote on hidden inputs, inside bubblewrap.

``check`` holds ``entry_point``, the ``prelude`` of the prompt (imports and
helper functions it defines) and ``tests`` with ``args`` and ``expected``.
"""

from __future__ import annotations

import ast
import re
import tempfile

from hipengine.benchmark.agentic_quality2_sandbox import AgenticQuality2Sandbox, SandboxLimits
from hipengine.benchmark.evals.types import EvalError, Item, Reply, Verdict

_FENCE = re.compile(r"```[^\n`]*\n(.*?)```", re.DOTALL)
#: The sandbox has no network, no host files and no other processes. This list
#: only keeps a missing package from reading as a wrong answer.
IMPORTS = ("bisect", "cmath", "collections", "copy", "dataclasses", "datetime", "decimal", "enum", "fractions",
           "functools", "hashlib", "heapq", "itertools", "math", "operator", "random", "re", "statistics",
           "string", "sys", "time", "typing", "unicodedata")
LIMITS = SandboxLimits(wall_seconds=5.0, cpu_seconds=3, memory_bytes=512 << 20)


def preflight() -> None:
    result = run("def ready():\n    return 1\n", "ready", [{"args": [], "expected": 1}])
    if result["status"] != "passed":
        raise EvalError(f"the code task needs a working bubblewrap sandbox (bwrap): {result['reason']}")


def score(item: Item, reply: Reply) -> Verdict:
    entry_point = item.check["entry_point"]
    source = find_function(reply.answer, entry_point)
    if source is None:
        return Verdict(False, "no_function", f"no Python code that defines {entry_point}")
    result = run(item.check["prelude"] + "\n" + source, entry_point, item.check["tests"])
    if result["status"] == "blocked_sandbox":
        raise EvalError(f"the sandbox stopped working: {result['reason']}")
    if result["status"] == "passed":
        return Verdict(True)
    return Verdict(False, (result["failure"] or {}).get("kind", "rejected_source"), str(result["reason"]))


def run(source: str, entry_point: str, tests: list[dict]) -> dict:
    hidden = [{"args": test["args"], "kwargs": {}, "expected": test["expected"]} for test in tests]
    with tempfile.TemporaryDirectory(prefix="hipengine-eval-") as scratch:
        return AgenticQuality2Sandbox(limits=LIMITS).run_code_case(
            source=source, entry_point=entry_point, hidden_tests=hidden, scratch_root=scratch,
            allowed_imports=IMPORTS)


def find_function(text: str, entry_point: str) -> str | None:
    """The last code block that defines the function, else the text itself."""

    for source in (*reversed(_FENCE.findall(text)), text):
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError):
            continue
        if any(isinstance(node, ast.FunctionDef) and node.name == entry_point for node in tree.body):
            return source
    return None
