#!/usr/bin/env python3
"""Rebuild the task-eval items that come from public datasets.

    python scripts/build_eval_data.py --sources DIR

``DIR`` holds ``gorilla/`` (sparse checkout with berkeley-function-call-leaderboard),
``ifeval/input_data.jsonl``, ``gsm/test.jsonl`` and ``HumanEvalPlus.jsonl``. The
items are drawn with a fixed seed from every row the scorers support, without
looking at any model's answers. The hand-written files (``*-followup-v1``,
``*-ja-v1``) are edited directly. A changed selection is a new ``-v2`` file.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hipengine.benchmark.evals import code_answers, tool_calls  # noqa: E402
from hipengine.benchmark.evals.tasks import DATA  # noqa: E402
from hipengine.benchmark.evals.types import Item, Reply, ToolCall, read_jsonl  # noqa: E402

SEED = 20261229


def _draw(rows: list[dict[str, Any]], count: int, name: str, usable: Callable[[dict[str, Any]], bool]) -> list[dict]:
    """The first ``count`` usable rows of a seeded shuffle."""

    order = list(rows)
    random.Random(f"{SEED}:{name}").shuffle(order)
    chosen = []
    for row in order:
        if usable(row):
            chosen.append(row)
            if len(chosen) == count:
                return chosen
    raise SystemExit(f"{name}: only {len(chosen)} usable rows, need {count}")


def _user(text: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": text}]


# ------------------------------------------------------------------------- tools

BFCL = {"simple_python": 10, "multiple": 10, "parallel": 8, "parallel_multiple": 8, "live_simple": 8,
        "live_multiple": 12, "irrelevance": 8}
#: Rows whose answer key a person found wrong on reading it.
BAD_KEYS = {
    "parallel_183": "wants the length of each point, where the question asks for the distances between them",
    "live_simple_49-21-1": "accepts the aroma 'chocolatey', but not the 'rich, chocolatey' that the user asked for",
}
_JSON_TYPES = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}
_SCHEMA_KEYS = ("description", "enum", "default", "required")


def _schema(node: Mapping[str, Any]) -> dict[str, Any]:
    result = {"type": _JSON_TYPES.get(node["type"], node["type"]), **{k: node[k] for k in _SCHEMA_KEYS if k in node}}
    if "properties" in node:
        result["properties"] = {name: _schema(child) for name, child in node["properties"].items()}
    if "items" in node:
        result["items"] = _schema(node["items"])
    return result


def _api_name(name: str) -> str:
    return name.replace(".", "_")


def _bfcl_item(row: Mapping[str, Any]) -> dict[str, Any]:
    tools = [{"type": "function", "function": {"name": _api_name(f["name"]), "description": f["description"],
                                               "parameters": _schema(f["parameters"])}} for f in row["function"]]
    calls = [{_api_name(name): arguments for name, arguments in call.items()} for call in row["ground_truth"]]
    return {"id": row["id"], "category": row["id"].rsplit("_", 1)[0], "messages": row["question"][0],
            "max_tokens": 512, "tools": tools, "check": {"calls": calls}}


def reference_calls(check: Mapping[str, Any]) -> tuple[ToolCall, ...]:
    """Calls that use the first accepted value of every argument that has one."""

    def value(option: Any) -> Any:
        if isinstance(option, dict):
            return {k: value(next(x for x in v if x != "")) for k, v in option.items() if any(x != "" for x in v)}
        return [value(o) for o in option] if isinstance(option, list) else option

    return tuple(ToolCall(name, json.dumps(value(arguments), ensure_ascii=False))
                 for call in check["calls"] for name, arguments in call.items())


def _coherent(schema: Mapping[str, Any]) -> bool:
    """Whether every listed value has the declared type. Some upstream booleans list strings."""

    children = [*schema.get("properties", {}).values(), *([schema["items"]] if "items" in schema else [])]
    return (all(tool_calls.has_type(value, schema["type"]) for value in schema.get("enum", ()))
            and all(map(_coherent, children)))


def _one_call_would_do(item: Mapping[str, Any]) -> bool:
    """Whether the expected calls differ only in lists, so that one call with longer lists says the same."""

    calls = [next(iter(call.items())) for call in item["check"]["calls"]]
    if len(calls) < 2 or len({name for name, _ in calls}) > 1:
        return False
    schema = next(tool["function"]["parameters"] for tool in item["tools"] if tool["function"]["name"] == calls[0][0])
    differ = {key for _, given in calls for key in given if any(other.get(key) != given[key] for _, other in calls)}
    return bool(differ) and all(schema["properties"][key]["type"] == "array" for key in differ)


def _tool_row_usable(row: Mapping[str, Any]) -> bool:
    if row["id"] in BAD_KEYS:
        return False
    try:
        item = _bfcl_item(row)
        names = [tool["function"]["name"] for tool in item["tools"]]
        # A few upstream answers do not satisfy their own schema.
        reply = Reply(content="No tool fits.", tool_calls=reference_calls(item["check"]))
        scored = tool_calls.score(Item(**{**item, "tools": tuple(item["tools"])}), reply)
        coherent = all(_coherent(tool["function"]["parameters"]) for tool in item["tools"])
    except (KeyError, TypeError, StopIteration):
        return False
    return (scored.passed and coherent and not _one_call_would_do(item)
            and len(set(names)) == len(names) and len(json.dumps(item["tools"])) < 20_000
            and all(re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name) for name in names))


def build_tools(sources: Path) -> list[dict[str, Any]]:
    data = sources / "gorilla" / "berkeley-function-call-leaderboard" / "bfcl_eval" / "data"
    items = []
    for category, count in BFCL.items():
        answers = {}
        if category != "irrelevance":
            answers = {r["id"]: r["ground_truth"] for r in
                       read_jsonl(data / "possible_answer" / f"BFCL_v4_{category}.json")}
        rows = [{**row, "ground_truth": answers.get(row["id"], [])}
                for row in read_jsonl(data / f"BFCL_v4_{category}.json")]
        items += map(_bfcl_item, _draw(rows, count, category, _tool_row_usable))
    return items


# -------------------------------------------------------------------------- code

_EXPECTED = """
import json, sys
job = json.load(sys.stdin)
scope = {}
exec(job["source"], scope)
json.dump([scope[job["entry_point"]](*args) for args in job["inputs"]], sys.stdout)
"""


def _expected(source: str, entry_point: str, inputs: list[Any]) -> list[Any] | None:
    """Run the dataset's reference solution, boxed in like the answers are."""

    command = ["bwrap", "--unshare-all", "--die-with-parent", "--clearenv", "--ro-bind", "/usr", "/usr",
               "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64", "--proc", "/proc", "--dev", "/dev",
               "/usr/bin/python3", "-I", "-c", _EXPECTED]
    job = json.dumps({"source": source, "entry_point": entry_point, "inputs": inputs})
    try:
        done = subprocess.run(command, input=job, capture_output=True, text=True, timeout=10)
        return json.loads(done.stdout) if done.returncode == 0 else None
    except (subprocess.TimeoutExpired, ValueError):
        return None


def _has_float(value: Any) -> bool:
    if isinstance(value, (list, dict)):
        return any(map(_has_float, value.values() if isinstance(value, dict) else value))
    return isinstance(value, float)


def _beyond_float(value: Any) -> bool:
    """Whether this is number text too long for a float.

    The reference solutions round such text, so an exact solution would fail.
    """

    if isinstance(value, (list, tuple)):
        return any(map(_beyond_float, value))
    return (isinstance(value, str) and not value.strip("+-.0123456789")
            and sum(map(str.isdigit, value)) > sys.float_info.dig)


def _code_item(row: Mapping[str, Any]) -> dict[str, Any] | None:
    entry_point = row["entry_point"]
    small = [value for value in row["plus_input"] if len(json.dumps(value)) < 400 and not _beyond_float(value)]
    extra = random.Random(f"{SEED}:{row['task_id']}").sample(small, min(6, len(small)))
    inputs = [value for value in row["base_input"] if len(json.dumps(value)) < 400][:6] + extra
    solution = row["prompt"] + row["canonical_solution"]
    expected = _expected(solution, entry_point, inputs)
    # Exact comparison only: no tolerances.
    if row["atol"] or len(inputs) < 4 or expected is None or _has_float(expected):
        return None
    tests = [{"args": args, "expected": value} for args, value in zip(inputs, expected)]
    stub = f"def {entry_point}(*args):\n    return None\n"
    if (code_answers.run(solution, entry_point, tests)["status"] != "passed"
            or code_answers.run(stub, entry_point, tests)["status"] == "passed"):
        return None
    prompt = ("Complete this Python function. Reply with the whole function, including the imports it needs, "
              f"in one Python code block.\n\n```python\n{row['prompt'].strip()}\n```")
    return {"id": row["task_id"].replace("/", "_"), "category": "python", "messages": _user(prompt),
            "max_tokens": 1024, "check": {"entry_point": entry_point,
                                          "prelude": row["prompt"].split(f"def {entry_point}(")[0], "tests": tests}}


def build_code(sources: Path) -> list[dict[str, Any]]:
    rows = read_jsonl(sources / "HumanEvalPlus.jsonl")
    with ThreadPoolExecutor(8) as pool:
        built = {row["task_id"]: item for row, item in zip(rows, pool.map(_code_item, rows))}
    return [built[row["task_id"]] for row in _draw(rows, 40, "code", lambda row: built[row["task_id"]] is not None)]


# -------------------------------------------------------------------------- math


def build_math(sources: Path) -> list[dict[str, Any]]:
    rows = [{**row, "id": f"gsm8k_test_{index}"} for index, row in enumerate(read_jsonl(sources / "gsm" / "test.jsonl"))]
    return [{"id": row["id"], "category": "arithmetic",
             "messages": _user(row["question"].strip() + "\n\nWork it out step by step. End with one line: "
                               "`#### ` followed by the final number."),
             "max_tokens": 1024, "check": {"answer": row["answer"].rpartition("####")[2].strip().replace(",", "")}}
            for row in _draw(rows, 40, "math", lambda row: True)]


# ------------------------------------------------------------------ instructions

#: IFEval check -> our constraint and how its arguments are called there. The
#: checks that need a language detector or a sentence splitter are left out.
IFEVAL: dict[str, tuple[str, dict[str, str]]] = {
    "punctuation:no_comma": ("no_comma", {}),
    "length_constraints:number_words": ("word_count", {"relation": "relation", "count": "num_words"}),
    "length_constraints:number_paragraphs": ("paragraphs", {"count": "num_paragraphs"}),
    "length_constraints:nth_paragraph_first_word": (
        "nth_paragraph_first_word", {"count": "num_paragraphs", "nth": "nth_paragraph", "word": "first_word"}),
    "keywords:existence": ("contains_all", {"words": "keywords"}),
    "keywords:forbidden_words": ("contains_none", {"words": "forbidden_words"}),
    "keywords:frequency": ("word_frequency", {"relation": "relation", "word": "keyword", "count": "frequency"}),
    "keywords:letter_frequency": (
        "letter_count", {"relation": "let_relation", "letter": "letter", "count": "let_frequency"}),
    "detectable_format:number_highlighted_sections": ("highlights", {"count": "num_highlights"}),
    "detectable_format:number_bullet_lists": ("bullets", {"count": "num_bullets"}),
    "detectable_format:multiple_sections": ("sections", {"word": "section_spliter", "count": "num_sections"}),
    "detectable_format:title": ("title", {}),
    "detectable_format:json_format": ("json", {}),
    "detectable_content:number_placeholders": ("placeholders", {"count": "num_placeholders"}),
    "detectable_content:postscript": ("postscript", {"marker": "postscript_marker"}),
    "startend:quotation": ("quoted", {}),
    "startend:end_checker": ("ends_with", {"phrase": "end_phrase"}),
    "combination:repeat_prompt": ("starts_with", {"phrase": "prompt_to_repeat"}),
    "combination:two_responses": ("two_responses", {}),
    "change_case:english_lowercase": ("lowercase", {}),
    "change_case:english_capital": ("uppercase", {}),
}


def ifeval_constraints(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    result = []
    for name, arguments in zip(row["instruction_id_list"], row["kwargs"]):
        kind, names = IFEVAL[name]
        result.append({"kind": kind, **{ours: arguments[theirs] for ours, theirs in names.items()}})
    return result


def _ifeval_usable(row: Mapping[str, Any]) -> bool:
    # Long texts take most of the time and test the same thing.
    return (all(name in IFEVAL for name in row["instruction_id_list"])
            and all(int(arguments.get("num_words") or 0) <= 300 for arguments in row["kwargs"]))


def build_instructions(sources: Path) -> list[dict[str, Any]]:
    rows = read_jsonl(sources / "ifeval" / "input_data.jsonl")
    return [{"id": f"ifeval_{row['key']}", "category": "english", "messages": _user(row["prompt"]),
             "max_tokens": 1536, "check": {"constraints": ifeval_constraints(row)}}
            for row in _draw(rows, 40, "instructions", _ifeval_usable)]


BUILDERS = {"tools-v3": build_tools, "code-v1": build_code, "math-v1": build_math,
            "instructions-v1": build_instructions}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sources", type=Path, required=True)
    sources = parser.parse_args().sources
    for name, build in BUILDERS.items():
        path = DATA / f"{name}.jsonl"
        text = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in build(sources))
        path.write_text(text, encoding="utf-8")
        print(f"{path.relative_to(ROOT)}: {text.count(chr(10))} items, sha256 {hashlib.sha256(text.encode()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
