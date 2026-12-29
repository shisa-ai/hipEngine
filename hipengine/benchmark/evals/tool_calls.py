"""Did the model call the right tools with acceptable arguments?

``check["calls"]`` lists the expected calls as ``{name: {argument: [accepted
values]}}``; ``""`` among the values means the argument may be left out. An empty
list means no tool fits. ``check["answer_contains"]`` adds text the reply needs.

Matching follows the AST checker of the Berkeley Function Calling Leaderboard
(ShishirPatil/gorilla@6ea5797, Apache-2.0): calls in any order, text compared
without case, spaces and light punctuation. It differs in one point: whole
numbers count as numbers inside lists too, since JSON does not tell 1 from 1.0.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import re
from typing import Any

from hipengine.benchmark.evals.types import Item, Reply, ToolCall, Verdict

_IGNORED = re.compile(r"[ ,./\-_*^]")
#: Tool syntax that reached the text: the model tried, the parser missed it.
_LEAKED = re.compile(r"<tool_call>|<function=|<\|tool_call|\[TOOL_CALLS\]|<\|python_tag\|>")
_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}


def score(item: Item, reply: Reply) -> Verdict:
    if _LEAKED.search(reply.answer):
        return Verdict(False, "unparsed_tool_call", reply.answer[:200])
    expected = item.check.get("calls", [])
    if len(reply.tool_calls) != len(expected):
        reason = "missing_call" if len(reply.tool_calls) < len(expected) else "extra_call"
        return Verdict(False, reason, f"{len(reply.tool_calls)} calls, expected {len(expected)}")
    schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in item.tools}
    remaining = list(reply.tool_calls)
    for call in expected:
        (name, arguments), = call.items()
        failures = []
        for actual in remaining:
            failure = _call_failure(actual, name, arguments, schemas[name])
            if failure is None:
                remaining.remove(actual)
                break
            failures.append(failure)
        else:
            # With several calls, show the one that got furthest: the right tool.
            return next((f for f in failures if f.reason != "wrong_tool"), failures[0])
    if not expected and not reply.answer:
        return Verdict(False, "empty_reply")
    wanted = item.check.get("answer_contains", [])
    missing = [text for text in wanted if _plain(text) not in _plain(reply.answer)]
    return Verdict(False, "wrong_answer", f"missing {missing}") if missing else Verdict(True)


def _call_failure(actual: ToolCall, name: str, accepted: Mapping[str, Sequence[Any]],
                  schema: Mapping[str, Any]) -> Verdict | None:
    if actual.name != name:
        return Verdict(False, "wrong_tool", f"{actual.name}, expected {name}")
    try:
        arguments = json.loads(actual.arguments)
    except (TypeError, ValueError):
        arguments = None
    if not isinstance(arguments, dict):
        return Verdict(False, "invalid_arguments", str(actual.arguments)[:200])
    optional = {key for key, values in accepted.items() if "" in values}
    missing = (set(schema.get("required", ())) | (set(accepted) - optional)) - set(arguments)
    if missing:
        return Verdict(False, "missing_argument", f"{name}: {sorted(missing)}")
    for key, value in arguments.items():
        if key not in accepted or key not in schema["properties"]:
            return Verdict(False, "unexpected_argument", f"{name}: {key}")
        expected_type = schema["properties"][key]["type"]
        if not _has_type(value, expected_type) and not any(type(value) is type(v) for v in accepted[key] if v != ""):
            return Verdict(False, "wrong_type", f"{name}: {key}={value!r} is not {expected_type}")
        if not any(_matches(value, option) for option in accepted[key]):
            return Verdict(False, "wrong_value", f"{name}: {key}={value!r}, accepted {accepted[key]!r}")
    return None


def _has_type(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return name == "boolean"
    return isinstance(value, _TYPES[name])


def _matches(value: Any, option: Any) -> bool:
    if isinstance(option, dict):
        # Accepted objects list accepted values per key, like the arguments do.
        return (isinstance(value, dict) and set(value) <= set(option)
                and all("" in options for key, options in option.items() if key not in value)
                and all(any(_matches(value[key], o) for o in _options(option[key])) for key in value))
    if isinstance(option, list):
        return (isinstance(value, list) and len(value) == len(option)
                and all(_matches(v, o) for v, o in zip(value, option)))
    if isinstance(value, str) and isinstance(option, str):
        return _plain(value) == _plain(option)
    return isinstance(value, bool) == isinstance(option, bool) and value == option


def _options(values: Any) -> Sequence[Any]:
    return values if isinstance(values, list) else [values]


def _plain(text: str) -> str:
    return _IGNORED.sub("", text).lower().replace("'", '"')
