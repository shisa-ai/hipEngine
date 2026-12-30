"""What the runner, the tasks and the report pass to each other."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
from typing import Any

_THINK_BLOCK = re.compile(r"^\s*<think>.*?</think>", re.DOTALL)


class EvalError(RuntimeError):
    """The eval cannot run or cannot be compared. Not a wrong answer."""


@dataclass(frozen=True)
class Item:
    """One committed request and what a correct reply looks like."""

    id: str
    category: str
    messages: tuple[Mapping[str, Any], ...]
    max_tokens: int
    check: Mapping[str, Any]
    tools: tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True)
class ToolCall:
    name: str
    #: The JSON text as the server sent it: malformed arguments are a finding.
    arguments: str


@dataclass(frozen=True)
class Reply:
    content: str = ""
    reasoning: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    finish_reason: str = ""
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    accepted_draft_tokens: int = 0
    seconds: float = 0.0

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"

    @property
    def answer(self) -> str:
        """The text after reasoning, also for servers that leave it inline."""

        return _THINK_BLOCK.sub("", self.content, count=1).strip()


@dataclass(frozen=True)
class Verdict:
    passed: bool
    #: Short failure class, for counting. Empty when passed.
    reason: str = ""
    detail: str = ""


def _ready() -> None:
    return None


@dataclass(frozen=True)
class Task:
    name: str
    files: tuple[Path, ...]
    score: Callable[[Item, Reply], Verdict]
    #: Raises ``EvalError`` before any request when scoring could not work.
    preflight: Callable[[], None] = field(default=_ready)
    #: Not every model can do it. A run of all tasks leaves it out when the server refuses its first item.
    optional: bool = False

    def load(self) -> list[Item]:
        items = [_item(row, path) for path in self.files for row in read_jsonl(path)]
        ids = [item.id for item in items]
        if len(ids) != len(set(ids)):
            raise EvalError(f"task {self.name}: duplicate item ids")
        return items

    def data_sha256(self) -> str:
        digest = hashlib.sha256()
        for path in self.files:
            digest.update(path.read_bytes())
        return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _item(row: Mapping[str, Any], path: Path) -> Item:
    try:
        return Item(id=row["id"], category=row["category"], messages=tuple(row["messages"]),
                    max_tokens=int(row["max_tokens"]), check=row["check"], tools=tuple(row.get("tools", ())))
    except KeyError as exc:
        raise EvalError(f"{path}: row {row.get('id')!r} has no {exc.args[0]!r}") from exc
