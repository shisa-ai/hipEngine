"""Send every item, keep every reply. Knows nothing about single tasks.

A run directory holds ``run.json`` (what was asked of which server),
``records.jsonl`` (one line per item, written as it finishes) and, for a server
on this computer, ``power.jsonl`` (the GPU power each second). Starting the same
run again sends only what is missing or failed on the server side.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import time
from typing import Any

from hipengine.benchmark.evals import speed
from hipengine.benchmark.evals.client import ChatClient, RequestFailed, RequestRefused
from hipengine.benchmark.evals.types import EvalError, Item, Reply, Task, ToolCall, Verdict, read_jsonl

REFUSED = "refused"
POWER_FILE = "power.jsonl"
REASONING_LEVELS = ("off", "default", "low", "medium", "high")
#: Room for reasoning plus the answer. Items name the room the answer needs.
REASONING_MAX_TOKENS = 16384
#: Sent before the items, so that a wrong name, key or setting stops the run.
PROBE = Item("probe", "", ({"role": "user", "content": "Reply with OK."},), 16, {})


@dataclass(frozen=True)
class Settings:
    """What makes two runs the same run."""

    model: str
    tasks: tuple[str, ...]
    #: ``off``, a level, or ``default`` to send nothing and take the server's.
    reasoning: str = "off"
    max_tokens: int | None = None
    #: Evenly spaced items per task. A smoke test, not a gate result.
    limit: int | None = None
    #: One at a time is what a single user gets, drafting included.
    concurrency: int = 1
    extra_body: Mapping[str, Any] = field(default_factory=dict)

    def body(self, item: Item) -> dict[str, Any]:
        """The request. Server defaults stay in force for everything unnamed."""

        cap = self.max_tokens or (item.max_tokens if self.reasoning == "off" else REASONING_MAX_TOKENS)
        body: dict[str, Any] = {"model": self.model, "messages": list(item.messages), "max_tokens": cap,
                                "temperature": 0.0}
        if item.tools:
            body.update(tools=list(item.tools), tool_choice="auto")
        if self.reasoning == "off":
            # Engines read one or the other.
            body.update(reasoning_effort="none", chat_template_kwargs={"enable_thinking": False})
        elif self.reasoning != "default":
            body["reasoning_effort"] = self.reasoning
        return {**body, **self.extra_body}


def refusal(client: ChatClient, settings: Settings, item: Item) -> str | None:
    """Why the server does not answer this item, or None when it does."""

    try:
        client.chat({**settings.body(item), "max_tokens": PROBE.max_tokens})
    except (RequestRefused, RequestFailed) as exc:
        return str(exc)
    return None


def run(settings: Settings, tasks: Iterable[Task], client: ChatClient, output: Path, *,
        details: Mapping[str, Any], progress: Callable[[dict[str, Any]], None]) -> list[dict[str, Any]]:
    tasks = list(tasks)
    for task in tasks:
        task.preflight()
    meta = {"settings": json.loads(json.dumps(asdict(settings))),
            "data_sha256": {task.name: task.data_sha256() for task in tasks},
            # Two profiles are often served under one name; one run holds one of them.
            "server": client.identity()}
    if reason := refusal(client, settings, PROBE):
        raise EvalError(f"the server did not answer a plain request with these settings: {reason}")
    records = _open_run(output, meta, details)
    pending = [(task, item) for task in tasks for item in spaced(task.load(), settings.limit)
               if (task.name, item.id) not in records]
    power = speed.sampled_power(output / POWER_FILE) if client.is_local and pending else nullcontext()
    with power, (output / "records.jsonl").open("a", encoding="utf-8") as stream, \
            ThreadPoolExecutor(settings.concurrency) as pool:
        futures = [pool.submit(_record, task, item, settings, client) for task, item in pending]
        try:
            for future in as_completed(futures):
                record = future.result()
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                records[record["task"], record["id"]] = record
                progress(record)
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    return list(records.values())


def _open_run(output: Path, meta: Mapping[str, Any], details: Mapping[str, Any]) -> dict[tuple[str, str], Any]:
    """Create the directory, or return the finished records of the same run."""

    path = output / "run.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if any(previous[key] != meta[key] for key in meta):
            changed = ", ".join(key for key in meta if previous[key] != meta[key])
            raise EvalError(f"{output} holds a run with other {changed}; choose another directory")
        kept = [record for record in load_records(output) if record["error"] is None]
        write_records(output, kept)
        return {(record["task"], record["id"]): record for record in kept}
    if output.exists() and any(output.iterdir()):
        raise EvalError(f"{output} is not empty and holds no eval run")
    output.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**meta, **details}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {}


def _record(task: Task, item: Item, settings: Settings, client: ChatClient) -> dict[str, Any]:
    body = settings.body(item)
    asked = {key: value for key, value in body.items() if key not in ("model", *settings.extra_body)}
    record = {"task": task.name, "id": item.id, "category": item.category, "request_sha256": _sha256(asked),
              "started_at": time.time(),
              "reply": None, "verdict": None, "error": None}
    try:
        reply = client.chat(body)
    except RequestFailed as exc:
        return {**record, "error": str(exc)}
    except RequestRefused as exc:
        # Another engine may serve this item, so it counts.
        return {**record, "reply": asdict(Reply()), "verdict": asdict(Verdict(False, REFUSED, str(exc)))}
    return {**record, "reply": asdict(reply), "verdict": asdict(judge(task, item, reply))}


def judge(task: Task, item: Item, reply: Reply) -> Verdict:
    # A reply that runs into the cap is a failure, never a missing sample: text
    # that does not stop is how broken arithmetic usually shows.
    if reply.truncated:
        return Verdict(False, "truncated", f"{reply.completion_tokens} tokens")
    return task.score(item, reply)


def rescore(tasks: Iterable[Task], records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Judge stored replies again, without the server. A withdrawn item keeps its verdict."""

    items = {(task.name, item.id): (task, item) for task in tasks for item in task.load()}
    result = []
    for record in records:
        asked = items.get((record["task"], record["id"]))
        if asked and record["reply"] is not None and record["verdict"]["reason"] != REFUSED:
            calls = tuple(ToolCall(**call) for call in record["reply"]["tool_calls"])
            reply = Reply(**{**record["reply"], "tool_calls": calls})
            record = {**record, "verdict": asdict(judge(*asked, reply))}
        result.append(dict(record))
    return result


def spaced(items: list[Item], limit: int | None) -> list[Item]:
    if limit is None or limit >= len(items):
        return items
    return [items[index * len(items) // limit] for index in range(limit)]


def load_records(output: Path) -> list[dict[str, Any]]:
    path = output / "records.jsonl"
    return read_jsonl(path) if path.exists() else []


def load_power(output: Path) -> list[dict[str, Any]]:
    path = output / POWER_FILE
    return read_jsonl(path) if path.exists() else []


def write_records(output: Path, records: Iterable[Mapping[str, Any]]) -> None:
    """Replace the file in one step, so that a crash leaves the old one."""

    temporary = output / "records.jsonl.tmp"
    temporary.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    temporary.replace(output / "records.jsonl")


def _sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
