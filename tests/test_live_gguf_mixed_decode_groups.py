"""Decode groups that share the packed slots must not read each other's state.

Every request copies its own list of words. The right answer then does not depend
on how many rows decode together, and another request's words are unmistakable.
"""
from __future__ import annotations

import ctypes
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pytest

_MODEL = Path(os.environ.get("HIPENGINE_MIXED_GROUPS_MODEL", "/models/gguf/Qwen3.8-27B-Q4_K_M.gguf"))
_WORDS = (
    "lighthouse bicycle bread clock storm harbor copper violin marble ladder orchid tunnel "
    "pepper glacier candle anchor saddle meadow lantern puzzle falcon velvet barrel compass "
    "timber quartz ribbon walnut chimney beacon thistle canyon hammer pillow raven sulfur"
).split()


def _available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return _MODEL.is_file()


pytestmark = pytest.mark.skipif(not _available(), reason="requires ROCm and the GGUF model")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from hipengine.server.api import create_app
    from hipengine.server.config import ServerConfig

    app = create_app(ServerConfig(
        model=str(_MODEL), served_model_name="m", max_context_tokens=2048,
        max_active_requests=4, speculative_mtp_serving="enabled", startup_chat_smoke=False,
    ))
    with TestClient(app) as test_client:
        yield test_client


def _words(seed: int) -> str:
    return " ".join(random.Random(seed).sample(_WORDS, len(_WORDS)))


@dataclass(frozen=True)
class _Reply:
    want: str
    got: str
    mtp: bool
    draft_cycles: int
    started: float
    ended: float


def _copy(client, seed: int, *, mtp: bool, delay: float = 0.0, automatic: bool = False) -> _Reply:
    time.sleep(delay)
    text = _words(seed)
    body = {
        "model": "m", "max_tokens": 130, "temperature": 0, "reasoning_effort": "none",
        "messages": [{"role": "user", "content": f"Repeat these words exactly, nothing else: {text}"}],
    }
    if not automatic:
        body["speculative_mtp"] = mtp
    started = time.monotonic()
    response = client.post("/v1/chat/completions", json=body)
    ended = time.monotonic()
    assert response.status_code == 200, response.text
    payload = response.json()
    cycles = int((payload["hipengine"].get("speculative_mtp") or {}).get("draft_cycles") or 0)
    got = payload["choices"][0]["message"]["content"].strip()
    return _Reply(text, got, mtp, cycles, started, ended)


def _run(client, jobs, *, automatic: bool = False) -> list[_Reply]:
    with ThreadPoolExecutor(len(jobs)) as pool:
        futures = [
            pool.submit(_copy, client, seed, mtp=mtp, delay=delay, automatic=automatic and mtp)
            for seed, mtp, delay in jobs
        ]
        replies = [future.result(120) for future in futures]
    assert [reply.got for reply in replies] == [reply.want for reply in replies]
    # The text is only evidence if both kinds of group really decoded.
    assert [reply.draft_cycles > 0 for reply in replies] == [reply.mtp for reply in replies]
    return replies


def _overlap(left: _Reply, right: _Reply) -> bool:
    return min(left.ended, right.ended) - max(left.started, right.started) > 0.3


@pytest.mark.parametrize("delay", [0.0, 0.5, 0.9])
@pytest.mark.parametrize("first,second", [
    ((False, False), (False, False)),
    ((False, False), (True,)),
    ((False, False), (True, True)),
    ((True,), (False, False)),
    ((True, True), (True, True)),
], ids=["plain+plain", "plain+one-mtp", "plain+mtp", "one-mtp+plain", "mtp+mtp"])
def test_a_second_group_does_not_change_the_first(client, first, second, delay) -> None:
    jobs = [(seed, mtp, 0.0) for seed, mtp in enumerate(first)]
    jobs += [(10 + seed, mtp, delay) for seed, mtp in enumerate(second)]
    replies = _run(client, jobs)
    assert all(_overlap(a, b) for a in replies[:len(first)] for b in replies[len(first):])


def test_automatic_speculation_beside_plain_requests(client) -> None:
    """The same mix when the server, not the request, chooses to speculate."""

    replies = _run(client, [(0, False, 0.0), (1, False, 0.0), (10, True, 0.7)], automatic=True)
    assert _overlap(replies[0], replies[2])


@pytest.fixture
def ran(monkeypatch) -> list[tuple[bool, tuple[int, ...]]]:
    """Every group the engine runs, in order: whether it drafts, and its rows.

    Requests that overlap at the client may still run one after another in the server.
    """

    from hipengine.generation.engine_loop import ResidentEngineLoop

    groups: list[tuple[bool, tuple[int, ...]]] = []
    run = ResidentEngineLoop._run_decode_group

    def record(loop, group):
        groups.append((group.drafts, tuple(group.work.request_ids)))
        return run(loop, group)

    monkeypatch.setattr(ResidentEngineLoop, "_run_decode_group", record)
    return groups


@pytest.mark.parametrize("rows", [2, 3, 4])
def test_automatic_requests_draft_together(client, ran, rows) -> None:
    _run(client, [(seed, True, 0.0) for seed in range(rows)], automatic=True)
    assert any(drafts and len(ids) == rows for drafts, ids in ran), ran


def test_neighbours_do_not_spoil_a_rows_drafts(client, ran) -> None:
    """The target rejects a bad draft, so wrong drafter input only shows in what is accepted."""

    topics = ("how tides work", "why bread rises", "how a bicycle stays upright", "what makes glaciers move")

    def accepted(jobs) -> list[int]:
        def ask(job) -> int:
            topic, mtp = job
            response = client.post("/v1/completions", json={
                "model": "m", "max_tokens": 48, "temperature": 0, "ignore_eos": True, "speculative_mtp": mtp,
                "prompt": f"Explain in plain words {topic}, step by step, with one example.\n\n",
            })
            assert response.status_code == 200, response.text
            report = response.json()["hipengine"].get("speculative_mtp") or {}
            assert (int(report.get("draft_cycles") or 0) > 0) == mtp, report
            return int(report.get("accepted_draft_tokens") or 0)

        ran.clear()
        with ThreadPoolExecutor(len(jobs)) as pool:
            return list(pool.map(ask, jobs))

    alone = [accepted([(topic, True)])[0] for topic in topics]
    assert min(alone) >= 8, "the prompts must be ones the drafter can help with"
    for drafting, plain in ((2, 0), (4, 0), (2, 2)):
        jobs = [(topic, index < drafting) for index, topic in enumerate(topics[:drafting + plain])]
        for got, best, (_topic, mtp) in zip(accepted(jobs), alone, jobs, strict=False):
            assert not mtp or got >= 0.7 * best, (jobs, got, best)
        # The rows start and finish at slightly different ticks; in between they must share cycles.
        cycles = [index for index, (drafts, _) in enumerate(ran) if drafts]
        shared = [index for index in cycles if len(ran[index][1]) == drafting]
        assert len(shared) > len(cycles) / 2, ran
        if plain:
            beside = [index for index in shared if ran[index + 1:index + 2]
                      and not ran[index + 1][0] and len(ran[index + 1][1]) == plain]
            assert len(beside) > len(cycles) / 2, ran


def test_a_long_prompt_does_not_break_the_groups_after_it(client, monkeypatch) -> None:
    """A long prompt in a group grows the shared slots, whose pages are then out of order."""

    from hipengine.runtime import gguf_packed_decode_graph as graph

    captured: list[str] = []
    build = graph.build_packed_decode_execution_manifest

    def record(**kwargs):
        captured.append(kwargs["metadata_prepare_path"])
        return build(**kwargs)

    monkeypatch.setattr(graph, "build_packed_decode_execution_manifest", record)

    def ask(text: str) -> int:
        return client.post("/v1/chat/completions", json={
            "model": "m", "max_tokens": 16, "temperature": 0, "reasoning_effort": "none",
            "speculative_mtp": False, "messages": [{"role": "user", "content": text}],
        }).status_code

    notes = "The harbor crew logs each crate, its weight and its berth. " * 130
    with ThreadPoolExecutor(4) as pool:
        texts = [notes + "Summarize the notes.", "List ten rivers.", "List ten birds.", "List ten trees."]
        assert list(pool.map(ask, texts)) == [200] * 4
    captured.clear()
    for group in ((False, False), (False,) * 4, (False, False, True, True)):
        _run(client, [(seed, mtp, 0.0) for seed, mtp in enumerate(group)])
    assert "device_positions_persistent_host_block_table" in captured, captured


def test_members_leave_and_others_take_their_slots(client) -> None:
    """Staggered arrivals keep changing both groups; the prompts repeat, so prefixes are reused."""

    replies = _run(client, [(i % 5, bool(i % 3 == 0), 0.6 * i) for i in range(10)])
    # Ten requests shared four slots, plain ones beside speculative ones.
    assert any(_overlap(a, b) for a in replies for b in replies if a.mtp and not b.mtp)
    assert max(sum(_overlap(a, b) for b in replies) for a in replies) > 4


def test_a_cancelled_request_leaves_its_slot_clean(client) -> None:
    def leave(seed: int, mtp: bool) -> tuple[str, float]:
        response = client.post("/v1/chat/completions", json={
            "model": "m", "max_tokens": 400, "temperature": 0, "stream": True,
            "messages": [{"role": "user", "content": f"Write a long story using: {_words(seed)}"}],
            "timeout_ms": 2000, "speculative_mtp": mtp,
        })
        return response.text, time.monotonic()

    with ThreadPoolExecutor(2) as pool:
        leaving = [pool.submit(leave, 30 + i, bool(i)) for i in range(2)]
        stay_a, stay_b, late_a, late_b = _run(
            client, [(1, False, 0.3), (2, True, 0.5), (3, False, 2.2), (4, True, 2.2)]
        )
        left = [future.result(60) for future in leaving]
    for text, _ in left:
        # Tokens arrived, so it held a slot when its deadline ended it.
        assert '"content":"' in text or '"reasoning_content":"' in text, text[-600:]
        assert "deadline_exceeded" in text, text[-600:]
    # Four slots, two still taken: the late pair can only run in the freed ones.
    assert _overlap(stay_a, stay_b) and _overlap(late_a, late_b)
    assert min(stay_a.ended, stay_b.ended) > max(ended for _, ended in left)
