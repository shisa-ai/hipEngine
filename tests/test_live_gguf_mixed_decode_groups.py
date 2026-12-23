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
    return " ".join(random.Random(seed).sample(_WORDS, 24))


def _copy(client, seed: int, *, mtp: bool, delay: float = 0.0) -> tuple[int, str, str]:
    time.sleep(delay)
    text = _words(seed)
    body = {
        "model": "m", "max_tokens": 90, "temperature": 0, "reasoning_effort": "none",
        "messages": [{"role": "user", "content": f"Repeat these words exactly, nothing else: {text}"}],
    }
    if not mtp:
        body["speculative_mtp"] = False
    response = client.post("/v1/chat/completions", json=body)
    if response.status_code != 200:
        return seed, text, response.text
    return seed, text, response.json()["choices"][0]["message"]["content"].strip()


def _run(client, jobs) -> None:
    with ThreadPoolExecutor(len(jobs)) as pool:
        futures = [pool.submit(_copy, client, seed, mtp=mtp, delay=delay) for seed, mtp, delay in jobs]
        results = [future.result(120) for future in futures]
    assert [got for _, _, got in results] == [want for _, want, _ in results]


@pytest.mark.parametrize("delay", [0.0, 0.7, 1.5])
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
    _run(client, jobs)


def test_members_leave_and_others_take_their_slots(client) -> None:
    """Staggered arrivals keep changing both groups; the prompts repeat, so prefixes are reused."""

    _run(client, [(i % 5, bool(i % 3 == 0), 0.6 * i) for i in range(10)])


def test_a_cancelled_request_leaves_its_slot_clean(client) -> None:
    def leave(seed: int, mtp: bool) -> None:
        body = {
            "model": "m", "max_tokens": 200, "temperature": 0, "stream": True,
            "messages": [{"role": "user", "content": f"Write a long story using: {_words(seed)}"}],
            "timeout_ms": 2500,
        }
        if not mtp:
            body["speculative_mtp"] = False
        client.post("/v1/chat/completions", json=body)

    with ThreadPoolExecutor(2) as pool:
        ending = [pool.submit(leave, 30 + i, bool(i)) for i in range(2)]
        _run(client, [(1, False, 0.3), (2, True, 0.5), (3, False, 3.2), (4, True, 3.2)])
        for future in ending:
            future.result(60)
