"""Clients that leave while memory is short: nothing stays reserved, and later answers are what they were before.

Every allocation that may drop stored prompts fails once before it is tried, and there is room for few of them. Ordinary
and drafting requests with common beginnings run side by side, and many end early: in their prompt, or in their answer.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
from pathlib import Path
import random
import socket
from threading import Thread
import time

import pytest

from tests._long_text import long_text
from tests.test_live_prompt_routes import MODELS, _hip_available

pytestmark = pytest.mark.skipif(not _hip_available(), reason="requires ROCm")


@contextmanager
def running(app):
    """The server behind a real socket, because a client in the same process cannot leave."""
    import uvicorn

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        thread = Thread(target=server.run, kwargs={"sockets": [sock]})
        thread.start()
        try:
            while not server.started:
                time.sleep(0.05)
            yield f"http://127.0.0.1:{sock.getsockname()[1]}"
        finally:
            server.should_exit = True
            thread.join()


@pytest.mark.parametrize("name", MODELS)
def test_clients_that_leave_while_memory_is_short(name, monkeypatch):
    model = MODELS[name]
    if not Path(model).exists():
        pytest.skip(f"requires {Path(model).name}")
    import httpx

    from hipengine import LLM
    from hipengine.kvcache.prompt_reuse import PromptReuse
    from hipengine.server.api import create_app
    from hipengine.server.config import ServerConfig

    stores, short, begin, with_room = [], [], PromptReuse.__init__, PromptReuse.with_room

    def seen(self, *args, **how):
        begin(self, *args, **how)
        stores.append(self)

    def scarce(self, make):
        fails = [MemoryError("out of memory, for the test")] if short else []

        def attempt():
            if fails and len(self):
                raise fails.pop()
            return make()

        return with_room(self, attempt)

    monkeypatch.setattr(PromptReuse, "__init__", seen)
    monkeypatch.setattr(PromptReuse, "with_room", scarce)
    words = long_text().split()
    # Three unrelated beginnings for two places, each with several related continuations.
    starts = ["Read these notes.\n\n" + " ".join(words[at:at + 700]) for at in (0, 700, 1200)]
    prompts = [start + tail for start in starts for tail in (
        "", "\n\nWhat are they about? They are about", "\n\n" + " ".join(words[1400:1700]), "\n\n" + " ".join(words[1500:1900]))]

    def body(prompt, drafts, tokens):
        return {"model": "m", "prompt": prompt, "max_tokens": tokens, "temperature": 0, "ignore_eos": True, "speculative_mtp": drafts}

    def alone(client):
        """Each prompt cold, and each again."""
        for store in stores:
            store.clear()
        answers = []
        for drafts in (False, True):
            for prompt in prompts[:3] * 2:
                answer = client.post("/v1/completions", json=body(prompt, drafts, 12)).raise_for_status().json()
                answers.append((answer["choices"][0]["text"], answer["usage"]["prompt_tokens_details"]["cached_tokens"]))
        return answers

    def visit(client, number):
        """What a client meant to do, and what it did. Only one that means to leave in its prompt may run out of time."""
        pick = random.Random(number)
        ask = body(pick.choice(prompts), pick.random() < 0.5, 24) | {"stream": True}
        meant, enough = pick.choice(("stays", "in its prompt", "in its answer")), pick.randrange(1, 7)
        texts, reasons = 0, []
        try:
            with client.stream("POST", "/v1/completions", json=ask,
                               timeout=httpx.Timeout(300, read=pick.uniform(0.1, 1) if meant == "in its prompt" else 300)) as answer:
                assert answer.status_code == 200, answer.read()
                for line in answer.iter_lines():
                    if line == "data: [DONE]":
                        assert reasons == ["length"] and texts, (number, meant, texts, reasons)
                        return meant, "stays"
                    if line.startswith("data: "):
                        event = json.loads(line[6:])
                        assert "error" not in event, line
                        texts += any(choice.get("text") for choice in event["choices"])
                        reasons += [choice["finish_reason"] for choice in event["choices"] if choice.get("finish_reason")]
                    if meant == "in its answer" and texts >= enough:
                        return meant, meant
        except httpx.ReadTimeout:
            if meant != "in its prompt":
                raise
            return meant, "in its answer" if texts else "in its prompt"
        raise AssertionError(f"client {number}, which {meant}, got an answer without an end: {texts} texts, {reasons}")

    llm = LLM(model, max_sequence_length=8192)
    config = ServerConfig(model=model, served_model_name="m", max_context_tokens=8192)
    with running(create_app(config, llm=llm)) as url, httpx.Client(base_url=url, timeout=300) as client:
        before = alone(client)
        used = [store for store in stores if len(store)]
        assert used and any(cached for _, cached in before)
        limits = {store: (store._limit, store.most, max(entry.nbytes for entry in store._store.held())) for store in used}

        def gone():
            """How many prompts gave way. A model can move them to the host first."""
            return sum(store.counts["evictions"] + store.counts.get("host_moves", 0) for store in used)

        # All three must be cacheable, independent of which streaming clients leave early.
        for start in starts:
            client.post("/v1/completions", json=body(start, False, 2)).raise_for_status()
        assert any(len(store.states()) >= 3 for store in used), [store.counts for store in used]
        gave_way = gone()
        short.append(True)
        for store, (limit, _, largest) in limits.items():
            store._limit, store._sized, store.most = 2 * largest or limit, 0, 2  # Rows in a pool of pages have no bytes here.
        with ThreadPoolExecutor(6) as clients:
            ended = list(clients.map(lambda number: visit(client, number), range(48)))
        assert {"stays", "in its prompt", "in its answer"} == {did for _, did in ended}, ended
        assert all(did == "stays" for meant, did in ended if meant == "stays"), ended
        client.post("/v1/completions", json=body("One more.", False, 2)).raise_for_status()  # After those that left.
        assert gone() > gave_way and all(len(store.states()) <= 2 for store in used), [len(store.states()) for store in used]
        short.clear()
        for store, (limit, most, _) in limits.items():
            store._limit, store._sized, store.most = limit, 0, most
        for store in stores:
            assert not store._reading and not [entry for entry in store._store.held() if entry.leases]
            assert store.nbytes == sum(entry.nbytes for entry in store._store.held())
        assert alone(client) == before
        for store in stores:
            store.clear()
            assert not store.nbytes and not store._store.held()
