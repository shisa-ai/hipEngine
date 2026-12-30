"""A sampled request reuses a cached prefix, and its seed picks the same tokens either way.

Each case runs a prompt and repeats it. Then another request, which shares only the cached
pages, runs from the cache and again with the cache emptied: it must not inherit the first
one's draws, penalty counts or way of picking tokens. The first prompt is longer than 512 tokens on purpose: the prefill picks its
attention route by the length of the whole prompt, so a prefix cached by a shorter prompt
rounds differently from the same tokens inside a longer one.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

MODEL = Path(os.environ.get("HIPENGINE_INT8_MTP_MODEL", "/models/gguf/Qwen3.8-27B-Q4_K_M.gguf"))


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


pytestmark = pytest.mark.skipif(
    not (_hip_available() and MODEL.is_file()), reason="requires ROCm and the dense 27B GGUF")

SAMPLED = {"temperature": 0.7, "seed": 3}
RESEEDED = {"temperature": 0.7, "seed": 5}
PLAIN = {"speculative_mtp": False}
# Who fills the cache, and who reuses it. Penalties count the whole prompt, cached or not.
KINDS = {
    "drafting": (SAMPLED, RESEEDED),
    "plain then drafting": (PLAIN, {"speculative_mtp": True}),
    "sampled plain then drafting": ({**SAMPLED, **PLAIN}, {**RESEEDED, "speculative_mtp": True}),
    "greedy, then sampled": (PLAIN, {**RESEEDED, **PLAIN, "repetition_penalty": 1.2}),
    "host sampler, then greedy": (
        {**SAMPLED, **PLAIN, "top_k": 100, "presence_penalty": 0.8, "frequency_penalty": 0.4},
        PLAIN),
}
NOTES = "The crew logs each crate before it is loaded onto the ship. " * 45


def test_a_seed_picks_the_same_tokens_from_a_cached_prefix(monkeypatch):
    from fastapi.testclient import TestClient

    from hipengine.generation.qwen35_gguf import Qwen35GGUFResidentModelRunner as Loop
    from hipengine.server import ServerConfig, create_app

    loops, rows, empty_cache = [], [], []
    barrier, release = Loop.loop_barrier, Loop._release_row_resources

    def observed_barrier(self, **counts):
        if empty_cache and not self._rows:
            self._prompts.clear()
            empty_cache.clear()
        return barrier(self, **counts)

    def observed_release(self, row, **kwargs):
        loops[:] = [self]
        rows.append((row, tuple(row.slot.generated_ids)))
        return release(self, row, **kwargs)

    monkeypatch.setattr(Loop, "loop_barrier", observed_barrier)
    monkeypatch.setattr(Loop, "_release_row_resources", observed_release)
    config = ServerConfig(model=str(MODEL), served_model_name="m", max_context_tokens=4096,
                          max_active_requests=4, startup_chat_smoke=False)
    with TestClient(create_app(config)) as client:
        def ask(messages, options, tokens):
            response = client.post("/v1/chat/completions", json={
                "model": "m", "max_tokens": tokens, "ignore_eos": True, "temperature": 0,
                "reasoning_effort": "none", "messages": messages, **options})
            assert response.status_code == 200, response.text
            return response.json()["usage"]["prompt_tokens_details"]["cached_tokens"]

        def run(messages, options, tokens=20):
            rows.clear()
            cached = ask(messages, options, tokens)
            while not rows or loops[0]._rows:  # the row is released after its response
                time.sleep(0.01)
            (row, tokens), = rows
            assert row.native_sampled == ("temperature" in options)
            return cached, tokens, tuple(row.mtp2_accepted_counts), row.mtp2_prompt_prime_rows, len(row.prompt_ids)

        def clear():
            empty_cache.append(True)
            run([{"role": "user", "content": "Hello"}], {}, 1)
            assert not empty_cache

        def checkpoint():
            # Even if the answers and accepted counts match, different K/V
            # can change a later draft length at a confidence threshold.
            (copy,) = [state.kept["drafter"] for state in loops[0]._prompts.states()
                       if "drafter" in state.kept and state.kept["drafter"].prefix_len == 512]
            return tuple(hashlib.sha256(part).hexdigest() for part in (*copy.rows, *copy.states, copy.hidden))

        for name, (options, others) in KINDS.items():
            first = [{"role": "user", "content": f"Log {name}. {NOTES}\nDescribe the harbour."}]
            other = [{"role": "user", "content": f"Log {name}. {NOTES}\nName three ships."},
                     {"role": "assistant", "content": "It is quiet and grey. " * 20},
                     {"role": "user", "content": "Now describe it at night, in the rain. " * 12}]
            plain_to_draft = name.endswith("plain then drafting")
            if plain_to_draft:
                clear()  # Leave exactly one cached conversation for the checkpoint comparison.
            miss, repeat = run(first, options), run(first, options)
            assert (miss[0], repeat[0]) == (0, 512), name
            branch = run(other, others)
            replay = checkpoint() if plain_to_draft else None
            clear()
            uncached = run(other, others)
            assert (branch[0], uncached[0]) == (512, 0), name
            assert repeat[1] == miss[1], name
            assert branch[1] == uncached[1], name
            if name == "drafting":
                assert repeat[2] == miss[2] and sum(repeat[2]) > 0
            if name.endswith("drafting"):
                # A restored drafter that lost its place would still give the right text.
                assert branch[2] == uncached[2] and sum(branch[2]) > 0
                if plain_to_draft:
                    assert not miss[2] and not repeat[2]
                    # The target skipped the prefix. NextN still read every row,
                    # then left a real checkpoint for the next matching request.
                    assert branch[3] == branch[4]
                    assert not miss[3] and not repeat[3]
                    # Prime the same prefix directly with the original split.
                    clear()
                    cold = run(first, {**options, "speculative_mtp": True})
                    assert cold[0] == 0 and cold[3] == cold[4]
                    assert checkpoint() == replay, name

        # Requests that arrive together wait for one of them to reach the shared boundary.
        together = [[{"role": "user", "content": f"Shift. {NOTES}\nQuestion {n}: what is item {n}?"}]
                    for n in range(4)]
        with ThreadPoolExecutor(4) as pool:
            cached = list(pool.map(lambda text: ask(text, {**SAMPLED, **PLAIN}, 8), together))
        # The first two may start before the others have arrived.
        assert cached.count(512) >= 2, cached
