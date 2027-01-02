"""A request that drafts keeps its drafts, and its text, when its prefix comes from the cache.

Each prompt runs twice, first uncached. A drafter restored to the wrong place would still
give the right text, so the accepted drafts of every step are compared too. One prompt
leaves a single token behind the cached pages, which is the smallest suffix there is.
"""
from __future__ import annotations

import ctypes
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

DENSE = Path(os.environ.get("HIPENGINE_INT8_MTP_MODEL", "/models/gguf/Qwen3.8-27B-Q4_K_M.gguf"))
MOE = Path(os.environ.get(
    "HIPENGINE_QWEN35_MOE_GGUF", "/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"))


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


pytestmark = pytest.mark.skipif(not _hip_available(), reason="requires ROCm")
KINDS = {"greedy": {"temperature": 0}, "sampled": {"temperature": 0.7, "seed": 3}}


@pytest.mark.parametrize("model", (DENSE, MOE), ids=("dense", "moe"))
def test_a_cached_prefix_keeps_the_drafts(model, monkeypatch):
    if not model.is_file():
        pytest.skip(f"requires {model.name}")
    from fastapi.testclient import TestClient

    from hipengine.generation.qwen35_gguf import Qwen35GGUFResidentModelRunner as Loop
    from hipengine.server import ServerConfig, create_app

    loops, rows = [], []
    release = Loop._release_row_resources

    def observed_release(self, row, **kwargs):
        loops[:] = [self]
        rows.append((tuple(row.slot.generated_ids), tuple(row.mtp2_accepted_counts),
                     row.mtp2_prompt_fallback_reason, tuple(row.prompt_ids)))
        return release(self, row, **kwargs)

    monkeypatch.setattr(Loop, "_release_row_resources", observed_release)
    config = ServerConfig(model=str(model), served_model_name="m", max_context_tokens=4096,
                          max_active_requests=4, startup_chat_smoke=False)
    with TestClient(create_app(config)) as client:
        def post(text, options, tokens):
            response = client.post("/v1/chat/completions", json={
                "model": "m", "max_tokens": tokens, "ignore_eos": True, "reasoning_effort": "none",
                "messages": [{"role": "user", "content": text}], **options})
            assert response.status_code == 200, response.text
            usage = response.json()["usage"]
            return usage["prompt_tokens"], usage["prompt_tokens_details"]["cached_tokens"]

        def settled(count):
            while len(rows) < count or loops[0]._rows:  # a row outlives its response
                time.sleep(0.01)
            return list(rows)

        def run(text, options, tokens=24):
            rows.clear()
            length, cached = post(text, {**options, "speculative_mtp": True}, tokens)
            return length, cached, settled(1)[0]

        def prompt(name, length):
            """A prompt of exactly ``length`` tokens; the padding is one token a word."""
            pad = 0
            for _ in range(6):
                text = f"1 {name}. Describe the harbour." + " a" * pad
                rows.clear()
                have, _cached = post(text, {"temperature": 0, "speculative_mtp": False}, 1)
                settled(1)
                if have == length:
                    return text
                pad += length - have
            raise AssertionError(f"no prompt of {length} tokens")

        for name, options in KINDS.items():
            for length in (513, 556):
                # Measuring its length cached it, so run a twin with another first digit.
                text = "2" + prompt(f"{name} {length}", length)[1:]
                miss, hit = run(text, options), run(text, options)
                # Recurrent snapshots skip the final eight header tokens. A
                # 513-token prompt stores 256, but can *read* a longer match.
                stored = 256 if length == 513 else 512
                assert (miss[:2], hit[:2]) == ((length, 0), (length, stored)), (name, length)
                assert hit[2] == miss[2], (name, length)
                assert sum(hit[2][1]) > 0 and hit[2][2] is None, (name, length)
                if length == 513:
                    # Extend the exact rendered IDs, not the user text: the
                    # chat template rewrites the tail when the text changes.
                    rows.clear()
                    response = client.post("/v1/completions", json={
                        "model": "m", "prompt": list(miss[2][3]) + [9707] * 16,
                        "max_tokens": 8, "ignore_eos": True, "speculative_mtp": True, **options})
                    assert response.status_code == 200, response.text
                    assert settled(1)[0][3][:512] == miss[2][3][:512]
                    one_left = run(text, options)
                    assert one_left[:2] == (513, 512), name
                    # One row goes through the kernels of a decode step, which round the sums of a long prompt in
                    # another order, so a close draft may fall the other way. Drafts from a wrong place would all miss.
                    assert (one_left[2][0], one_left[2][2]) == (miss[2][0], None), name
                    assert sum(one_left[2][1]) >= 0.7 * sum(miss[2][1]), (name, one_left[2][1], miss[2][1])

        rows.clear()
        with ThreadPoolExecutor(2) as pool:
            together = list(pool.map(
                lambda tail: post(text + tail, {"temperature": 0, "speculative_mtp": True}, 24),
                (" Be brief.", " Use a list. Give five items.")))
        assert [cached for _length, cached in together] == [512, 512]
        assert all(sum(accepted) > 0 and reason is None for _ids, accepted, reason, _prompt in settled(2))
