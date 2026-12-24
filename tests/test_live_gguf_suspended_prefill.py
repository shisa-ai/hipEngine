"""A long INT8 prompt is prefilled in segments while two other requests decode."""

import ctypes
import inspect
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

_MODEL = Path(os.environ.get("HIPENGINE_INT8_MTP_MODEL", "/models/gguf/Qwen3.8-27B-Q4_K_M.gguf"))


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
        return True
    except OSError:
        return False


pytestmark = pytest.mark.skipif(
    not _hip_available() or not _MODEL.is_file(), reason="HIP or dense GGUF model unavailable",
)


def test_a_suspended_prefill_and_a_decoding_pair_leave_each_other_alone(monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from hipengine.runtime import qwen35_gguf_runner as runner
    from hipengine.server import ServerConfig, create_app

    # gfx1100 takes this route by default. gfx1151 can prefill INT8 directly and has a
    # recorded INT8 quality failure for this file; the test compares INT8 with itself.
    monkeypatch.setenv("HIPENGINE_GGUF_INT8_KV_ALLOW_UNVERIFIED_LONG", "1")
    plan_name, plan = next(
        (name, value) for name, value in vars(runner).items()
        if inspect.isfunction(value) and "direct_int8_prefill" in inspect.signature(value).parameters
        and "LifetimePlan" in str(inspect.signature(value).return_annotation)
    )
    monkeypatch.setattr(
        runner, plan_name, lambda *a, **k: plan(*a, **{**k, "direct_int8_prefill": False}))

    events: list[str] = []
    restore = runner._GGUFResumablePrefillScratch.restore
    step = runner.Qwen35GGUFResidentSession.step_batch_native

    def resumed(self, **kwargs):
        events.append("resume")
        return restore(self, **kwargs)

    def stepped(self, *args, **kwargs):
        events.append("decode")
        return step(self, *args, **kwargs)

    monkeypatch.setattr(runner._GGUFResumablePrefillScratch, "restore", resumed)
    monkeypatch.setattr(runner.Qwen35GGUFResidentSession, "step_batch_native", stepped)

    config = ServerConfig(
        model=str(_MODEL), served_model_name="m", max_context_tokens=12288, max_active_requests=4,
        startup_chat_smoke=False, kv_storage="int8_per_token_head", kv_scale_dtype="fp32",
        prefix_cache="off",
    )
    notes = "The harbor crew logs each crate, its weight and its berth. " * 330
    with TestClient(create_app(config)) as client:
        def ask(text: str, tokens: int) -> str:
            response = client.post("/v1/chat/completions", json={
                "model": "m", "max_tokens": tokens, "temperature": 0, "speculative_mtp": False,
                "reasoning_effort": "none", "messages": [{"role": "user", "content": text}],
            })
            assert response.status_code == 200, response.text
            return response.json()["choices"][0]["message"]["content"]

        def pair() -> list[str]:
            with ThreadPoolExecutor(2) as pool:
                return list(pool.map(
                    lambda text: ask(text, 96), ("Tell a story about a lake.", "Explain how tides work.")))

        question = notes + "Summarize the notes in one line."
        alone, long_alone = pair(), ask(question, 12)
        events.clear()
        together: list[str] = []
        decoding = threading.Thread(target=lambda: together.extend(pair()))
        decoding.start()
        deadline = time.monotonic() + 30
        while events.count("decode") < 4 and time.monotonic() < deadline:
            time.sleep(0.01)
        long_beside = ask(question, 12)
        decoding.join()

    interleaved = sum(a == "resume" and b == "decode" for a, b in zip(events, events[1:]))
    assert interleaved >= 2, events
    assert together == alone
    assert long_beside == long_alone
