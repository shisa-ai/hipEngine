"""A mixture-of-experts server with one slot drafts for greedy and sampled requests alike.

One slot uses its own drafting adapter; every other live test starts more slots. A
sampled prompt reaches that adapter through a different prefill than a greedy one.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import pytest

MODEL = Path(os.environ.get(
    "HIPENGINE_QWEN35_MOE_GGUF", "/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"))


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


pytestmark = pytest.mark.skipif(
    not (_hip_available() and MODEL.is_file()), reason="requires ROCm and the MoE GGUF")


def _diagnostics(value):
    if isinstance(value, dict):
        if "requested_budget" in value and "recoverable_failures" in value:
            return value
        value = list(value.values())
    if isinstance(value, list):
        return next((found for item in value if (found := _diagnostics(item))), None)
    return None


def test_one_slot_drafts_for_every_kind_of_request():
    from fastapi.testclient import TestClient

    from hipengine.server import ServerConfig, create_app

    config = ServerConfig(model=str(MODEL), served_model_name="m", max_context_tokens=2048,
                          max_active_requests=1, startup_chat_smoke=False)
    with TestClient(create_app(config)) as client:
        def ask(prompt, options, draft):
            response = client.post("/v1/chat/completions", json={
                "model": "m", "max_tokens": 32, "ignore_eos": True, "reasoning_effort": "none",
                "speculative_mtp": draft, "messages": [{"role": "user", "content": prompt}],
                **options})
            assert response.status_code == 200, response.text
            body = response.json()
            return body["choices"][0]["message"]["content"], _diagnostics(body)

        for prompt, options in (
            ("Explain how tides work.", {"temperature": 0}),
            ("Describe a harbour at night.", {"temperature": 0.7, "seed": 5}),
            ("Give a recipe for lentil soup.", {"temperature": 0.7, "seed": 5, "top_p": 0.9}),
        ):
            _text, drafted = ask(prompt, options, True)
            assert drafted["cycles"] > 0 and drafted["recoverable_failures"] == 0
            ask(prompt, options, False)
