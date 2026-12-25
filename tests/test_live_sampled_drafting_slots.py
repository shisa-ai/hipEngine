"""A lone drafted request on a server with several slots samples its tokens.

Drafting has one target graph that samples and one that takes the most likely token. This
kind of server used the second for sampled requests, so their text was greedy after the
first token.

Each server has its own test, and the smaller model gets a second one. The suite used to
forget, after each test, the kernels that a server registered while it started. Every
later server in the process then ran without its recorded graphs, and nothing said so.
"""
from __future__ import annotations

import ctypes
from pathlib import Path

import pytest

MODELS = (
    Path("/models/gguf/Qwen3.8-27B-Q4_K_M.gguf"),
    Path("/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"),
)
KERNELS: dict[Path, set] = {}  # What the first server of a model registered beyond the suite's baseline.
PROMPT = "Once upon a time, there was a lighthouse keeper who"


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


pytestmark = pytest.mark.skipif(
    not (_hip_available() and all(path.is_file() for path in MODELS)),
    reason="requires ROCm and both GGUF models")


@pytest.mark.parametrize("model", (*MODELS, MODELS[1]), ids=("dense", "moe", "moe again"))
def test_a_drafted_request_is_sampled(model, monkeypatch):
    from fastapi.testclient import TestClient

    from hipengine.kernels import registry
    from hipengine.runtime.gguf_native_spec_cycle import Qwen35GGUFNativeB2TargetGraph as Graph
    from hipengine.server import ServerConfig, create_app

    launches = []
    launch = Graph.launch

    def recorded(self, *args, **kwargs):
        launches.append(bool(self.sampled_accept))
        return launch(self, *args, **kwargs)

    monkeypatch.setattr(Graph, "launch", recorded)
    known = set(registry._KERNELS)
    config = ServerConfig(model=str(model), served_model_name="m", max_context_tokens=1024,
                          max_active_requests=4, startup_chat_smoke=False)
    with TestClient(create_app(config)) as client:
        def ask(prompt, tokens, draft, **options):
            response = client.post("/v1/completions", json={
                "model": "m", "prompt": prompt, "max_tokens": tokens, "ignore_eos": True,
                "speculative_mtp": draft, **options})
            assert response.status_code == 200, response.text
            return response.json()["choices"][0]["text"]

        for seed in range(3):
            # So hot that a sampled text cannot be the most likely one.
            options = {"temperature": 1.5, "seed": seed}
            launches.clear()
            drafted = ask(PROMPT, 24, True, **options)
            assert launches and all(launches), (model.name, launches)
            assert drafted == ask(PROMPT, 24, True, **options)
            first = ask(PROMPT, 1, True, **options)
            assert drafted.startswith(first)
            greedy = ask(PROMPT + first, 12, False, temperature=0)
            assert not drafted.startswith(first + greedy), (model.name, drafted)
    registered = set(registry._KERNELS) - known
    assert KERNELS.setdefault(model, registered) == registered, "a later server lacks kernels"
