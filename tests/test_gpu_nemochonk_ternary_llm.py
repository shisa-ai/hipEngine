"""Ternary NemoChonk GGUFs through ``LLM`` and the HTTP server."""
from contextlib import closing

import pytest

from hipengine import LLM, SamplingParams
from tests._nemochonk_gguf_tiny import write_tiny_nemochonk_gguf
from tests._rocm_guard import hip_runtime_available

pytestmark = pytest.mark.skipif(not hip_runtime_available(), reason="HIP runtime unavailable")


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    return write_tiny_nemochonk_gguf(tmp_path_factory.mktemp("nemochonk") / "model")


def test_folder_and_first_shard_generate_the_same(model):
    params = SamplingParams(temperature=0, max_tokens=12, ignore_eos=True)
    prompts, seen = ["hello there", "a longer prompt, 12345 " * 8], []
    for path in (model, sorted(model.glob("*.gguf"))[0]):
        with closing(LLM(str(path))) as llm:
            runs = [[o.generated_token_ids for o in llm.generate_detailed(prompts, params)] for _ in range(2)]
            assert llm.resolved_quant == "gguf_ternary"
        assert runs[0] == runs[1] and all(len(ids) == 12 for ids in runs[0])
        seen.append(runs[0])
    assert seen[0] == seen[1]


def test_strict_profile_is_refused(model):
    with pytest.raises(LookupError, match="no strict execution-profile plan"):
        with closing(LLM(str(model), execution_profile="strict")) as llm:
            llm.generate(["x"], SamplingParams(max_tokens=1))


def test_chat_over_http(model):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from hipengine.server import ServerConfig, create_app

    app = create_app(ServerConfig(model=str(model), served_model_name="tiny", max_context_tokens=1024))
    body = {"model": "tiny", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 6, "temperature": 0,
            "ignore_eos": True}
    with TestClient(app) as client:
        replies = [client.post("/v1/chat/completions", json=body | extra)
                   for extra in ({}, {}, {"reasoning_effort": "low"})]
    assert [r.status_code for r in replies] == [200] * 3, replies[0].text
    usage = [r.json()["usage"] for r in replies]
    assert usage[0]["completion_tokens"] == 6
    assert replies[0].json()["choices"] == replies[1].json()["choices"]
    assert usage[2]["prompt_tokens"] == usage[0]["prompt_tokens"] - 1  # "low" is a byte shorter than "high"
