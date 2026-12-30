"""Ternary NemoChonk GGUFs through ``LLM`` and the HTTP server."""
from contextlib import closing

import numpy as np
import pytest

from hipengine import LLM, SamplingParams
from hipengine.llm import _candidate_budget_owner
from tests._nemochonk_gguf_tiny import write_tiny_mtp_gguf, write_tiny_nemochonk_gguf, write_tiny_vision_gguf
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


@pytest.fixture(scope="module")
def drafting_model(tmp_path_factory):
    folder = write_tiny_nemochonk_gguf(tmp_path_factory.mktemp("nemochonk") / "model")
    write_tiny_mtp_gguf(folder.parent / "tiny-MTP" / "head.gguf")
    return folder


def test_drafting_keeps_the_answer(drafting_model):
    prompts = ["hello there", "a longer prompt, 12345 " * 8]
    with closing(LLM(str(drafting_model))) as llm:
        runs = [llm.generate_detailed(prompts, SamplingParams(temperature=0, max_tokens=24, ignore_eos=True,
                                                              speculative_mtp=mtp)) for mtp in (False, True)]
    assert [o.generated_token_ids for o in runs[0]] == [o.generated_token_ids for o in runs[1]]
    assert all(o.telemetry.diagnostics["specdec2_mtp2"]["generated_draft_tokens"] > 0 for o in runs[1])


@pytest.mark.parametrize("packed_prompt", [False, True])
def test_ternary_automatic_drafts_resume_with_four_occupied_slots(drafting_model, packed_prompt):
    """A fifth request pauses the others. As they finish, the survivors get deeper checks again."""
    from dataclasses import replace

    from hipengine.generation import GenerationRequest

    lengths = (4, 10, 16, 24, 24)
    with closing(LLM(str(drafting_model), max_active_requests=5, max_sequence_length=1024, prefix_cache="off")) as llm:
        service = llm._get_text_generator()
        requests = [
            GenerationRequest(prompts=(f"row {i}" if packed_prompt else (20 + i,),), max_tokens=count,
                              temperature=0, top_p=1, ignore_eos=True)
            for i, count in enumerate(lengths)
        ]
        # Packing five text prompts uses different projections than reading one at a time.
        plain = [handle.result(timeout=30) for handle in service.submit_children(requests)]
        if not packed_prompt:
            for request, expected in zip(requests, plain, strict=True):
                assert service.submit_child(request).result(timeout=30).generated_token_ids == expected.generated_token_ids
        handles = service.submit_speculative_children([replace(r, speculative_mtp_automatic=True) for r in requests])
        outputs = [handle.result(timeout=30) for handle in handles]
        assert [o.generated_token_ids for o in outputs] == [o.generated_token_ids for o in plain]
        assert "specdec2_mtp2" not in outputs[0].telemetry.diagnostics
        for output in outputs[1:3]:
            stats = output.telemetry.diagnostics["specdec2_mtp2"]
            assert 0 < stats["mtp_output_tokens"] < len(output.generated_token_ids) - 1
            assert set(stats["selected_depth_histogram"]) == {"1"}
        for output in outputs[3:]:
            stats = output.telemetry.diagnostics["specdec2_mtp2"]
            assert {"1", "3"} <= set(stats["selected_depth_histogram"])
        runner = _candidate_budget_owner(service)._resident_model_runner
        assert not runner.active_request_ids and not runner._mtp_runner.kv_store.used_pages


def test_explicit_drafting_uses_the_configured_slots_over_http(drafting_model):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from hipengine.server import ServerConfig, create_app

    app = create_app(ServerConfig(model=str(drafting_model), served_model_name="tiny", max_context_tokens=1024,
                                  max_active_requests=6, prefix_cache="off"))
    body = dict(model="tiny", prompt=[f"row {i}" for i in range(6)], temperature=0, max_tokens=8, ignore_eos=True)
    with TestClient(app) as client:
        for mode in (False, None, True):
            params = {} if mode is None else {"speculative_mtp": mode}
            response = client.post("/v1/completions", json=body | params)
            assert response.status_code == 200, response.text
            result = response.json()
            texts = [choice["text"] for choice in result["choices"]]
            if mode is False:
                plain = texts
            assert texts == plain and len(texts) == 6
            summary = result["hipengine"]["speculative_mtp"]
            if mode:
                assert summary["used"] and summary["output_accounting"]["reconciled"]
                assert set(summary["selected_depth_histogram"]) == {"1"}
            else:
                assert not summary["used"] and summary["effective_route"] == "default"
        overflow = client.post("/v1/completions", json=body | {"prompt": body["prompt"] + ["extra"],
                                                               "speculative_mtp": True})
        assert overflow.status_code == 429
        assert overflow.json()["error"]["hipengine"]["routing"]["admission"]["capacity_units"] == 6


@pytest.mark.parametrize("stream", [False, True])
def test_logprobs_report_plain_decoding_with_draft_head(drafting_model, stream):
    import json
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from hipengine.server import ServerConfig, create_app

    app = create_app(ServerConfig(model=str(drafting_model), served_model_name="tiny", max_context_tokens=1024))
    body = dict(model="tiny", prompt="hello", temperature=0, max_tokens=8, ignore_eos=True)
    with TestClient(app) as client:
        plain = body | {"logprobs": 2, "stream": stream}
        if stream:
            plain["stream_options"] = {"include_usage": True, "include_hipengine": True}
        response = client.post("/v1/completions", json=plain)
        assert response.status_code == 200, response.text
        if stream:
            chunks = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")]
            choices = [choice for chunk in chunks for choice in chunk.get("choices", ())]
            extra, = [choice["hipengine"] for choice in choices if choice.get("finish_reason")]
        else:
            choices, extra = response.json()["choices"], response.json()["hipengine"]
        assert sum(len(c["logprobs"]["tokens"]) for c in choices if c.get("logprobs")) == 8
        shape, summary = extra["generation_shape"], extra["speculative_mtp"]
        assert shape["route"] == shape["route_decision"]["selected_route"] == summary["effective_route"] == "default"
        assert not summary["used"] and summary["draft_cycles"] == 0
        refused = client.post("/v1/completions", json=body | {"logprobs": 2, "speculative_mtp": True})
        assert refused.status_code == 400 and "logprobs" in refused.json()["error"]["message"]
        actual = client.post("/v1/completions", json=body | {"speculative_mtp": True})
        summary = actual.json()["hipengine"]["speculative_mtp"]
        assert summary["effective_route"] == "speculative_mtp" and summary["used"] and summary["draft_cycles"] > 0


def test_a_draft_head_in_the_model_folder_is_used(tmp_path):
    folder = write_tiny_nemochonk_gguf(tmp_path / "model")
    write_tiny_mtp_gguf(folder / "a-head.gguf")
    with closing(LLM(str(folder))) as llm:
        output, = llm.generate_detailed(["hi"], SamplingParams(temperature=0, max_tokens=4, ignore_eos=True,
                                                               speculative_mtp=True))
    assert output.telemetry.diagnostics["specdec2_mtp2"]["cycles"] > 0


def test_drafting_without_a_draft_head_is_refused(model):
    with closing(LLM(str(model))) as llm, pytest.raises((LookupError, NotImplementedError)):
        llm.generate(["x"], SamplingParams(max_tokens=2, speculative_mtp=True))


def test_served_drafting_keeps_the_answer(drafting_model):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from hipengine.server import ServerConfig, create_app

    app = create_app(ServerConfig(model=str(drafting_model), served_model_name="tiny", max_context_tokens=1024))
    body = {"model": "tiny", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 20, "temperature": 0,
            "ignore_eos": True}
    with TestClient(app) as client:
        replies = [client.post("/v1/chat/completions", json=body | {"speculative_mtp": mtp}) for mtp in (False, True)]
    assert [r.status_code for r in replies] == [200, 200], replies[1].text
    plain, drafted = (r.json() for r in replies)
    assert plain["choices"][0]["message"] == drafted["choices"][0]["message"]
    assert "specdec2_mtp2" in str(drafted)


@pytest.mark.parametrize("named", [False, True])
def test_served_images_change_the_answer(tmp_path, named):
    pytest.importorskip("fastapi")
    import base64
    import io

    from fastapi.testclient import TestClient
    from PIL import Image

    from hipengine.server import ServerConfig, create_app

    folder = write_tiny_nemochonk_gguf(tmp_path / "model")
    tower = write_tiny_vision_gguf(tmp_path / ("elsewhere/a.gguf" if named else "model/mmproj.gguf"))
    write_tiny_mtp_gguf(tmp_path / "tiny-MTP" / "head.gguf")
    app = create_app(ServerConfig(model=str(folder), served_model_name="tiny", max_context_tokens=1024,
                                  vision_model=str(tower) if named else None))

    def ask(client, color, **options):
        buffer = io.BytesIO()
        Image.new("RGB", (16, 12), color).save(buffer, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
        content = [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "hi"}]
        reply = client.post("/v1/chat/completions", json={
            "model": "tiny", "messages": [{"role": "user", "content": content}], "max_tokens": 12, "temperature": 0,
            "ignore_eos": True, **options})
        assert reply.status_code == 200, reply.text
        return reply.json()

    def logprobs(client, color):
        return [item["logprob"] for item in ask(client, color, logprobs=True)["choices"][0]["logprobs"]["content"]]

    with TestClient(app) as client:
        red, blue, again = (logprobs(client, color) for color in ("red", "blue", "red"))
        plain, drafted = (ask(client, "red", speculative_mtp=mtp) for mtp in (False, True))
    assert red == again and red != blue
    assert plain["choices"][0]["message"] == drafted["choices"][0]["message"] and "specdec2_mtp2" in str(drafted)


def test_images_with_drafts_through_the_library(tmp_path):
    folder = write_tiny_nemochonk_gguf(tmp_path / "model")
    write_tiny_vision_gguf(folder / "mmproj.gguf")
    write_tiny_mtp_gguf(folder / "head.gguf")
    image = np.random.default_rng(0).integers(0, 256, (16, 16, 3), dtype=np.uint8)
    with closing(LLM(str(folder))) as llm:
        plain, drafted = (llm.generate_multimodal_detailed("what is it?", image, SamplingParams(
            temperature=0, max_tokens=12, ignore_eos=True, speculative_mtp=mtp)) for mtp in (False, True))
        expected = llm.count_multimodal_tokens("what is it?", image)
        assert expected and plain.prompt_tokens == drafted.prompt_tokens == expected
        assert _candidate_budget_owner(llm._get_text_generator())._runner is None  # The engine's one is enough.
    assert plain.generated_token_ids == drafted.generated_token_ids and "specdec2_mtp2" in drafted.telemetry.diagnostics
