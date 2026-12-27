"""Every route of a model reuses the same tokens of the same prompts, and says so.

Direct calls and the server, streaming or not, as completion and as chat, with drafts and without. An ordinary request
goes on from what a drafting one stored, and the other way round. The store is emptied before each route.

The strict profile also gives the same completion on every route. In production a drafting request may read its prompt
with other kernels than an ordinary one, and in a chat it takes the limit on thinking as a hint. There the texts are
compared among requests of one kind.
"""
from __future__ import annotations

import ctypes
import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "nemochonk": os.environ.get("HIPENGINE_NEMOCHONK_MODEL", "/models/NemoChonk-Nano-95B-A7B-Preview"),
    "qwen-moe": os.environ.get("HIPENGINE_QWEN35_MOE_GGUF", "/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"),
    "qwen-dense": os.environ.get("HIPENGINE_INT8_MTP_MODEL", "/models/gguf/Qwen3.8-27B-Q4_K_M.gguf"),
    "qwen4": os.environ.get("HIPENGINE_QWEN4EXP_MODEL", "/models/gguf/unsloth-Qwen4-35B-A3B-UD-Q4_K_XL/UD-Q4_K_XL"),
}


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


pytestmark = pytest.mark.skipif(not _hip_available(), reason="requires ROCm")


@pytest.mark.parametrize("name, profile", [(name, None) for name in MODELS] + [("qwen-moe", "strict"), ("qwen-dense", "strict")])
def test_all_routes_reuse_the_same(name, profile, monkeypatch):
    model = MODELS[name]
    if not Path(model).exists():
        pytest.skip(f"requires {Path(model).name}")
    from fastapi.testclient import TestClient

    from hipengine import LLM, SamplingParams
    from hipengine.kvcache.prompt_reuse import PromptReuse
    from hipengine.server.api import create_app
    from hipengine.server.config import ServerConfig

    stores, begin = [], PromptReuse.__init__

    def seen(self, *args, **how):
        begin(self, *args, **how)
        stores.append(self)

    monkeypatch.setattr(PromptReuse, "__init__", seen)
    words = (ROOT / "docs/ARCHITECTURE.md").read_text().split()
    first = "Read these notes.\n\n" + " ".join(words[:900])
    # The last one leaves the first one in its middle. Not every model keeps a state there the first time.
    turns = (first, first + "\n\nWhat are they about? They are about", first + "\n\n" + " ".join(words[900:1300]),
             "Read these notes.\n\n" + " ".join(words[:850] + words[1300:1500]))
    greedy = SamplingParams(max_tokens=12, temperature=0, ignore_eos=True)

    def direct(prompt):
        (output,) = llm.generate_detailed([prompt], greedy)
        return output.text, output.telemetry.diagnostics["prefix_cache"]["reused_tokens"]

    def direct_stream(prompt):
        chunks = list(llm.stream_detailed(prompt, greedy))
        return "".join(chunk.text for chunk in chunks), chunks[-1].telemetry.diagnostics["prefix_cache"]["reused_tokens"]

    def served(*, chat=False, stream=False, drafts=False):
        def ask(prompt):
            body = {"model": "m", "max_tokens": 12, "temperature": 0, "ignore_eos": True, "speculative_mtp": drafts, "stream": stream}
            body |= {"messages": [{"role": "user", "content": prompt}]} if chat else {"prompt": prompt}
            if stream:
                body["stream_options"] = {"include_usage": True}
            response = client.post("/v1/chat/completions" if chat else "/v1/completions", json=body)
            assert response.status_code == 200, response.text
            answers = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")] if stream else [response.json()]
            (usage,) = [answer["usage"] for answer in answers if answer.get("usage")]
            said = [choice.get("delta") or choice.get("message") or {"content": choice.get("text")}
                    for answer in answers for choice in answer["choices"]]
            text = "".join((part.get("reasoning_content") or "") + (part.get("content") or "") for part in said)
            return text, usage["prompt_tokens_details"]["cached_tokens"]
        return ask

    def run(*asks):
        for store in stores:
            store.clear()
        return [ask(prompt) for ask, prompt in zip(asks * len(turns), turns)]

    def agree(routes, *alike, closed=False):
        """All routes reuse the same. Those of each group in ``alike`` also say the same.

        If a template has ``closed`` the first prompt, the second one does not continue it. Some models then store what
        they share only now, for the third one.
        """
        done = {name: run(*asks) for name, asks in routes.items()}
        reused = {name: [tokens for _, tokens in answers] for name, answers in done.items()}
        assert len(set(map(tuple, reused.values()))) == 1, reused
        first, second, third, _ = next(iter(reused.values()))
        assert first == 0 and (second or closed) and third >= 1000, reused
        for names in alike:
            texts = {name: [text for text, _ in done[name]] for name in names}
            assert all(map("".join, texts.values())) and len(set(map(tuple, texts.values()))) == 1, texts

    kinds = ("ordinary", "streaming", "direct", "direct, streaming"), ("drafting", "drafting, streaming")
    if profile == "strict":
        kinds = (*kinds[0], *kinds[1], "drafting after ordinary", "ordinary after drafting"),
    llm = LLM(model, max_sequence_length=8192, execution_profile=profile)
    config = ServerConfig(model=model, served_model_name="m", max_context_tokens=8192, execution_profile=profile)
    with TestClient(create_app(config, llm=llm)) as client:
        plain, drafting = served(), served(drafts=True)
        agree({
            "ordinary": (plain,), "streaming": (served(stream=True),), "direct": (direct,), "direct, streaming": (direct_stream,),
            "drafting": (drafting,), "drafting, streaming": (served(stream=True, drafts=True),),
            "drafting after ordinary": (plain, drafting, drafting), "ordinary after drafting": (drafting, plain, plain),
        }, *kinds)
        agree({
            "ordinary": (served(chat=True),), "streaming": (served(chat=True, stream=True),),
            "drafting": (served(chat=True, drafts=True),), "drafting, streaming": (served(chat=True, stream=True, drafts=True),),
        }, ("ordinary", "streaming"), ("drafting", "drafting, streaming"), closed=True)

        # A call that streams gives the same end, and the record of each token once, with the text its token completes.
        # Both go on from the same stored prompt, so not even the probabilities differ. The first call asks for them too:
        # Qwen 4 answers a repeated prompt from what it stored, and reads it again if that has no probabilities.
        records_too = replace(greedy, logprobs=True, top_logprobs=2)
        ids = llm.generate_detailed([first], records_too)[0].generated_token_ids
        for how in ({}, {"stop_token_sequences": (ids[4:6],)}, {"stop_token_ids": (ids[5],)}, {"eos_token_id": ids[5], "ignore_eos": False}):
            params = replace(records_too, **how)
            (whole,), chunks = llm.generate_detailed([first], params), list(llm.stream_detailed(first, params))
            ends = [(end.reason, end.eos_token_id, tuple(end.stop_sequence)) for end in (whole.finish_details, chunks[-1].finish_details)]
            assert ends[0] == ends[1] and "".join(chunk.text for chunk in chunks) == whole.text, (how, ends)
            starts = {end.telemetry.diagnostics["prefix_cache"]["reused_tokens"] for end in (whole, chunks[-1])}
            records = [entry for chunk in chunks for entry in chunk.token_logprobs]
            assert len(starts) == 1 and records == list(whole.token_logprobs), (how, starts, records, whole.token_logprobs)
            assert records and all(entry.logprob is not None and len(entry.top_logprobs) == 2 for entry in records), (how, records)
