"""An ordinary new model: paged attention, a tokenizer, a prefill and a step. It gets everything else from the engine.

``PagedModel`` and ``Paged`` are what such a model has to write. Nothing in them is about stored prompts, and
the tests run them where users do: through ``LLM`` and through the HTTP server.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from hipengine import LLM, SamplingParams
from hipengine.generation import GenerationOutput, register_text_generator
from hipengine.generation.session_text import SessionTextGenerator, TextSession
from hipengine.server import create_app
from hipengine.server.config import ServerConfig
from hipengine.generation.row_scores import ScreenedRows
from hipengine.kernels.hip_gfx1100.sampling.shortlist import Shortlist
from hipengine.kvcache.prompt_parts import KVRows
from tests.test_unit_prompt_reuse import WIDTH, Memory, Pool

VOCAB, STEP = 128, 8


class Characters:
    """A token for each character."""

    eos_token_id = 0

    def encode(self, text):
        return [ord(c) for c in text]

    def decode(self, tokens, *, skip_special=False):
        return "".join(map(chr, tokens))


def scores(rows):
    """Logits that depend on every row."""
    seen = np.sin(rows @ np.float32([1, 3, 7])).sum(dtype=np.float64)
    logits = np.sin(np.arange(VOCAB) * (seen + 1)).astype(np.float32)
    logits[:32] = -9  # Only characters that can be seen.
    return logits


class Paged(TextSession):
    prefill_rows = STEP

    def __init__(self, model):
        self.runtime, self.model, self.kv_pages = model.memory, model, (model.pool, 0)

    def prefill_chunk(self, ids, *, logits, check):
        pool = self.model.pool
        for at, token in enumerate(ids, self.position):
            pool.row(0, at)[:] = token, at, 1
        self.position += len(ids)
        self.model.read += len(ids)
        if logits:
            return scores(np.concatenate([pool.rows[page] for page in pool.tables[0]])[:self.position])

    def step(self, token):
        return self.prefill_chunk([token], logits=True, check=None)

    def close(self):
        self.model.pool.restore_prefix(0, ())


class Resident(TextSession):
    """The same with one array for the model's whole life. A request goes on in what the last one left."""

    prefill_rows, stays = STEP, True

    def __init__(self, model):
        self.runtime, self.model, self.tokens = model.memory, model, []
        self.rows_, self.held_tokens = np.zeros((512, WIDTH), np.float32), (np.empty(0, np.int64), None)

    def kv_rows(self):
        return [KVRows(self.rows_.ctypes.data, self.rows_.strides[0], len(self.rows_))]

    def resume(self, tokens, tags):
        self.position, self.held_tokens = len(tokens), (np.array(tokens, np.int64), None)

    def prefill_chunk(self, ids, *, logits, check):
        for at, token in enumerate(ids, self.position):
            self.rows_[at] = token, at, 1
        self.resume([*self.held_tokens[0], *ids], None)
        self.model.read += len(ids)
        return scores(self.rows_[:self.position]) if logits else None


Resident.step = Paged.step


class PagedModel(SessionTextGenerator):
    vocab_size = VOCAB

    def __init__(self, *, max_sequence_length=None, pages=400, **_):
        super().__init__(Characters(), max_sequence_length or 512)
        self.memory, self.pool, self.read = Memory(), Pool(pages), 0

    def _make_session(self, needed, prompt_length):
        return Paged(self)


class ResidentModel(PagedModel):
    def __init__(self, **options):
        super().__init__(**options)
        self.session = Resident(self)

    def _make_session(self, needed, prompt_length):
        return self.session


@pytest.fixture(params=[PagedModel, ResidentModel])
def made(monkeypatch, request):
    import hipengine.generation as generation
    import hipengine.loading as loading
    import hipengine.models as models

    monkeypatch.setattr(generation, "register_builtin_generators", lambda: None)
    monkeypatch.setattr(loading, "load_weight_index", lambda model: SimpleNamespace(
        config={"architectures": ["NewForCausalLM"]}, model_path="/tmp/unused-model"))
    monkeypatch.setattr(models, "resolve_model", lambda architecture: SimpleNamespace(name="new"))
    made = []

    def factory(*, model_path, weight_index, model_plugin, **options):
        made.append(request.param(**options))
        return made[-1]

    register_text_generator(model="new", backend="fake_backend", quant="fake_quant", factory=factory, replace=True)
    yield made
    for model in made:
        assert not any(model.pool.refs) and not model.memory.live


A = "The system text that all of these requests share. "
PROMPTS = [A + "First?", A + "First?", A + "And a second one?", A + "First? Then more of it.", "Something else."]


def llm(**options):
    return closing(LLM("unused", backend="fake_backend", quant="fake_quant", **options))


def cached(output):
    return output.telemetry.diagnostics["prefix_cache"]["reused_tokens"]


def test_a_new_model_reuses_its_prompts(made):
    params = SamplingParams(max_tokens=12, temperature=0)
    cold = []
    for prompt in PROMPTS:
        with llm(prefix_cache="off") as one:
            (output,) = one.generate_detailed([prompt], params)
            cold.append((output.text, output.generated_token_ids))
            assert not cached(output) and made[-1].read == len(prompt) + 11
    with llm() as one:
        outputs, read = [], []
        for prompt in PROMPTS:
            before = made[-1].read if len(made) > len(PROMPTS) else 0
            outputs += one.generate_detailed([prompt], params)
            read.append(made[-1].read - before)
        assert [(o.text, o.generated_token_ids) for o in outputs] == cold
        assert [cached(o) for o in outputs] == [0, 48, 48, 56, 0]
        # What is not read again is all that differs.
        assert read == [len(p) + 11 - cached(o) for p, o in zip(PROMPTS, outputs, strict=True)]


def test_a_session_that_drafts_by_itself_reports_each_request(made, monkeypatch):
    """Every check of three rows here serves its own token and one accepted draft."""

    def step(self, token):
        if self.ahead:
            self.stats["accepted"] += 1
        else:
            self.stats["drafts"] += 1
            self.stats["verified_rows"] += 3
        self.ahead = not self.ahead
        return self.prefill_chunk([token], logits=True, check=None)

    for session in (Paged, Resident):
        monkeypatch.setattr(session, "step", step)
        monkeypatch.setattr(session, "ahead", False, raising=False)
        monkeypatch.setattr(session, "stats", property(
            lambda self: self.__dict__.setdefault("counts", {"drafts": 0, "verified_rows": 0, "accepted": 0})))
    config = ServerConfig(model="unused", served_model_name="new", backend="fake_backend", quant="fake_quant",
                          eager_load=False, startup_chat_smoke=False, startup_scratch_probe=False)
    with llm() as one, TestClient(create_app(config, llm=one)) as client:
        for _ in range(2):
            usage = client.post("/v1/completions", json=dict(
                model="new", prompt="Hello there", max_tokens=9, temperature=0)).json()["usage"]
            details = usage["completion_tokens_details"]
            assert usage["completion_tokens"] == 9
            assert (details["accepted_prediction_tokens"], details["rejected_prediction_tokens"]) == (4, 4)


class Near:
    """What a ``ScreenedHead`` finds in the last row of scores. Every fourth row is too flat for a list."""

    rows = 1

    def __init__(self):
        self.whole, self.passes, self.temperature = None, 0, 0.0

    def launch_draws(self, scores, temperatures):
        self.whole, self.passes, (self.temperature,) = scores, self.passes + 1, temperatures

    def launch(self, scores, rows):
        self.launch_draws(scores, [0.0] * rows)

    def shortlists(self):
        if self.passes % 4 == 0:
            return [None]
        wanted, margin = self.temperature or 1.0, 3.0 if self.temperature else 0.0
        order = np.lexsort((np.arange(VOCAB), -self.whole))
        ids = order[self.whole[order] >= self.whole.max() - margin * wanted]
        weight = np.exp((self.whole.astype(np.float64) - self.whole.max()) / wanted).sum()
        return [Shortlist(ids, self.whole[ids].astype(np.float64), float(weight), wanted, margin, VOCAB, 1e-9)]

    def winners(self, rows):
        return self.shortlists()


@pytest.mark.parametrize("ask,whole_rows", [
    ({"temperature": 0}, 6), ({"temperature": 0, "suppress_token_ids": (ord("a"),)}, None),
    ({"temperature": 0.7, "seed": 5}, None), ({"temperature": 1.3, "seed": 6, "top_p": 0.9, "top_k": 20}, None),
    ({"temperature": 0, "repetition_penalty": 1.3}, None), ({"temperature": 0, "logit_bias": {65: 2.0}}, 24),
    ({"temperature": 0, "logprobs": True, "top_logprobs": 2}, 24)], ids=str)
def test_rows_that_stay_on_the_device_give_the_same_tokens(made, monkeypatch, ask, whole_rows):
    params = SamplingParams(max_tokens=24, **ask)
    with llm() as one:
        expected = [one.generate_detailed([prompt], params)[0] for prompt in PROMPTS]
    read = []

    def whole_row(row):
        assert row == 0
        read.append(near.whole)
        return near.whole

    near = Near()
    rows = ScreenedRows(near, whole_row)
    for session in (Paged, Resident):
        def prefill_chunk(self, ids, *, logits, check, chunk=session.prefill_chunk):
            rows.before_overwriting()
            found = chunk(self, ids, logits=logits, check=check)
            if found is None or self.likely_at is None:
                read.append(found)
                return found
            return rows.rows(found, [self.likely_at])[0]

        monkeypatch.setattr(session, "prefill_chunk", prefill_chunk)
    with llm() as one:
        for prompt, output in zip(PROMPTS, expected, strict=True):
            near.passes = 0
            read.clear()
            found = one.generate_detailed([prompt], params)[0]
            assert (found.text, found.generated_token_ids, found.token_logprobs) == (
                output.text, output.generated_token_ids, output.token_logprobs)
            given = len([row for row in read if row is not None])
            assert given == whole_rows if whole_rows else 6 <= given < 24


def test_scores_of_an_older_pass_are_gone():
    near = Near()
    rows = ScreenedRows(near, lambda row: near.whole)
    first, = rows.rows(np.zeros(VOCAB, np.float32), [0.0])
    second, = rows.rows(np.ones(VOCAB, np.float32), [0.0])
    assert np.asarray(second).sum() == VOCAB
    for lost in (first, rows.rows(np.ones(VOCAB, np.float32), [0.0])[0]):
        rows.before_overwriting()
        with pytest.raises(RuntimeError, match="overwritten"):
            np.asarray(lost)


def test_a_closed_model_answers_nothing(made):
    with llm() as one:
        one.generate_detailed(["Hello there"], SamplingParams(max_tokens=2, temperature=0))
        made[-1].close()
        with pytest.raises(RuntimeError, match="closed"):
            one.generate_detailed(["Hello there"], SamplingParams(max_tokens=2, temperature=0))


def test_streaming_says_the_same(made):
    params = SamplingParams(max_tokens=12, temperature=0)
    with llm() as one:
        whole = [one.generate_detailed([prompt], params)[0] for prompt in PROMPTS]
    with llm() as one:
        for prompt, output in zip(PROMPTS, whole, strict=True):
            chunks = list(one.stream_detailed(prompt, params))
            assert "".join(chunk.text for chunk in chunks) == output.text and len(chunks) > 2
            assert cached(chunks[-1]) == cached(output)


class Halves(Characters):
    """Two tokens for each character, as bytes of UTF-8 are."""

    def encode(self, text):
        return [ord(c) for c in text for _ in range(2)]

    def decode(self, tokens, *, skip_special=False):
        return "".join(map(chr, tokens[::2][:len(tokens) // 2])) + "\ufffd" * (len(tokens) % 2)


@pytest.mark.parametrize("tokenizer", [Characters, Halves])
def test_a_stream_brings_each_log_probability_with_its_text(made, tokenizer):
    ask = dict(max_tokens=12, temperature=0, logprobs=True, top_logprobs=2)
    with llm() as one:
        one.generate_detailed(["Hello there"], SamplingParams(max_tokens=1, temperature=0))
        made[-1].tokenizer = tokenizer()
        ids = one.generate_detailed(["Hello there"], SamplingParams(**ask))[0].generated_token_ids
        for stops, held in (((), 0), ((ids[4:6],), 2), (((ids[4], 1), ids[6:9]), 3), (((ids[2], ids[3], 1),), 0)):
            params = SamplingParams(**ask, stop_token_sequences=stops)
            whole = one.generate_detailed(["Hello there"], params)[0]
            chunks = list(one.stream_detailed("Hello there", params))
            assert "".join(chunk.text for chunk in chunks) == whole.text
            assert sum((chunk.token_logprobs for chunk in chunks), ()) == whole.token_logprobs
            assert len(whole.token_logprobs) == len(whole.generated_token_ids) - held > 0
            for chunk in chunks[:-1]:
                assert made[-1].tokenizer.decode([entry.token_id for entry in chunk.token_logprobs]) == chunk.text


@pytest.mark.parametrize("chat", [False, True])
def test_the_server_streams_log_probabilities(made, chat):
    body = {"model": "new", "max_tokens": 12, "temperature": 0} | (
        {"messages": [{"role": "user", "content": "Hello there"}], "logprobs": True, "top_logprobs": 2} if chat
        else {"prompt": "Hello there", "logprobs": 2})

    def entries(choice):
        found = choice.get("logprobs") or {}
        if not chat:
            return list(zip(found.get("tokens", ()), found.get("token_logprobs", ())))
        return [(entry["token"], entry["logprob"]) for entry in found.get("content") or ()]

    with server() as client:
        path = "/v1/chat/completions" if chat else "/v1/completions"
        whole = client.post(path, json=body).json()["choices"][0]
        lines = client.post(path, json=body | {"stream": True}).text.splitlines()
        events = [json.loads(line[6:])["choices"][0] for line in lines if line.startswith("data: {")]
    assert len(entries(whole)) == 12 and sum(map(entries, events), []) == entries(whole)
    assert sum(1 for event in events if entries(event)) > 2


def test_a_short_pool_gives_up_stored_prompts_and_not_requests(made):
    params = SamplingParams(max_tokens=4, temperature=0)
    with llm() as roomy, llm() as short:
        one = [roomy.generate_detailed([p], params)[0].text for p in PROMPTS * 2]
        short.generate_detailed(["x"], params)
        model = made[-1]
        model.pool.refs[45:] = [1] * len(model.pool.refs[45:])  # 45 pages of 2 tokens. The longest request needs 39.
        assert [short.generate_detailed([p], params)[0].text for p in PROMPTS * 2] == one
        model.pool.refs[45:] = [0] * len(model.pool.refs[45:])


def server(**options):
    return TestClient(create_app(ServerConfig(model="unused", served_model_name="new", backend="fake_backend",
                                              quant="fake_quant", eager_load=True, **options)))


def ask(client, prompt, *, stream=False, **body):
    body = {"model": "new", "prompt": prompt, "max_tokens": 12, "temperature": 0, "stream": stream, **body}
    if stream:
        body["stream_options"] = {"include_usage": True}
    response = client.post("/v1/completions", json=body)
    assert response.status_code == 200, response.text
    if not stream:
        payload = response.json()
        return payload["choices"][0]["text"], payload["usage"]["prompt_tokens_details"]["cached_tokens"]
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")]
    (usage,) = [event["usage"] for event in events if event.get("usage")]
    text = "".join(choice.get("text", "") for event in events for choice in event["choices"])
    return text, usage["prompt_tokens_details"]["cached_tokens"]


@pytest.mark.parametrize("stream", [False, True])
def test_the_server_reports_what_was_reused(made, stream):
    with server(prefix_cache="off") as client:
        cold = [ask(client, prompt, stream=stream) for prompt in PROMPTS]
    assert not any(reused for _text, reused in cold)
    with server() as client:
        assert [ask(client, prompt, stream=stream) for prompt in PROMPTS] == [
            (text, reused) for (text, _), reused in zip(cold, [0, 48, 48, 56, 0], strict=True)]
        with ThreadPoolExecutor(4) as pool:  # They take turns.
            assert [text for text, _ in pool.map(lambda p: ask(client, p, stream=stream), PROMPTS)] == [text for text, _ in cold]


def test_a_model_that_reuses_nothing_does_not_claim_to(made, caplog):
    """One that has a loop of its own, without the engine's setting."""

    class Older:
        def generate_detailed(self, request):
            return [GenerationOutput("text", generated_token_ids=(1,), prompt_tokens=9) for _ in request.prompts]

    def shown(client):
        text = next(r.getMessage() for r in caplog.records if "Prefix cache" in r.getMessage())
        caplog.clear()
        return client.get("/v1/hipengine/capabilities").json()["cache"]["prefix_cache"], text.split("Prefix cache ")[1].split("\n")[0]

    caplog.set_level("INFO", logger="uvicorn.error")
    with server() as client:
        assert shown(client) == ("radix", "radix")
    with server(prefix_cache="off") as client:
        assert shown(client) == ("off", "off")
    register_text_generator(model="new", backend="fake_backend", quant="fake_quant", factory=lambda **_: Older(), replace=True)
    with server() as client:
        assert shown(client) == ("unsupported", "not available for this model")
        assert "cached_tokens" not in client.post("/v1/completions", json={"model": "new", "prompt": A}).text


def test_the_rest_of_a_request_works_too(made):
    with llm() as one:
        plain = one.generate_detailed(["Hello there"], SamplingParams(max_tokens=12, temperature=0))[0]
        assert plain.finish_details.reason == "length"
        stop = plain.generated_token_ids[4:6]
        ended = one.generate_detailed(["Hello there"], SamplingParams(
            max_tokens=12, temperature=0, stop_token_sequences=(stop,), logprobs=True, top_logprobs=2))[0]
        assert ended.text == plain.text[:plain.text.index("".join(map(chr, stop)))] and ended.finish_details.reason == "stop"
        assert [entry.token_id for entry in ended.token_logprobs] == list(plain.generated_token_ids[:len(ended.text)])
        sampled = [one.generate_detailed(["Hello there"], SamplingParams(max_tokens=12, temperature=0.9, seed=n))[0].text
                   for n in (1, 1, 2)]
        assert sampled[0] == sampled[1] != sampled[2]
