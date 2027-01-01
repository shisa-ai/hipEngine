"""Every registered draft provider on one CPU target, with a reference decode.

``target_scores`` is a next-token distribution that depends on the whole prefix.
Each case runs a real provider against it: the provider's own request check, its
draft/verify cycle and its finish rule. Only device work is replaced. The drafts
follow the target for a while and then miss, so blocks are both accepted and
rejected.

``reference`` decodes the same target one token at a time. A control counts as
applied when the provider's output equals the reference and the reference without
that control does not.
"""
from __future__ import annotations

import hashlib
import threading
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from importlib import import_module
from types import SimpleNamespace as NS
from typing import Any

import numpy as np

from hipengine.generation.constraints import ToolCallConstraintSpec
from hipengine.generation.grammar import GrammarSession
from hipengine.generation.registry import GenerationOutput, GenerationRequest, TokenLogprob
from hipengine.generation.sampling import row_sampling_state, select_token
from hipengine.speculative.registry import SpeculativeProviderConfig
from tests._fake_streaming import StreamsByDecode

EOS = 256
VOCAB = 261
LIKELY = (*b"abcdefgh ", ord("{"), ord("}"), ord('"'), EOS)
CLOSE = ord("z")
BUDGET = 3
MAX_TOKENS = 14


def _byte_tokenizer():
    from tests.test_unit_grammar_masks import tokenizer

    return tokenizer()


class Tokenizer(StreamsByDecode):
    """One token per byte plus ``</s>``, with the names each generator reads."""

    eos_token_id = EOS
    eot_token_id = None
    stop_token_ids = (EOS,)
    chat_template = ""

    def __init__(self) -> None:
        self.grammar = _byte_tokenizer()

    def encode(self, text, **_):
        return self.grammar.tokenize_str(text, parse_special=True)

    def decode(self, ids, **_):
        return self.grammar.decode_str([int(i) for i in ids if int(i) != EOS])

    def decode_token_bytes(self, token):
        return self.decode((token,)).encode()


def target_scores(history) -> np.ndarray:
    """The target's raw logits after ``history``."""

    key = ",".join(str(int(token)) for token in history).encode()
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))
    scores = np.full(VOCAB, -9.0, dtype=np.float32)
    scores[list(LIKELY)] = rng.uniform(0.0, 3.0, len(LIKELY))
    return scores


def target_rows(history, tokens) -> list[np.ndarray]:
    return [target_scores([*history, *tokens[:i + 1]]) for i in range(len(tokens))]


class Drafts:
    """Propose the target's greedy continuation, wrong at a moving position."""

    def __init__(self) -> None:
        self.calls = 0

    def after(self, history, count) -> list[int]:
        self.calls += 1
        history, wrong_at, out = list(history), self.calls % (BUDGET + 1), []
        for index in range(count):
            token = int(np.argmax(target_scores(history)))
            token = ord("y") if index == wrong_at else token
            out.append(token)
            history.append(token)
        return out


# The request each control is added to, and the control itself.
SAMPLED = dict(temperature=0.9)
CONTROLS: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {
    "temperature": ({}, SAMPLED),
    "seed": (SAMPLED, dict(seed=3)),
    "row_seeds": (SAMPLED, dict(row_seeds=(5,))),
    "top_p": (SAMPLED, dict(top_p=0.4)),
    "top_k": (SAMPLED, dict(top_k=2)),
    "min_p": (SAMPLED, dict(min_p=0.6)),
    "logit_bias": ({}, dict(logit_bias=((ord("a"), 2.0),))),
    "repetition_penalty": ({}, dict(repetition_penalty=1.8)),
    "presence_penalty": ({}, dict(presence_penalty=1.5)),
    "frequency_penalty": ({}, dict(frequency_penalty=1.5)),
    "suppress_token_ids": ({}, dict(suppress_token_ids=(ord("a"), ord("b"), ord("c")))),
    "min_tokens": (dict(eos_token_id=EOS), dict(min_tokens=MAX_TOKENS)),
    "ignore_eos": ({}, dict(ignore_eos=True)),
    "eos_token_id": ({}, dict(eos_token_id=ord("a"))),
    "stop_token_ids": ({}, dict(stop_token_ids=(ord(" "),))),
    "stop_token_sequences": ({}, dict(stop_token_sequences=tuple(
        (ord(first), ord(second)) for first in "abc" for second in "abcdefgh"))),
    "logprobs": ({}, dict(logprobs=True)),
    "top_logprobs": (dict(logprobs=True), dict(top_logprobs=2)),
    "thinking_budget": ({}, dict(thinking_close_token_ids=(CLOSE,), thinking_hard_token_cap=2)),
    "forced_tokens_pending": ({}, dict(forced_tokens_pending=(CLOSE, CLOSE))),
    "post_thinking_forced_tokens_pending": (
        dict(thinking_close_token_ids=(CLOSE,), thinking_hard_token_cap=2),
        dict(post_thinking_forced_tokens_pending=(ord("x"),))),
    "force_sequence_completion_token_sequences": ({}, dict(
        force_sequence_completion_token_sequences=tuple(
            (ord(first), CLOSE) for first in "abcdefgh"))),
    "json_object_close_forcing": ({}, dict(json_object_close_forcing=True)),
    "tool_call_constraint": ({}, dict(
        tool_call_constraint=ToolCallConstraintSpec(tool_names=("f",), mode="required"))),
    "grammar": ({}, dict(grammar={"format": "json_schema", "value": {"const": {"x": 7}}})),
}


def request_for(prompt=(1, 2, 3, 4, 5), **fields) -> GenerationRequest:
    base = dict(max_tokens=MAX_TOKENS, temperature=0.0, top_p=1.0, ignore_eos=False)
    return GenerationRequest(prompts=(tuple(prompt),), **{**base, **fields})


def observed(output) -> tuple:
    """What a client can tell apart: the tokens and, when asked for, their scores."""

    return (tuple(output.generated_token_ids), tuple(
        (item.token_id, round(item.logprob, 5), tuple(
            (token, round(score, 5)) for token, _, score in item.top_logprobs))
        for item in output.token_logprobs or ()))


def reference(request: GenerationRequest, tokenizer: Tokenizer, *, end_is_text: bool = False) -> GenerationOutput:
    """Decode ``request`` one token at a time with the shared selection rules."""

    if request.eos_token_id is None:
        request = replace(request, eos_token_id=EOS)
    prompt = list(request.prompts[0])
    state = row_sampling_state(request, prompt)
    grammar = None if request.grammar is None else GrammarSession(tokenizer.grammar, request.grammar)
    out, logprobs, hidden = [], [], 0
    while len(out) < request.max_tokens:
        scores = target_scores(prompt + out)
        if grammar is not None:
            scores = grammar.mask_logits(scores)
        sample = select_token(scores, request, state, token_text_for_id=lambda t: tokenizer.decode([t]))
        token = int(sample.token_id)
        if grammar is not None:
            grammar.accept_token(token)
        out.append(token)
        if request.logprobs or request.top_logprobs:
            logprobs.append(TokenLogprob(
                token_id=token, token_text=tokenizer.decode([token]), logprob=sample.logprob,
                top_logprobs=tuple((t, tokenizer.decode([t]), score) for t, score in sample.top_logprobs)))
        if state.has_token_text_constraint:
            state.observe_selected_token_text(
                tokenizer.decode([token]), remaining_tokens=request.max_tokens - len(out),
                encode_text=tokenizer.encode)
        hidden = max((len(s) for s in request.stop_token_sequences if tuple(out[-len(s):]) == tuple(s)), default=0)
        if (token == request.eos_token_id and not request.ignore_eos) or token in request.stop_token_ids:
            hidden = int(token != request.eos_token_id or not end_is_text)
            break
        if hidden:
            break
    shown = len(out) - hidden  # What ended the answer is not part of its text.
    return GenerationOutput(
        text=tokenizer.decode(out[:shown]), generated_token_ids=tuple(out), token_logprobs=tuple(logprobs[:shown]))


def asks_for(name: str, tokenizer: Tokenizer) -> GenerationRequest:
    """A request for ``name`` whose answer differs from the same request without it."""

    base, control = CONTROLS[name]
    for seed in range(200):
        prompt = (10 + seed, 2, 3, 4, 5)
        with_control = request_for(prompt, **{**base, **control})
        plain = reference(request_for(prompt, **base), tokenizer)
        if observed(reference(with_control, tokenizer)) != observed(plain):
            return with_control
    raise AssertionError(f"{name} never changes the reference decode")


@dataclass
class Case:
    """One attached provider: the real target class publishes and forwards to it."""

    name: str
    provider: Any
    generator: Any
    drafts: Drafts
    route: str = "speculative"  # The request field and LLM method that select it.
    # Gemma 4 keeps the target's distribution by accept/reject, so its draws differ.
    same_draws: bool = True
    streams: bool = True
    end_is_text: bool = False  # Gemma 4 leaves its end token in the text and in the log-probabilities.

    def generate(self, request):
        return list(getattr(self.generator, f"generate_{self.route}_detailed")(request))[0]

    def reference(self, request):
        return reference(request, self.generator.tokenizer, end_is_text=self.end_is_text)


def _bare(module: str, name: str, **attributes):
    """The real generator class without its model."""

    real = getattr(import_module(f"hipengine.generation.{module}"), name)
    computed = {key: item for key, item in attributes.items()
                if isinstance(getattr(real, key, None), property)}
    value = object.__new__(type(name, (real,), computed))
    for key in attributes.keys() - computed.keys():
        object.__setattr__(value, key, attributes[key])
    return value


# -- Qwen3.5/3.8 GGUF feature drafters ---------------------------------------


class _QwenSession:
    last_native_spec_target_submitted = True

    def __init__(self) -> None:
        self.runner = NS(hidden_size=1)
        self.runtime = NS(device_synchronize=lambda: None)
        self.history: list[int] = []

    @property
    def position(self):
        return len(self.history)

    def reset(self):
        self.history = []

    def prefill(self, ids, **_):
        self.history = [int(i) for i in ids]
        scores = target_scores(self.history)
        return NS(token_id=int(np.argmax(scores)), logits=scores)

    def verify(self, tokens, **_):
        rows = target_rows(self.history, tokens)
        self._pending = [*self.history, *tokens]
        return NS(
            token_ids=[int(np.argmax(row)) for row in rows],
            logits=NS(read=lambda k, runtime: rows[k]),
            layer_output_hidden_device=None,
            layer_output_hidden={0: np.zeros((len(tokens), 1), np.float32)})

    def _commit_verify_linear_state_row(self, k, position):
        self.history = self._pending[:position]


def _qwen35(monkeypatch, method: str, class_name: str) -> Case:
    session, drafts, tokenizer = _QwenSession(), Drafts(), Tokenizer()

    @contextmanager
    def scope(**_):
        yield session, False

    generator = _bare(
        "qwen35_gguf", "Qwen35GGUFBringupGenerator", model_path="unused.gguf", backend="hip_gfx1151",
        tokenizer=tokenizer, _prepared_max_sequence_length=256,
        _prepare_kv_policy=lambda request: None, _get_shared_runner=object,
        _resident_session_scope=scope)
    module = import_module(f"hipengine.generation.qwen35_gguf_{method}")
    provider = getattr(module, class_name)(
        generator, SpeculativeProviderConfig(method, "unused", BUDGET))
    generator._speculative_provider = provider
    provider._loaded = True
    provider._weights = {}
    monkeypatch.setattr(provider, "_target_config", lambda: NS(ssm_conv_kernel=4))
    cycle = import_module(f"hipengine.speculative.{method}_cycle")
    monkeypatch.setattr(cycle, "verify_qwen35_gguf_native_b2_target",
                        lambda owner, tokens, **kwargs: owner.verify(tokens, **kwargs))
    ends = [None]
    native = NS(max_context_len=256, ctx_len=0, block_size=BUDGET + 1, close=lambda: None,
                sliding_window=0, vocab_size=VOCAB,
                config=NS(target_layer_ids=(0,)))
    if method == "dflash2":
        provider._config = NS(block_size=BUDGET + 1)
        monkeypatch.setattr(module, "DFlash2Prompt", lambda *_: NS())  # This session has no state to store.
        monkeypatch.setattr(cycle, "malloc", lambda *a, **k: NS(ptr=1))
        monkeypatch.setattr(cycle, "free", lambda *a, **k: None)
        monkeypatch.setattr(cycle, "_append_verified_taps", lambda *a: None)
        monkeypatch.setattr(cycle, "_prefill_with_taps",
                            lambda owner, native, ids, *a, **k: owner.prefill(ids))
        monkeypatch.setattr(cycle, "_propose", lambda owner, native, ids, root, runtime, scored:
                            cycle.Drafts(drafts.after([*owner.history, root], BUDGET), (1.0,) * BUDGET))
    else:
        def capture(owner, ids, *_):
            return np.zeros((len(ids), 1), np.float32), owner.prefill(ids).token_id

        def committed(_, ids):
            ends[0] = ids[-1]

        provider._config = {"block_size": BUDGET + 1}
        provider._nd = NS(aux_layers=[0], mask_token_id=0, project_target_hidden=lambda x: x,
                          config={"dflash_config": {"target_layer_ids": [0]}, "block_size": BUDGET + 1})
        provider._token_embd = provider._head = np.zeros((VOCAB, 1), np.float32)
        monkeypatch.setattr(cycle, "_capture_prompt_aux" if method == "eagle4" else "_capture_prompt_taps",
                            capture)
        native.prefill_context = lambda aux, ids, bonus: ends.__setitem__(0, bonus)
        native.append_committed = committed
        native.draft_greedy_chain_cached = lambda n: (
            drafts.after([*session.history, ends[0]], n), None)
        native.reset_projected_context = native.append_projected_rows = lambda *a: None
        native.forward = lambda *a, anchor_id: ends.__setitem__(0, anchor_id)
        native.refine_gpu = lambda head, bonus, n_rows: drafts.after([*session.history, bonus], n_rows)
    provider._make_native = lambda *_: native
    return Case(method, provider, generator, drafts)


def dflash2(monkeypatch, tmp_path):
    return _qwen35(monkeypatch, "dflash2", "Qwen35DFlash2TextProvider")


def eagle4(monkeypatch, tmp_path):
    return _qwen35(monkeypatch, "eagle4", "Qwen35EAGLE4TextProvider")


def dspine(monkeypatch, tmp_path):
    return _qwen35(monkeypatch, "dspine", "Qwen35DSpineTextProvider")


# -- Laguna --------------------------------------------------------------------


def laguna(monkeypatch, tmp_path):
    import hipengine.generation.laguna_dflash as module
    from tests.test_integration_generation_laguna_dflash import _model_files

    drafts = Drafts()

    class Session:
        runtime = NS(device_synchronize=lambda: None)
        history: list[int] = []

        def reset_state(self):
            self.history = []

        def close(self):
            pass

    class Drafter:
        def __init__(self, *_, **__):
            pass

        def reset_state(self):
            pass

        def close(self):
            pass

    class Cycle:
        max_copied = 7

        def __init__(self, target, drafter):
            self.target = target
            self.drafter = drafter

        def prefill(self, ids):
            self.target.history = [int(i) for i in ids]
            return NS(next_token_id=int(np.argmax(target_scores(self.target.history))), next_token_logit=1.0)

        def run_cycle(self, root, *, remaining_decode, stop_token_ids=(), copied=()):
            history = [*self.target.history, int(root)]
            candidates = list(copied) or drafts.after(history, 4)
            visible, accepted = [], 0
            for candidate in candidates:
                token = int(np.argmax(target_scores(history)))
                visible.append(token)
                history.append(token)
                if token != candidate or token in stop_token_ids or len(visible) == remaining_decode:
                    break
                accepted += 1
            ended = visible[-1] in stop_token_ids or len(visible) == remaining_decode
            self.target.history = history[:-1]
            return NS(
                visible_output_ids=tuple(visible),
                proposal=NS(candidate_token_ids=tuple(candidates), topk_values=((1.0,),) * 4),
                target_batch=NS(tokens=(root, *candidates)),
                target_result=NS(accepted_draft_count=accepted, target_top1_values=(1.0,) * (accepted + 1),
                                 next_token_id=None if ended else visible[-1]),
                proposal_seconds=0.0, target_verify_seconds=0.0, draft_commit_enqueue_seconds=0.0,
                cycle_host_seconds=0.0, verifier_addresses_stable=True)

        def close(self):
            pass

    monkeypatch.setattr(module, "LagunaDFlashResidentDrafter", Drafter)
    monkeypatch.setattr(module, "LagunaDFlashResidentCycle", Cycle)
    model, cache, snapshot = _model_files(tmp_path)
    generator = _bare(
        "laguna_gguf", "LagunaGGUFGenerator", model_path=model, backend="hip_gfx1151", context_length=4096,
        tokenizer=Tokenizer(), repacked_cache_path=cache, _lock=threading.RLock(), _closed=False,
        resident_weights=None, last_generation_outputs=(), last_batch_generation=None,
        _prepare_locked=lambda: None,
        _open_session_locked=Session)
    provider = module.LagunaDFlashTextProvider(generator, SpeculativeProviderConfig("dflash", snapshot, 4))
    generator._speculative_provider = provider
    return Case("laguna", provider, generator, drafts)


# -- Muse Glimmer --------------------------------------------------------------


class _MuseSession:
    max_context = 512
    drafter_rows = NS(prompt=None)

    def __init__(self) -> None:
        self.history = np.zeros(0, dtype=np.int64)

    def align_resume(self, start):
        return 0

    def truncate(self, rows):
        self.history = self.history[:rows]

    _int8_verify = None

    def prefill_with_taps_steps(self, ids, layers, *, tap_sink, start, check_stop=None):
        self.history = np.asarray(ids, dtype=np.int64)
        tap_sink(np.zeros((len(ids), 1)), 0)
        yield len(ids)
        return target_scores(self.history), None

    def verify_with_taps(self, ids, layers, *, tap_destination=None):
        rows = target_rows(self.history, ids)
        self.history = np.concatenate([self.history, np.asarray(ids, dtype=np.int64)])
        return np.asarray(rows), np.zeros((len(ids), 1))

    def verify_greedy_with_taps(self, ids, layers, *, tap_destination=None):
        rows, taps = self.verify_with_taps(ids, layers)
        return rows.argmax(axis=1), taps


def _muse(module: str, generator_name: str, provider_module: str, provider_name: str) -> Case:
    session, drafts = _MuseSession(), Drafts()

    class Drafter:
        context_length = 0
        tap_destination = None
        tokens = np.zeros(0, dtype=np.int64)
        config = NS(block_size=BUDGET + 1)

        def reset(self):
            self.context_length = 0

        def can_resume(self, start):
            return True

        def truncate(self, rows):
            self.context_length = rows

        def inject(self, taps, begin):
            self.context_length = begin + len(taps)

        def draft_block_ids(self, block):
            # ``block[0]`` is the last committed token, which the target may not hold yet.
            history = [int(t) for t in session.history]
            committed = history if history and history[-1] == int(block[0]) else [*history, int(block[0])]
            return drafts.after(committed, len(block) - 1)

        def close(self):
            pass

    generator = _bare(module, generator_name, tokenizer=Tokenizer(), backend="hip_gfx1151",
                      _lock=threading.RLock(), _closed=False, max_prompt_tokens=512, context_length=512,
                      _reuse=NS(mode="off"), _lanes=[], _shared_checks=None,
                      _ensure_session=lambda: session, prefix_reuse_start=lambda *_: 0)
    provider_class = getattr(import_module(f"hipengine.generation.{provider_module}"), provider_name)
    provider = provider_class(generator, SpeculativeProviderConfig(
        provider_class.provider_name, "unused", BUDGET))
    provider._drafter = Drafter()
    provider._dcfg = NS(block_size=BUDGET + 1, target_layers=(0,), mask_token_id=0,
                        sliding_window=0, selector_top_k=0, is_dflash2=provider_name == 'FractionalProvider')
    generator._speculative_provider = provider
    return Case(provider_module, provider, generator, drafts)


def muse(monkeypatch, tmp_path):
    return _muse("muse_glimmer_gguf", "MuseGlimmerGGUFGenerator",
                 "muse_glimmer_dflash", "MuseGlimmerDFlashTextProvider")


def muse_packed(monkeypatch, tmp_path):
    return _muse("muse_fractional_q4", "FractionalGenerator", "muse_fractional_q4", "FractionalProvider")


def muse_solospec(monkeypatch, tmp_path):
    from hipengine.generation.muse_glimmer_solospec import MuseGlimmerSoloSpecTextProvider

    drafts = Drafts()

    class Session(_MuseSession):
        draft_adapter = NS(mask_token_id=0, draft_width=12)
        verify_launches: dict = {}

        def uniform_verification(self, variant):
            return nullcontext()

        def verify_graph_stats(self, before):
            return {}

        def prefill_steps(self, ids, *, start, check_stop=None):
            self.history = np.asarray(ids, dtype=np.int64)
            yield len(ids)
            return target_scores(self.history)

        def verify_and_draft(self, plan, rows, *, logits):
            paths = []
            for token, parent in zip(plan.tokens, plan.parents):
                paths.append([*(paths[parent] if parent >= 0 else []), token])
            self.block = paths
            picks = np.stack([target_scores([*self.history, *path]) for path in paths])
            ids = np.asarray(drafts.after([*self.history, plan.tokens[0]], rows))
            return (picks if logits else picks.argmax(axis=1),
                    np.stack([ids, np.full(rows, ord("a"))], axis=1), np.tile(np.float32([2, 1]), (rows, 1)))

        def commit_path(self, rows):
            self.history = np.concatenate([self.history, self.block[rows[-1]]]).astype(np.int64)

    session = Session()
    generator = _bare("muse_glimmer_gguf", "MuseGlimmerGGUFGenerator", tokenizer=Tokenizer(), backend="hip_gfx1151",
                      _lock=threading.RLock(), _closed=False, max_prompt_tokens=512, context_length=512,
                      uniform_verify_variant="int8", sampled_verify_variant="int8", _reuse=NS(mode="off"), _lanes=[], _shared_checks=None,
                      _ensure_session=lambda: session, prefix_reuse_start=lambda *_: 0)
    provider = MuseGlimmerSoloSpecTextProvider(generator, SpeculativeProviderConfig("solospec", "unused", BUDGET))
    generator._speculative_provider = provider
    return Case("muse_glimmer_solospec", provider, generator, drafts)


# -- Gemma 4 -------------------------------------------------------------------


def gemma4(monkeypatch, tmp_path):
    from hipengine.generation.gemma4_mtp import Gemma4MTPTextProvider

    drafts = Drafts()

    class Runner:
        def __init__(self):
            self.history = []

        @property
        def position(self):
            return len(self.history)

        def reset(self):
            self.history = []

        def rewind(self, position):
            self.history = self.history[:position]

        def forward(self, tokens, *, apply_softcap=True, logits_rows=1, verification=False):
            rows = target_rows(self.history, [int(t) for t in tokens])[-logits_rows:]
            self.history += [int(t) for t in tokens]
            return np.stack(rows) if logits_rows > 1 else rows[0]

    runner = Runner()

    class Drafter:
        max_drafts = BUDGET

        def draft(self, token, *, hidden_row=-1, select=None):
            history = [*runner.history, int(token)]
            if select is None:
                return drafts.after(history, self.max_drafts)
            drafts.calls += 1
            out = []
            for _ in range(self.max_drafts):
                # A different law from the target's, so the accept rule has work to do.
                out.append(int(select(target_scores([0, *history]))))
                history.append(out[-1])
            return out

    generator = _bare("gemma4_gguf", "Gemma4GGUFGenerator", tokenizer=Tokenizer(), context_length=4096,
                      _ensure_runner=lambda: runner)
    provider = Gemma4MTPTextProvider(
        target_generator=generator, drafter=Drafter(),
        config=SpeculativeProviderConfig("gemma4_mtp", "unused", BUDGET))
    drafter = provider._drafter
    monkeypatch.setattr(provider, "_ensure_drafter", lambda: drafter)
    generator._speculative_provider = provider
    return Case("gemma4", provider, generator, drafts, route="speculative_mtp", same_draws=False,
                end_is_text=True)


# -- Inkling 2 -----------------------------------------------------------------


def inkling2(monkeypatch, tmp_path):
    from hipengine.generation.inkling2_dspark import Inkling2DSparkProvider

    drafts, tokenizer = Drafts(), Tokenizer()

    class Session:
        def __init__(self):
            self.history = []

        def step(self, token, *, logits=True, capture=None):
            self.history.append(int(token))
            capture(0, np.array([token]))
            return target_scores(self.history) if logits else None

    session = []

    def open_session(capacity):
        session[:] = [Session()]
        return session[0]

    generator = _bare(
        "inkling2_gguf", "Inkling2GGUFGenerator", tokenizer=tokenizer, eos_token_id=EOS,
        max_sequence_length=4096, prefill_block_width=1, _draft_provider=None,
        model=NS(session=open_session), detokenize=tokenizer.decode, tokenize=tokenizer.encode,
        _owned=NS(callback=lambda close: None), _decorate_output=lambda output, session=None: output)
    draft = NS(taps=(0,), cfg={"block_size": BUDGET + 1}, session=lambda capacity: NS(
        append=lambda captured: None,
        propose=lambda anchor, depth: drafts.after([*session[0].history, anchor], depth)))
    provider = Inkling2DSparkProvider(generator, draft, NS(close=lambda: None))
    generator.attach_speculative_provider(provider)
    return Case("inkling2", provider, generator, drafts, route="speculative_mtp", streams=False)


# -- Qwen 3.6 / 4 Exp ----------------------------------------------------------


def _qwen4(monkeypatch, provider_module: str, provider_name: str) -> Case:
    from tests._qwen4_exp_c1_control import select_request_owned_c1
    from tests.test_unit_qwen4exp_mtp_sampling import Draft, Target
    from tests.test_unit_qwen4exp_sampling import generator as make_generator

    select_request_owned_c1(monkeypatch)
    drafts = Drafts()

    class Model(Target):
        mixed_taps = None

        def scores(self):
            return target_scores(self.history)

    target = Model()

    class Drafter(Draft):
        taps = None

        def reset(self):
            self.position = 0

        def propose_chain(self, *, start_token, draft_n_max, **_):
            self.position += draft_n_max
            return tuple(NS(token_id=t) for t in drafts.after([*target.history, start_token], draft_n_max))

        def close(self):
            pass

    generator = make_generator(target)
    generator.tokenizer = Tokenizer()
    generator._grammar_tokenizer = generator.tokenizer.grammar
    module = import_module(f"hipengine.generation.{provider_module}")
    provider_class = getattr(module, provider_name)
    config = SpeculativeProviderConfig(provider_class.provider_name, "unused", BUDGET)
    if provider_module == "qwen4_dflash2":
        monkeypatch.setattr(module, "Qwen4DFlash2Draft", lambda runner, path, adaptive: Drafter())
        provider = provider_class(target_generator=generator, config=config)
    else:
        provider = provider_class(target_generator=generator, config=config,
                                  draft_runner=Drafter(), draft_resident=object())
    generator.attach_speculative_provider(provider)
    return Case(provider_module, provider, generator, drafts, route="speculative_mtp")


def qwen4_mtp(monkeypatch, tmp_path):
    return _qwen4(monkeypatch, "qwen4_exp_mtp", "Qwen4ExpMTPTextProvider")


def qwen4_dflash2(monkeypatch, tmp_path):
    return _qwen4(monkeypatch, "qwen4_dflash2", "Qwen4DFlash2Provider")


CASES = {
    "Qwen35DFlash2TextProvider": dflash2,
    "Qwen35EAGLE4TextProvider": eagle4,
    "Qwen35DSpineTextProvider": dspine,
    "LagunaDFlashTextProvider": laguna,
    "MuseGlimmerDFlashTextProvider": muse,
    "MuseGlimmerSoloSpecTextProvider": muse_solospec,
    "FractionalProvider": muse_packed,
    "Gemma4MTPTextProvider": gemma4,
    "Inkling2DSparkProvider": inkling2,
    "Qwen4ExpMTPTextProvider": qwen4_mtp,
    "Qwen4DFlash2Provider": qwen4_dflash2,
}

