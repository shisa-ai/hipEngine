"""Qwen3.5 DFlash2 cycle: token accounting, tap appends and prompt windowing."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from hipengine.runtime.qwen35_gguf_runner import (
    DFlash2HiddenCaptureTargets,
    Qwen35GGUFResidentSession,
)
from hipengine.core.memory import DeviceBuffer
from hipengine.speculative import dflash2_cycle as cycle


def _sure(tokens):
    return cycle.Drafts(tokens, (1.0,) * len(tokens))


def _case(monkeypatch, *, wrong_at, on_device=True):
    """A target that always continues n -> n+1; draft ``wrong_at`` misses."""
    appended, freed, allocated = [], [], []
    native = NS(block_size=8, vocab_size=1000, ctx_len=0, sliding_window=2048,
                config=NS(target_layer_ids=(0, 2), mask_token_id=0))

    def append(ptrs, rows, positions, *, tap_dtype):
        assert len(ptrs) == 2 and list(positions) == list(range(native.ctx_len, native.ctx_len + rows))
        appended.append((rows, tap_dtype))
        native.ctx_len += rows

    native.append_target_taps_device = append
    native.reset_context = lambda: setattr(native, "ctx_len", 0)
    native.skip_to = lambda position: setattr(native, "ctx_len", position)
    session = NS(runner=NS(hidden_size=4), position=0, last_native_spec_target_submitted=on_device)
    session.reset = lambda: setattr(session, "position", 0)
    session.checked = []

    def prefill(ids, **kwargs):
        session.position = len(ids)
        return NS(token_id=100)

    session.prefill = prefill
    session._commit_verify_linear_state_row = lambda k, position: setattr(session, "position", position)

    def propose(_session, _native, _ids, bonus, _runtime, _scored=None):
        return _sure([bonus + i + 1 if i != wrong_at else 9 for i in range(7)])

    def verify(_session, tokens, **kwargs):
        assert kwargs["capture_layer_output_hidden"] == [0, 2]
        rows = len(tokens)
        session.checked.append(rows)
        host = {layer: np.zeros((rows, 4), np.float32) for layer in (0, 2)}
        return NS(token_ids=[tokens[0] + i + 1 for i in range(rows)], layer_output_device_dtype="fp32",
                  layer_output_hidden_device={0: 11, 2: 12} if on_device else None,
                  layer_output_hidden=None if on_device else host)

    def malloc(nbytes, runtime):
        allocated.append(DeviceBuffer(1000 + len(allocated), nbytes))
        return allocated[-1]

    monkeypatch.setattr(cycle, "_propose", propose)
    monkeypatch.setattr(cycle, "verify_qwen35_gguf_native_b2_target", verify)
    monkeypatch.setattr(cycle, "malloc", malloc)
    monkeypatch.setattr(cycle, "free", lambda buffer, runtime: freed.append(buffer))
    monkeypatch.setattr(cycle, "copy_host_array_to_device", lambda *a, **k: None)
    return session, native, appended, allocated, freed


@pytest.mark.parametrize("on_device", [True, False])
@pytest.mark.parametrize("wrong_at", [0, 3, 7])
@pytest.mark.parametrize("budget", [1, 7])
@pytest.mark.parametrize("limit", [0, 1, 20])
def test_cycle_emits_the_target_sequence(monkeypatch, on_device, wrong_at, budget, limit):
    session, native, appended, allocated, freed = _case(
        monkeypatch, wrong_at=wrong_at, on_device=on_device)
    result = cycle.run_dflash2_cycle(
        session, native, prompt_ids=(1, 2, 3), max_new_tokens=limit,
        runtime=NS(device_synchronize=lambda: None), candidate_budget=budget)
    assert result["finished"] and result["output_ids"] == list(range(100, 100 + limit))
    assert appended[0] == (3, "bf16")
    assert all(dtype == "fp32" for _, dtype in appended[1:])
    if limit:
        accepted = result["diagnostics"]["accepted_draft_tokens"]
        # Prefill supplies the first token; every check adds its accepted run plus one.
        assert accepted + len(session.checked) == limit - 1
        # A last check that can add one token only has no use for drafts.
        assert result["draft_forwards"] == len(session.checked) - (session.checked[-1:] == [1])
        # The final block needs no context: nothing drafts after it.
        assert len(appended) == max(1, len(session.checked))
        assert session.position == 3 + limit - 1
    assert freed and sorted(b.ptr for b in freed) == sorted(b.ptr for b in allocated)


@pytest.mark.parametrize("copies", [False, True])
def test_no_draft_is_checked_past_the_last_token_of_the_answer(monkeypatch, copies):
    for limit in range(2, 20):
        session, native, *_ = _case(monkeypatch, wrong_at=7)
        # Text that has occurred before is copied, which has a limit of its own.
        source = NS(propose=lambda ids, most, sure: tuple(ids[-1] + i + 1 for i in range(most)),
                    observe=lambda *args: None) if copies else None
        steps = cycle.iter_dflash2_cycle(
            session, native, prompt_ids=(1, 2, 3), max_new_tokens=limit, copies=source,
            runtime=NS(device_synchronize=lambda: None), candidate_budget=7)
        assert list(steps)[-1]["output_ids"] == list(range(100, 100 + limit))
        # Every draft is right, so all the rows of every check are tokens of the answer.
        assert sum(session.checked) == limit - 1 and max(session.checked) <= 8


def test_confident_prefix_stops_where_the_whole_prefix_becomes_unlikely():
    def rows(*confidence):
        # Two candidates per row; the path takes the better one.
        return np.log([[p, 1.0 - p] for p in confidence]) + 17.0

    assert cycle._likely_prefix(rows(*[.99] * 7)) == pytest.approx([.99 ** (i + 1) for i in range(7)])
    # 0.6 * 0.6 = 0.36 is kept; a third 0.6 gives 0.216.
    assert cycle._likely_prefix(rows(.6, .6, .6, .99, .99, .99, .99)) == pytest.approx([.6, .36])
    # One draft is always verified, however unsure the selector is.
    assert cycle._likely_prefix(np.zeros((7, 16))) == (1 / 16,)


def test_cycle_accounts_for_blocks_of_different_lengths(monkeypatch):
    session, native, appended, _, _ = _case(monkeypatch, wrong_at=7)
    lengths, sizes = iter([2, 7, 1, 4, 7, 7]), []

    def propose(_session, _native, _ids, bonus, _runtime, _scored=None):
        sizes.append(next(lengths))
        return _sure([bonus + i + 1 for i in range(sizes[-1])])

    monkeypatch.setattr(cycle, "_propose", propose)
    result = cycle.run_dflash2_cycle(
        session, native, prompt_ids=(1, 2, 3), max_new_tokens=19,
        runtime=NS(device_synchronize=lambda: None), candidate_budget=7)
    assert result["output_ids"] == list(range(100, 119))
    assert sizes == [2, 7, 1, 4]
    assert result["diagnostics"]["proposed_draft_tokens"] == 14
    assert result["mean_acceptance"] == 1.0
    assert [rows for rows, _ in appended[1:]] == [3, 8, 2]


def test_long_prompt_captures_only_the_draft_window(monkeypatch):
    session, native, appended, allocated, _ = _case(monkeypatch, wrong_at=0)
    native.sliding_window = 5
    seen = []
    inner = session.prefill
    session.prefill = lambda ids, **kw: (seen.append(kw["dflash2_capture"]), inner(ids, **kw))[1]
    assert cycle._prefill_with_taps(
        session, native, tuple(range(12)), [0, 2], NS(device_synchronize=lambda: None)).token_id == 100
    assert (seen[0].start_row, seen[0].rows) == (7, 5)
    assert {b.nbytes for b in allocated} == {5 * 4 * 2}
    assert appended == [(5, "bf16")] and native.ctx_len == 12


@pytest.mark.parametrize("chunk, reads", [
    (None, [(0, 23, 18, 5)]),
    # The target reads every chunk, the drafter gets the last five tokens only.
    (8, [(0, 8, None, 0), (8, 16, None, 0), (16, 23, 18, 5)]),
    (10, [(0, 10, None, 0), (10, 19, 18, 1), (19, 23, 19, 4)]),  # No chunk is shorter than four tokens.
])
def test_a_prompt_is_read_in_the_chunks_of_the_target(monkeypatch, chunk, reads):
    session, native, appended, _, _ = _case(monkeypatch, wrong_at=0)
    native.sliding_window, session.runner.weights = 5, NS(config=NS(ssm_conv_kernel=4))
    seen, done, inner = [], [], session.prefill

    def prefill(ids, **kwargs):
        taps = kwargs.get("dflash2_capture")
        seen.append((kwargs.get("resume", 0), len(ids), *((None, 0) if taps is None else (taps.start_row, taps.rows))))
        assert kwargs["return_logits"] is (len(ids) == 23)
        return inner(ids, **kwargs)

    session.prefill = prefill
    run = NS(start=0, take=lambda at, most: most, done=done.append)
    steps = cycle._read_prompt(session, native, tuple(range(23)), [0, 2], NS(device_synchronize=lambda: None),
                               run, return_logits=True, chunk=chunk)
    for _ in reads[1:]:
        assert next(steps) is None  # Other requests have a turn between two chunks.
    with pytest.raises(StopIteration) as end:
        next(steps)
    assert seen == reads and end.value.value.token_id == 100
    assert sum(rows for rows, _ in appended) == 5 and native.ctx_len == 23
    assert done == [23]  # A state is stored where the run wants it, not after every chunk.


@pytest.mark.parametrize("start_row", [0, 3, 4, 7])
def test_prefill_capture_clips_rows_before_the_window(start_row):
    total, chunk = 10, 4
    copies = []
    runtime = NS(memcpy_async=lambda dst, src, nbytes, kind, stream: copies.append((dst, src, nbytes)))
    targets = DFlash2HiddenCaptureTargets(
        hidden_size=1, rows=total - start_row, start_row=start_row,
        buffers={1: DeviceBuffer(5000, (total - start_row) * 2)})
    for begin in range(0, total, chunk):
        Qwen35GGUFResidentSession._capture_dflash2_prefill_taps(
            None, layer_id=0, src_ptr=100 + begin * 2, chunk_start=begin,
            chunk_rows=min(chunk, total - begin), targets=targets, runtime=runtime)
    covered = {}
    for dst, src, nbytes in copies:
        for offset in range(0, nbytes, 2):
            covered[(dst + offset - 5000) // 2] = (src + offset - 100) // 2
    assert covered == {row - start_row: row for row in range(start_row, total)}


VOCAB, EOS, CLOSE = 40, 39, 30


class _Tokenizer:
    eos_token_id = EOS

    def decode(self, ids, **_):
        return "".join(chr(97 + int(i) % 26) for i in ids)

    def encode(self, text):
        return [ord(c) - 97 for c in text]


def _logits(history):
    """Deterministic target law of the whole history."""
    rng = np.random.default_rng([len(history), *history[-3:]])
    return (rng.normal(size=VOCAB) * 2.0).astype(np.float32)


def _request(**fields):
    from hipengine.generation.registry import GenerationRequest

    base = dict(prompts=((1, 2, 3),), max_tokens=40, temperature=0.0, top_p=1.0, ignore_eos=False)
    return GenerationRequest(**{**base, **fields})


def _ar_reference(request):
    """The resident AR sampled loop, reduced to its selection and finish calls."""
    from hipengine.generation import qwen35_gguf as ar

    tokenizer, prompt = _Tokenizer(), [1, 2, 3]
    params = ar.request_with_tokenizer_eos(request, tokenizer)
    state = ar.row_sampling_state(params, prompt, row_index=0)
    ids, samples = [], []
    while True:
        sample = ar._select_from_gguf_logits(
            NS(logits=_logits(prompt + ids)), params, state, tokenizer)
        ids.append(int(sample.token_id))
        samples.append(sample)
        ar.gguf_queue_json_object_close_if_needed(
            state, tokenizer, ar.gguf_token_text(tokenizer, sample),
            remaining_tokens=request.max_tokens - len(ids))
        if len(ids) >= request.max_tokens or ar.gguf_finished(ids, tokenizer, request):
            telemetry = ar._gguf_telemetry(
                prompt, ids, params, row_index=0, sampling_state=state, forced_sample=sample)
            return ids, samples, ar.gguf_finish_details(ids, tokenizer, params, state), telemetry


def _run_controlled(monkeypatch, request, accuracy):
    from hipengine.generation.qwen35_gguf_dflash2 import TargetControl

    session, native, *_ = _case(monkeypatch, wrong_at=7)
    committed, block, reads = [1, 2, 3], [], []
    rng = np.random.default_rng(5)
    session.prefill = lambda ids, **kw: (
        setattr(session, "position", len(ids)),
        NS(token_id=int(np.argmax(_logits(list(ids)))), logits=_logits(list(ids))))[1]

    def commit(row, position):
        committed.extend(block[: row + 1])
        assert position == len(committed)
        session.position = position

    session._commit_verify_linear_state_row = commit

    def propose(_session, _native, _ids, root, _runtime, _scored=None):
        history, drafts = committed + [root], []
        for _ in range(7):
            guess = int(np.argmax(_logits(history))) if rng.random() < accuracy else 5
            drafts.append(guess)
            history.append(guess)
        return _sure(drafts)

    def verify(_session, tokens, *, require_logits=False, **_):
        block[:] = tokens
        # Multirow checks always publish logits. A lone root can use top-1 only.
        logits = NS(read=read) if len(block) > 1 or require_logits else None
        return NS(token_ids=[int(np.argmax(_logits(committed + block[: i + 1]))) for i in range(len(block))],
                  layer_output_hidden_device={0: 11, 2: 12}, layer_output_hidden=None, layer_output_device_dtype="fp32",
                  logits=logits)

    def read(row, *, runtime):
        reads.append(row)
        return _logits(committed + block[: row + 1])

    monkeypatch.setattr(cycle, "_propose", propose)
    monkeypatch.setattr(cycle, "verify_qwen35_gguf_native_b2_target", verify)
    control = TargetControl(request, (1, 2, 3), _Tokenizer())
    result = None
    for update in cycle.iter_dflash2_cycle(
            session, native, prompt_ids=(1, 2, 3), max_new_tokens=request.max_tokens,
            runtime=NS(device_synchronize=lambda: None), candidate_budget=7, control=control):
        if update is not None:
            result = control.annotate(update)
    return result, reads


THINK = dict(thinking_close_token_ids=(CLOSE, 31), thinking_hard_token_cap=12)
CASES = {
    "greedy": {},
    "sampled": dict(temperature=0.8, seed=7),
    "sampled_filters": dict(temperature=1.1, top_p=0.8, top_k=12, min_p=0.02, seed=3),
    "penalties": dict(repetition_penalty=1.3, presence_penalty=0.4, frequency_penalty=0.2),
    "bias_suppress": dict(logit_bias=((4, 3.0),), suppress_token_ids=(7, 8), min_tokens=20,
                          eos_token_id=EOS),
    "logprobs": dict(logprobs=True, top_logprobs=3),
    "sampled_logprobs": dict(temperature=0.7, seed=1, logprobs=True, top_logprobs=2),
    "stops": dict(stop_token_ids=(11, 12)),
    "forced": dict(forced_tokens_pending=(9, 10, 11)),
    "stop_sequence": dict(temperature=1.5, seed=4, stop_token_sequences=((5,), (6, 7))),
    "ignore_eos": dict(temperature=1.5, seed=4, ignore_eos=True),
}


@pytest.mark.parametrize("accuracy", [0.0, 0.8, 1.0])
@pytest.mark.parametrize("name", [*CASES, "thinking", "thinking_soft", "thinking_sampled"])
def test_controlled_cycle_matches_autoregressive_selection(monkeypatch, name, accuracy):
    fields = CASES.get(name)
    if fields is None:
        fields = {**THINK, **({"temperature": 0.9, "seed": 2} if name == "thinking_sampled" else {}),
                  **({"thinking_soft_close_window": 6} if name == "thinking_soft" else {})}
    request = _request(**fields)
    ids, samples, details, telemetry = _ar_reference(request)
    result, _ = _run_controlled(monkeypatch, request, accuracy)
    assert result["output_ids"] == ids
    assert result["finish_details"].to_json_dict() == details.to_json_dict()
    if request.logprobs:
        assert [t.logprob for t in result["token_logprobs"]] == [s.logprob for s in samples]
    else:
        assert "token_logprobs" not in result
    _assert_same_selection_report(result["decode_state"], telemetry)


def _assert_same_selection_report(reported, telemetry):
    """Both routes describe the same selection; only where it ran may differ."""
    from hipengine.generation.registry import DecodeState

    expected = telemetry.decode_state.to_json_dict()
    actual = DecodeState(**{"phase": expected["phase"], **reported}).to_json_dict()
    where_it_ran = {"sampler_fallback_reason"}
    for name in {*reported, "phase"} - where_it_ran:
        assert actual.get(name) == expected.get(name), name


def test_sampled_last_token_reads_the_lone_root_row(monkeypatch):
    request = _request(temperature=0.7, seed=11, max_tokens=2, ignore_eos=True)
    result, reads = _run_controlled(monkeypatch, request, 1.0)
    assert result["output_ids"] == _ar_reference(request)[0]
    assert reads == [0]


def test_thinking_budget_reads_logits_only_when_a_processor_can_act(monkeypatch):
    request = _request(ignore_eos=True, max_tokens=40, **THINK)
    result, reads = _run_controlled(monkeypatch, request, 1.0)
    # Two forced close tokens and any suppressed EOS; every other row is the raw argmax.
    assert len(result["output_ids"]) == 40 and 2 <= len(reads) <= 5
    assert CLOSE in result["output_ids"]


def test_a_sampled_cycle_refuses_a_block_without_logits(monkeypatch):
    from hipengine.generation.qwen35_gguf_dflash2 import TargetControl

    session, native, *_ = _case(monkeypatch, wrong_at=7)
    session.prefill = lambda ids, **kw: NS(token_id=1, logits=_logits(list(ids)))
    verify = cycle.verify_qwen35_gguf_native_b2_target
    monkeypatch.setattr(cycle, "verify_qwen35_gguf_native_b2_target",
                        lambda *a, **k: NS(**vars(verify(*a, **k)), logits=None))
    control = TargetControl(_request(temperature=0.8, seed=7), (1, 2, 3), _Tokenizer())
    with pytest.raises(RuntimeError, match="published no logits"):
        cycle.run_dflash2_cycle(
            session, native, prompt_ids=(1, 2, 3), max_new_tokens=8,
            runtime=NS(device_synchronize=lambda: None), candidate_budget=7, control=control)


def _unloaded_provider(monkeypatch, *, drafter_hidden=16, **target):
    from types import SimpleNamespace

    from hipengine.generation.qwen35_gguf_dflash2 import Qwen35DFlash2TextProvider
    from hipengine.loading import dflash, qwen35_gguf, safetensors
    from hipengine.speculative.registry import SpeculativeProviderConfig

    geometry = {"block_count": 64, "hidden_size": 16, "vocab_size": 100, "ssm_conv_kernel": 4, **target}
    drafter = SimpleNamespace(
        is_dflash2=True, architecture="DFlash2", block_size=8, num_target_layers=64,
        hidden_size=drafter_hidden, target_hidden_size=target.get("declared_hidden", 16), vocab_size=100, target_layer_ids=(5, 61))
    monkeypatch.setattr(safetensors, "load_weight_index", lambda path: None)
    monkeypatch.setattr(
        dflash, "validate_dflash_drafter_metadata", lambda *a, **k: SimpleNamespace(config=drafter))
    monkeypatch.setattr(
        qwen35_gguf, "qwen35_gguf_config_from_metadata", lambda info: SimpleNamespace(**geometry))
    return Qwen35DFlash2TextProvider(
        SimpleNamespace(weight_index=None, _prepared_max_sequence_length=4096),
        SpeculativeProviderConfig(provider="dflash2", draft_model="unused", candidate_budget=7))


@pytest.mark.parametrize("target", [
    {"vocab_size": 101}, {"hidden_size": 32}, {"block_count": 40},
    # The drafter's own width differs while its declared target width matches.
    {"drafter_hidden": 32}, {"hidden_size": 32, "declared_hidden": 32},
])
def test_a_drafter_for_another_target_is_refused_before_its_weights_load(monkeypatch, target):
    provider = _unloaded_provider(monkeypatch, **target)
    for attempt in (provider._ensure_loaded, provider.capabilities):
        with pytest.raises(ValueError, match="does not fit the target"):
            attempt()


def test_provider_declares_the_request_sizes_it_can_run(monkeypatch):
    limits = _unloaded_provider(monkeypatch).capabilities()["request_limits"]
    assert limits == {"min_prompt_tokens": 4, "workspace_tokens": 10, "max_context_tokens": 4096}


def test_requests_draft_with_weights_that_were_loaded_once(monkeypatch, tmp_path):
    from hipengine.generation import qwen35_gguf_dflash2 as provider_module
    from hipengine.speculative import dflash2_native

    made, closed = [], []

    class Drafter:
        def __init__(self, config, weights, *, runtime, max_context_len, own_context):
            assert weights == {"w": 1} and not own_context
            self.context, self.lent = max_context_len, 0
            made.append(self)

        def grow_context(self, context):
            return context <= 1000  # Longer ones need other buffers.

        def for_another_request(self):
            self.lent += 1
            return (self, self.lent)

        def close(self):
            closed.append(self)

    monkeypatch.setattr(dflash2_native, "DFlash2NativeDrafter", Drafter)
    provider = provider_module.Qwen35DFlash2TextProvider(
        NS(prefix_cache_mode="off"), NS(provider="dflash2", draft_model=tmp_path, candidate_budget=7))
    reads = []
    provider._read_weights = lambda: reads.append(1) or {"w": 1}
    provider._drafter_config = lambda: None
    session = NS(runtime=None)
    provider._ensure_loaded()
    first = provider._make_native(session, 500)
    provider._ensure_loaded()
    assert provider._make_native(session, 800) == (first[0], 2) and len(made) == len(reads) == 1
    assert provider._weights is None  # The host copy is gone once they are on the device.
    assert provider._make_native(session, 2000)[0] is made[1] and closed == [made[0]] and len(reads) == 2
    provider.close()
    assert closed == made
