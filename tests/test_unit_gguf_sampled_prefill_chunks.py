"""Sampled prompts: a cache hit repeats the calls a miss made from that boundary.

The same calls on the same state give the same logits, so a seed picks the same tokens
whether or not the prefix was cached.
"""

from collections import Counter
from types import SimpleNamespace

import pytest

import hipengine.generation.qwen35_gguf as gguf_generation
from hipengine.generation.qwen35_gguf import Qwen35GGUFResidentModelRunner


class _Run:
    """Feed a prompt past ``reused`` to the sampled route in scheduler chunks."""

    def __init__(self, monkeypatch, prompt, reused=0, *, sink=None, native=False, chunk=256,
                 width=0, cached=True, int8=False, refuse=(), one_slot=False):
        _Run.latest = self
        self.calls, self.finishes, self.captures, self.sampled = [], [], [], []
        self.sinks, self.resets, run = [], 0, self
        monkeypatch.setattr(
            gguf_generation, "backend_package_capability",
            lambda backend, name, default=None: (
                {"test-geometry": width} if name == "GGUF_WHOLE_PROMPT_PREFILL_MAX_ROWS"
                else default))

        class Session:
            position = reused
            kv_attention_source = "int8_direct" if int8 else None
            runner = SimpleNamespace(
                backend="hip_gfx1151", weights=SimpleNamespace(geometry="test-geometry"))

            def prefill_batch_native(self, prompts, **kwargs):
                if len(prompts[0]) in refuse:
                    raise NotImplementedError("shape")
                assert kwargs["full_prompt_lengths"] == [len(prompt)]
                wants = kwargs["return_logits"] or kwargs.get("require_logits", False)
                assert kwargs["sample_output"] is wants
                assert not (native and kwargs["return_logits"])
                if sink is not None and row.mtp2_candidate_budget:
                    assert kwargs["target_hidden_chunk_sinks"] == (sink,)
                    assert kwargs["target_hidden_chunk_starts"] == (self.position - reused,)
                    assert kwargs["finish_target_hidden_sinks"] is False
                run.calls.append(("packed", self.position, len(prompts[0]), wants))
                self.position += len(prompts[0])
                return [SimpleNamespace(logits=[1.0, 2.0])]

            def prefill(self, tokens, *, return_logits):
                run.calls.append(("scalar", self.position, len(tokens), return_logits or native))
                self.position += len(tokens)
                return SimpleNamespace(logits=[1.0, 2.0])

            def step(self, token, *, return_logits):
                run.calls.append(("step", self.position, 1, return_logits or native))
                self.position += 1
                return SimpleNamespace(logits=[1.0, 2.0])

            def reset(self):
                self.position, run.resets = 0, run.resets + 1

            def sample_native_from_packed_logits(self, index, request, state, *, output_session):
                assert (index, output_session) == (0, self)
                run.sampled.append("packed")
                return "sample"

            def sample_native_from_last_logits(self, request, state):
                run.sampled.append("last")
                return "sample"

        session = self.session = Session()
        runner = object.__new__(Qwen35GGUFResidentModelRunner)
        runner._route_counts, runner._fallback_reasons = Counter(), Counter()
        runner._resident_batch_owner = None if one_slot else session
        last = len(prompt) // 256 * 256
        row = self.row = SimpleNamespace(
            slot=None, lease=SimpleNamespace(session=session), native_sampler=native,
            prompt_ids=prompt, prefix_reused_tokens=reused, request_id=7, native_sampled=True,
            incremental_prefill=None, mtp2_candidate_budget=3 if sink else 0,
            mtp2_prompt_fallback_reason=None, prefill_ms=0, prefill_chunk_count=0,
            prompt_run=SimpleNamespace(last=last, done=lambda end: end == last and self.captures.append(end))
            if cached else None)
        for name, value in {
            "_prepare_sampled_prefill": lambda row: (None, None),
            "_begin_mtp2_prompt_streaming": lambda rows: (sink,),
            "_finish_mtp2_prompt_streaming":
                lambda rows, sinks, *, success: self.sinks.append(success),
            "_prefix_phase_add": lambda *a: None,
            "_finish_sampled_prefill": lambda row, result, **kw: self.finishes.append(kw),
        }.items():
            monkeypatch.setattr(runner, name, value)
        for start in range(0, len(prompt), chunk):
            end = min(start + chunk, len(prompt))
            if end > reused:
                runner._prefill_sampled_chunk(
                    row, prompt[max(start, reused):end], final_chunk=end == len(prompt))
        assert session.position == len(prompt)
        assert [call[-1] for call in self.calls].count(True) == 1 and self.calls[-1][-1]
        assert len(self.finishes) == 1
        assert row.prefill_chunk_count == len(self.calls) and row.prefill_ms > 0


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("sink", [None, object()])
@pytest.mark.parametrize("chunk", [256, 1024])
@pytest.mark.parametrize("length", [257, 258, 420, 511, 720, 1383, 2500])
def test_a_hit_repeats_the_calls_of_a_miss(monkeypatch, length, chunk, sink, native) -> None:
    prompt = tuple(range(length))
    options = dict(sink=sink, native=native, chunk=chunk)
    miss = _Run(monkeypatch, prompt, **options)
    # Every boundary the scheduler stops at, and the prompt's own, which is captured.
    last = length // 256 * 256
    captured = last in [start for _, start, _, _ in miss.calls]
    assert miss.captures == ([last] if captured else [])
    assert captured or (sink is not None and length - last == 1 and chunk > 256)
    for boundary in {*range(chunk, length, chunk), *([last] if captured else [])}:
        hit = _Run(monkeypatch, prompt, boundary, **options)
        assert hit.calls == [call for call in miss.calls if call[1] >= boundary]
        assert (hit.finishes, hit.sampled) == (miss.finishes, miss.sampled)
    assert len(miss.sampled) == native
    assert miss.sinks == ([True] if sink is not None else [])


@pytest.mark.parametrize("sink", [None, object()])
@pytest.mark.parametrize("width,length", [(256, 1006), (256, 420), (512, 1400), (1024, 1006)])
def test_a_prompt_in_one_piece_is_cut_to_the_row_cap(monkeypatch, sink, width, length) -> None:
    """Direct INT8 cannot stop between scheduler chunks, but still stops at the boundary."""

    prompt, boundary = tuple(range(length)), length // 256 * 256
    run = _Run(monkeypatch, prompt, sink=sink, width=width, int8=True)
    assert [rows for _, _, rows, _ in run.calls] == [
        *[min(width, boundary - at) for at in range(0, boundary, width)], length - boundary]
    assert run.captures == [boundary]


@pytest.mark.parametrize("native", [False, True])
def test_one_slot_takes_the_scalar_prefill_only_for_a_whole_prompt(monkeypatch, native) -> None:
    short = _Run(monkeypatch, tuple(range(200)), one_slot=True, native=native)
    assert short.calls == [("scalar", 0, 200, True)]
    assert short.sampled == (["last"] if native else [])
    longer = _Run(monkeypatch, tuple(range(300)), one_slot=True, native=native)
    assert longer.calls == [("packed", 0, 256, False), ("packed", 256, 44, True)]


def test_a_prompt_that_is_not_cached_is_not_cut(monkeypatch) -> None:
    run = _Run(monkeypatch, tuple(range(700)), cached=False, chunk=1024)
    assert run.calls == [("packed", 0, 700, True)] and run.captures == []


def test_a_one_token_tail_takes_a_decode_step(monkeypatch) -> None:
    run = _Run(monkeypatch, tuple(range(257)), native=True, chunk=1024)
    assert run.calls == [("packed", 0, 256, False), ("step", 256, 1, True)]
    assert run.sampled == ["last"]
    assert run.finishes == [{"native_compact_prefill": False, "native_sample": "sample"}]


@pytest.mark.parametrize("sink", [None, object()])
def test_a_refused_chunk_runs_the_prompt_in_one_piece(monkeypatch, sink) -> None:
    run = _Run(monkeypatch, tuple(range(600)), sink=sink, refuse=(256,))
    assert run.resets == 1 and run.calls == [("packed", 0, 512, False), ("packed", 512, 88, True)]
    assert run.row.mtp2_candidate_budget == 0
    assert run.sinks == ([False] if sink is not None else [])


def test_a_refused_suffix_is_an_error(monkeypatch) -> None:
    """The reused tokens cannot be prefilled again, so there is nothing to fall back to."""

    with pytest.raises(NotImplementedError):
        _Run(monkeypatch, tuple(range(600)), 256, refuse=(256,))
    failed = _Run.latest
    # The boundary at 512 was never reached, so nothing may offer it to others.
    assert failed.captures == [] and failed.finishes == [] and failed.calls == []
    assert failed.row.prefill_chunk_count == 0
