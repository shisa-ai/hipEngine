"""A processed-argmax cache miss prefills its unaligned tail as a hit would."""

from collections import Counter
from types import SimpleNamespace

import pytest

import hipengine.generation.qwen35_gguf as gguf_generation
from hipengine.generation.qwen35_gguf import Qwen35GGUFResidentModelRunner
from hipengine.generation.sampling import SamplingMode


def _run(monkeypatch, prompt, reused, sink=None, width=0):
    """Return the prefill/step calls that cover ``prompt`` past ``reused``."""

    calls, finishes = [], []
    monkeypatch.setattr(
        gguf_generation, "backend_package_capability",
        lambda backend, name, default=None: (
            {"test-geometry": width} if name == "GGUF_WHOLE_PROMPT_PREFILL_MAX_ROWS"
            else default))
    boundary = len(prompt) // 256 * 256

    class Session:
        position = reused
        runner = SimpleNamespace(
            backend="hip_gfx1151", weights=SimpleNamespace(geometry="test-geometry"))

        def prefill_batch_native(self, prompts, **kwargs):
            calls.append(("packed", tuple(prompts[0]), kwargs.get("return_logits")))
            self.position += len(prompts[0])
            return [SimpleNamespace(logits=[1.0, 2.0])]

        def step(self, token, *, return_logits):
            calls.append(("step", (token,), return_logits))
            self.position += 1
            return SimpleNamespace(logits=[1.0, 2.0])

        def finish_prefix_state_snapshot_in_kernel(self):
            assert self.position == boundary
            return object()

    session = Session()
    runner = object.__new__(Qwen35GGUFResidentModelRunner)
    runner._route_counts = Counter()
    runner._fallback_reasons = Counter()
    row = SimpleNamespace(
        slot=None, lease=SimpleNamespace(session=session),
        sampler_plan=SimpleNamespace(mode=SamplingMode.PROCESSED_ARGMAX),
        prompt_ids=prompt, prefix_reused_tokens=reused, request_id=7,
        mtp2_candidate_budget=3 if sink else 0, prefill_ms=0, prefill_chunk_count=0)
    monkeypatch.setattr(
        "hipengine.generation.qwen35_gguf._gguf_single_row_block_table_prefill_required",
        lambda session: True)
    for name, value in {
        "_prepare_sampled_prefill": lambda row: (None, None),
        "_begin_mtp2_prompt_streaming": lambda rows: (sink,),
        "_packed_execution_owner": lambda session: session,
        # The kernel can capture any boundary the offered chunk reaches.
        "_begin_in_kernel_prefix_snapshot": lambda row, *, chunk_abs_start, chunk: (
            (object(), boundary)
            if chunk_abs_start < boundary <= chunk_abs_start + len(chunk) else (None, 0)),
        "_register_in_kernel_prefix_snapshot": lambda *a, **kw: None,
        "_refresh_prefix_cache_at_prompt_boundary": lambda *a: None,
        "_refresh_prefix_cache": lambda row: None,
        "_finish_mtp2_prompt_streaming": lambda *a, **kw: None,
        "_prefix_phase_add": lambda *a: None,
        "_finish_sampled_prefill": lambda *a, **kw: finishes.append(kw),
    }.items():
        monkeypatch.setattr(runner, name, value)
    runner._prefill_processed_argmax_chunk(row, prompt[reused:], final_chunk=True)
    assert session.position == len(prompt)
    return calls, finishes


@pytest.mark.parametrize("length", [258, 420, 511, 720, 1383])
def test_miss_tail_uses_the_same_call_as_a_hit(monkeypatch, length) -> None:
    prompt = tuple(range(length))
    boundary = length // 256 * 256
    miss, miss_finish = _run(monkeypatch, prompt, 0)
    hit, hit_finish = _run(monkeypatch, prompt, boundary)
    assert hit == [("packed", prompt[boundary:], True)]
    assert miss == [("packed", prompt[:boundary], False), *hit]
    assert miss_finish == hit_finish == [{"native_compact_prefill": True}]


@pytest.mark.parametrize("length", [258, 420, 1006])
def test_draft_sink_miss_tail_uses_the_same_call_as_a_hit(monkeypatch, length) -> None:
    prompt = tuple(range(length))
    boundary = length // 256 * 256
    sink = object()
    miss, _ = _run(monkeypatch, prompt, 0, sink)
    hit, _ = _run(monkeypatch, prompt, boundary, sink)
    assert hit == [("packed", prompt[boundary:], True)]
    assert miss == [("packed", prompt[:boundary], False), *hit]


@pytest.mark.parametrize("sink", [None, object()])
@pytest.mark.parametrize("width,length", [(256, 1006), (256, 420), (512, 1400), (1024, 1006)])
def test_miss_is_cut_to_the_row_cap(monkeypatch, sink, width, length) -> None:
    prompt = tuple(range(length))
    boundary = length // 256 * 256
    miss, _ = _run(monkeypatch, prompt, 0, sink, width)
    assert [len(tokens) for _, tokens, _ in miss] == [
        *[min(width, boundary - at) for at in range(0, boundary, width)], length - boundary]
    assert tuple(token for _, tokens, _ in miss for token in tokens) == prompt
    assert [logits for *_, logits in miss] == [False] * (len(miss) - 1) + [True]


def test_one_token_tail_steps_on_both_paths(monkeypatch) -> None:
    prompt = tuple(range(257))
    miss, miss_finish = _run(monkeypatch, prompt, 0)
    hit, hit_finish = _run(monkeypatch, prompt, 256)
    assert miss[1:] == hit == [("step", (256,), True)]
    assert miss_finish == hit_finish == [{"native_compact_prefill": False}]


def test_aligned_prompt_has_no_tail(monkeypatch) -> None:
    prompt = tuple(range(512))
    calls, _ = _run(monkeypatch, prompt, 0)
    assert calls == [("packed", prompt, True)]
