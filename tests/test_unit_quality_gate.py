"""Model-quality gate scoring: teacher forcing alignment and the 4.2 verdict."""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import quality_gate as gate

ROOT = Path(__file__).resolve().parents[1]
VOCAB = 16


def _logits_for(token: int, *, margin: float = 4.0) -> np.ndarray:
    row = np.zeros(VOCAB, dtype=np.float32)
    row[token] = margin
    return row


class _Runner:
    """Predicts ``(fed + 1) % VOCAB`` and records every fed token."""

    def __init__(self) -> None:
        self.fed: list[int] = []
        self.prefills: list[list[int]] = []

    def reset(self) -> None:
        self.fed.clear()

    def prefill(self, ids):
        self.prefills.append(list(ids))
        return SimpleNamespace(logits=_logits_for((ids[-1] + 1) % VOCAB))

    def step(self, token):
        self.fed.append(int(token))
        return SimpleNamespace(logits=_logits_for((int(token) + 1) % VOCAB))


def test_teacher_force_feeds_gold_and_scores_the_next_token() -> None:
    runner = _Runner()
    trajectory = gate.teacher_force(runner, [3, 4], [5, 6, 7, 9])
    # Prefill predicts gold[0]; each step feeds gold[i-1]; the last is never fed.
    assert runner.prefills == [[3, 4]]
    assert runner.fed == [5, 6, 7]
    assert trajectory.argmax == [5, 6, 7, 8]
    expected_hit = -float(gate.log_softmax(_logits_for(0))[0])
    assert trajectory.nll[:3] == pytest.approx([expected_hit] * 3)
    assert trajectory.nll[3] > expected_hit  # 9 was not the predicted token
    assert trajectory.finite


def test_non_finite_logits_are_flagged() -> None:
    trajectory = gate.Trajectory()
    row = _logits_for(1)
    row[2] = np.nan
    trajectory.add(row, 1)
    assert not trajectory.finite


def _trajectory(nll, argmax=None, salt="") -> gate.Trajectory:
    return gate.Trajectory(nll=list(nll), argmax=list(argmax or [0] * len(nll)),
                           row_sha256=[f"{salt}{i}" for i in range(len(nll))])


def _evaluate(deltas_by_item, *, categories=None, repeats=3, retrieval=None,
              reference_argmax=None, candidate_argmax=None, salts=None, extra=()):
    items, reference, candidate = [], {}, {}
    for index, (pid, deltas) in enumerate(deltas_by_item.items()):
        base = [1.0] * len(deltas)
        items.append({"id": pid, "category": (categories or {}).get(pid, "general"),
                      "gold_ids": [0] * len(deltas), "extra": pid in extra})
        reference[pid] = _trajectory(base, (reference_argmax or {}).get(pid))
        candidate[pid] = _trajectory([b + d for b, d in zip(base, deltas)],
                                     (candidate_argmax or {}).get(pid))
    runs = [candidate]
    for repeat in range(1, repeats):
        salt = (salts or {}).get(repeat, "")
        runs.append({pid: _trajectory(t.nll, t.argmax, salt) for pid, t in candidate.items()})
    return gate.evaluate(items, retrieval_spans=retrieval or {}, candidate_repeats=runs,
                         reference=reference)


@pytest.mark.parametrize(
    ("delta", "passed"),
    [(0.004, True), (0.006, False), (-0.2, True), (0.5, False)],
)
def test_mean_delta_nll_limit_both_sides_and_far_away(delta, passed) -> None:
    verdict = _evaluate({"a": [delta] * 10, "b": [delta] * 10})
    assert verdict["checks"]["gold_nll_mean"] is passed
    assert verdict["delta_nll_mean"] == pytest.approx(delta)
    assert verdict["perplexity_ratio"] == pytest.approx(math.exp(delta))


def test_one_category_above_its_limit_fails_even_when_the_mean_passes() -> None:
    deltas = {"code": [0.03] * 10, **{f"other{i}": [0.0] * 10 for i in range(9)}}
    categories = {"code": "code", **{f"other{i}": "general" for i in range(9)}}
    verdict = _evaluate(deltas, categories=categories)
    assert verdict["checks"]["gold_nll_mean"] is True  # 0.003 overall
    assert verdict["checks"]["gold_nll_categories"] is False
    assert verdict["failing_categories"] == ["code"]
    assert verdict["passed"] is False


def test_category_just_under_its_limit_passes() -> None:
    deltas = {"code": [0.019] * 10, **{f"other{i}": [-0.01] * 10 for i in range(9)}}
    categories = {"code": "code", **{f"other{i}": "general" for i in range(9)}}
    verdict = _evaluate(deltas, categories=categories)
    assert verdict["checks"]["gold_nll_categories"] is True


def test_extra_texts_sharpen_their_category_without_diluting_the_others() -> None:
    texts = {"code": [0.015] * 40, "mixed": [0.0] * 20}
    categories = {"code": "code", "mixed": "mixed", "more": "mixed"}
    alone = _evaluate(texts, categories=categories)
    both = _evaluate({**texts, "more": [0.012] * 60}, categories=categories, extra=("more",))
    assert both["delta_nll_by_category"]["mixed"] == pytest.approx(0.009)  # All 80 tokens count here.
    assert alone["delta_nll_mean"] == pytest.approx(0.01)
    assert both["delta_nll_mean"] == pytest.approx((40 * 0.015 + 20 * 0.009) / 60)
    assert both["gold_tokens"] == 120


@pytest.mark.parametrize(
    ("texts", "reading"),
    [
        ([0.030, 0.032, 0.031, 0.033], "worse"),
        ([0.010, 0.012, 0.011, 0.013], "slightly_worse"),
        ([-0.010, -0.012, -0.011, -0.013], "better"),
        ([0.004, -0.004, 0.003, -0.002], "rounding"),
        ([0.0, 0.0, 0.0], "rounding"),
        ([0.05, -0.03, 0.04, -0.01], "unclear"),  # Could still hide more than the limit.
        ([0.017, 0.031], "unclear"),  # Two texts never settle it,
        ([0.03], "unclear"),  # and one says nothing about the next.
    ],
)
def test_reading_separates_a_shift_from_rounding(texts, reading) -> None:
    verdict = _evaluate({f"t{i}": [d] * 10 for i, d in enumerate(texts)})
    category = verdict["categories"]["general"]
    assert category["reading"] == reading
    assert category["texts"] == len(texts) and category["tokens"] == 10 * len(texts)
    assert category["delta_nll_mean"] == pytest.approx(np.mean(texts))


def test_margin_is_the_t_interval_of_the_text_means_and_never_decides() -> None:
    texts = [0.05, -0.03, 0.06, 0.02]
    verdict = _evaluate({f"t{i}": [d] * 10 for i, d in enumerate(texts)})
    category = verdict["categories"]["general"]
    assert category["margin"] == pytest.approx(3.182 * np.std(texts, ddof=1) / 2, rel=1e-3)
    assert category["reading"] == "unclear"
    assert verdict["checks"]["gold_nll_categories"] is False  # 0.025 is above the limit all the same.
    assert verdict["overall"]["texts"] == 4


def test_a_longer_text_counts_for_more_in_the_margin() -> None:
    mean, margin = gate.mean_and_margin([0.0, 0.1], [3.0, 1.0])
    assert mean == pytest.approx(0.025)
    assert margin == pytest.approx(12.706 * math.sqrt(2 * ((0.75 * 0.025) ** 2 + (0.25 * 0.075) ** 2)))
    assert gate.mean_and_margin([0.1], [1.0]) == (pytest.approx(0.1), None)


def test_retrieval_needs_at_least_the_reference_count() -> None:
    spans = {"r": [[0], [1]]}
    fewer = _evaluate({"r": [0.0, 0.0]}, retrieval=spans,
                      reference_argmax={"r": [0, 0]}, candidate_argmax={"r": [0, 7]})
    assert fewer["retrieval"]["reference_correct"] == 2
    assert fewer["retrieval"]["candidate_correct"] == 1
    assert fewer["checks"]["retrieval"] is False
    more = _evaluate({"r": [0.0, 0.0]}, retrieval=spans,
                     reference_argmax={"r": [0, 7]}, candidate_argmax={"r": [0, 0]})
    assert more["checks"]["retrieval"] is True


@pytest.mark.parametrize('count', [1, 2])
def test_short_screens_cannot_claim_determinism(count):
    result = _evaluate({'a': [0.]}, repeats=count)
    assert result['checks']['determinism'] is None
    assert result['status'] == 'screen' and result['passed'] is False
    assert _evaluate({'a': [0.1]}, repeats=count)['status'] == 'failed'


def test_repeat_coverage_is_not_vacuous():
    items = [{'id': 'a', 'category': 'c', 'gold_ids': [0]}]
    whole = {'a': _trajectory([1.])}
    for runs in ([whole, {}, whole], [whole, whole, {'a': _trajectory([])}]):
        with pytest.raises(gate.GateError, match='coverage'):
            gate.evaluate(items, retrieval_spans={}, reference=whole, candidate_repeats=runs)
    limited = gate.evaluate(items, retrieval_spans={}, reference=whole, candidate_repeats=[whole]*3, limited=True)
    assert limited['status'] == 'screen' and limited['passed'] is False


@pytest.mark.parametrize('nemo', [False, True])
@pytest.mark.parametrize(('args', 'status', 'code'), [
    ([], 'passed', 0), (['--limit', '1'], 'screen', 3),
    (['--repeats', '1'], 'screen', 3), (['--repeats', '2'], 'screen', 3),
])
def test_quality_runners_report_screen_separately(monkeypatch, tmp_path, nemo, args, status, code):
    import json
    from scripts import nemochonk_quality_gate

    runner = nemochonk_quality_gate if nemo else gate
    items = [{'id': 'a', 'category': 'general', 'gold_ids': [0]}]
    ref = {'a': _trajectory([1.0])}
    workers = []

    def fake_arm(worker, options, *data):
        workers.append(worker)
        if worker is runner._reference_arm:
            return {'manifest_sha256': 'strict'}, items, {}, ref
        assert data == (items,)
        result = ({'manifest_sha256': 'candidate'}, [ref] * options.repeats)
        return (*result, [{'task': 'tools', 'passed': True}]) if nemo else result

    monkeypatch.setattr(runner, 'isolated_arm', fake_arm)
    monkeypatch.setattr(runner, '_git', lambda *args: '')
    path = tmp_path / 'result.json'
    assert runner.main(['--model', 'fake', '--output', str(path), *args]) == code
    assert workers == [runner._reference_arm, runner._candidate_arm]
    report = json.loads(path.read_text())
    assert report['status'] == status and report['passed'] is (code == 0)


def test_repeats_must_be_bit_identical() -> None:
    assert _evaluate({"a": [0.0]}, repeats=3)["checks"]["determinism"] is True
    verdict = _evaluate({"a": [0.0]}, repeats=3, salts={2: "x"})
    assert verdict["checks"]["determinism"] is False
    assert verdict["determinism"]["mismatches"] == [{"repeat": 2, "id": "a"}]


def test_repeats_leave_out_the_extra_texts() -> None:
    items = [{"id": "a", "category": "c", "gold_ids": [0], "extra": False},
             {"id": "b", "category": "c", "gold_ids": [0], "extra": True}]
    assert [item["id"] for item in gate.repeated_items(items)] == ["a"]
    whole = {"a": _trajectory([1.0]), "b": _trajectory([1.0])}
    verdict = gate.evaluate(items, retrieval_spans={}, reference=whole, candidate_repeats=[whole, {"a": whole["a"]}, {"a": whole["a"]}])
    assert verdict["checks"]["determinism"] is True
    assert verdict["determinism"] == {"repeats": 3, "texts": 1, "mismatches": []}
    assert verdict["categories"]["c"]["texts"] == 2


def test_top1_agreement_is_reported_but_never_decides() -> None:
    verdict = _evaluate({"a": [0.0, 0.0]}, reference_argmax={"a": [1, 2]},
                        candidate_argmax={"a": [3, 4]})
    assert verdict["diagnostics"]["top1_agreement"] == 0.0
    assert verdict["passed"] is True


def test_retrieval_gold_tokens_mark_each_answer_span() -> None:
    ids, spans = gate.retrieval_gold_tokens(lambda text: [ord(c) for c in text], [42, 7])
    assert "".join(map(chr, ids)) == "1: 42\n2: 7"
    assert ["".join(chr(ids[i]) for i in span) for span in spans] == ["42", "7"]


def test_committed_gold_corpus_covers_the_category_suite() -> None:
    base = gate.DEFAULT_GOLD[0]
    items = gate.load_gold(base)
    suite = [json.loads(line) for line in
             (ROOT / "benchmarks/prompts/mtpbench-code-general-ja.jsonl").read_text().splitlines()]
    assert [(i.id, i.category) for i in items] == [(r["id"], r["category"]) for r in suite]
    assert all(len(i.gold_text) > 200 for i in items)
    assert not any(i.extra for i in items)
    both = gate.load_gold(*gate.DEFAULT_GOLD)
    assert both[:len(items)] == items and all(i.extra and len(i.gold_text) > 150 for i in both[len(items):])
    assert Counter(i.category for i in both) == {"code": 4, "general_en": 14, "general_ja": 14, "mixed_ja_en": 16}
    retrieval = gate.load_retrieval(gate.DEFAULT_RETRIEVAL)
    assert retrieval and all(i.is_retrieval and i.category == gate.RETRIEVAL_CATEGORY
                             for i in retrieval)


def test_gold_rows_without_gold_text_are_refused(tmp_path) -> None:
    path = tmp_path / "gold.jsonl"
    path.write_text(json.dumps({"id": "x", "category": "c", "messages": []}) + "\n")
    with pytest.raises(gate.GateError, match="no gold text"):
        gate.load_gold(path)


def test_the_same_id_in_two_gold_files_is_refused(tmp_path) -> None:
    path = tmp_path / "gold.jsonl"
    path.write_text(json.dumps({"id": "x", "category": "c", "messages": [], "gold": "text"}) + "\n")
    with pytest.raises(gate.GateError, match="duplicate ids"):
        gate.load_gold(path, path)


def test_inkling_gate_uses_public_tokenizer_and_single_user_template():
    from hipengine.generation.inkling2_gguf import Inkling2GGUFGenerator
    from scripts.inkling2_gguf_task_check import _PREFIX, _SUFFIX

    generator = Inkling2GGUFGenerator.__new__(Inkling2GGUFGenerator)
    generator.tokenize = lambda text: tuple(map(ord, text))
    user = {'role': 'user', 'content': 'hi'}
    item = gate.GoldItem('test', 'chat', (user,), 'yes')
    items, spans = gate.encode_items(generator, [item], [])
    assert items[0]['prompt_ids'] == list(map(ord, _PREFIX + 'hi' + _SUFFIX))
    assert items[0]['gold_ids'] == list(map(ord, 'yes')) and not spans
    with pytest.raises(gate.GateError, match='single user'):
        gate.encode_items(generator, [gate.GoldItem('multi', 'chat', (user, user), 'yes')], [])


@pytest.mark.parametrize('count', [1, 3, 4, 5, 7])
def test_inkling_gate_chunks_prompt_and_closes_each_session(count):
    from hipengine.generation.inkling2_gguf import Inkling2GGUFGenerator

    calls = []

    class Session:
        def __init__(self, capacity):
            calls.append(('open', capacity))

        def prefill_block(self, ids, *, logits):
            calls.append(('block', list(ids), logits))
            return _logits_for(ids[-1] + 1) if logits else None

        def step(self, token, *, logits=True):
            calls.append(('step', token, logits))
            if token == 15:
                raise RuntimeError('step failed')
            return _logits_for(token + 1)

        def close(self):
            calls.append(('close',))

    generator = Inkling2GGUFGenerator.__new__(Inkling2GGUFGenerator)
    generator.model = SimpleNamespace(session=Session)
    generator.prefill_block_width = 3
    generator.max_sequence_length = count + 3
    item = dict(id='row', prompt_ids=list(range(count)), gold_ids=[count, 10, 11])
    result = gate.run_arm(generator, [item], label='test')['row']
    assert result.argmax == [count, count + 1, 11]
    assert calls[0] == ('open', count + 2)
    assert calls[-3:] == [('step', count, True), ('step', 10, True), ('close',)]
    assert [c[-1] for c in calls[1:-3]] == [False] * ((count - 1) // 3) + [True]
    with pytest.raises(RuntimeError, match='step failed'):
        gate.run_arm(generator, [dict(item, gold_ids=[15, 1])], label='test')
    assert calls[-1] == ('close',)
    with pytest.raises(gate.GateError, match='context'):
        gate.run_arm(generator, [dict(item, gold_ids=[1] * 4)], label='test')


def test_muse_gate_renders_low_effort_instead_of_unsupported_off():
    from hipengine.generation.muse_glimmer_gguf import MuseGlimmerGGUFGenerator

    generator = object.__new__(MuseGlimmerGGUFGenerator)
    generator.tokenizer = SimpleNamespace(chat_template='', encode=lambda text: list(text.encode()))
    user = {'role': 'user', 'content': 'Give a one-word answer.'}
    item = gate.GoldItem('muse', 'chat', (user,), 'yes')
    items, _ = gate.encode_items(generator, [item], [])
    expected = generator.render_chat_prompt([user], reasoning_strength='low')
    assert bytes(items[0]['prompt_ids']).decode() == expected
    assert bytes(items[0]['gold_ids']).decode() == 'yes'


def test_muse_gate_feeds_gold_with_remaining_step_budget():
    from hipengine.generation.muse_glimmer_gguf import MuseGlimmerGGUFGenerator

    calls = []
    generator = object.__new__(MuseGlimmerGGUFGenerator)
    session = SimpleNamespace(
        reset=lambda: calls.append('reset'),
        prefill=lambda ids: _logits_for(ids[-1] + 1),
        decode_step=lambda token, *, remaining_steps: (
            calls.append((token, remaining_steps)) or _logits_for(token + 1)),
    )
    generator._ensure_session = lambda: session
    item = dict(id='row', prompt_ids=[2, 3], gold_ids=[4, 10, 11])
    result = gate.run_arm(generator, [item], label='test')['row']
    assert result.argmax == [4, 5, 11]
    assert calls == ['reset', (4, 2), (10, 1)]


def test_gemma4_gate_uses_the_profile_runner_for_prefill_and_gold_steps():
    from hipengine.generation.gemma4_gguf import Gemma4GGUFGenerator

    calls = []
    generator = object.__new__(Gemma4GGUFGenerator)
    generator.backend = "hip_gfx1151"
    runner = SimpleNamespace(
        reset=lambda: calls.append("reset"),
        forward=lambda ids: calls.append(ids) or _logits_for(ids[-1] + 1),
        next_token=np.argmax,
    )
    generator._ensure_runner = lambda: runner
    result = gate.teacher_force(gate.forcing_runner(generator), [2, 3], [4, 10, 11])
    assert calls == ["reset", [2, 3], [4], [10]]
    assert result.argmax == [4, 5, 11]


def test_qwen35_gate_prefills_through_the_serving_call() -> None:
    from hipengine.generation.qwen35_gguf import Qwen35GGUFBringupGenerator

    calls = []

    class Session:
        def reset(self):
            calls.append("reset")

        def prefill_batch_native(self, prompts, *, sessions, full_prompt_lengths,
                                 return_logits, require_logits):
            assert sessions == [self] and return_logits and require_logits
            calls.append(("prefill", prompts, full_prompt_lengths))
            return [SimpleNamespace(logits=np.array([0.0, 1.0, 0.0, 0.0]))]

        def step(self, token, *, return_logits):
            assert return_logits
            calls.append(("step", token))
            return SimpleNamespace(logits=np.array([0.0, 0.0, 1.0, 0.0]))

    generator = object.__new__(Qwen35GGUFBringupGenerator)
    generator._get_shared_runner = lambda: "runner"
    generator._acquire_shared_session = lambda runner, pool_name: (Session(), "key", False)
    result = gate.teacher_force(gate.forcing_runner(generator), [3, 3], [1, 2])
    assert calls == ["reset", ("prefill", [[3, 3]], [2]), ("step", 1)]
    assert result.argmax == [1, 2]


@pytest.mark.parametrize('scope,rows,quant,owner', [
    ('decode', 1, 'gguf_iq3_s', 'local32_gemv_bf16_bf16_out'),
    ('prefill', 32, 'gguf_q3_k', 'dense_wmma_w4a16_prefill_coop_bf16_bf16_out'),
])
def test_iq_pin_experiment_changes_only_the_candidate_and_requires_a_witness(monkeypatch, scope, rows, quant, owner):
    from hipengine.runtime import gguf_linear as gl
    from hipengine.runtime.qwen35_gguf_runner import Qwen35GGUFResidentSession as Session

    method = '_iq_dense_decode_strict_slots' if scope == 'decode' else '_iq_dense_mmq_strict_slots'
    monkeypatch.setattr(Session, method, lambda self: ('slot',))
    session = object.__new__(Session)
    monkeypatch.setattr(gl, '_record_gguf_linear_dispatch', lambda **kw: None)
    for candidate in (False, True):
        identity = {}
        with gate.iq_pin_probe(scope, identity, candidate=candidate):
            assert getattr(session, method)() == (() if candidate else ('slot',))
            gl._record_gguf_linear_dispatch(quant=quant, rows=rows, variant=owner if candidate else 'gemv_bf16_bf16_out')
        assert getattr(session, method)() == ('slot',)
        assert identity['iq_pin_probe']['unpin'] == candidate
    with pytest.raises(gate.GateError, match='witness'):
        with gate.iq_pin_probe(scope, {}, candidate=True):
            getattr(session, method)()
    assert getattr(session, method)() == ('slot',)
    with pytest.raises(gate.GateError, match='witness'):
        with gate.iq_pin_probe(scope, {}, candidate=True):
            getattr(session, method)()
            gl._record_gguf_linear_dispatch(quant=quant, rows=rows, variant='unrelated')


def test_a_generator_without_a_forcing_runner_is_refused_by_name() -> None:
    with pytest.raises(gate.GateError, match="reset, prefill, step"):
        gate.forcing_runner(SimpleNamespace(runner=None))


def test_position_buckets_split_delta_nll_and_top1_by_position_and_category() -> None:
    deltas = {
        "code": [0.01] * 20,
        "general": [0.02] * 20,
    }
    categories = {"code": "code", "general": "general"}
    verdict = _evaluate(
        deltas,
        categories=categories,
        reference_argmax={"code": [0] * 20, "general": [0] * 20},
        candidate_argmax={"code": [1] * 20, "general": [0] * 20},
    )
    buckets = verdict["position_buckets"]
    assert buckets["0-16"]["rows"] == 32
    assert buckets["16-64"]["rows"] == 8
    assert buckets["64-256"]["rows"] == 0
    assert buckets["0-16"]["mean_nll_delta"] == pytest.approx(0.015)
    assert buckets["16-64"]["mean_nll_delta"] == pytest.approx(0.015)
    assert buckets["0-16"]["top1_agreement_pct"] == pytest.approx(50.0)
    assert verdict["position_buckets_by_category"]["code"]["buckets"]["0-16"]["rows"] == 16
    assert verdict["position_buckets_by_category"]["general"]["buckets"]["16-64"]["rows"] == 4
    assert verdict["position_buckets_definition"][-1]["label"] == "512+"
    assert verdict["position_buckets_bootstrap"]["method"] == "percentile_bootstrap"
