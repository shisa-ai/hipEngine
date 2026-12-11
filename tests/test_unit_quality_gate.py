"""Model-quality gate scoring: teacher forcing alignment and the 4.2 verdict."""

from __future__ import annotations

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


def _evaluate(deltas_by_item, *, categories=None, repeats=1, retrieval=None,
              reference_argmax=None, candidate_argmax=None, salts=None):
    items, reference, candidate = [], {}, {}
    for index, (pid, deltas) in enumerate(deltas_by_item.items()):
        base = [1.0] * len(deltas)
        items.append({"id": pid, "category": (categories or {}).get(pid, "general"),
                      "gold_ids": [0] * len(deltas)})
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


def test_repeats_must_be_bit_identical() -> None:
    assert _evaluate({"a": [0.0]}, repeats=3)["checks"]["determinism"] is True
    verdict = _evaluate({"a": [0.0]}, repeats=3, salts={2: "x"})
    assert verdict["checks"]["determinism"] is False
    assert verdict["determinism"]["mismatches"] == [{"repeat": 2, "id": "a"}]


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
    items = gate.load_gold(gate.DEFAULT_GOLD)
    suite = [json.loads(line) for line in
             (ROOT / "benchmarks/prompts/mtpbench-code-general-ja.jsonl").read_text().splitlines()]
    assert [(i.id, i.category) for i in items] == [(r["id"], r["category"]) for r in suite]
    assert all(len(i.gold_text) > 200 for i in items)
    retrieval = gate.load_retrieval(gate.DEFAULT_RETRIEVAL)
    assert retrieval and all(i.is_retrieval and i.category == gate.RETRIEVAL_CATEGORY
                             for i in retrieval)


def test_gold_rows_without_gold_text_are_refused(tmp_path) -> None:
    path = tmp_path / "gold.jsonl"
    path.write_text(json.dumps({"id": "x", "category": "c", "messages": []}) + "\n")
    with pytest.raises(gate.GateError, match="no gold text"):
        gate.load_gold(path)


def test_a_generator_without_a_forcing_runner_is_refused_by_name() -> None:
    with pytest.raises(gate.GateError, match="reset, prefill, step"):
        gate.forcing_runner(SimpleNamespace(runner=None))
