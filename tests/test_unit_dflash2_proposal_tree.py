import numpy as np
import pytest

from hipengine.speculative.dflash2_tree import proposal_tree


def test_conditional_edges_choose_alternative_and_preserve_positions():
    ids = np.array([[10, 20], [30, 40], [50, 60]])
    scores = np.log([[[.55, .45], [.55, .45]], [[.6, .4], [.01, .99]], [[.5, .5], [.5, .5]]])
    tree = proposal_tree(ids, scores, anchor=9, position=128, budget=4)
    assert tree.tokens == (9, 10, 20, 40, 30)
    assert tree.parent_rows == (-1, 0, 0, 2, 1)
    assert tree.positions == (128, 129, 129, 130, 130)
    accepted = tree.accept_from_top1((20, 30, 40, 55, 60))
    assert accepted.accepted_tokens == ((20, 40),)
    assert accepted.next_tokens == (55,)
    assert accepted.selected_candidate_rows == (3,)


@pytest.mark.parametrize('budget', [1, 4, 7, 15])
def test_deterministic_tree_with_tied_logits_and_shared_token_ids(budget):
    ids = np.tile(np.arange(16), (15, 1))
    scores = np.full((15, 16, 16), 10000.)
    tree = proposal_tree(ids, scores, anchor=0, position=0, budget=budget)
    assert tree.tokens == (0, *range(budget))
    assert tree.parent_rows == (-1,) + (0,) * budget


@pytest.mark.parametrize('probability, count', [(.12, 3), (.14, 4), (.19, 4), (.20, 5), (.201, 4)])
def test_calibrated_tree_charges_for_extra_siblings(probability, count):
    # Equal siblings compete with a diffuse second level, so the fourth
    # sibling must clear .13 and the fifth must clear .20.
    ids = np.tile(np.arange(16), (7, 1))
    scores = np.zeros((7, 16, 16))
    if probability == .20:
        probs = [probability] * 5  # Exact tie, without a rounded 1 - 4*p.
    elif probability < .20:
        probs = [1 - 4 * probability] + [probability] * 4
    else:
        probs = [probability] * 4 + [1 - 4 * probability]
    scores[0, 0] = np.log(np.maximum(probs + [0.] * 11, 1e-30))
    tree = proposal_tree(ids, scores, anchor=42, position=0, budget=7, calibrated=True)
    assert tree.candidate_count == count
    assert tree.positions == (0,) + (1,) * count


def test_calibrated_certain_chain_reaches_full_width():
    ids = np.tile(np.arange(16), (7, 1))
    scores = np.zeros((7, 16, 16))
    scores[:, :, 0] = 100
    tree = proposal_tree(ids, scores, anchor=42, position=0, budget=7, calibrated=True)
    assert tree.parent_rows == tuple(range(-1, 7))


def test_single_candidate_per_depth_and_invalid_inputs():
    ids = np.array([[2], [3], [4]])
    scores = np.zeros((3, 1, 1))
    tree = proposal_tree(ids, scores, anchor=1, position=0, budget=3)
    assert tree.tokens == (1, 2, 3, 4)
    assert tree.positions == (0, 1, 2, 3)
    for bad in (scores[:-1], scores + np.nan, scores.reshape(1, 3)):
        with pytest.raises(ValueError):
            proposal_tree(ids, bad, anchor=1, position=0, budget=3)
    for budget in (0, 4):
        with pytest.raises(ValueError):
            proposal_tree(ids, scores, anchor=1, position=0, budget=budget)
