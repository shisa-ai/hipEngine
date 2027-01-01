import itertools

import numpy as np
import pytest

from hipengine.speculative.solospec import Proposal, chain, padded, plan_proposal


def _scores(p, plan, ids):
    depth, out = plan.depths(), [1.0]
    for row in range(1, len(plan.tokens)):
        level = depth[row] - 1
        out.append(out[plan.parents[row]] * p[level, list(ids[level]).index(plan.tokens[row])])
    return out


@pytest.mark.parametrize('seed', range(6))
def test_plan_takes_the_likeliest_nodes(seed):
    rng = np.random.default_rng(seed)
    ids = np.stack([rng.permutation(50)[:3] for _ in range(4)])
    logits = -np.sort(-rng.normal(0, 2, ids.shape), axis=1)
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    plan = plan_proposal(7, ids, logits, 9)
    every = [np.prod([p[i, c] for i, c in enumerate(path)])
             for depth in range(1, 5) for path in itertools.product(range(3), repeat=depth)]
    np.testing.assert_allclose(sorted(_scores(p, plan, ids)[1:]), sorted(every)[-8:])
    assert plan.tokens[1:plan.chain] == tuple(ids[:plan.chain - 1, 0])


def test_certain_drafts_become_a_chain_and_unsure_ones_branch():
    ids = np.arange(12).reshape(4, 3)
    sure = np.array([[20., 0, 0]] * 4)
    assert plan_proposal(9, ids, sure, 5) == chain(9, ids[:, 0])
    flat = plan_proposal(9, ids, np.zeros((4, 3)), 4)
    assert flat.parents == (-1, 0, 0, 0) and flat.chain == 2


def test_accept_follows_the_target_through_a_sibling():
    #      root -> 5 -> 6, and root -> 8 -> 9
    tree = Proposal((1, 5, 6, 8, 9), (-1, 0, 1, 0, 3), 3)
    assert tree.accept([5, 6, 30, 0, 0].__getitem__) == ([0, 1, 2], 30)
    assert tree.accept([8, 0, 0, 9, 40].__getitem__) == ([0, 3, 4], 40)
    assert tree.accept([8, 0, 0, 7, 40].__getitem__) == ([0, 3], 7)
    assert tree.accept([2, 0, 0, 0, 0].__getitem__) == ([0], 2)


def test_rejects_rows_that_are_not_a_rooted_tree():
    for tokens, parents, main in (((1, 2), (-1, 1), 1), ((1, 2, 3), (-1, 0, 0), 3), ((), (), 0)):
        with pytest.raises(ValueError):
            Proposal(tokens, parents, main)


def test_accept_draws_only_for_rows_on_the_path():
    seen = []
    tree = Proposal((1, 5, 6, 8, 9), (-1, 0, 1, 0, 3), 3)
    tree.accept(lambda row: seen.append(row) or [8, 0, 0, 7, 40][row])
    assert seen == [0, 3]


def test_padding_keeps_the_chain_and_never_grows_it():
    plan = padded(chain(1, [4]), 4, 99)
    assert plan == Proposal((1, 4, 99, 99), (-1, 0, 0, 0), 2)
    with pytest.raises(ValueError):
        padded(plan, 3, 99)


@pytest.mark.parametrize('greedy,sampled', [(True, True), (True, False), (False, False)])
def test_the_profile_decides_which_requests_it_drafts(greedy, sampled):
    from types import SimpleNamespace as NS

    from hipengine.generation.muse_glimmer_solospec import MuseGlimmerSoloSpecTextProvider
    from hipengine.speculative.registry import SpeculativeProviderConfig

    target = NS(backend='hip_gfx1100', execution_profile='production', model_path='unused',
                uniform_verify_variant='int8' if greedy else None, sampled_verify_variant='int8' if sampled else None)
    config = SpeculativeProviderConfig('solospec', 'unused', 6)
    if not greedy:
        with pytest.raises(NotImplementedError, match="INT8 verifier.*'production' or 'fast'"):
            MuseGlimmerSoloSpecTextProvider(target, config)
        return
    published = MuseGlimmerSoloSpecTextProvider(target, config).capabilities()
    assert ('temperature' in published['supported_sampling_fields']) == sampled
    assert 'stop_token_ids' in published['supported_sampling_fields']
    assert published['processed_target_verification'] == sampled
    assert published['exactness_mode'] == ('uniform_int8' if sampled else 'uniform_int8_greedy')
