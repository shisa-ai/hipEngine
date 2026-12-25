"""A request's draw depends on its seed and the token's position, on nothing else."""
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.generation.sampling import RowSamplingState, position_draw, select_token


def params(temperature=1):
    return SimpleNamespace(temperature=temperature, top_p=1, top_k=0, min_p=0)


@pytest.mark.parametrize("seed,step,draw", [
    (0, 0, 0.2088572233915329),
    (17, 1, 0.5287182331085205),
    (17, 31, 0.6153938174247742),
    (2**63 - 1, 1025, 0.23952235281467438),
    (33004884, 0, 1 - 2**-24),  # Rounds up to 1 as a float.
])
def test_the_draw_is_the_one_the_gpu_sampler_makes(seed, step, draw):
    """Values of the kernel's ``sampler_uniform01``. A change gives every seed new text."""

    assert position_draw(seed, step) == draw


def test_draws_are_uniform_and_below_one():
    draws = np.asarray([position_draw(seed, step) for seed in range(100) for step in range(100)])
    assert draws.min() >= 0.0 and draws.max() < 1.0
    assert abs(draws.mean() - 0.5) < 0.012  # four standard errors
    counts, _ = np.histogram(draws, bins=20, range=(0.0, 1.0))
    assert abs(counts - 500).max() < 110


def test_reading_a_draw_changes_nothing():
    state = RowSamplingState(seed=7, step_index=3)
    assert state.random_unit() == state.random_unit() == position_draw(7, 3)
    assert state.step_index == 3


@pytest.mark.parametrize("history", ["sampled", "greedy", "forced", "thrown away"])
def test_what_happened_before_does_not_move_the_draw(history):
    """Plain decoding, a forced token and a discarded draft all leave the next draw alone."""

    state = RowSamplingState(seed=42, forced_tokens_pending=(1, 0) if history == "forced" else ())
    for _ in range(2):
        if history == "thrown away":
            select_token([0.5, 1, -0.5], params(), state.clone())
        select_token([0.5, 1, -0.5], params(0 if history == "greedy" else 1), state)
    assert state.step_index == 2
    assert state.random_unit() == position_draw(42, 2) == state.clone().random_unit()


def test_a_request_resumed_from_its_tokens_continues_its_draws():
    state = RowSamplingState(seed=9)
    picks = [select_token([0.1, 0.2, 0.3], params(), state).token_id for _ in range(12)]
    resumed = RowSamplingState(seed=9, generated_tokens=picks[:5], step_index=5)
    assert [select_token([0.1, 0.2, 0.3], params(), resumed).token_id for _ in range(7)] == picks[5:]
