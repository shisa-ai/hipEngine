"""Which greedy requests need the scores of all tokens only where a forbidden one is the likeliest."""
import pytest

from hipengine import SamplingParams
from hipengine.generation.sampling import greedy_without


@pytest.mark.parametrize("params,forbidden", [
    ({}, frozenset()),
    ({"suppress_token_ids": (7, 9)}, frozenset((7, 9))),
    ({"suppress_token_ids": (7,), "logit_bias": ((3, 1.0),)}, None),
    ({"suppress_token_ids": (7,), "repetition_penalty": 1.1}, None),
    ({"suppress_token_ids": (7,), "logprobs": True}, None),
    ({"suppress_token_ids": (7,), "min_tokens": 4, "eos_token_id": 2}, None),
    ({"temperature": 0.7}, None),
    ({"temperature": 0.7, "suppress_token_ids": (7,)}, None),
])
def test_only_suppression_leaves_the_likeliest_token_in_place(params, forbidden):
    assert greedy_without(SamplingParams(**{"temperature": 0, "max_tokens": 4, **params})) == forbidden
