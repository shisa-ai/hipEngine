"""Shared-prefix cohort planning helpers for resident serving runners.

A prefix cache only helps a later request.  When a burst of requests sharing a
long leading prompt arrives before any cache entry exists, the scheduler can
admit one representative, let it reach a shared checkpoint boundary, and then
admit its peers against that state.  These helpers keep the cohort boundary
policy in one place for runners with different KV layouts:

* a 256-token-aligned boundary can share immutable KV pages;
* a shorter boundary (at least 64 tokens) can still reuse a cloned current
  state when the runner supports copying disjoint KV pages.
"""

from __future__ import annotations

from typing import Sequence

# Shortest shared prefix worth stopping a representative for.  Shorter
# prefixes are usually cheaper to recompute than to clone or checkpoint.
MIN_COHORT_PREFIX_TOKENS = 64
# Short-prefix boundaries align down to this many tokens so snapshots remain
# valid for pooled/indexed state layouts that capture in small groups.
SHORT_COHORT_ALIGNMENT_TOKENS = 64
# Page-sharing boundary used by both GGUF device KV pools and Qwen4Exp
# checkpoints.
COHORT_PAGE_TOKENS = 256


def longest_common_prefix(
    left: Sequence[int],
    right: Sequence[int],
) -> int:
    """Return the number of leading token ids shared by two prompts."""

    limit = min(len(left), len(right))
    index = 0
    while index < limit and int(left[index]) == int(right[index]):
        index += 1
    return index


def cohort_prefix_target(
    shared_tokens: int,
    *,
    min_prompt_length: int,
    min_prefix_tokens: int = MIN_COHORT_PREFIX_TOKENS,
) -> int:
    """Choose the largest reusable boundary below the shortest cohort prompt.

    The target must leave at least one suffix token so the existing prefill
    paths can publish a final result (a full-prompt checkpoint is rejected by
    the prefix-reuse contract).  Page-sized prefixes align to 256 tokens;
    shorter prefixes align to 64 tokens, matching the pooled checkpoint grid.
    """

    shared = int(shared_tokens)
    shortest = int(min_prompt_length)
    floor = max(1, int(min_prefix_tokens))
    if shared < floor or shortest <= floor:
        return 0
    maximum = min(shared, shortest - 1)
    if maximum < floor:
        return 0
    if maximum >= COHORT_PAGE_TOKENS:
        target = (maximum // COHORT_PAGE_TOKENS) * COHORT_PAGE_TOKENS
    else:
        target = (
            maximum // SHORT_COHORT_ALIGNMENT_TOKENS
        ) * SHORT_COHORT_ALIGNMENT_TOKENS
    if target < floor:
        return 0
    if target >= shortest:
        return 0
    return int(target)
