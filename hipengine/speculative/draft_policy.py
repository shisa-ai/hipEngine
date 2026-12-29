"""What one request drafts next: how deep a chain goes, and when tokens are copied instead.

Both parts are free of any model or backend, so a new drafter gets them by calling them
from its cycle. ``docs/reference/DRAFTING.md`` says what a drafter has to offer for each.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from hipengine.speculative.prompt_lookup import MIN_MATCH, SAMPLED_MIN_MATCH, PromptLookup


@dataclass(frozen=True)
class ChainPolicy:
    """Depth of a chain from what the drafter thinks of it.

    ``chain`` is the product of the probabilities that the drafter gives its drafts.
    """

    max_drafts: int = 5
    draft_on: float = 0.5  # Below this no further draft is made.
    check: float = 0.3  # A draft that takes the chain below this is not checked.

    def goes_on(self, chain: float, drafts: int) -> bool:
        return drafts < self.max_drafts and chain >= self.draft_on

    def keeps(self, chain: float) -> bool:
        return chain >= self.check


def top_probability(maxima: Any) -> float:
    """The probability of the best token, from the best score of every block of the vocabulary.

    The blocks' other scores are left out, so it is a slight overestimate. An argmax that
    works in blocks leaves these scores behind, so no pass over the vocabulary is needed.
    """

    scores = np.asarray(maxima, dtype=np.float64)
    return float(1.0 / np.exp(scores - scores.max()).sum())


# Copies after a match of this length were right in 81 of 83 checks of seven tokens
# (NemoChonk Nano). Shorter ones were often wrong, above all where the drafter disagreed.
SURE_MATCH = 24
UNSURE_COPY = 4

# Most tokens that one check copies: with the token before them they fill the eight rows of a target check.
COPIED_DRAFTS = 7


class CopyDrafts:
    """Drafts for one request that continue an earlier place where its last tokens stood.

    The prompt is indexed only once the answer is long enough to match anything.
    """

    def __init__(self, prompt_ids: Sequence[int], *, sampled: bool = False, tokenizer: Any = None) -> None:
        has_text = callable(getattr(tokenizer, "encode", None)) and callable(getattr(tokenizer, "decode", None))
        self._lookup = PromptLookup(sampled=sampled, shadow_tokenizer=tokenizer if has_text else None)
        self._prompt = tuple(int(token) for token in prompt_ids)
        self._least = SAMPLED_MIN_MATCH if sampled else MIN_MATCH
        self._seen = 0
        self._offered = 0  # Tokens of the last proposal.
        self._counts = dict.fromkeys(("calls", "hit_cycles", "proposed_tokens", "accepted_tokens"), 0)

    def propose(
        self, generated: Sequence[int], limit: int, *, first: int | None = None, sure: bool = False,
    ) -> tuple[int, ...]:
        """Up to ``limit`` tokens to follow ``generated``, which holds every committed token of the answer.

        ``first`` is the drafter's own next token, if it is known already. A copy after a
        short match has to begin with it, and is short too. With ``sure`` there is none after
        a short match, for a drafter that would have to run first to say what it thinks.
        """

        copied = self._propose(generated, limit, first, sure)
        self._offered = len(copied)
        return copied

    def _propose(self, generated: Sequence[int], limit: int, first: int | None, sure: bool) -> tuple[int, ...]:
        if limit < 1 or len(generated) < self._least:
            return ()
        self._counts["calls"] += 1
        if not self._seen:
            self._lookup.propose((*self._prompt, int(generated[0])), limit)
            self._prompt, self._seen = (), 1
        delta, self._seen = generated[self._seen:], len(generated)
        copied = self._lookup.propose_extension(delta, limit)
        match = self._lookup.last_match
        if not copied or match is None or match.length >= SURE_MATCH:
            return copied
        if sure or first is not None and copied[0] != int(first):
            return ()
        return copied if len(copied) <= UNSURE_COPY else self._lookup.propose_extension((), UNSURE_COPY)

    def observe(self, accepted: int, checked: int | None = None) -> None:
        """Say how many of the proposed tokens were right, of the first ``checked`` or of all.

        Only a proposal that was checked is reported. One that the drafter did not use is
        not, so the counters leave it out.
        """

        checked = self._offered if checked is None else int(checked)
        self._lookup.observe(accepted, checked)
        self._offered = 0
        if checked:
            for name, count in (("hit_cycles", 1), ("proposed_tokens", checked), ("accepted_tokens", int(accepted))):
                self._counts[name] += count

    def diagnostics(self) -> dict[str, Any]:
        """``calls`` that searched, and the copies that were really checked: cycles, tokens and right ones."""

        return {**self._lookup.diagnostics(), **self._counts}


__all__ = ["COPIED_DRAFTS", "ChainPolicy", "CopyDrafts", "top_probability"]
