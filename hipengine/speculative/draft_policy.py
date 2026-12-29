"""What one request drafts next: how deep a chain goes, and when tokens are copied instead.

Both parts are free of any model or backend, so a new drafter gets them by calling them
from its cycle. ``docs/reference/DRAFTING.md`` says what a drafter has to offer for each.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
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


@dataclass(frozen=True)
class Drafts:
    """Tokens to check after the root. ``likely[i]`` is the chance that all up to ``tokens[i]`` are right."""

    tokens: list[int]
    likely: tuple[float, ...]
    copied: bool = False

    def first(self, count: int) -> "Drafts":
        return Drafts(self.tokens[:count], self.likely[:count], self.copied)


def rows_worth_checking(
    likely: Sequence[Sequence[float]], cost: Callable[[int], float], *, most: int | None = None,
) -> list[int]:
    """How many drafts of each request to check, for the most tokens per time.

    ``likely`` holds the chance of every draft that it and all before it are right, which falls along
    a request. ``cost`` is the time of a cycle by the target rows of all requests together. Each request
    has a row for its last token, which yields one more, and the likeliest drafts of all come next.
    A pass holds at most ``most`` rows.
    """

    order = sorted((-chance, place, request) for request, chances in enumerate(likely)
                   for place, chance in enumerate(chances))
    least = len(likely)
    if most is not None:
        order = order[:max(0, most - least)]
    best, best_rate, tokens = 0, least / cost(least), float(least)
    for count, (chance, _, _) in enumerate(order, 1):
        tokens -= chance
        rate = tokens / cost(least + count)
        if rate > best_rate:
            best, best_rate = count, rate
    counts = [0] * least
    for _, _, request in order[:best]:
        counts[request] += 1
    return counts


@dataclass(frozen=True)
class CycleCosts:
    """What a pass of the target costs, in units of one more row of it. Only the proportions matter."""

    fixed: float  # Before the first row.
    request: float  # For each request: what is read and committed for it.

    def check(self, requests: int, rows: int) -> float:
        return self.fixed + self.request * requests + rows

    def plain_rate(self, requests: int) -> float:
        """Tokens per unit of time if nobody drafts."""

        return requests / self.check(requests, requests)


class DraftPace:
    """When a request stops drafting for a while, because it does not pay beside the others.

    A draft and its rows take time from everybody in the pass. They pay if they yield more tokens
    than plain decoding of all requests would in that time. The more requests, the higher that is.
    A request whose drafts have lost ``DEBT`` tokens rests, longer each time, and then tries again.
    Single cycles say little, as the accepted tokens differ much from one to the next.
    """

    DEBT = 4.0
    REST = 16
    LONGEST_REST = 64

    def __init__(self) -> None:
        self._gain = 0.0  # Since the last rest. Earlier gains count for no more than one debt.
        self._rest = self._pause = self._beside = 0
        self.rests = 0

    def drafts(self, requests: int) -> bool:
        """Whether to draft in this cycle of ``requests`` requests. To be asked once per cycle."""

        if self._rest and requests < self._beside:
            self._rest = self._pause = 0  # The price has fallen.
        if self._rest:
            self._rest -= 1
            return False
        return True

    def saw(self, accepted: int, cost: float, plain_rate: float, requests: int) -> None:
        """A draft that took ``cost`` with its rows added ``accepted`` tokens."""

        self._gain = min(self.DEBT, self._gain + accepted - cost * plain_rate)
        if self._gain >= self.DEBT:
            self._pause = 0
        if self._gain > -self.DEBT:
            return
        self._rest = self._pause = min(self.LONGEST_REST, max(self.REST, 2 * self._pause))
        self._beside, self._gain = requests, 0.0
        self.rests += 1


# Copies after a match of this length were right in 81 of 83 checks of seven tokens
# (NemoChonk Nano). Shorter ones were often wrong, above all where the drafter disagreed.
SURE_MATCH = 24
UNSURE_COPY = 4

# Most tokens that one check copies: with the token before them they fill the eight rows of a target check.
COPIED_DRAFTS = 7


# The chance that one more copied token is right, after a match that is long enough to be copied unasked.
COPIED_CONFIDENCE = 0.97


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


__all__ = [
    "COPIED_CONFIDENCE", "COPIED_DRAFTS", "ChainPolicy", "CopyDrafts", "CycleCosts", "DraftPace", "Drafts",
    "rows_worth_checking", "top_probability",
]
