"""What one request drafts next: how deep a chain goes, and when tokens are copied instead.

Both parts are free of any model or backend, so a new drafter gets them by calling them
from its cycle. ``docs/reference/DRAFTING.md`` says what a drafter has to offer for each.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from hipengine.speculative.prompt_lookup import MIN_MATCH, SAMPLED_MIN_MATCH, PromptLookup


@dataclass(frozen=True)
class ChainPolicy:
    """Depth of a chain from what the drafter thinks of it.

    ``chain`` is the product of the probabilities that the drafter gives its drafts. Drafters tend to be
    surer than they are right, so the thresholds belong to a drafter and are not the odds of its drafts.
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

    The blocks' other scores are left out, so it is an overestimate, by up to 0.18 around 0.5
    for the Qwen4 head. An argmax that works in blocks leaves these scores behind, so no pass over
    the vocabulary is needed.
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
    fits: Callable[[int], bool] | None = None,
) -> list[int]:
    """How many drafts of each request to check, for the most tokens per time.

    ``likely`` holds the chance of every draft that it and all before it are right, which falls along
    a request. ``cost`` is the time of a cycle by the target rows of all requests together. Each request
    has a row for its last token, which yields one more, and the likeliest drafts of all come next.
    A pass holds at most ``most`` rows. ``fits`` says which numbers of rows it should have, unless there are
    no more drafts.
    """

    order = sorted((-chance, place, request) for request, chances in enumerate(likely)
                   for place, chance in enumerate(chances))
    least = len(likely)
    if most is not None:
        order = order[:max(0, most - least)]
    best, best_rate, tokens = 0, least / cost(least), float(least)
    for count, (chance, _, _) in enumerate(order, 1):
        tokens -= chance
        if fits is not None and count < len(order) and not fits(least + count):
            continue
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
    even: float = math.inf  # Up to so many rows each costs the same. After that most weights are read anyway,
    further: float = 1.0  # and one more row costs this.

    def check(self, requests: int, rows: float) -> float:
        return self.fixed + self.request * requests + min(rows, self.even) + self.further * max(0.0, rows - self.even)


@dataclass(frozen=True)
class MeasuredCosts:
    """The same from measured passes: ``rows`` has pairs of a number of rows and its cost, straight lines between them."""

    request: float
    rows: tuple[tuple[float, float], ...]

    def check(self, requests: int, rows: float) -> float:
        after = next((i for i, (count, _) in enumerate(self.rows) if rows <= count), len(self.rows) - 1)
        (low, below), (high, above) = self.rows[max(1, after) - 1:max(1, after) + 1]
        return self.request * requests + below + (above - below) * (rows - low) / (high - low)


class DraftPace:
    """What the drafts of one request yield and cost.

    Few cycles say little, as the accepted tokens differ much from one to the next. So a request starts
    as if it had seen ``TRUST`` drafts that were all right, and what it sees outweighs that with time.
    While it does without drafts, that fades again, so it gets another try: the later, the worse they were.
    With ``common``, the pace of all requests of a server, it starts with what the others see instead of with hope.
    """

    TRUST = 2.0
    MEMORY = 32.0  # Drafts after which an observation has faded,
    IDLE_MEMORY = 256.0  # and cycles without a draft.

    def __init__(self, common: DraftPace | None = None) -> None:
        self.common = common
        self._seen = self._accepted = self._rows = self._cost = 0.0
        self._drafting = True
        self.rests = 0

    @property
    def untried(self) -> bool:
        return self._seen == 0.0

    def expects(self, hoped: float, price: float) -> tuple[float, float, float]:
        """Accepted tokens, rows to check and drafting cost of the next draft. ``hoped`` drafts for ``price`` may all be right."""

        weight = self.TRUST + self._seen
        hopes = (hoped, hoped, price) if self.common is None else self.common.expects(hoped, price)
        return tuple((self.TRUST * hope + seen) / weight
                     for hope, seen in zip(hopes, (self._accepted, self._rows, self._cost)))

    def saw(self, accepted: int, rows: float, cost: float) -> None:
        """A draft that took ``cost`` had ``rows`` tokens checked and ``accepted``."""

        self._fade(self.MEMORY)
        self._seen, self._accepted = self._seen + 1.0, self._accepted + accepted
        self._rows, self._cost = self._rows + rows, self._cost + cost
        if self.common is not None:
            self.common.saw(accepted, rows, cost)

    def goes(self, drafting: bool) -> None:
        """Whether the request drafts in this cycle. To be told once per cycle."""

        self.rests += self._drafting and not drafting
        self._drafting = drafting
        if not drafting:
            self._fade(self.IDLE_MEMORY)

    def _fade(self, memory: float) -> None:
        keep = 1.0 - 1.0 / memory
        self._seen, self._accepted = self._seen * keep, self._accepted * keep
        self._rows, self._cost = self._rows * keep, self._cost * keep


# By how much drafting has to win, as a share of each request's speed. The estimates are hopeful at first, and
# a pass with drafts serves the requests unevenly.
MARGIN = 0.1


def worth_drafting(
    expected: Sequence[tuple[float, float, float]], *, requests: int, check: Callable[[float], float],
    most: float = math.inf, price: Callable[[int], float] | None = None,
) -> list[bool]:
    """Which requests should draft, so that the product of the speeds of all ``requests`` is the highest.

    ``expected`` holds for each request that could draft how many tokens are accepted, how many rows are checked
    for them, and what the draft costs. ``check`` is the cost of a pass by the rows it has for drafts, ``most`` at
    most. With ``price`` a draft costs what that says for the number of requests that draft. The cost falls on everybody. For one request this is the most tokens per time. Of several, those with easy text have to gain
    more than they take from the others.
    """

    order = sorted(range(len(expected)), key=lambda i: -math.log1p(expected[i][0]) / (expected[i][1] + expected[i][2]))
    best, best_gain, rows, cost, plain = 0, 0.0, 0.0, 0.0, check(0.0)
    for count, i in enumerate(order, 1):
        rows, cost = rows + expected[i][1], cost + expected[i][2] if price is None else count * price(count)
        room = min(1.0, most / rows) if rows else 1.0  # They share the rows that there are.
        own = sum(math.log1p(room * expected[j][0]) for j in order[:count])
        gain = own - requests * (math.log((check(min(rows, most)) + cost) / plain) + MARGIN)
        if gain > best_gain:
            best, best_gain = count, gain
    chosen = set(order[:best])
    return [i in chosen for i in range(len(expected))]


# Copies after a match of this length were right in 81 of 83 checks of seven tokens
# (NemoChonk Nano). Shorter ones were often wrong, above all where the drafter disagreed.
SURE_MATCH = 24
UNSURE_COPY = 4

# Most tokens that one check copies: with the token before them they fill the eight rows of a target check.
COPIED_DRAFTS = 7


# The chance that one more copied token is right, after a match that is long enough to be copied unasked.
COPIED_CONFIDENCE = 0.97
UNSURE_CONFIDENCE = 0.7  # The same after a short match.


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
        self.confidence = COPIED_CONFIDENCE  # The chance of each of them, if those before it are right.
        self._counts = dict.fromkeys(("calls", "hit_cycles", "proposed_tokens", "accepted_tokens"), 0)

    def propose(
        self, generated: Sequence[int], limit: int, *, first: int | None = None, sure: bool = False,
        short_limit: int = UNSURE_COPY,
    ) -> tuple[int, ...]:
        """Up to ``limit`` tokens to follow ``generated``, which holds every committed token of the answer.

        ``first`` is the drafter's own next token, if it is known already. A copy after a
        short match has to begin with it. With ``sure`` there is none after a short match.
        A block drafter can set ``short_limit`` to the width it would check anyway.
        """

        copied = self._propose(generated, limit, first, sure, short_limit)
        self._offered = len(copied)
        return copied

    def _propose(
        self, generated: Sequence[int], limit: int, first: int | None, sure: bool, short_limit: int,
    ) -> tuple[int, ...]:
        if limit < 1 or len(generated) < self._least:
            return ()
        self._counts["calls"] += 1
        if not self._seen:
            self._lookup.propose((*self._prompt, int(generated[0])), limit)
            self._prompt, self._seen = (), 1
        delta, self._seen = generated[self._seen:], len(generated)
        copied = self._lookup.propose_extension(delta, limit)
        match = self._lookup.last_match
        self.confidence = COPIED_CONFIDENCE
        if not copied or match is None or match.length >= SURE_MATCH:
            return copied
        self.confidence = UNSURE_CONFIDENCE
        if sure or first is not None and copied[0] != int(first):
            return ()
        return copied[:max(0, short_limit)]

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
    "rows_worth_checking", "worth_drafting", "top_probability",
]
