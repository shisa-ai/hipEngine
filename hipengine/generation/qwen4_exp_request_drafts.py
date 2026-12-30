"""What one request drafts in the cycles that several Qwen4Exp requests share.

A cycle asks every drafting request for an ``offer``, checks the rows of all requests in one pass of the target,
and tells each with ``follow`` how many it keeps. ``withdraw`` takes an offer back when the cycle fails.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from hipengine.speculative.draft_policy import (
    COPIED_DRAFTS, ChainPolicy, CopyDrafts, CycleCosts, DraftPace, Drafts, rows_worth_checking,
    worth_drafting,
)

# Radeon 8060S, 1 to 4 requests with 1 to 7 rows each: 16.5 ms + 1.5 ms per request + 2.8 ms per row on
# Qwen4-35B-A3B, and 38 ms + 1.5 ms + 5.3 ms on Qwen3.8-Flash-Next (UD-Q4_K_XL both).
COSTS = CycleCosts(fixed=6.0, request=0.5)

# A shorter copy is left to the drafter, which has more to offer.
SHORTEST_COPY = 4

_NOTHING = Drafts((), ())


class RequestDrafts:
    """The drafter of one request, its copied text, and the accepted tokens that the drafter has yet to read.

    ``hidden`` is the target's row that the next token came from. A drafter with taps reads the target's
    layers instead. Without a ``policy`` the request checks as many drafts as it may each time, as somebody
    asked for that depth.
    """

    def __init__(self, draft: Any, prompt_ids: Sequence[int], *, hidden: Any, policy: ChainPolicy | None,
                 sampled: bool = False, tokenizer: Any = None) -> None:
        self.draft, self.hidden, self.policy = draft, hidden, policy
        self.taps = getattr(draft, "taps", None)
        self.copies = CopyDrafts(prompt_ids, sampled=sampled, tokenizer=tokenizer)
        self.pace = DraftPace()
        self._history = [int(token) for token in prompt_ids]
        self._prompt_tokens = len(self._history)
        self._unread: list[tuple[tuple[int, ...], np.ndarray]] = []
        self._before = hidden  # The row before the first unread token.
        self._offer, self._start = _NOTHING, None
        self._ask = 0, 0  # The token to continue from and the depth, for a drafter that has to be asked.
        # What ``choose_drafters`` decides for the next offer: how many rows its drafts can have at most,
        self.room = COPIED_DRAFTS
        self.resting = False  # whether it has to do without the drafter,
        self.deepest = COPIED_DRAFTS  # and how many drafts that one is worth asking for.
        self.cost = 0.0  # What the last offer took to draft, in rows of the target.

    @property
    def position(self) -> int:
        """Tokens of the target that this request accounts for."""

        return int(self.draft.position) + sum(len(tokens) for tokens, _ in self._unread)

    def offer(self, generated: Sequence[int], *, position: int, most: int) -> Drafts:
        """Up to ``most`` drafts after ``generated``, the answer so far."""

        if self.prepare(generated, position=position, most=most):
            start, limit = self._ask
            self.propose(self.draft.propose_likely(start, self.hidden, limit, policy=self.policy))
        return self._offer

    def prepare(self, generated: Sequence[int], *, position: int, most: int) -> bool:
        """Offer copied text or nothing, or say that the drafter has to be asked. ``propose`` takes its answer."""

        if self.position != position:
            raise RuntimeError(f"the draft stands at {self.position} and the target at {position}")
        self._offer, self.cost, self._start = _NOTHING, 0.0, None
        most = min(most, self.room)
        if most < 1:
            return False
        copied = self.copies.propose(generated, most, sure=not self.resting)
        enough = most if self.policy is None else 1 if self.resting else min(most, SHORTEST_COPY)
        if len(copied) >= enough:
            chance = self.copies.confidence
            self._offer = Drafts(list(copied), tuple(chance ** (i + 1) for i in range(len(copied))), copied=True)
        if self._offer.copied or self.resting:
            return False
        self._read()
        self._history.extend(int(token) for token in generated[len(self._history) - self._prompt_tokens:])
        prepare = getattr(self.draft, "prepare_draft_vocabulary", None)
        if callable(prepare):
            prepare(self._history, anchor=int(generated[-1]))
        self._start = self.draft.snapshot()
        self._ask = int(generated[-1]), most if self.policy is None else min(most, self.deepest)
        return True

    def propose(self, answer: tuple[Sequence[int], Sequence[float], float]) -> None:
        """Offer what the drafter answers: tokens, the chance of each and those before it, and the cost."""

        tokens, likely, self.cost = answer
        self._offer = Drafts(list(tokens), likely)

    def follow(self, root: int, checked: int, *, kept: int, accepted: int, hidden_rows: Any) -> None:
        """The target keeps ``kept`` rows: ``root`` and drafts of the ``checked`` ones. ``accepted`` were right."""

        offer, drafted = self._offer, self._start is not None
        read = (int(root), *offer.tokens[:checked])[:kept]
        if self.taps is not None:
            self.draft.hold(kept)
        elif drafted:
            # The chain has read the root and all its drafts but the last.
            if kept > max(1, len(offer.tokens)):
                self.draft.forward(
                    read[-1], hidden_rows[kept - 2], capture_logits=False, capture_hidden_seed=False,
                    capture_token_id=False, run_head=False)
            self.draft.trim(self._start.position + kept)
        else:
            if not self._unread:
                self._before = self.hidden
            self._unread.append((read, np.array(hidden_rows[:kept], dtype=np.float32)))
        if hidden_rows is not None:
            self.hidden = np.array(hidden_rows[kept - 1], dtype=np.float32)
        if offer.copied:
            if checked:
                self.copies.observe(accepted, checked)
        elif drafted and self.policy is not None:
            self.pace.saw(accepted, self.cost + checked)
        self._offer, self._start = _NOTHING, None

    @property
    def drafts_blocks(self) -> bool:
        """Whether a draft of any length costs the same."""

        return hasattr(self.draft, "block_cost")

    def draft_cost(self, tokens: float, *, beside: int = 1) -> float:
        """What a draft of so many tokens takes, in rows of the target, where ``beside`` requests draft."""

        if not self.drafts_blocks:
            return float(self.draft.draft_cost * tokens)
        together = getattr(self.draft, "cost_beside", None)
        return float(self.draft.block_cost if together is None else together(beside))

    def withdraw(self) -> None:
        """The cycle came to nothing. The next offer is made from the same place."""

        if self.taps is not None:
            self.draft.captured.clear()
        elif self._start is not None:
            self.draft.restore(self._start)
        self._offer, self._start = _NOTHING, None

    def _read(self) -> None:
        if not self._unread:
            return
        tokens = [token for some, _ in self._unread for token in some]
        rows = np.concatenate([rows for _, rows in self._unread])
        self.draft.read_checked_tokens(tokens, rows, self._before)
        self._unread.clear()

    def diagnostics(self) -> dict[str, Any]:
        return {**self.copies.diagnostics(), "rests": self.pace.rests}


def offer_together(requests: Sequence[tuple[RequestDrafts, Sequence[int], int, int]]) -> list[Drafts]:
    """``offer`` for several requests, each with its answer so far, its position and the most drafts it may offer.

    Drafters that can work for several requests at once do so.
    """

    asked = [drafts for drafts, generated, position, most in requests
             if drafts.prepare(generated, position=position, most=most)]
    together = getattr(asked[0].draft, "propose_together", None) if asked else None
    if together is not None:
        answers = together([drafts.draft for drafts in asked], [drafts._ask[0] for drafts in asked],
                           [drafts._ask[1] for drafts in asked], [drafts.policy for drafts in asked])
        for drafts, answer in zip(asked, answers, strict=True):
            drafts.propose(answer)
    else:
        for drafts in asked:
            start, limit = drafts._ask
            drafts.propose(drafts.draft.propose_likely(start, drafts.hidden, limit, policy=drafts.policy))
    return [drafts._offer for drafts, *_ in requests]


def choose_drafters(
    drafts: Sequence[tuple[RequestDrafts, int]], *, requests: int, most: int, waiting: int = 0, turn: int = 0,
) -> None:
    """Decide who drafts, and how much, in a pass of ``requests`` requests and at most ``most`` rows.

    Each request comes with the drafts it may offer. Every request of the pass has a row for its last
    token, and nobody drafts for rows that are not there. Those who asked for a depth share what is left,
    and take turns, by ``turn``, where it is less than a row for each. The others are decided on all
    together, each time: several that draft side by side can be worth it where one alone is not.
    ``waiting`` more requests have a prompt to be read, and a longer pass keeps them waiting too.
    """

    left = max(0, most - requests)
    asked = [(request, count) for request, count in drafts if request.policy is None]
    start = turn % max(1, len(asked))
    asked, sharing = asked[start:] + asked[:start], min(left, len(asked))
    share, more = divmod(left, max(1, sharing))
    for place, (request, count) in enumerate(asked):
        request.room = min(count, share + (place < more)) if place < sharing else 0
        left -= request.room

    free = [request for request, _ in drafts if request.policy is not None]
    hoped = min(COPIED_DRAFTS, max(1.0, left / requests))
    chosen = worth_drafting(
        [request.pace.expects(hoped, hoped + request.draft_cost(hoped, beside=len(free))) for request in free],
        requests=requests + waiting, plain=COSTS.check(requests, requests)) if left else [False] * len(free)
    # One more than its share of the rows, as others may have less likely drafts. A block costs the same at any depth.
    deepest = min(left, 1 + left // max(1, sum(chosen)))
    for request, drafting in zip(free, chosen, strict=True):
        request.room, request.resting = left, not drafting
        request.deepest = COPIED_DRAFTS if request.drafts_blocks else deepest
        request.pace.goes(drafting)


def rows_to_check(offers: Sequence[tuple[Drafts, float]], *, requests: int, most: int) -> list[int]:
    """How many drafts of each offer to check, in a pass of ``requests`` requests and at most ``most`` rows.

    Each offer comes with the cost of drafting it, which is spent already.
    """

    spent = sum(cost for _, cost in offers)
    alone = [()] * (requests - len(offers))  # They have a row, which yields a token, and no drafts.
    counts = rows_worth_checking(
        [*(drafts.likely for drafts, _ in offers), *alone],
        lambda rows: spent + COSTS.check(requests, rows), most=most)
    return counts[:len(offers)]


__all__ = ["COSTS", "RequestDrafts", "choose_drafters", "offer_together", "rows_to_check"]
