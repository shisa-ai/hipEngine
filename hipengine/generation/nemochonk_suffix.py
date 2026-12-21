"""Lossless suffix/lookup drafting for NemoChonk MTP generation.

The lookup index is a small per-slot LZ77-style hash chain over the prompt and
committed generated tokens.  It proposes a continuation from the most recent
earlier occurrence of the current suffix; the target model always verifies the
proposal, so using the lookup cannot change the output distribution.

A second lookup view strips common line-number prefixes from tool output so
matches can span numbered lines whose prefixes differ between occurrences.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Sequence

_MIN_MATCH = 4
_MAX_DRAFT = 10
_MAX_CHAIN = 64
_MAX_BACKTRACK = 64
_LINE_NUMBER_PREFIX = re.compile(r"(?m)^[ \t]*\d+[ \t]*(?:[:|→]|\t|->)[ \t]*")


@dataclass(frozen=True)
class SuffixDraftMatch:
    """A suffix match continuation and the matched suffix length."""

    tokens: tuple[int, ...]
    match_length: int
    view: str = "default"


def strip_line_number_prefixes(text: str) -> str:
    """Remove leading ``123:``/``123<TAB>``/``123|`` style line prefixes."""

    return _LINE_NUMBER_PREFIX.sub("", text)


class SuffixDrafter:
    """Per-slot suffix lookup index over token ids.

    ``min_match`` is the shortest suffix accepted for a lookup.  ``max_draft``
    bounds the number of continuation tokens returned.  When a tokenizer is
    supplied, a line-number-stripped lookup view is consulted if the default
    token view has no match and the prompt actually contains numbered lines.
    """

    def __init__(
        self,
        tokens: Sequence[int] = (),
        *,
        min_match: int = _MIN_MATCH,
        max_draft: int = _MAX_DRAFT,
        max_chain: int = _MAX_CHAIN,
        tokenizer: Any | None = None,
    ) -> None:
        if min_match < 1:
            raise ValueError("min_match must be positive")
        if max_draft < 1:
            raise ValueError("max_draft must be positive")
        if max_chain < 1:
            raise ValueError("max_chain must be positive")
        self.min_match = int(min_match)
        self.max_draft = int(max_draft)
        self.max_chain = int(max_chain)
        self._tokenizer = tokenizer
        self._history: list[int] = []
        self._index: dict[tuple[int, ...], list[int]] = {}
        self._line_view_enabled = False
        self._stripped_history: list[int] | None = None
        self._stripped_index: dict[tuple[int, ...], list[int]] | None = None
        self._stripped_dirty = True
        self._lookup_attempts = [0] * (self.max_draft + 1)
        self._lookup_accepts = [0] * (self.max_draft + 1)
        self.reset(tokens)

    @property
    def history(self) -> tuple[int, ...]:
        return tuple(self._history)

    def reset(self, tokens: Sequence[int]) -> None:
        self._history = [int(token) for token in tokens]
        self._index = self._build_index(self._history)
        self._stripped_history = None
        self._stripped_index = None
        self._stripped_dirty = True
        self._line_view_enabled = self._prompt_has_line_numbers(self._history)
        self._lookup_attempts = [0] * (self.max_draft + 1)
        self._lookup_accepts = [0] * (self.max_draft + 1)

    def append(self, token_id: int) -> None:
        self._history.append(int(token_id))
        self._add_to_index(self._history, self._index, len(self._history) - 1)
        self._stripped_dirty = True

    def _prompt_has_line_numbers(self, history: Sequence[int]) -> bool:
        if self._tokenizer is None or not history:
            return False
        try:
            text = self._tokenizer.decode(history, skip_special=False)
        except Exception:
            return False
        return strip_line_number_prefixes(text) != text

    def _build_index(self, history: Sequence[int]) -> dict[tuple[int, ...], list[int]]:
        index: dict[tuple[int, ...], list[int]] = {}
        for end in range(self.min_match - 1, len(history)):
            self._add_to_index(history, index, end)
        return index

    def _add_to_index(
        self,
        history: Sequence[int],
        index: dict[tuple[int, ...], list[int]],
        end: int,
    ) -> None:
        if end < self.min_match - 1:
            return
        key = tuple(history[end - self.min_match + 1 : end + 1])
        index.setdefault(key, []).append(end)

    def _rebuild_line_view(self) -> None:
        self._stripped_dirty = False
        self._stripped_history = None
        self._stripped_index = None
        if not self._line_view_enabled or self._tokenizer is None:
            return
        try:
            text = self._tokenizer.decode(self._history, skip_special=False)
            stripped_text = strip_line_number_prefixes(text)
            if stripped_text == text:
                return
            stripped = [int(token) for token in self._tokenizer.encode(stripped_text)]
        except Exception:
            return
        self._stripped_history = stripped
        self._stripped_index = self._build_index(stripped)

    def _search(
        self,
        history: Sequence[int],
        index: dict[tuple[int, ...], list[int]],
    ) -> SuffixDraftMatch | None:
        n = len(history)
        if n <= self.min_match:
            return None
        key = tuple(history[n - self.min_match : n])
        positions = index.get(key)
        if not positions:
            return None
        best: SuffixDraftMatch | None = None
        best_rank = (-1, -1)
        scanned = 0
        for cand in reversed(positions):
            if cand >= n - 1:
                continue
            if cand + 1 >= n:
                continue
            scanned += 1
            if scanned > self.max_chain:
                break
            match_length = self.min_match
            max_back = min(cand + 1, n - 1, _MAX_BACKTRACK)
            while (
                match_length < max_back
                and history[cand - match_length] == history[n - 1 - match_length]
            ):
                match_length += 1
            continuation = tuple(
                history[cand + 1 : min(n, cand + 1 + self.max_draft)]
            )
            if not continuation:
                continue
            rank = (match_length, cand)
            if rank > best_rank:
                best_rank = rank
                best = SuffixDraftMatch(
                    tokens=continuation,
                    match_length=match_length,
                )
        return best

    def observe_lookup(self, outcomes: Sequence[tuple[int, bool]]) -> None:
        """Record verified lookup outcomes as ``(draft_position, accepted)``."""

        for position, accepted in outcomes:
            index = int(position)
            if 1 <= index <= self.max_draft:
                self._lookup_attempts[index] += 1
                if accepted:
                    self._lookup_accepts[index] += 1

    def _position_acceptance(self, position: int) -> float:
        # Beta(9, 1) prior: a long suffix match usually predicts its first few
        # continuation tokens, while observations adapt quickly on failures.
        return (self._lookup_accepts[position] + 9.0) / (
            self._lookup_attempts[position] + 10.0
        )

    def choose_draft_length(
        self,
        available: int,
        min_budget: int,
        *,
        max_rows: int = 7,
    ) -> int:
        """Pick a lookup draft length maximizing expected tokens per verify ms.

        The expected emitted-token expression accounts for the target
        correction/bonus token and for the prefix product of per-position
        acceptance probabilities.  Verify cost is approximated by a linear
        row-count model fitted to the measured gfx1151 verify sweep.
        """

        min_budget = max(1, int(min_budget))
        max_rows = max(1, int(max_rows))
        max_k = min(self.max_draft, max_rows, max(int(available), min_budget))
        if max_k <= min_budget:
            return min_budget
        first_probability = 0.90
        best_k = min_budget
        best_score = -1.0
        for k in range(min_budget, max_k + 1):
            prefix = first_probability
            expected = 1.0 + prefix
            for position in range(1, k):
                if position < int(available):
                    probability = self._position_acceptance(position)
                else:
                    probability = first_probability
                prefix *= probability
                expected += prefix
            verify_cost = 3.8 + (k + 1)
            score = expected / verify_cost
            if score > best_score:
                best_score = score
                best_k = k
        return best_k

    def propose(self) -> SuffixDraftMatch | None:
        """Return the best suffix continuation, or ``None``."""

        match = self._search(self._history, self._index)
        if match is not None:
            return match
        if not self._line_view_enabled:
            return None
        if self._stripped_dirty:
            self._rebuild_line_view()
        if self._stripped_history is None or self._stripped_index is None:
            return None
        stripped_match = self._search(self._stripped_history, self._stripped_index)
        if stripped_match is None:
            return None
        return SuffixDraftMatch(
            tokens=stripped_match.tokens,
            match_length=stripped_match.match_length,
            view="line_numbers_stripped",
        )
