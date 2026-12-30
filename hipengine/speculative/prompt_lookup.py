"""Request-local prompt-lookup proposals copied from committed tokens.

This is a CPU policy mirror of ``src/models/qwen38_flash_next/prompt_lookup.hpp``
in gufo@f020bd3a037d58aa42138ca11fa895524e43cdd6. It keeps the C++ rule and
replaces the open-addressed 21-bit key table with plain Python tuples, so a key
is an exact token triple and cannot alias another triple.

The rule: the context ends in a three-token key. Among the newest 16 earlier
occurrences of that key, the one whose preceding tokens match the context
furthest back wins, and the tokens that followed it become the proposals.
Ties keep the newest occurrence because the length test is strict.

Policy choices carried over from the source:

* A request's first speculative step copies nothing. That step's position also
  bounds every later query, so a shared chat wrapper or tool header cannot count
  as a long matching answer before the answer exists.
* Greedy requests require 12 matched tokens and index everything they commit, so
  they may copy repetition inside their own answer. Sampled requests require 24
  and index only their starting context: an earlier part of a freshly generated
  answer is a poor source for new prose or code at temperature.
* The match is capped at 64 tokens, and a copy never crosses the indexed source
  boundary.
* Where the last verified copy's source continues, five matched tokens are
  enough to resume: output that edits a line of the text it is copying rejoins
  it a few tokens later. The copy must have kept at least half of its proposal,
  and the match must sit between 8 tokens before and 512 tokens after the resume
  point. A copy that kept fewer than half cannot open the shorter gate, because
  a long matching prefix can still precede a different field value or a
  different function body.

Proposals depend only on the committed prefix, so rejecting them cannot change
the target distribution: the verifier keeps its own sampling.

One instance belongs to one request. ``propose`` receives the prompt plus every
committed generated token, including the current root, and never uncommitted
drafts. It must extend what the instance has already seen; a shorter or
rewritten history raises instead of splicing two requests, so a caller starts a
new request with a new instance. There is no module-level state and no reset.

``snapshot`` and ``restore`` exist for a shared scheduler that plans a cycle and
then abandons the plan. They carry only the small decision state (request
boundary, resume point, pending copy, counters), never the token index: the
index holds derived entries for committed tokens only, so an aborted cycle
leaves it valid and the same history can be replayed. A rollback that shortens
the committed history is not supported and raises on the next ``propose``.
"""

from __future__ import annotations

import json
import operator
import re
import time
from dataclasses import dataclass
from typing import Any, Sequence

#: Context key width: the three tokens a proposal is looked up by.
KEY_TOKENS = 3
#: Matched tokens a greedy request needs before copying.
MIN_MATCH = 12
#: Matched tokens a sampled request needs before copying.
SAMPLED_MIN_MATCH = 24
#: Longest backwards match considered, in context tokens.
MAX_MATCH = 64
#: Earlier occurrences examined per query, newest first.
MAX_CANDIDATES = 16
#: Matched tokens that resume an accepted copy.
RESUME_MIN_MATCH = 5
#: How far past the last copy's end a resumed copy may continue.
RESUME_WINDOW = 512
#: How far before the last copy's end a resumed copy may sit.
RESUME_BACK = 8
#: Prompt tokens considered when building shadow views.
MAX_SHADOW_PROMPT_TOKENS = 32_768
#: Minimum suffix match length for a shadow view proposal.
SHADOW_MIN_MATCH = 10

#: The C++ source keeps token ids in ``std::int32_t``; the same range is
#: accepted here so this mirror cannot silently take wider ids.
MAX_TOKEN_ID = 2**31


@dataclass(frozen=True, slots=True)
class PromptLookupMatch:
    """Winning earlier occurrence: ``start`` is the first proposal index."""

    start: int
    length: int


@dataclass(frozen=True, slots=True)
class PromptLookupSnapshot:
    """One cycle's decision state. Never holds the token index or the tokens."""

    request_start: int | None
    resume: int | None
    pending: tuple[int, int] | None
    match: PromptLookupMatch | None
    calls: int
    hit_cycles: int
    proposed_tokens: int
    accepted_tokens: int
    sampled: bool
    shadow_hits: int = 0


def _as_int(value: object, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, not bool")
    try:
        number = operator.index(value)  # type: ignore[arg-type]
    except TypeError:
        raise TypeError(f"{name} must be an integer") from None
    return int(number)


def _as_tokens(committed: Sequence[int]) -> tuple[int, ...]:
    try:
        raw = tuple(committed)
    except TypeError:
        raise TypeError("committed must be a sequence of token ids") from None
    tokens: list[int] = []
    for token in raw:
        token_id = _as_int(token, "token id")
        if token_id < 0 or token_id >= MAX_TOKEN_ID:
            raise ValueError("token ids must be in [0, 2**31)")
        tokens.append(token_id)
    return tuple(tokens)


#: ``12<TAB>code``, ``12:code``, ``12 | code`` and similar, as tools list a file.
_NUMBERED_LINE = re.compile(r"[ \t]*(\d{1,9})(?:\t|[ ]*(?:->|[:|\u2192]))")
#: Consecutive numbers that make a listing. A short enumeration is just text.
_LISTING_LINES = 3


def without_line_numbers(text: str) -> str:
    """Drop the line numbers of file listings, but keep the indentation of the code."""

    lines = text.splitlines(keepends=True)
    found = [_NUMBERED_LINE.match(line) for line in lines]
    start = 0
    while start < len(lines):
        end = start + 1
        while end < len(lines) and found[end - 1] and found[end] and int(found[end][1]) == int(found[end - 1][1]) + 1:
            end += 1
        if end - start >= _LISTING_LINES:
            rest = [line[match.end():] for line, match in zip(lines[start:end], found[start:end])]
            if all(line.startswith(" ") for line in rest if line.strip()):  # It belongs to the number.
                rest = [line.removeprefix(" ") for line in rest]
            lines[start:end] = rest
        start = end
    return "".join(lines)


def shadow_view_texts(prompt_text: str) -> tuple[tuple[str, str], ...]:
    """Return the renderings of prompt text that an answer may repeat it in.

    Shadow views let a token-level lookup see copies whose token sequence is
    transformed by an agent's formats: a tool numbers the lines of a file it
    reads, a JSON string escapes newlines, quotes and backslashes, and a
    unified diff prefixes lines with ``+`` or a space. Views are gated by prompt
    content so ordinary prose does not pay tokenization cost or risk spurious
    matches from an unrelated format.
    """

    text = str(prompt_text)
    if not text:
        return ()
    lower = text.lower()
    views: list[tuple[str, str]] = []
    plain = without_line_numbers(text)
    if plain != text:
        views.append(("lines", plain))
        text = plain  # Nobody writes the numbers back into JSON or a diff.
    lines = text.splitlines(keepends=True)

    def mentions(words: tuple[str, ...]) -> bool:
        pattern = r"(?<![a-z0-9])(" + "|".join(map(re.escape, words)) + r")(?![a-z0-9])"
        return re.search(pattern, lower) is not None

    json_like = mentions(
        ("json", "jsonl", "tool_call", "write_file", "edit_file", "apply_patch")
    )
    if json_like:
        views.append(("json", json.dumps(text, ensure_ascii=False)[1:-1]))
    diff_like = mentions(
        ("diff", "patch", "unified", "write_file", "edit_file", "apply_patch")
    )
    has_diff_markers = any(
        line.startswith(("@@", "+++", "---")) for line in lines
    )
    if "\n" in text and (diff_like or has_diff_markers):
        views.append(("plus", "".join("+" + line for line in lines)))
        views.append(("space", "".join(" " + line for line in lines)))
    return tuple(views)


def _tokenizer_encode(tokenizer: Any, text: str) -> tuple[int, ...]:
    try:
        values = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        values = tokenizer.encode(text)
    return tuple(int(value) for value in values)


def _tokenizer_decode(tokenizer: Any, tokens: Sequence[int]) -> str:
    try:
        return str(tokenizer.decode(tokens, skip_special=True))
    except TypeError:
        try:
            return str(tokenizer.decode(tokens, skip_special_tokens=True))
        except TypeError:
            return str(tokenizer.decode(tokens))


class _SuffixAutomaton:
    """Linear-time suffix automaton over one shadow token view."""

    __slots__ = ("_next", "_link", "_length", "_first_pos")

    def __init__(self, tokens: Sequence[int]) -> None:
        transitions: list[dict[int, int]] = [{}]
        link = [-1]
        length = [0]
        first_pos = [-1]
        last = 0
        for position, token in enumerate(tokens):
            cur = len(transitions)
            transitions.append({})
            length.append(length[last] + 1)
            link.append(0)
            first_pos.append(position)
            state = last
            while state != -1 and token not in transitions[state]:
                transitions[state][token] = cur
                state = link[state]
            if state == -1:
                link[cur] = 0
            else:
                nxt = transitions[state][token]
                if length[state] + 1 == length[nxt]:
                    link[cur] = nxt
                else:
                    clone = len(transitions)
                    transitions.append(dict(transitions[nxt]))
                    length.append(length[state] + 1)
                    link.append(link[nxt])
                    first_pos.append(first_pos[nxt])
                    while state != -1 and transitions[state].get(token) == nxt:
                        transitions[state][token] = clone
                        state = link[state]
                    link[nxt] = clone
                    link[cur] = clone
            last = cur
        self._next = transitions
        self._link = link
        self._length = length
        self._first_pos = first_pos

    def longest_suffix(self, pattern: Sequence[int], max_length: int) -> tuple[int, int]:
        """Return (match length, end index in view) of the longest suffix match."""

        if max_length <= 0 or not pattern or len(self._next) == 1:
            return 0, -1
        state = 0
        matched = 0
        for token in pattern[-max_length:]:
            while state != 0 and token not in self._next[state]:
                state = self._link[state]
                matched = self._length[state]
            nxt = self._next[state].get(token)
            if nxt is not None:
                state = nxt
                matched += 1
            else:
                state = 0
                matched = 0
        if matched == 0:
            return 0, -1
        return matched, self._first_pos[state]


class PromptLookup:
    """One request's index over its own committed tokens.

    The request boundary is captured by the first :meth:`propose` call, so a new
    request needs a new instance rather than a reset.
    """

    def __init__(
        self, sampled: bool = False, *, shadow_tokenizer: Any | None = None
    ) -> None:
        if not isinstance(sampled, bool):
            raise TypeError("sampled must be a bool")
        if shadow_tokenizer is not None and not (
            callable(getattr(shadow_tokenizer, "encode", None))
            and callable(getattr(shadow_tokenizer, "decode", None))
        ):
            raise TypeError("shadow_tokenizer must expose encode() and decode()")
        self._sampled = sampled
        self._shadow_tokenizer = shadow_tokenizer
        self._shadow_built = False
        self._shadow_views: tuple[tuple[str, tuple[int, ...]], ...] = ()
        self._shadow_sams: tuple[_SuffixAutomaton, ...] = ()
        self._shadow_build_ms = 0.0
        self._shadow_hits = 0
        # Key -> end of its most recent occurrence; ``_previous[end]`` chains
        # earlier occurrences of the same key, newest first.
        self._heads: dict[tuple[int, ...], int] = {}
        self._previous: list[int] = []
        self._committed: tuple[int, ...] | list[int] = ()
        self._request_start: int | None = None
        self._resume: int | None = None
        self._pending: tuple[int, int] | None = None
        self._match: PromptLookupMatch | None = None
        self._calls = 0
        self._hit_cycles = 0
        self._proposed_tokens = 0
        self._accepted_tokens = 0

    @property
    def sampled(self) -> bool:
        return self._sampled

    @property
    def request_start(self) -> int | None:
        """Committed index of the first proposal step, before it runs."""

        return self._request_start

    @property
    def committed_tokens(self) -> int:
        """History already supplied, including the sampled answer we cannot copy."""

        return len(self._committed)

    @property
    def indexed_tokens(self) -> int:
        """Committed tokens whose continuations may be copied."""

        return len(self._previous)

    @property
    def resume_point(self) -> int | None:
        """Committed index the last mostly accepted copy continues at."""

        return self._resume

    @property
    def last_match(self) -> PromptLookupMatch | None:
        """Winning match of the last :meth:`propose` call, if any."""

        return self._match

    def diagnostics(self) -> dict[str, int | bool | float]:
        """Plain snapshot of this request's copy counters.

        ``calls`` counts completed :meth:`propose` calls (a rejected argument or
        history does not count), ``hit_cycles`` counts the calls that returned a
        non-empty proposal, ``proposed_tokens`` sums those proposals, and
        ``accepted_tokens`` sums :meth:`observe`'s accepted counts.
        """

        diagnostics: dict[str, int | bool | float] = {
            "calls": self._calls,
            "hit_cycles": self._hit_cycles,
            "proposed_tokens": self._proposed_tokens,
            "accepted_tokens": self._accepted_tokens,
            "sampled": self._sampled,
        }
        if self._shadow_tokenizer is not None:
            diagnostics["shadow_views"] = len(self._shadow_views)
            diagnostics["shadow_hits"] = self._shadow_hits
            diagnostics["shadow_build_ms"] = round(self._shadow_build_ms, 3)
        return diagnostics

    def snapshot(self) -> PromptLookupSnapshot:
        """Capture this cycle's decision state without touching the index."""

        return PromptLookupSnapshot(
            request_start=self._request_start,
            resume=self._resume,
            pending=self._pending,
            match=self._match,
            calls=self._calls,
            hit_cycles=self._hit_cycles,
            proposed_tokens=self._proposed_tokens,
            accepted_tokens=self._accepted_tokens,
            sampled=self._sampled,
            shadow_hits=self._shadow_hits,
        )

    def restore(self, snapshot: PromptLookupSnapshot) -> None:
        """Roll the decision state back to ``snapshot``.

        The index keeps the entries it derived from committed tokens: an aborted
        cycle indexed exactly the history it was given, so replaying that same
        history proposes the same tokens. Restoring a first-step snapshot puts
        the request boundary back to ``None`` so the first step copies nothing
        again. A snapshot with a different sampling policy is rejected; callers
        must retain snapshots with their owning request.
        """

        if not isinstance(snapshot, PromptLookupSnapshot):
            raise TypeError("restore() needs a PromptLookupSnapshot")
        if snapshot.sampled != self._sampled:
            raise ValueError("snapshot belongs to a different request policy")
        self._request_start = snapshot.request_start
        self._resume = snapshot.resume
        self._pending = snapshot.pending
        self._match = snapshot.match
        self._calls = snapshot.calls
        self._hit_cycles = snapshot.hit_cycles
        self._proposed_tokens = snapshot.proposed_tokens
        self._accepted_tokens = snapshot.accepted_tokens
        self._shadow_hits = snapshot.shadow_hits

    def propose(self, committed: Sequence[int], max_tokens: int, *, require_full: bool = False) -> tuple[int, ...]:
        """Return up to ``max_tokens`` copied tokens for this committed prefix.

        The first call for a request captures the request boundary at the
        current root token, indexes the copy sources and returns nothing.
        Later calls must extend the same history. ``require_full`` declines a
        source with fewer than ``max_tokens`` remaining tokens, for schedulers
        whose reservation requires exactly that many candidates.
        """

        tokens = _as_tokens(committed)
        budget = _as_int(max_tokens, "max_tokens")
        if budget <= 0:
            raise ValueError("max_tokens must be positive")

        if self._request_start is None:
            if not tokens:
                raise ValueError(
                    "the first propose() call needs the prompt plus the current "
                    "root token"
                )
            if self._committed and tokens != tuple(self._committed):
                # Only a replayed first step reaches here with an index already
                # built: keep it exact rather than splicing a second request.
                raise ValueError(
                    "a restored first step must replay the history it indexed; a "
                    "new request needs a new PromptLookup"
                )
            # The root is the last committed token and has no continuation yet.
            self._request_start = len(tokens) - 1
            self._committed = tokens
            self._index(tokens, self._source_limit())
            self._build_shadow_views(tokens[: self._request_start])
            self._pending = None
            self._match = None
            self._calls += 1
            return ()

        self._require_append_only(tokens)
        return self._propose_indexed(tokens, budget, require_full)

    def propose_extension(
        self, committed_delta: Sequence[int], max_tokens: int, *, require_full: bool = False,
    ) -> tuple[int, ...]:
        """Append only newly committed IDs after the initial full-history proposal."""
        if self._request_start is None:
            raise ValueError('propose the initial committed history first')
        budget = _as_int(max_tokens, 'max_tokens')
        if budget <= 0:
            raise ValueError('max_tokens must be positive')
        delta = _as_tokens(committed_delta)
        if not isinstance(self._committed, list):
            self._committed = list(self._committed)
        self._committed.extend(delta)
        return self._propose_indexed(self._committed, budget, require_full)

    def _propose_indexed(
        self, tokens: Sequence[int], budget: int, require_full: bool,
    ) -> tuple[int, ...]:
        self._index(tokens, self._source_limit())
        self._calls += 1

        match = self._find(tokens)
        raw_count = (
            min(budget, self.indexed_tokens - match.start)
            if match is not None else 0
        )
        raw_valid = (
            match is not None
            and raw_count > 0
            and not (require_full and raw_count != budget)
        )
        shadow = None
        if self._shadow_sams:
            shadow = self._find_shadow(
                tokens, min_continuation=budget if require_full else 1
            )
        if shadow is not None and (not raw_valid or shadow[0] > match.length):
            length, view_tokens, end, _name = shadow
            count = min(budget, len(view_tokens) - end)
            self._match = PromptLookupMatch(start=len(tokens), length=length)
            self._pending = (-1, count)
            self._hit_cycles += 1
            self._proposed_tokens += count
            self._shadow_hits += 1
            return tuple(view_tokens[end : end + count])

        self._match = match
        if not raw_valid:
            # Nothing was proposed, so there is no copy to resume or to observe.
            self._pending = None
            return ()
        self._pending = (match.start, raw_count)
        self._hit_cycles += 1
        self._proposed_tokens += raw_count
        return tuple(tokens[match.start : match.start + raw_count])

    def observe(self, accepted: int, checked: int | None = None) -> None:
        """Attribute ``accepted`` verified tokens to the pending proposal.

        ``checked`` says that only that many of its first tokens were verified.

        The accepted count is recorded once and the pending proposal is cleared,
        so a repeated call cannot double count. ``accepted`` of zero after a
        cycle that proposed nothing is allowed; anything else without a pending
        proposal is a caller error.
        """

        kept = _as_int(accepted, "accepted")
        if kept < 0:
            raise ValueError("accepted must be non-negative")
        pending = self._pending
        if pending is None:
            if kept != 0:
                raise ValueError("observe() has no pending proposal to attribute")
            return
        start, proposed = pending
        if checked is not None:
            proposed = min(proposed, _as_int(checked, "checked"))
        if kept > proposed:
            raise ValueError("accepted must not exceed the proposed token count")
        if not proposed:  # None of it was verified, so nothing is known about it.
            self._pending = None
            return
        self._pending = None
        self._accepted_tokens += kept
        if start < 0:
            # Shadow-view proposals have no committed source index; they do
            # not open the raw-copy resume window.
            self._resume = None
        elif 2 * kept < proposed:
            self._resume = None
        else:
            self._resume = start + kept

    def _build_shadow_views(self, prompt_tokens: Sequence[int]) -> None:
        if self._shadow_built:
            return
        self._shadow_built = True
        tokenizer = self._shadow_tokenizer
        if tokenizer is None or not prompt_tokens:
            return
        started = time.perf_counter()
        prompt_slice = tuple(prompt_tokens[-MAX_SHADOW_PROMPT_TOKENS:])
        text = _tokenizer_decode(tokenizer, prompt_slice)
        views: list[tuple[str, tuple[int, ...]]] = []
        for name, view_text in shadow_view_texts(text):
            view_tokens = _tokenizer_encode(tokenizer, view_text)
            if len(view_tokens) > MAX_SHADOW_PROMPT_TOKENS:
                view_tokens = view_tokens[-MAX_SHADOW_PROMPT_TOKENS:]
            if len(view_tokens) < SHADOW_MIN_MATCH + 1:
                continue
            views.append((name, view_tokens))
        self._shadow_views = tuple(views)
        self._shadow_sams = tuple(_SuffixAutomaton(tokens) for _, tokens in views)
        self._shadow_build_ms = (time.perf_counter() - started) * 1000.0

    def _find_shadow(
        self, tokens: Sequence[int], *, min_continuation: int,
    ) -> tuple[int, tuple[int, ...], int, str] | None:
        request_start = self._request_start
        if request_start is None or not self._shadow_sams:
            return None
        context = len(tokens)
        available = context - min(context, request_start)
        max_match = min(MAX_MATCH, available)
        if max_match < SHADOW_MIN_MATCH:
            return None
        best: tuple[int, tuple[int, ...], int, str] | None = None
        for (name, view_tokens), automaton in zip(
            self._shadow_views, self._shadow_sams
        ):
            length, position = automaton.longest_suffix(tokens, max_match)
            if length < SHADOW_MIN_MATCH:
                continue
            end = position + 1
            if len(view_tokens) - end < min_continuation:
                continue
            if best is None or length > best[0]:
                best = (length, view_tokens, end, name)
        return best

    def _source_limit(self) -> int:
        if self._sampled:
            request_start = self._request_start
            if request_start is None:  # pragma: no cover - propose() sets it first
                return 0
            return request_start
        return len(self._committed)

    def _require_append_only(self, tokens: tuple[int, ...]) -> None:
        previous = self._committed
        if len(tokens) < len(previous):
            raise ValueError(
                "committed history shrank; a new request needs a new PromptLookup"
            )
        if previous and tokens[:len(previous)] != tuple(previous):
            raise ValueError(
                "committed history was rewritten in place; a new request needs a "
                "new PromptLookup"
            )
        self._committed = tokens

    def _index(self, tokens: Sequence[int], stop: int) -> None:
        """Index keys for every end index below ``stop``, append-only."""

        for end in range(len(self._previous), stop):
            previous = -1
            if end >= KEY_TOKENS:
                key = tuple(tokens[end - KEY_TOKENS : end])
                previous = self._heads.get(key, -1)
                self._heads[key] = end
            self._previous.append(previous)

    def _find(self, tokens: Sequence[int]) -> PromptLookupMatch | None:
        request_start = self._request_start
        if request_start is None:  # pragma: no cover - propose() sets it first
            return None
        context = len(tokens)
        # Only tokens at or after the first proposal step may be matched, so a
        # wrapper shared with the prompt cannot count as a long matching answer.
        available = context - min(context, request_start)
        max_match = min(MAX_MATCH, available)
        if max_match < KEY_TOKENS:
            return None
        minimum = SAMPLED_MIN_MATCH if self._sampled else MIN_MATCH
        indexed = len(self._previous)
        best: PromptLookupMatch | None = None
        end = self._heads.get(tuple(tokens[context - KEY_TOKENS : context]))
        for _ in range(MAX_CANDIDATES):
            if end is None or end < 0:
                break
            length = KEY_TOKENS
            while (
                length < max_match
                and end > length
                and tokens[end - length - 1] == tokens[context - length - 1]
            ):
                length += 1
            resumes = (
                self._resume is not None
                and end + RESUME_BACK >= self._resume
                and end <= self._resume + RESUME_WINDOW
            )
            if (
                end < indexed
                and (best is None or length > best.length)
                and (length >= minimum or (resumes and length >= RESUME_MIN_MATCH))
            ):
                best = PromptLookupMatch(start=end, length=length)
            end = self._previous[end]
        return best


__all__ = [
    "KEY_TOKENS",
    "MAX_CANDIDATES",
    "MAX_MATCH",
    "MAX_SHADOW_PROMPT_TOKENS",
    "MAX_TOKEN_ID",
    "MIN_MATCH",
    "PromptLookup",
    "PromptLookupMatch",
    "PromptLookupSnapshot",
    "RESUME_BACK",
    "RESUME_MIN_MATCH",
    "RESUME_WINDOW",
    "SAMPLED_MIN_MATCH",
    "SHADOW_MIN_MATCH",
    "shadow_view_texts",
    "without_line_numbers",
]
