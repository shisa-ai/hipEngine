from __future__ import annotations

from hipengine.generation.nemochonk_suffix import (
    SuffixDrafter,
    strip_line_number_prefixes,
)


def test_strip_line_number_prefixes_common_tool_formats() -> None:
    text = "1: alpha\n 22\tbeta\n3|gamma\n123 plain\n-> arrow\n"
    assert strip_line_number_prefixes(text) == (
        "alpha\nbeta\ngamma\n123 plain\n-> arrow\n"
    )


def test_suffix_drafter_min_match_boundary_and_continuation() -> None:
    # A suffix shorter than min_match must not match.
    short = SuffixDrafter([1, 2, 3, 9, 1, 2], min_match=4, max_draft=8)
    assert short.propose() is None

    # At min_match, the continuation is copied from the earlier occurrence.
    match = SuffixDrafter(
        [1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4],
        min_match=4,
        max_draft=8,
    )
    proposal = match.propose()
    assert proposal is not None
    assert proposal.tokens == (5, 6, 7, 1, 2, 3, 4)
    assert proposal.match_length == 4
    assert proposal.view == "default"


def test_suffix_drafter_max_draft_and_append_update() -> None:
    drafter = SuffixDrafter(
        [10, 11, 12, 13, 14, 15, 10, 11, 12, 13],
        min_match=4,
        max_draft=2,
    )
    proposal = drafter.propose()
    assert proposal is not None
    assert proposal.tokens == (14, 15)
    assert proposal.match_length == 4

    drafter.append(14)
    drafter.append(15)
    extended = drafter.propose()
    assert extended is not None
    assert extended.match_length == 6
    assert extended.tokens == (10, 11)


def test_suffix_drafter_prefers_longest_match() -> None:
    tokens = [0, 1, 2, 3, 4, 5, 8, 9, 1, 2, 3, 4, 5, 9, 0, 1, 2, 3, 4, 5]
    drafter = SuffixDrafter(tokens, min_match=4, max_draft=4)
    proposal = drafter.propose()
    assert proposal is not None
    # The older occurrence matches six suffix tokens, beating the more recent
    # five-token match.
    assert proposal.match_length == 6
    assert proposal.tokens == (8, 9, 1, 2)


def test_suffix_drafter_tie_prefers_most_recent_match() -> None:
    tokens = [1, 2, 3, 4, 50, 1, 2, 3, 4, 60, 1, 2, 3, 4]
    drafter = SuffixDrafter(tokens, min_match=4, max_draft=4)
    proposal = drafter.propose()
    assert proposal is not None
    assert proposal.match_length == 4
    assert proposal.tokens == (60, 1, 2, 3)


def test_suffix_drafter_acceptance_model_adjusts_draft_length() -> None:
    fresh = SuffixDrafter([], max_draft=10)
    initial = fresh.choose_draft_length(7, 1, max_rows=7)
    assert 1 < initial < 7

    for _ in range(10):
        fresh.observe_lookup([(1, False), (2, False), (3, False)])
    rejected = fresh.choose_draft_length(7, 1, max_rows=7)
    assert 1 <= rejected < initial

    accepted = SuffixDrafter([], max_draft=10)
    for _ in range(10):
        accepted.observe_lookup([(position, True) for position in range(1, 7)])
    assert accepted.choose_draft_length(7, 1, max_rows=7) == 7


class _CharTokenizer:
    def decode(self, token_ids, *, skip_special: bool = False) -> str:
        return "".join(chr(int(token)) for token in token_ids)

    def encode(self, text: str) -> tuple[int, ...]:
        return tuple(ord(ch) for ch in text)


def test_suffix_drafter_line_number_stripped_view() -> None:
    tokenizer = _CharTokenizer()
    text = "1: a\n2: b\n3: c\n4: d\n5: a\n6: b\n7: c\n8: d"
    tokens = [ord(ch) for ch in text]
    drafter = SuffixDrafter(
        tokens,
        min_match=5,
        max_draft=10,
        tokenizer=tokenizer,
    )
    # The default view cannot match across differing line numbers.
    assert drafter._search(drafter._history, drafter._index) is None
    proposal = drafter.propose()
    assert proposal is not None
    assert proposal.view == "line_numbers_stripped"
    assert proposal.tokens == tuple(ord(ch) for ch in "\na\nb\nc\nd")
    assert proposal.match_length == 7


def test_suffix_drafter_line_view_is_skipped_without_line_numbers() -> None:
    tokenizer = _CharTokenizer()
    tokens = [ord(ch) for ch in "alpha beta gamma alpha beta gamma"]
    drafter = SuffixDrafter(
        tokens,
        min_match=4,
        max_draft=6,
        tokenizer=tokenizer,
    )
    proposal = drafter.propose()
    assert proposal is not None
    assert proposal.view == "default"
