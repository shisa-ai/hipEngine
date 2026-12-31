from __future__ import annotations

import json

import pytest

from hipengine.speculative import prompt_lookup as pl
from hipengine.speculative.prompt_lookup import (
    PromptLookup,
    PromptLookupMatch,
    shadow_view_texts,
    without_line_numbers,
)


class _ByteTokenizer:
    """Minimal byte tokenizer with the two common encode/decode signatures."""

    def encode(self, text: str, *, add_special_tokens: bool = False):
        del add_special_tokens
        return list(str(text).encode("utf-8"))

    def decode(self, token_ids, *, skip_special: bool = True) -> str:
        del skip_special
        return bytes(int(token) for token in token_ids).decode("utf-8")


class _PositionalTokenizer:
    """Tokenizer without keyword options, like the unit-test fake tokenizers."""

    def encode(self, text: str):
        return [ord(char) for char in str(text)]

    def decode(self, token_ids):
        return "".join(chr(int(token)) for token in token_ids)


def test_shadow_view_texts_builds_json_and_diff_views_only_for_matching_prompts() -> None:
    json_code = 'Return JSON for this file:\n# json\ndef f():\n    """doc"""\n    return "x"\n'
    json_views = dict(shadow_view_texts(json_code))
    assert set(json_views) == {"json"}
    assert json_views["json"] == json.dumps(json_code, ensure_ascii=False)[1:-1]

    diff_code = "Output a unified diff:\n@@ -1,2 +1,2 @@\ndef f():\n    return 1\n"
    diff_views = dict(shadow_view_texts(diff_code))
    assert set(diff_views) == {"plus", "space"}
    assert diff_views["plus"] == "".join("+" + line for line in diff_code.splitlines(keepends=True))
    assert diff_views["space"] == "".join(" " + line for line in diff_code.splitlines(keepends=True))

    review = 'Review this code for bugs:\ndef f():\n    return "x"\n'
    assert shadow_view_texts(review) == ()
    assert shadow_view_texts("Explain the difference between two dispatches.") == ()
    prose = "Explain why the sky is blue in two short sentences."
    assert shadow_view_texts(prose) == ()
    assert shadow_view_texts("") == ()


def test_prompt_lookup_json_shadow_view_proposes_escaped_continuation() -> None:
    tokenizer = _ByteTokenizer()
    code = '# json\ndef f():\n    """doc"""\n    return "x"\n'
    prompt = tuple(code.encode("utf-8"))
    view = json.dumps(code, ensure_ascii=False)[1:-1].encode("utf-8")
    lookup = PromptLookup(shadow_tokenizer=tokenizer)

    root = ord("{")
    assert lookup.propose(prompt + (root,), 8) == ()
    generated = b'{"content": "' + view[:12]
    proposal = lookup.propose(prompt + tuple(generated), 8)
    assert proposal == tuple(view[12:20])
    assert lookup.last_match == PromptLookupMatch(start=len(prompt) + len(generated), length=12)
    assert lookup.diagnostics()["shadow_hits"] == 1
    assert lookup.diagnostics()["shadow_views"] == 1

    lookup.observe(5)
    assert lookup.diagnostics()["accepted_tokens"] == 5
    assert lookup.resume_point is None
    assert lookup.diagnostics()["shadow_hits"] == 1


def test_prompt_lookup_diff_shadow_view_proposes_prefixed_continuation() -> None:
    tokenizer = _ByteTokenizer()
    code = "Output a unified diff:\n def f():\n    return 1\n"
    prompt = tuple(code.encode("utf-8"))
    view = "".join(" " + line for line in code.splitlines(keepends=True)).encode("utf-8")
    lookup = PromptLookup(shadow_tokenizer=tokenizer)

    root = ord("`")
    assert lookup.propose(prompt + (root,), 8) == ()
    generated = b"```diff\n" + view[:12]
    proposal = lookup.propose(prompt + tuple(generated), 8)
    assert proposal == tuple(view[12:20])
    assert lookup.diagnostics()["shadow_hits"] == 1


_CODE = "def area(w, h):\n    if w < 0:\n        raise ValueError(w)\n\n    return w * h\n"


@pytest.mark.parametrize("number", [
    lambda n: f"{n:6d}\t", lambda n: f"{n}:", lambda n: f"{n}: ", lambda n: f"{n:4d} | ", lambda n: f"{n:3d}\u2192",
    lambda n: f"{n}-> ",
])
def test_line_numbers_go_and_indentation_stays(number) -> None:
    listing = "".join(number(n) + line for n, line in enumerate(_CODE.splitlines(keepends=True), 98))
    assert without_line_numbers(f"Read a.py:\n{listing}Fix it.\n") == f"Read a.py:\n{_CODE}Fix it.\n"


@pytest.mark.parametrize("text", [
    "", "At 12:30 we met.\n", "1: one\n2: two\nand no more\n", "10: a\n20: b\n30: c\n", "1. one\n2. two\n3. three\n",
    "3|a\n2|b\n1|c\n", ("9" * 5000 + ":\n") * 3,
])
def test_text_with_other_numbers_stays_as_it_is(text) -> None:
    assert without_line_numbers(text) == text
    assert shadow_view_texts(text) == ()


def test_a_numbered_file_is_copied_across_its_lines_without_the_numbers() -> None:
    listing = "".join(f"{n}\t{line}" for n, line in enumerate(_CODE.splitlines(keepends=True), 1))
    prompt = tuple(f"Read a.py:\n{listing}".encode())
    code = _CODE.encode()
    at = code.index(b"raise")  # Behind a line break, so the numbered text matches less.
    lookup = PromptLookup(shadow_tokenizer=_ByteTokenizer())
    assert lookup.propose((*prompt, ord("`")), 16) == ()
    assert lookup.propose((*prompt, ord("`"), *code[:at]), 16) == tuple(code[at:at + 16])
    end = code.index(b"\n", at)
    assert lookup.propose((*prompt, ord("`"), *code[:end]), 16) == tuple(code[end:end + 16])
    assert lookup.diagnostics()["shadow_hits"] == 2


def test_a_numbered_file_is_copied_into_a_tool_call() -> None:
    """The arguments of the call are JSON, and the numbers are not in them."""

    listing = "".join(f"{n}\t{line}" for n, line in enumerate(_CODE.splitlines(keepends=True), 1))
    views = dict(shadow_view_texts(f"Use write_file.\n{listing}"))
    assert set(views) == {"lines", "json", "plus", "space"}
    assert views["json"] == json.dumps(f"Use write_file.\n{_CODE}")[1:-1]
    assert "\n+    return w * h\n" in views["plus"]


def test_prompt_lookup_shadow_requires_full_continuation_and_ignores_short_views() -> None:
    tokenizer = _ByteTokenizer()
    code = '# json\ndef f():\n    """doc"""\n    return "x"\n'
    prompt = tuple(code.encode("utf-8"))
    view = json.dumps(code, ensure_ascii=False)[1:-1].encode("utf-8")
    lookup = PromptLookup(shadow_tokenizer=tokenizer)
    root = ord("{")
    assert lookup.propose(prompt + (root,), 8) == ()
    generated = b'{"content": "' + view[:12]
    # The view has fewer than 200 continuation tokens, so require_full declines.
    assert lookup.propose(prompt + tuple(generated), 200, require_full=True) == ()
    assert lookup.diagnostics()["hit_cycles"] == 0

    short = PromptLookup(shadow_tokenizer=tokenizer)
    # A prompt that does not build any view still returns no proposal.
    assert short.propose((1, 2, 3), 4) == ()
    assert short.propose((1, 2, 3, 4, 5), 4) == ()
    assert short.diagnostics()["shadow_views"] == 0


def test_prompt_lookup_shadow_requires_ten_token_match() -> None:
    tokenizer = _ByteTokenizer()
    code = '# json\ndef f():\n    """doc"""\n    return "x"\n'
    prompt = tuple(code.encode("utf-8"))
    view = json.dumps(code, ensure_ascii=False)[1:-1].encode("utf-8")
    lookup = PromptLookup(shadow_tokenizer=tokenizer)
    root = ord("{")
    assert lookup.propose(prompt + (root,), 8) == ()
    # A six-token suffix is below the shadow confidence floor.
    assert lookup.propose(prompt + tuple(b'{"content": "' + view[:6]), 8) == ()
    assert lookup.diagnostics()["shadow_hits"] == 0
    # Ten matched tokens are enough for a shadow proposal.
    assert lookup.propose(prompt + tuple(b'{"content": "' + view[:10]), 8) == tuple(view[10:18])
    assert lookup.diagnostics()["shadow_hits"] == 1


def test_prompt_lookup_shadow_snapshot_replays_pending_proposal() -> None:
    tokenizer = _ByteTokenizer()
    code = '# json\ndef f():\n    """doc"""\n    return "x"\n'
    prompt = tuple(code.encode("utf-8"))
    view = json.dumps(code, ensure_ascii=False)[1:-1].encode("utf-8")
    lookup = PromptLookup(shadow_tokenizer=tokenizer)
    root = ord("{")
    assert lookup.propose(prompt + (root,), 8) == ()
    generated = b'{"content": "' + view[:12]
    committed = prompt + tuple(generated)
    before = lookup.snapshot()
    counters = lookup.diagnostics()
    first = lookup.propose(committed, 8)
    assert first == tuple(view[12:20])
    lookup.observe(4)
    lookup.restore(before)
    assert lookup.diagnostics() == counters
    assert lookup.propose(committed, 8) == first
    assert lookup.last_match is not None
    assert lookup.resume_point is None


def test_prompt_lookup_shadow_caps_prompt_tokens_and_accepts_positional_tokenizer(monkeypatch) -> None:
    monkeypatch.setattr(pl, "MAX_SHADOW_PROMPT_TOKENS", 64)
    tokenizer = _PositionalTokenizer()
    prompt = tuple(tokenizer.encode("x" * 200 + "\n# json\ndef f():\n    return 1\n"))
    lookup = PromptLookup(shadow_tokenizer=tokenizer)
    assert lookup.propose(prompt + (1,), 4) == ()
    # Every built view uses only the capped prompt slice.
    for _name, tokens in lookup._shadow_views:
        assert len(tokens) <= 64
    assert lookup.diagnostics()["shadow_views"] >= 1


def test_prompt_lookup_shadow_rejects_unsupported_tokenizer() -> None:
    with pytest.raises(TypeError):
        PromptLookup(shadow_tokenizer=object())
