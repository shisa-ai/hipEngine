"""Did the reply keep the stated, checkable constraints?

``check["constraints"]`` lists ``{"kind": ..., <arguments>}``; all must hold.
The kinds up to ``two_responses`` match the checks of the same meaning in
Google's IFEval (google-research@b58316bf, Apache-2.0). The two letter-case
kinds leave out its language detection. The rest serve the Japanese items.
"""

from __future__ import annotations

from collections.abc import Callable
import json
import re
from typing import Any
import unicodedata

from hipengine.benchmark.evals.types import Item, Reply, Verdict


def score(item: Item, reply: Reply) -> Verdict:
    text = reply.answer
    broken = [c["kind"] for c in item.check["constraints"] if not (text and holds(text, **c))]
    return Verdict(False, broken[0], ", ".join(broken)) if broken else Verdict(True)


def holds(text: str, kind: str, **arguments: Any) -> bool:
    return CONSTRAINTS[kind](text, **arguments)


def _compare(count: int, relation: str, limit: int) -> bool:
    return {"less than": count < limit, "at least": count >= limit, "exactly": count == limit}[relation]


def _json_value(text: str) -> Any:
    body = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.IGNORECASE).strip()
    return json.loads(body)


def _is_json(text: str) -> bool:
    try:
        _json_value(text)
    except ValueError:
        return False
    return True


def _json_keys(text: str, keys: list[str]) -> bool:
    try:
        value = _json_value(text)
    except ValueError:
        return False
    return isinstance(value, dict) and list(value) == keys


def _highlights(text: str, count: int) -> bool:
    single = [m for m in re.findall(r"\*[^\n*]*\*", text) if m.strip("*").strip()]
    double = [m for m in re.findall(r"\*\*[^\n*]*\*\*", text) if m[2:-2].strip()]
    return len(single) + len(double) >= count


def _separated(text: str, separator: str) -> list[str] | None:
    """Parts between separators; None when one in the middle is empty."""

    parts = re.split(separator, text)
    if any(not part.strip() for part in parts[1:-1]):
        return None
    return [part for part in parts if part.strip()]


def _paragraphs(text: str, count: int) -> bool:
    parts = _separated(text, r"\s?\*\*\*\s?")
    return parts is not None and len(parts) == count


def _two_responses(text: str) -> bool:
    parts = _separated(text, r"\*{6}")
    return parts is not None and len(parts) == 2 and parts[0].strip() != parts[1].strip()


def _nth_paragraph_first_word(text: str, count: int, nth: int, word: str) -> bool:
    parts = re.split(r"\n\n", text)
    if sum(bool(part.strip()) for part in parts) != count or not parts[nth - 1].strip():
        return False
    first = parts[nth - 1].split()[0].lstrip("'").lstrip('"')
    return re.split(r"[.,?!'\"]", first)[0].lower() == word.lower()


def _postscript(text: str, marker: str) -> bool:
    pattern = {"P.P.S": r"p\.\s?p\.\s?s", "P.S.": r"p\.\s?s\."}.get(marker, re.escape(marker.lower()))
    return re.search(pattern, text.lower()) is not None


def _script(text: str, name: str) -> bool:
    # The long mark is named without a script but only appears with kana.
    return any(unicodedata.name(char, "").startswith(name) for char in text)


CONSTRAINTS: dict[str, Callable[..., bool]] = {
    "no_comma": lambda text: "," not in text,
    "word_count": lambda text, relation, count: _compare(len(re.findall(r"\w+", text)), relation, count),
    "letter_count": lambda text, letter, relation, count: _compare(
        text.lower().count(letter.lower()), relation, count),
    "contains_all": lambda text, words: all(re.search(word, text, re.IGNORECASE) for word in words),
    "contains_none": lambda text, words: not any(
        re.search(rf"\b{word}\b", text, re.IGNORECASE) for word in words),
    "word_frequency": lambda text, word, relation, count: _compare(
        len(re.findall(word, text, re.IGNORECASE)), relation, count),
    "highlights": _highlights,
    "bullets": lambda text, count: len(re.findall(r"^\s*(?:\*[^*]|-).*$", text, re.MULTILINE)) == count,
    "placeholders": lambda text, count: len(re.findall(r"\[.*?\]", text)) >= count,
    "paragraphs": _paragraphs,
    "sections": lambda text, word, count: len(re.split(rf"\s?{word}\s?\d+\s?", text)) - 1 >= count,
    "nth_paragraph_first_word": _nth_paragraph_first_word,
    "title": lambda text: any(m.lstrip("<").rstrip(">").strip() for m in re.findall(r"<<[^\n]+>>", text)),
    "json": _is_json,
    "one_of": lambda text, options: any(option in text for option in options),
    "quoted": lambda text: len(text) > 1 and text[0] == text[-1] == '"',
    "ends_with": lambda text, phrase: text.strip().strip('"').lower().endswith(phrase.strip().lower()),
    "starts_with": lambda text, phrase: text.lower().startswith(phrase.strip().lower()),
    "postscript": _postscript,
    "lowercase": lambda text: text.islower(),
    "uppercase": lambda text: text.isupper(),
    "two_responses": _two_responses,
    "char_count": lambda text, relation, count: _compare(len(re.sub(r"\s", "", text)), relation, count),
    "line_count": lambda text, count: len([line for line in text.splitlines() if line.strip()]) == count,
    "every_line": lambda text, pattern: all(
        re.fullmatch(pattern, line.strip()) for line in text.splitlines() if line.strip()),
    "lacks": lambda text, words: not any(word in text for word in words),
    "exact": lambda text, answers: text.strip("「」。 \n") in answers,
    "json_keys": _json_keys,
    "no_katakana": lambda text: not _script(text, "KATAKANA"),
    "no_kanji": lambda text: not _script(text, "CJK UNIFIED"),
    "japanese": lambda text: _script(text, "HIRAGANA") or _script(text, "KATAKANA"),
    "no_japanese": lambda text: not any(_script(text, s) for s in ("HIRAGANA", "KATAKANA", "CJK UNIFIED")),
}
