"""Short answers about a picture: a color, a word, a number."""

from __future__ import annotations

import re
import unicodedata

from hipengine.benchmark.evals.types import Item, Reply, Verdict


def _plain(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _names(text: str, answer: str) -> bool:
    """Whether the answer stands in the text on its own: 5 is not in 50, nor red in bored."""

    wanted = _plain(answer)
    if not wanted.isascii():
        # Japanese puts no spaces between words, and models add some.
        return wanted.replace(" ", "") in text.replace(" ", "")
    return re.search(rf"(?<![\w.]){re.escape(wanted)}(?!\w|\.\d)", text) is not None


def score(item: Item, reply: Reply) -> Verdict:
    text = _plain(reply.answer)
    if not text:
        return Verdict(False, "empty_reply")
    if not any(_names(text, answer) for answer in item.check["accept"]):
        return Verdict(False, "wrong_answer", reply.answer[:200])
    named = [answer for answer in item.check["reject"] if _names(text, answer)]
    if named:
        return Verdict(False, "several_answers", ", ".join(named))
    return Verdict(True)
