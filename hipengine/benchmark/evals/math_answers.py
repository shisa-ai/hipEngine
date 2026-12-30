"""Does the final number match? ``check["answer"]`` is the number as text."""

from __future__ import annotations

from decimal import Decimal
import re

from hipengine.benchmark.evals.types import Item, Reply, Verdict

_NUMBERS = re.compile(r"(?<![\w.])-?\$?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)")
_BOXED = re.compile(r"\\boxed\{([^{}]*)\}")


def score(item: Item, reply: Reply) -> Verdict:
    found = final_number(reply.answer)
    if found is None:
        return Verdict(False, "no_number", reply.answer[-200:])
    if found != Decimal(item.check["answer"]):
        return Verdict(False, "wrong_number", f"{found}, expected {item.check['answer']}")
    return Verdict(True)


def final_number(text: str) -> Decimal | None:
    """The number after the last ``####``, else the last boxed one, else the last one.

    The format is requested, but only the arithmetic is scored: a correct
    ``#### $18.`` or ``\\boxed{18}`` is a correct answer.
    """

    text = text.replace("\\$", "$").replace("\\!", "").replace("*", "")
    boxed = _BOXED.findall(text)
    for part, position in ((text.rpartition("####")[2] if "####" in text else "", 0),
                           (boxed[-1] if boxed else "", 0), (text, -1)):
        numbers = _NUMBERS.findall(part)
        if numbers:
            return Decimal(numbers[position].replace("$", "").replace(",", ""))
    return None
