#!/usr/bin/env python3
"""Write word problems no model has seen: our own texts, drawn numbers, computed answers.

    python scripts/build_fresh_math.py

Another ``SEED`` gives another set of the same difficulty; save it as the next version.
"""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
import json
from pathlib import Path
import random

SEED = 20261229
PER_PROBLEM = 2
OUTPUT = Path(__file__).resolve().parents[1] / "benchmarks" / "evals" / "math-fresh-v1.jsonl"
REQUEST = "\n\nWork it out step by step. End with one line: `#### ` followed by the final number."
Pick = Callable[..., int]
Problem = tuple[str, Fraction]


def bakery(n: Pick) -> Problem:
    trays, rolls, share, early, late = n(6, 15), n(20, 48, 4), n(40, 80, 5), n(3, 6), n(1, 2)
    baked = trays * rolls
    morning = Fraction(baked * share, 100)
    afternoon = (baked - morning) / 2
    return (f"A bakery bakes {trays} trays of {rolls} rolls. It sells {share}% of the rolls in the morning for "
            f"${early} each. In the afternoon it sells half of the remaining rolls for ${late} each and gives the rest "
            "away. How many dollars does the bakery take in?",
            _whole(morning, afternoon) and morning * early + afternoon * late)


def tank(n: Pick) -> Problem:
    size, full, pump, leak, minutes = n(600, 1600, 50), n(20, 45, 5), n(18, 35), n(3, 9), n(8, 20)
    level = Fraction(size * full, 100) + (pump - leak) * minutes
    return (f"A tank holds {size} liters and is {full}% full. For {minutes} minutes a pump adds {pump} liters per "
            f"minute while a leak drains {leak} liters per minute. How many liters are then missing to fill the tank?",
            size - level)


def cyclists(n: Pick) -> Problem:
    first, second, hours, more = n(14, 24), n(12, 22), n(2, 4), n(2, 5)
    distance = (first + second) * hours + second * more
    return (f"Two cyclists start at the same time from towns {distance} km apart and ride toward each other, one at "
            f"{first} km/h and the other at {second} km/h. After {hours} hours the first cyclist stops and waits. How "
            "many more hours does the second cyclist ride until they meet?", Fraction(more))


def wages(n: Pick) -> Problem:
    wage, hours, tax, insurance = n(16, 34, 2), n(43, 56), n(90, 180, 5), n(25, 70, 5)
    earned = 40 * wage + (hours - 40) * Fraction(3 * wage, 2)
    return (f"Mina earns ${wage} an hour for the first 40 hours of a week and one and a half times as much for every "
            f"hour after that. Last week she worked {hours} hours. ${tax} was taken off for tax and ${insurance} for "
            "insurance. How many dollars was she paid?", earned - tax - insurance)


def nuts(n: Pick) -> Problem:
    a, x, b, y, spoiled = n(12, 30), n(6, 10), n(10, 25), n(11, 16), n(2, 6)
    price = n(17, 24)
    return (f"A shop buys {a} kg of peanuts at ${x} per kg and {b} kg of cashews at ${y} per kg and mixes them. "
            f"{spoiled} kg of the mix spoil. The shop sells all the rest at ${price} per kg. How many dollars of "
            "profit does it make?", Fraction((a + b - spoiled) * price - a * x - b * y))


def ages(n: Pick) -> Problem:
    child, times, years, later = n(6, 14), n(3, 5), n(3, 9), n(11, 18)
    return (f"Ravi is {times} times as old as his daughter. In {years} years their ages will add up to "
            f"{(times + 1) * child + 2 * years}. How old will Ravi be in {later} years?",
            Fraction(times * child + later))


def garden(n: Pick) -> Problem:
    width, longer, fence, turf = n(7, 16), n(3, 12), n(8, 19), n(4, 9)
    return (f"A rectangular garden is {longer} m longer than it is wide, and its perimeter is "
            f"{4 * width + 2 * longer} m. A fence around it costs ${fence} per meter and turf for the whole garden "
            f"costs ${turf} per square meter. How many dollars do the fence and the turf cost together?",
            Fraction((4 * width + 2 * longer) * fence + width * (width + longer) * turf))


def clubs(n: Pick) -> Problem:
    students, sport, music, both = n(240, 640, 20), n(35, 55, 5), n(20, 35, 5), n(18, 40)
    return (f"A school has {students} students. {sport}% of them play a sport and {music}% play an instrument. "
            f"{both} students do both. How many students do neither?",
            students - Fraction(students * (sport + music), 100) + both)


def savings(n: Pick) -> Problem:
    a, x, b, y, weeks = n(120, 300, 10), n(30, 60, 5), n(40, 110, 10), n(10, 25, 5), n(6, 14)
    return (f"Olga has ${a} and saves ${x} every week. Tom has ${b} and saves ${y} every week. After {weeks} weeks "
            "Olga spends a third of her money on a bicycle. How many dollars more than Tom does she have then?",
            Fraction(2 * (a + x * weeks), 3) - b - y * weeks)


def order(n: Pick) -> Problem:
    chairs, price, tables, cost, off, coupon, delivery = (n(4, 12), n(35, 80, 5), n(2, 4), n(120, 260, 20),
                                                        n(10, 30, 5), n(15, 40, 5), n(20, 45))
    return (f"A cafe orders {chairs} chairs at ${price} each and {tables} tables at ${cost} each. The seller takes "
            f"{off}% off the total, then another ${coupon} for a coupon, and adds ${delivery} for delivery. How many "
            "dollars does the cafe pay?",
            Fraction((chairs * price + tables * cost) * (100 - off), 100) - coupon + delivery)


def machines(n: Pick) -> Problem:
    a, b, alone, together = n(35, 70), n(40, 90), n(2, 6), n(3, 9)
    return (f"An old machine makes {a} parts per hour and a new one {b} parts per hour. For an order of "
            f"{a * alone + (a + b) * together} parts the old machine works alone for {alone} hours. Then both work "
            "until the order is done. How many hours does the whole order take?", Fraction(alone + together))


def novel(n: Pick) -> Problem:
    pages, days, more, rest = n(18, 34), n(5, 9), n(6, 15), n(4, 11)
    return (f"Yuki reads {pages} pages a day for {days} days. From then on she reads {more} pages a day more than "
            f"before and finishes the book of {pages * days + (pages + more) * rest} pages. How many days does she "
            "read in total?", Fraction(days + rest))


def pencils(n: Pick) -> Problem:
    boxes, each, weight, teachers, taken, classes = n(14, 30), n(24, 60, 12), n(150, 320, 10), n(5, 9), n(6, 15), n(6, 12)
    return (f"A school gets {boxes} boxes of {each} pencils. Every box weighs {weight} grams. {teachers} teachers take "
            f"{taken} pencils each, and the remaining pencils are shared equally among {classes} classes. How many "
            "pencils does each class get?", Fraction(boxes * each - teachers * taken, classes))


def eggs(n: Pick) -> Problem:
    hens, each, brown, kept, price, weeks = n(30, 70), n(4, 6), n(8, 20), n(12, 40), n(3, 6), n(3, 8)
    dozens = Fraction(hens * each - kept, 12)
    return (f"A farmer has {hens} hens, {brown} of them brown. Every hen lays {each} eggs a week. The family keeps "
            f"{kept} eggs a week and sells the others for ${price} a dozen. How many dollars do they take in over "
            f"{weeks} weeks?", _whole(dozens) and dozens * price * weeks)


def fuel(n: Pick) -> Problem:
    use, distance, left, price, seats = n(5, 9), n(250, 700, 50), n(8, 20), n(2, 3), n(4, 7)
    needed = Fraction(2 * distance * use, 100)
    return (f"A car with {seats} seats uses {use} liters of fuel per 100 km. It is to drive to a town {distance} km "
            f"away and back, and it has {left} liters in the tank. Fuel costs ${price} per liter. How many dollars "
            "of fuel must be bought for the whole trip?", (needed - left) * price)


def marbles(n: Pick) -> Problem:
    red, blue, unit, given = n(5, 9), n(2, 4), n(8, 16), n(5, 14)
    return (f"A bag holds {(red + blue) * unit} marbles, red and blue in the ratio {red} to {blue}. {given} red marbles "
            "are taken out and twice as many blue ones are put in. How many more red than blue marbles are in the bag "
            "now?", Fraction(red * unit - given - blue * unit - 2 * given))


PROBLEMS = (bakery, tank, cyclists, wages, nuts, ages, garden, clubs, savings, order, machines, novel, pencils, eggs,
            fuel, marbles)


def _whole(*values: Fraction) -> bool:
    return all(value.denominator == 1 for value in values)


def draw(problem: Callable[[Pick], Problem], rng: random.Random) -> Problem:
    """Numbers whose answer is a whole number above 1."""

    while True:
        text, answer = problem(lambda low, high, step=1: rng.randrange(low, high + 1, step))
        if answer and _whole(answer) and answer > 1:
            return text, answer


def build(seed: int = SEED) -> list[dict]:
    items = []
    for problem in PROBLEMS:
        rng, seen = random.Random(f"{seed}:{problem.__name__}"), set()
        while len(seen) < PER_PROBLEM:
            text, answer = draw(problem, rng)
            if text in seen:
                continue
            seen.add(text)
            items.append({"id": f"{problem.__name__}_{len(seen)}", "category": "fresh",
                          "messages": [{"role": "user", "content": text + REQUEST}], "max_tokens": 1024,
                          "check": {"answer": str(int(answer))}})
    return items


if __name__ == "__main__":
    OUTPUT.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in build()), encoding="utf-8")
    print(f"{OUTPUT}: {len(build())} items")
