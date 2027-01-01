"""Task evals: scoring, committed items, counting and comparison."""

from __future__ import annotations

import base64
from dataclasses import asdict
from decimal import Decimal, ROUND_HALF_UP
import json

import pytest

from hipengine.benchmark.evals import instructions, math_answers, report, runner, speed, tool_calls
from hipengine.benchmark.evals.code_answers import find_function
from hipengine.benchmark.evals.tasks import TASKS
from hipengine.benchmark.evals.types import EvalError, Item, Reply, ToolCall, Verdict
from scripts import build_fresh_math
from scripts.build_eval_data import BAD_KEYS, _one_call_would_do, reference_calls

TOOL = {"type": "function", "function": {"name": "book", "parameters": {
    "type": "object", "required": ["city", "nights"],
    "properties": {"city": {"type": "string"}, "nights": {"type": "integer"}, "price": {"type": "number"},
                   "sizes": {"type": "array", "items": {"type": "number"}},
                   "guest": {"type": "object", "properties": {"name": {"type": "string"}}}}}}}
BOOK = {"book": {"city": ["New York", "NYC"], "nights": [2], "price": ["", 80.0], "sizes": ["", [1.0, 2.5]],
                 "guest": ["", {"name": ["Ann"], "age": ["", 40]}]}}


def _item(check, tools=(TOOL,)):
    return Item("x", "c", ({"role": "user", "content": "q"},), 64, check, tuple(tools))


def _calls(*arguments, name="book"):
    return Reply(tool_calls=tuple(ToolCall(name, a if isinstance(a, str) else json.dumps(a)) for a in arguments))


@pytest.mark.parametrize("arguments", [
    {"city": "new york", "nights": 2},
    {"city": "NYC", "nights": 2, "price": 80},
    {"city": "NYC", "nights": 2, "sizes": [1, 2.5]},
    {"city": "NYC", "nights": 2, "guest": {"name": "Ann"}},
])
def test_acceptable_tool_calls_pass(arguments):
    assert tool_calls.score(_item({"calls": [BOOK]}), _calls(arguments)) == Verdict(True)


@pytest.mark.parametrize("reply, reason", [
    (_calls(), "missing_call"),
    (_calls({"city": "NYC", "nights": 2}, {"city": "NYC", "nights": 2}), "extra_call"),
    (_calls({"city": "NYC", "nights": 2}, name="cancel"), "wrong_tool"),
    (_calls('{"city": "NYC", '), "invalid_arguments"),
    (_calls("[]"), "invalid_arguments"),
    (_calls({"city": "NYC"}), "missing_argument"),
    (_calls({"city": "NYC", "nights": 2, "pets": 1}), "unexpected_argument"),
    (_calls({"city": "NYC", "nights": "2"}), "wrong_type"),
    (_calls({"city": "NYC", "nights": True}), "wrong_type"),
    (_calls({"city": "Boston", "nights": 2}), "wrong_value"),
    (_calls({"city": "NYC", "nights": 2, "guest": {"age": 40}}), "wrong_value"),
    (Reply(content='<tool_call>{"name": "book"}'), "unparsed_tool_call"),
])
def test_tool_call_failures_are_named(reply, reason):
    assert tool_calls.score(_item({"calls": [BOOK]}), reply).reason == reason


def test_calls_match_in_any_order_and_only_once():
    item = _item({"calls": [{"book": {"city": ["Oslo"], "nights": [1]}}, {"book": {"city": ["Rome"], "nights": [2]}}]})
    oslo, rome = {"city": "Oslo", "nights": 1}, {"city": "Rome", "nights": 2}
    assert tool_calls.score(item, _calls(rome, oslo)).passed
    assert tool_calls.score(item, _calls(rome, rome)).reason == "wrong_value"


def test_no_call_expected():
    item = _item({"calls": [], "answer_contains": ["8443"]})
    assert tool_calls.score(item, Reply(content="Port 8443.")).passed
    assert tool_calls.score(item, Reply(content="Port 80.")).reason == "wrong_answer"
    assert tool_calls.score(item, _calls({"city": "NYC", "nights": 2})).reason == "extra_call"
    # A server that stops at once must not collect the items without a call.
    assert tool_calls.score(_item({"calls": []}), Reply()).reason == "empty_reply"


@pytest.mark.parametrize("text, number", [
    ("#### 18", "18"), ("**#### $18.**", "18"), (r"#### \$1,018 dollars", "1018"), (r"so \boxed{18}", "18"),
    ("The answer is 18.", "18"), ("3 + 4 = 7\n#### 7\n", "7"), ("#### -0.5", "-0.5"), ("costs $.75", "0.75"),
    ("12.50 left", "12.5"), ("#### unknown, about 9", "9"),
])
def test_final_number(text, number):
    assert math_answers.final_number(text) == Decimal(number)


def test_no_final_number():
    assert math_answers.final_number("I cannot say.") is None


def test_find_function_takes_the_last_complete_definition():
    text = "```python\ndef f(:\n```\n```python\nimport math\ndef f(x):\n    return x\n```\n```\nf(1)\n```"
    assert find_function(text, "f").startswith("import math")
    assert find_function("def f():\n    return 1", "f") is not None
    assert find_function("```python\ndef g(): pass\n```", "f") is None


#: One reply per hand-written item that a person would accept.
GOOD_REPLIES = {
    "ja_no_katakana": "霜が降りて、空気が澄んでいる。息が白く、道は静かだ。",
    "ja_no_kanji": "こんど、いっしょにおちゃをのみませんか。",
    "ja_at_most_100": "富士山は日本で最も高い山で、標高は3776メートルです。",
    "ja_at_least_200": "電車通勤には、渋滞を避けられるという良い点があります。" * 8,
    "ja_five_lines": "東京\n大阪\n名古屋\n札幌\n福岡",
    "ja_json_keys": '```json\n{"name": "佐藤美咲", "age": 34, "city": "福岡"}\n```',
    "ja_fixed_ending": "玄関のドアに傘を掛けておきましょう。以上です。",
    "ja_fixed_start": "結論：食べるべきです。集中力が続くからです。",
    "ja_include_exclude": "川沿いに桜が咲き、花びらが水面を流れていく。",
    "ja_to_kanji": "今日はいい天気です。",
    "ja_reading": "コクサイレンゴウ",
    "ja_honorific": "「社長がおっしゃった」",
    "ja_to_english": "The station is next to the hotel.",
    "ja_english_asks_japanese": "炊飯器は、米と水を入れて自動でご飯を炊く家電です。",
    "ja_romaji_lines": "Hokkaido\nOsaka\nFukuoka",
    "ja_bullets_from_english": "・4月から平日は午後6時に閉館\n・週末の時間は変わらない\n・本は入口の箱でいつでも返せる",
}


def test_every_japanese_item_accepts_a_good_reply_and_rejects_a_poor_one():
    items = {item.id: item for item in TASKS["instructions"].load() if item.id.startswith("ja_")}
    assert items.keys() == GOOD_REPLIES.keys()
    poor = "Sure! " + "Here is some English text. " * 8
    for name, text in GOOD_REPLIES.items():
        assert instructions.score(items[name], Reply(content=text)).passed, name
        assert not instructions.score(items[name], Reply(content=poor)).passed, name
        assert not instructions.score(items[name], Reply()).passed, name


@pytest.mark.parametrize("text, constraint, expected", [
    ("a b c", {"kind": "word_count", "relation": "at least", "count": 3}, True),
    ("a b c", {"kind": "word_count", "relation": "less than", "count": 3}, False),
    ("one *two* **three**", {"kind": "highlights", "count": 2}, True),
    ("* a\n- b\n**c**", {"kind": "bullets", "count": 2}, True),
    ("a\n***\nb", {"kind": "paragraphs", "count": 2}, True),
    ("a\n***\n***\nb", {"kind": "paragraphs", "count": 3}, False),
    ("a\n\nBut, b", {"kind": "nth_paragraph_first_word", "count": 2, "nth": 2, "word": "but"}, True),
    ("a\n\nb", {"kind": "nth_paragraph_first_word", "count": 3, "nth": 3, "word": "b"}, False),
    ("a ****** a", {"kind": "two_responses"}, False),
    ("cat catalog", {"kind": "contains_none", "words": ["log"]}, True),
    ("x P.P.S bye", {"kind": "postscript", "marker": "P.P.S"}, True),
    ("コーヒー", {"kind": "no_katakana"}, False),
])
def test_constraints(text, constraint, expected):
    assert instructions.holds(text, **constraint) is expected


def test_every_committed_item_can_be_asked_and_scored():
    settings = runner.Settings(model="m", tasks=tuple(TASKS))
    for task in TASKS.values():
        for item in task.load():
            body = settings.body(item)
            assert body["messages"] and body["max_tokens"] >= 256 and ("tools" in body) == (task.name == "tools")
            if task.name == "tools":
                answer = " ".join(item.check.get("answer_contains", ["Nothing to call."]))
                calls = reference_calls(item.check)
                reply = Reply(content="" if calls else answer, tool_calls=calls)
            elif task.name == "math":
                reply = Reply(content=f"#### {item.check['answer']}")
            elif task.name == "vision":
                reply = Reply(content=f"{item.check['accept'][0]}.")
            else:
                assert all(c["kind"] in instructions.CONSTRAINTS for c in item.check.get("constraints", ()))
                continue
            assert task.score(item, reply).passed, item.id


@pytest.mark.parametrize("content, accept, reject, reason", [
    ("Red.", ["red"], ["blue"], ""), ("**red**", ["red"], ["blue"], ""), ("It is bored", ["red"], [], "wrong_answer"),
    ("red or blue", ["red"], ["blue"], "several_answers"), ("50", ["5", "five"], [], "wrong_answer"),
    ("Five circles", ["5", "five"], [], ""), ("5.5", ["5"], [], "wrong_answer"), ("There are 5.", ["5"], [], ""),
    ("$12.85", ["12.85"], [], ""), ("112.85", ["12.85"], [], "wrong_answer"), ("出口は 左です。", ["出口は左です"], [], ""),
    ("Ｋ7P-42X", ["k7p-42x"], [], ""), ("", ["red"], [], "empty_reply"),
])
def test_picture_answers(content, accept, reject, reason):
    item = _item({"accept": accept, "reject": reject}, tools=())
    assert TASKS["vision"].score(item, Reply(content=content)).reason == reason


def test_pictures_are_png_within_common_limits():
    for item in TASKS["vision"].load():
        urls = [part["image_url"]["url"] for part in item.messages[0]["content"] if part["type"] == "image_url"]
        assert urls and all(url.startswith("data:image/png;base64,") for url in urls)
        for url in urls:
            header = base64.b64decode(url.partition(",")[2])[:26]
            width, height = (int.from_bytes(header[at:at + 4], "big") for at in (16, 20))
            assert header[1:4] == b"PNG" and max(width, height) <= 2048 and max(width, height) <= 3 * min(width, height)


def test_fresh_math_is_what_its_script_writes():
    committed = [json.loads(line) for line in build_fresh_math.OUTPUT.read_text(encoding="utf-8").splitlines()]
    assert committed == build_fresh_math.build()
    other = build_fresh_math.build(seed=1)
    assert len({item["messages"][0]["content"] for item in committed + other}) >= 2 * len(committed) - 2


def test_no_code_item_expects_float_rounding_of_long_numbers():
    item = next(item for item in TASKS["code"].load() if item.id == "HumanEval_99")
    for test in item.check["tests"]:
        exact = Decimal(test["args"][0]).quantize(Decimal(1), rounding=ROUND_HALF_UP)
        assert int(exact) == test["expected"]


def test_no_tool_definition_contradicts_itself():
    """Servers that compile tool schemas into a grammar refuse these."""

    def nodes(schema):
        yield schema
        for child in (*schema.get("properties", {}).values(), *filter(None, [schema.get("items")])):
            yield from nodes(child)

    for item in TASKS["tools"].load():
        for tool in item.tools:
            for node in nodes(tool["function"]["parameters"]):
                assert all(tool_calls.has_type(value, node["type"]) for value in node.get("enum", ())), item.id


def test_no_tool_item_wants_calls_that_one_call_could_make():
    movies = [{"find": {"city": ["Oslo"], "movie": [[name]], "time": [[time]]}} for name, time in (("A", "5"), ("B", "7"))]
    parameters = {"properties": {"city": {"type": "string"}, "movie": {"type": "array"}, "time": {"type": "array"}}}
    item = {"tools": [{"function": {"name": "find", "parameters": parameters}}], "check": {"calls": movies}}
    assert _one_call_would_do(item)
    movies[1]["find"]["city"] = ["Rome"]
    assert not _one_call_would_do(item)
    assert not BAD_KEYS.keys() & {item.id for item in TASKS["tools"].load()}
    assert not [item.id for item in TASKS["tools"].load() if _one_call_would_do(
        {"tools": item.tools, "check": item.check})]


def test_reasoning_settings_reach_the_request():
    item = _item({}, tools=())
    off = runner.Settings("m", ("math",)).body(item)
    assert off["reasoning_effort"] == "none" and off["max_tokens"] == 64
    high = runner.Settings("m", ("math",), reasoning="high").body(item)
    assert high["reasoning_effort"] == "high" and high["max_tokens"] == runner.REASONING_MAX_TOKENS
    default = runner.Settings("m", ("math",), reasoning="default", extra_body={"speculative_mtp": False}).body(item)
    assert "reasoning_effort" not in default and default["speculative_mtp"] is False


def test_inline_reasoning_is_not_scored():
    assert Reply(content="<think>#### 3</think>\n#### 4").answer == "#### 4"


def _record(index, passed=True, *, reason="wrong_number", error=None, request="same"):
    reply = asdict(Reply(prompt_tokens=20, completion_tokens=10, seconds=1.0))
    verdict = {"passed": passed, "reason": "" if passed else reason, "detail": ""}
    return {"task": "math", "id": str(index), "category": "arithmetic", "request_sha256": request, "started_at": float(index),
            "reply": None if error else reply, "verdict": None if error else verdict, "error": error}


def test_cost_counts_overlaps_once_and_skips_pauses():
    def row(start, seconds, passed=True, tokens=100):
        reply = {"prompt_tokens": 50, "cached_tokens": 10, "completion_tokens": tokens, "accepted_draft_tokens": 40,
                 "seconds": seconds}
        return {"started_at": start, "reply": reply, "verdict": {"passed": passed}}

    # Two at once for 10 s, a pause of 90 s, then one for 5 s, and two that cost nothing.
    rows = [row(0, 10), row(2, 6, passed=False), row(100, 5), row(200, 0, passed=False, tokens=0),
            {"started_at": 300, "reply": None, "verdict": None}]
    power = [{"time": t, "watts": 60 if t <= 10 or t >= 100 else 5} for t in range(0, 106)]
    cost = speed.measure(rows, power)
    assert (cost["answers"], cost["passed"], cost["seconds"]) == (3, 2, 15)
    assert cost["output_tokens_per_s"] == 20 and cost["mean_watts"] == 60
    assert cost["energy_wh"] == pytest.approx(0.25) and cost["per_pass"]["seconds"] == 7.5
    assert "20%" in speed.table({"all": cost}) and "40%" in speed.table({"all": cost})
    empty = speed.table({"none": speed.measure([])})
    assert "-" in empty and speed.measure(rows)["energy_wh"] is None


def test_scoring_again_keeps_the_verdict_of_a_withdrawn_item():
    item = next(iter(TASKS["math"].load()))
    record = {"task": "math", "id": item.id, "reply": asdict(Reply(content="#### -1")), "error": None,
              "verdict": asdict(Verdict(True))}
    again, withdrawn = runner.rescore([TASKS["math"]], [record, {**record, "id": "gone"}])
    assert not again["verdict"]["passed"] and withdrawn["verdict"]["passed"]


def test_truncated_replies_count_as_losses():
    """Runaway text is the usual sign of broken arithmetic; it must not leave the sample."""

    item = _item({"answer": "1"}, tools=())
    verdict = runner.judge(TASKS["math"], item, Reply(content="#### 1", finish_reason="length"))
    assert verdict.reason == "truncated"
    reference = [_record(i) for i in range(16)]
    result = report.compare([_record(i, i >= 8, reason="truncated") for i in range(16)], reference)
    assert result["tasks"]["math"]["net_loss"] == 8 and not result["passed"]
    assert result["paired"]["paired"]["n"] == 16


@pytest.mark.parametrize("items, lost, passed", [(40, 1, True), (40, 2, False), (150, 3, True), (150, 4, False)])
def test_comparison_limit_on_both_sides(items, lost, passed):
    result = report.compare([_record(i, i >= lost) for i in range(items)], [_record(i) for i in range(items)])
    assert result["passed"] is passed and len(result["lost"]) == lost
    assert result["decision"] == ("pass" if passed else "unclear")


def _arms(start, loss):
    return tuple([_record(start + i, i >= n, request=str(start + i)) for i in range(40)]
                 for n in (loss, -loss))


@pytest.mark.parametrize("third,decision", [(-4, "pass"), (-1, "pass"), (0, "fail"), (2, "fail")])
def test_final_sample_decides_on_all_items(third, decision):
    result = report.compare(*_arms(0, 3), retest=_arms(40, 0), final=_arms(80, third))
    math = result['tasks']['math']
    assert math['net_loss'] == 3 + third and math['allowed_loss'] == 2
    assert result['decision'] == decision and result['passed'] == (decision == 'pass')
    assert len(math['samples']) == 3 and result['paired']['paired']['n'] == 120


@pytest.mark.parametrize('second', [None, 2, -3])
def test_final_sample_cannot_skip_retest_or_reopen_a_decision(second):
    with pytest.raises(EvalError, match='unclear'):
        report.compare(*_arms(0, 3), retest=_arms(40, second) if second is not None else None,
                       final=_arms(80, -4))


@pytest.mark.parametrize('start', [0, 40])
def test_final_sample_must_be_independent_of_both_sets(start):
    with pytest.raises(EvalError, match='disjoint'):
        report.compare(*_arms(0, 3), retest=_arms(40, 0), final=_arms(start, -3))


@pytest.mark.parametrize("first,second,decision", [(2, 2, "fail"), (2, -1, "pass"), (3, 0, "unclear"),
                                                   (0, 2, "unclear"), (2, 1, "unclear")])
def test_compare_additional_items_counts_both_samples(first, second, decision):
    result = report.compare(*_arms(0, first), retest=_arms(40, second))
    assert result["tasks"]["math"]["net_loss"] == first + second
    assert result["decision"] == decision and result["passed"] == (decision == "pass")
    assert result["paired"]["paired"]["n"] == 80


def test_retest_cannot_reuse_items_or_prompts():
    records = [_record(i) for i in range(40)]
    for repeat in (records, [_record(i + 40) for i in range(40)]):
        with pytest.raises(EvalError, match="disjoint"):
            report.compare(records, records, retest=(repeat, repeat))
    with pytest.raises(EvalError, match="duplicate"):
        report.compare(records + records, records)


def test_gains_offset_losses():
    candidate = [_record(i, i >= 3) for i in range(40)]
    reference = [_record(i, i < 37) for i in range(40)]
    result = report.compare(candidate, reference)
    assert result["passed"] and len(result["lost"]) == len(result["gained"]) == 3


@pytest.mark.parametrize("candidate, message", [
    ([_record(0)], "same items"), ([], "same items"),
    ([_record(0), _record(1, error="HTTP 500")], "no reply"),
    ([_record(0), _record(1, request="other")], "asked differently"),
])
def test_unequal_runs_are_not_compared(candidate, message):
    with pytest.raises(EvalError, match=message):
        report.compare(candidate, [_record(0), _record(1)])


def test_summary_counts_failures_by_kind():
    records = [_record(0), _record(1, False), _record(2, False, reason="truncated"), _record(3, error="HTTP 500")]
    task = report.summarize(records)["tasks"]["math"]
    assert (task["items"], task["errors"], task["passed"]) == (4, 1, 1)
    assert task["pass_rate"] == pytest.approx(1 / 3)
    assert task["failures"] == {"wrong_number": 1, "truncated": 1}
    assert report.summarize(records)["complete"] is False
