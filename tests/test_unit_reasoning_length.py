import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from hipengine.benchmark import reasoning_length as rl
from hipengine.generation import FinishDetails, GenerationOutput


def test_split_reasoning_variants_and_wait_count():
    reasoning, answer = rl.split_reasoning(
        "<think>Let me check. Wait, 2+2=4.</think>\nThe answer is 4."
    )
    assert reasoning == "Let me check. Wait, 2+2=4."
    assert answer == "The answer is 4."
    assert rl.count_wait("Wait. wait. Wait—yes.") == 2

    reasoning, answer = rl.split_reasoning(
        "<|channel>thought\nstep 1<channel|>answer", initially_open=False
    )
    assert reasoning == "step 1"
    assert answer == "answer"

    reasoning, answer = rl.split_reasoning("no closing tag yet", initially_open=True)
    assert reasoning == "no closing tag yet"
    assert answer == ""
    reasoning, answer = rl.split_reasoning("just answer", initially_open=False)
    assert reasoning == ""
    assert answer == "just answer"
    reasoning, answer = rl.split_reasoning("</think>\n42")
    assert reasoning == ""
    assert answer == "42"


def test_answer_matches_numeric_fraction_latex_and_strings():
    assert rl.answer_matches("The ball costs $0.05.", "0.05")
    assert rl.answer_matches("480/49", "480/49")
    assert rl.answer_matches("\\boxed{\\frac{480}{49}}", "480/49")
    assert rl.answer_matches("final: 500", "500")
    assert not rl.answer_matches("final: 1500", "500")
    assert rl.answer_matches("The answer is **Paris**.", "paris")
    assert rl.answer_matches("costs $0.5", "1/2")
    with pytest.raises(ValueError):
        rl.answer_matches("anything", "")


def test_completion_token_count_and_analyze_run_with_finish_accounting():
    output = GenerationOutput(
        text="<think>Wait, let me reconsider.</think>42",
        generated_token_ids=(10, 11, 12, 13, 14, 15),
        finish_details=FinishDetails(reason="stop", reasoning_tokens=4, answer_tokens=2),
    )
    assert rl.completion_token_count(output) == 6
    analysis = rl.analyze_run(
        output,
        expected_answer="42",
        close_token_ids=(13,),
    )
    assert analysis["completion_tokens"] == 6
    assert analysis["reasoning_tokens"] == 4
    assert analysis["answer_tokens"] == 2
    assert analysis["wait_count"] == 1
    assert analysis["correct"] is True
    assert analysis["truncated"] is False
    assert analysis["reasoning_text"] == "Wait, let me reconsider."
    assert analysis["answer_text"] == "42"

    truncated = GenerationOutput(
        text="still thinking without closing",
        generated_token_ids=(1, 2, 3),
        finish_details=FinishDetails(reason="length", length_limit=3),
    )
    analysis = rl.analyze_run(
        truncated, expected_answer="7", close_token_ids=(9,), initially_open=True
    )
    assert analysis["reasoning_tokens"] == 3
    assert analysis["answer_tokens"] == 0
    assert analysis["correct"] is False
    assert analysis["truncated"] is True

    plain = SimpleNamespace(text="answer 7")
    assert rl.completion_token_count(plain) is None


def test_summarize_records_medians_and_compare_builds():
    records = [
        {"build": "base", "prompt_id": "p1", "seed": 1, "completion_tokens": 100,
         "reasoning_tokens": 80, "wait_count": 1, "reasoning_chars": 200,
         "correct": True, "truncated": False},
        {"build": "base", "prompt_id": "p1", "seed": 2, "completion_tokens": 120,
         "reasoning_tokens": 90, "wait_count": 3, "reasoning_chars": 220,
         "correct": True, "truncated": False},
        {"build": "base", "prompt_id": "p2", "seed": 1, "completion_tokens": 200,
         "reasoning_tokens": 150, "wait_count": 2, "reasoning_chars": 300,
         "correct": False, "truncated": False},
        {"build": "cand", "prompt_id": "p1", "seed": 1, "completion_tokens": 200,
         "reasoning_tokens": 180, "wait_count": 4, "reasoning_chars": 400,
         "correct": True, "truncated": False},
        {"build": "cand", "prompt_id": "p1", "seed": 2, "completion_tokens": 240,
         "reasoning_tokens": 200, "wait_count": 6, "reasoning_chars": 450,
         "correct": True, "truncated": True},
        {"build": "cand", "prompt_id": "p2", "seed": 1, "completion_tokens": 400,
         "reasoning_tokens": 300, "wait_count": 5, "reasoning_chars": 600,
         "correct": True, "truncated": False},
    ]
    summary = rl.summarize_records(records)
    assert summary["base"]["rows"]["p1"]["median_completion_tokens"] == 110.0
    assert summary["base"]["overall"]["median_completion_tokens"] == 120.0
    assert summary["cand"]["overall"]["correct_rate"] == 1.0
    assert summary["cand"]["overall"]["truncated_count"] == 1
    comparison = rl.compare_builds(
        summary,
        baseline="base",
        candidates=["cand"],
        decode_tok_s={"base": 40.0, "cand": 40.0},
    )
    entry = comparison["candidates"]["cand"]
    assert entry["row_token_inflation"]["p1"] == pytest.approx(220 / 110)
    assert entry["row_token_inflation"]["p2"] == pytest.approx(2.0)
    assert entry["overall_token_inflation"] == pytest.approx(240 / 120)
    assert entry["median_wait_delta"] == pytest.approx(5.0 - 2.0)
    assert entry["effective_decode_tok_s"] == pytest.approx(40.0 / (240 / 120))
    assert rl.effective_speed(45.0, 2.0) == pytest.approx(22.5)
    with pytest.raises(ValueError):
        rl.effective_speed(0.0, 2.0)
    with pytest.raises(ValueError):
        rl.effective_speed(10.0, 0.0)
    with pytest.raises(ValueError):
        rl.summarize_records([])
    with pytest.raises(ValueError):
        rl.compare_builds(summary, baseline="missing", candidates=["cand"])


def test_run_probe_callback_records_and_comparison():
    def run_fn(build, prompt, seed):
        tokens = 10 if build == "base" else 20
        return GenerationOutput(
            text="<think>Wait</think>42",
            generated_token_ids=tuple(range(tokens)),
            finish_details=FinishDetails(reason="stop"),
        )

    result = rl.run_probe(
        run_fn,
        prompts=[{"id": "p1", "prompt": "2+2?", "expected_answer": "42"}],
        builds=["base", "cand"],
        seeds=[1, 2],
    )
    assert result["kind"] == rl.KIND
    assert len(result["records"]) == 4
    assert result["summary"]["base"]["overall"]["median_completion_tokens"] == 10.0
    assert result["comparison"]["candidates"]["cand"]["overall_token_inflation"] == 2.0
    with pytest.raises(ValueError):
        rl.run_probe(run_fn, prompts=[], builds=["base"], seeds=[1])


def test_script_template_renderer_and_prompt_mode():
    script = Path(__file__).resolve().parents[1] / "scripts" / "reasoning_length_probe.py"
    spec = importlib.util.spec_from_file_location("reasoning_length_probe_render", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    args = SimpleNamespace(
        prompt_mode="gguf-template",
        enable_thinking=True,
        reasoning_effort="low",
    )
    template = (
        "{% if enable_thinking %}<think>{% endif %}"
        "{{ messages[0]['content'] }}|{{ reasoning_effort }}"
    )
    rendered = module._render_with_template(
        template, [{"role": "user", "content": "2+2?"}], args
    )
    assert rendered == "<think>2+2?|low"
    assert module._gguf_chat_template("/tmp/does-not-exist.gguf") is None


def test_cli_summarize_and_combine(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "reasoning_length_probe.py"
    spec = importlib.util.spec_from_file_location("reasoning_length_probe_cli", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    runs_path = tmp_path / "runs.jsonl"
    rows = [
        {"build": "base", "prompt_id": "p1", "seed": 1, "expected_answer": "42",
         "text": "<think>Wait</think>42", "generated_token_ids": list(range(10)),
         "finish_details": {"reason": "stop"}},
        {"build": "cand", "prompt_id": "p1", "seed": 1, "expected_answer": "42",
         "text": "<think>Wait Wait</think>42", "generated_token_ids": list(range(20)),
         "finish_details": {"reason": "stop"}},
    ]
    runs_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    output = tmp_path / "summary.json"
    assert module.main(
        [
            "summarize", "--input", str(runs_path), "--baseline", "base",
            "--decode-tok-s", "base=40,cand=40", "--output", str(output),
        ]
    ) == 0
    payload = json.loads(output.read_text())
    assert payload["summary"]["cand"]["overall"]["median_wait_count"] == 2.0
    assert payload["comparison"]["candidates"]["cand"]["overall_token_inflation"] == 2.0

    report_a = tmp_path / "a.json"
    report_b = tmp_path / "b.json"
    report_a.write_text(json.dumps({"records": [rows[0]]}))
    report_b.write_text(json.dumps({"records": [rows[1]]}))
    combined = tmp_path / "combined.json"
    assert module.main(
        [
            "combine", "--inputs", str(report_a), str(report_b),
            "--baseline", "base", "--output", str(combined),
        ]
    ) == 0
    assert json.loads(combined.read_text())["comparison"]["candidates"]["cand"]["overall_token_inflation"] == 2.0
