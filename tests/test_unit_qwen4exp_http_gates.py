"""The isolation and task-quality gates fail loudly instead of reporting 200s."""
import json

import httpx

from scripts.qwen4exp_http_isolation_gate import _chat, _check, _concurrent
from scripts.qwen4exp_http_task_quality_gate import _load, main as task_gate


def test_check_records_failure_with_detail():
    checks: list[dict] = []
    _check(checks, "repeat.identical", False, texts=["a", "b"])
    assert checks == [
        {"name": "repeat.identical", "passed": False, "texts": ["a", "b"]}
    ]


def test_chat_reports_a_refusal_instead_of_a_missing_answer():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": {"code": "resident_prepare_failed"}})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = _chat(client, "http://fixture", "m", "hello")
    assert result["status"] == 503
    assert result["body"]["error"]["code"] == "resident_prepare_failed"
    assert "text" not in result


def test_chat_carries_ids_and_usage_from_a_served_answer():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["temperature"] == 0.0
        assert payload["max_tokens"] == 24
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": "Paris"},
                        "finish_reason": "stop",
                    }
                ],
                "hipengine": {"generated_token_ids": [11, 12]},
                "usage": {"completion_tokens": 2},
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = _chat(client, "http://fixture", "m", "capital?", max_tokens=24)
    assert result["text"] == "Paris"
    assert result["ids"] == [11, 12]
    assert result["usage"]["completion_tokens"] == 2


def test_concurrent_keeps_every_result_in_request_order():
    import time

    def fake_call(client, url, model, content, **extra):
        # Later calls finish first, so a result list keyed by completion order
        # would come back reversed.
        time.sleep(0.05 * (3 - len(content)))
        return {"status": 200, "text": content.upper(), "ids": [len(content)]}

    calls = [{"content": "a"}, {"content": "bb"}, {"content": "ccc"}]
    results = _concurrent(calls, "http://fixture", "m", 5.0, call_fn=fake_call)
    assert [item["text"] for item in results] == ["A", "BB", "CCC"]


def test_concurrent_records_a_raised_client_error_as_a_failure():
    def boom(client, url, model, content, **extra):
        raise RuntimeError("connection reset")

    results = _concurrent([{"content": "a"}], "http://fixture", "m", 5.0, call_fn=boom)
    assert results[0]["status"] == 0
    assert "connection reset" in results[0]["error"]


def test_task_quality_loader_skips_blank_lines(tmp_path):
    path = tmp_path / "suite.jsonl"
    path.write_text(
        json.dumps({"id": "a", "category": "code", "messages": []}) + "\n\n"
        + json.dumps({"id": "b", "category": "general_ja", "messages": []}) + "\n",
        encoding="utf-8",
    )
    rows = _load(path)
    assert [row["id"] for row in rows] == ["a", "b"]


def test_task_gate_rejects_truncation_even_with_http_success(tmp_path, monkeypatch):
    budgets = []
    reasons = iter(['length', 'stop', 'stop', 'stop'])

    def post(self, url, *, json):
        budgets.append(json['max_tokens'])
        return httpx.Response(200, json={'choices': [{
            'finish_reason': next(reasons), 'message': {'content': 'answer'}}]})

    monkeypatch.setattr(httpx.Client, 'post', post)
    path = tmp_path / 'report.json'
    args = ['--output', str(path), '--ids', 'code_merge_intervals,code_topological_sort']
    assert task_gate([*args, '--max-tokens', '512']) == 1
    report = json.loads(path.read_text())
    assert report['error_count'] == report['truncated_count'] == 1
    assert report['cases'][0]['answer'] == 'answer'
    assert report['cases'][0]['error'] == 'truncated'
    assert report['cases'][1]['finish_reason'] == 'stop'
    assert task_gate(args) == 0
    assert budgets == [512, 512, 4096, 4096]
    report = json.loads(path.read_text())
    assert report['truncated_count'] == report['error_count'] == 0
    assert report['review']['status'] == 'pending'


def test_task_gate_merges_and_records_request_controls(tmp_path, monkeypatch):
    sent = []

    def post(self, url, *, json):
        sent.append(json)
        return httpx.Response(200, json={'choices': [{
            'finish_reason': 'stop', 'message': {'content': 'answer'}}]})

    monkeypatch.setattr(httpx.Client, 'post', post)
    path = tmp_path / 'report.json'
    args = ['--output', str(path), '--ids', 'code_merge_intervals',
            '--request-json', '{"enable_thinking": false}']
    assert task_gate(args) == 0
    assert sent[0]['enable_thinking'] is False
    assert json.loads(path.read_text())['request_extra'] == {'enable_thinking': False}
    # Without the option the request carries no reasoning control.
    assert task_gate(['--output', str(path), '--ids', 'code_merge_intervals']) == 0
    assert 'enable_thinking' not in sent[-1]
    assert json.loads(path.read_text())['request_extra'] == {}
