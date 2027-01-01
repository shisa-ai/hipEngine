"""Task evals across process and service boundaries: HTTP, resume, sandbox, CLI."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import shutil
import socket
import threading
import time
from urllib import error

from fastapi.testclient import TestClient
import pytest

from hipengine.benchmark.evals import code_answers, runner, speed
from hipengine.benchmark.evals.client import ChatClient
from hipengine.benchmark.evals.tasks import TASKS
from hipengine.benchmark.evals.types import EvalError, Reply, Task, Verdict
from hipengine.server import ServerConfig, create_app
from scripts import model_evals
from tests.support.server_api_fakes import FakeLLM

needs_bwrap = pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap is not installed")


@pytest.fixture
def service():
    """A chat server whose reply is ``server.answer(body) -> (status, message, finish_reason)``."""

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status, payload):
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            known = self.path == "/v1/hipengine/capabilities"
            self._send(200 if known else 404, {"model": {"id": "fake", "execution_profile": {"resolved": server.profile}}})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            probe = body["messages"][0]["content"] == runner.PROBE.messages[0]["content"]
            status, message, finish = server.answer_probe if probe else server.answer(body)
            if not probe:
                with server.lock:
                    server.bodies.append(body)
            self._send(status, {"choices": [{"message": message, "finish_reason": finish}],
                                "usage": {"prompt_tokens": 5, "prompt_tokens_details": {"cached_tokens": 2},
                                          "completion_tokens": 7,
                                          "completion_tokens_details": {"accepted_prediction_tokens": 3}}})

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.bodies, server.lock, server.profile = [], threading.Lock(), "production"
    server.answer = lambda body: (200, {"content": "#### 1"}, "stop")
    server.answer_probe = (200, {"content": "OK"}, "stop")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def _cli(service, output, *extra, tasks="math"):
    return model_evals.main(["run", "--base-url", f"http://127.0.0.1:{service.server_port}/v1", "--model", "fake",
                             "--output", str(output), "--tasks", tasks, "--limit", "4", *extra])


def _answer_correctly(body):
    gold = {item.messages[0]["content"]: item.check["answer"] for item in TASKS["math"].load()}
    return 200, {"content": f"#### {gold[body['messages'][0]['content']]}"}, "stop"


def test_run_then_compare(service, tmp_path, capsys):
    service.answer = _answer_correctly
    assert _cli(service, tmp_path / "strict") == 0
    run = json.loads((tmp_path / "strict" / "run.json").read_text())
    assert run["server"]["model"]["execution_profile"] == {"resolved": "production"}
    assert run["settings"]["reasoning"] == "off" and run["data_sha256"]["math"] and run["runner"]
    assert "speculative_mtp" not in service.bodies[0], "the server's own default must stay in force"

    service.answer = lambda body: (200, {"content": "and so on " * 9}, "length")
    assert _cli(service, tmp_path / "broken") == 0
    arms = ["--candidate", str(tmp_path / "broken"), "--reference", str(tmp_path / "strict")]
    assert model_evals.main(["compare", *arms, "--output", str(tmp_path / "result.json")]) == 3
    result = json.loads((tmp_path / "result.json").read_text())
    assert result["tasks"]["math"]["net_loss"] == 4 and result["screen_only"]
    assert model_evals.main(["compare", *arms, "--retest-candidate", str(tmp_path / "broken")]) == 2
    assert model_evals.main(['compare', *arms[2:], '--candidate', str(tmp_path / 'strict'),
                             '--output', str(tmp_path / 'same.json')]) == 3
    same = json.loads((tmp_path / 'same.json').read_text())
    assert same['decision'] == 'screen' and not same['passed'] and same['screen_only']
    assert same['tasks']['math']['net_loss'] == 0
    out = capsys.readouterr().out
    assert "4 of 4" in out and "candidate: fake, production\n" in out and "not a gate result" in out


def test_disjoint_task_retest(service, tmp_path):
    paths = []
    for i, source in enumerate(TASKS['math'].files):
        for arm in ('candidate', 'reference'):
            service.answer = _answer_correctly if arm == 'reference' else lambda body: (200, {}, 'length')
            output = tmp_path / f'{arm}-{i}'
            paths.extend(['--' + ('retest-' if i else '') + arm, str(output)])
            assert model_evals.main(['run', '--model', 'fake', '--tasks', 'math', '--items', str(source),
                                     '--base-url', f'http://127.0.0.1:{service.server_port}/v1',
                                     '--output', str(output)]) == 0
    result = tmp_path / 'comparison.json'
    assert model_evals.main(['compare', *paths, '--output', str(result)]) == 1
    assert json.loads(result.read_text())['decision'] == 'fail'
    assert model_evals.main(['compare', *paths[:4], '--retest-candidate', paths[1],
                             '--retest-reference', paths[3]]) == 2


def test_final_frozen_task_sample(service, tmp_path):
    paths = []
    source = TASKS['math'].files[0].read_text().splitlines()
    for i, prefix in enumerate(('', 'retest-', 'final-')):
        sample = tmp_path / f'sample-{i}.jsonl'
        sample.write_text('\n'.join(source[i * 2:i * 2 + 2]) + '\n')
        for arm in ('candidate', 'reference'):
            service.answer = _answer_correctly if i or arm == 'reference' else lambda body: (200, {}, 'length')
            output = tmp_path / f'{arm}-{i}'
            paths.extend([f'--{prefix}{arm}', str(output)])
            assert model_evals.main(['run', '--model', 'fake', '--tasks', 'math', '--items', str(sample),
                                     '--base-url', f'http://127.0.0.1:{service.server_port}/v1',
                                     '--output', str(output)]) == 0
    result = tmp_path / 'comparison.json'
    assert model_evals.main(['compare', *paths[:8]]) == 3
    assert model_evals.main(['compare', *paths[:-2]]) == 2
    assert model_evals.main(['compare', *paths, '--output', str(result)]) == 1
    assert json.loads(result.read_text())['tasks']['math']['items'] == 6
    run = tmp_path / 'candidate-2' / 'run.json'
    meta = json.loads(run.read_text())
    meta['settings']['concurrency'] += 1
    run.write_text(json.dumps(meta))
    assert model_evals.main(['compare', *paths]) == 2


def test_failed_items_are_sent_again_and_finished_ones_are_not(service, tmp_path):
    failing = {item.messages[0]["content"] for item in runner.spaced(TASKS["math"].load(), 4)[:2]}
    service.answer = lambda body: ((500, {}, "") if body["messages"][0]["content"] in failing
                                   else _answer_correctly(body))
    assert _cli(service, tmp_path / "run") == 1
    records = runner.load_records(tmp_path / "run")
    assert sum(record["error"] is not None for record in records) == 2
    service.bodies.clear()
    service.answer = _answer_correctly
    assert _cli(service, tmp_path / "run") == 0
    assert {body["messages"][0]["content"] for body in service.bodies} == failing
    assert len(runner.load_records(tmp_path / "run")) == 4


@pytest.mark.parametrize("status, message", [(400, "HTTP 400"), (404, "HTTP 404"), (500, "HTTP 500")])
def test_settings_the_server_cannot_serve_stop_before_the_first_item(service, tmp_path, capsys, status, message):
    service.answer_probe = (status, {}, "")
    assert _cli(service, tmp_path / "run") == 2
    assert message in capsys.readouterr().err
    assert service.bodies == [] and not (tmp_path / "run").exists()


def test_a_refused_item_is_a_failure_of_that_item(service, tmp_path, capsys):
    refused = runner.spaced(TASKS["math"].load(), 4)[0].messages[0]["content"]
    service.answer = lambda body: ((400, {}, "") if body["messages"][0]["content"] == refused
                                   else _answer_correctly(body))
    assert _cli(service, tmp_path / "run") == 0
    assert "3 of 4  (1 refused)" in capsys.readouterr().out
    service.bodies.clear()
    assert _cli(service, tmp_path / "run") == 0 and service.bodies == []
    assert model_evals.main(["score", "--output", str(tmp_path / "run")]) == 0
    assert "3 of 4  (1 refused)" in capsys.readouterr().out


def test_a_directory_is_never_reused_for_something_else(service, tmp_path):
    assert _cli(service, tmp_path / "run") == 0
    before = (tmp_path / "run" / "records.jsonl").read_bytes()
    assert _cli(service, tmp_path / "run", "--reasoning", "high") == 2
    assert (tmp_path / "run" / "records.jsonl").read_bytes() == before
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "notes.txt").write_text("mine")
    assert _cli(service, tmp_path / "other") == 2


def test_a_task_that_cannot_be_scored_sends_nothing(service, tmp_path):
    def broken():
        raise EvalError("no sandbox")

    task = Task("math", TASKS["math"].files, lambda item, reply: Verdict(True), broken)
    client = ChatClient(f"http://127.0.0.1:{service.server_port}")
    with pytest.raises(EvalError, match="no sandbox"):
        runner.run(runner.Settings("fake", ("math",)), [task], client, tmp_path / "run",
                   details={}, progress=lambda record: None)
    assert service.bodies == [] and not (tmp_path / "run").exists()


def test_stored_replies_can_be_scored_again(service, tmp_path):
    service.answer = _answer_correctly
    assert _cli(service, tmp_path / "run") == 0
    records = runner.load_records(tmp_path / "run")
    runner.write_records(tmp_path / "run", [{**r, "verdict": {"passed": False, "reason": "old", "detail": ""}}
                                            for r in records])
    assert model_evals.main(["score", "--output", str(tmp_path / "run")]) == 0
    assert all(record["verdict"]["passed"] for record in runner.load_records(tmp_path / "run"))


def test_a_run_reports_what_it_cost(service, tmp_path, monkeypatch, capsys):
    gpu, other = tmp_path / "hwmon" / "hwmon0", tmp_path / "hwmon" / "hwmon1"
    for device, name, microwatts in ((gpu, "amdgpu", "50000000"), (other, "k10temp", "7000000")):
        device.mkdir(parents=True)
        (device / "name").write_text(name + "\n")
        (device / "power1_average").write_text(microwatts + "\n")
    monkeypatch.setattr(speed, "HWMON", tmp_path / "hwmon")

    def slow(body):
        time.sleep(0.1)
        return _answer_correctly(body)

    monkeypatch.setattr(speed, "SAMPLE_S", 0.02)
    service.answer = slow
    assert _cli(service, tmp_path / "run", "--concurrency", "4") == 0
    cost = json.loads((tmp_path / "run" / "summary.json").read_text())["speed"]
    assert (cost["prompt_tokens"], cost["cached_tokens"]) == (20, 8)
    assert (cost["completion_tokens"], cost["accepted_draft_tokens"]) == (28, 12)
    assert cost["mean_watts"] == 50 and cost["energy_wh"] == pytest.approx(50 * cost["seconds"] / 3600)
    # Four requests at once take about as long as one.
    assert 0.1 <= cost["seconds"] < 0.35
    assert "output tokens/s" in capsys.readouterr().out


@needs_bwrap
def test_show_puts_runs_side_by_side(service, tmp_path, capsys):
    service.answer = _answer_correctly
    assert _cli(service, tmp_path / "good") == 0
    service.answer = lambda body: (200, {"content": "#### -1"}, "stop")
    assert _cli(service, tmp_path / "bad") == 0
    assert _cli(service, tmp_path / "fewer", "--limit", "2") == 0
    assert _cli(service, tmp_path / "more", "--tasks", "math", "code") == 0
    assert _cli(service, tmp_path / "code", "--tasks", "code") == 0
    capsys.readouterr()
    assert model_evals.main(["show", str(tmp_path / "good"), str(tmp_path / "bad")]) == 0
    out = capsys.readouterr().out
    assert "bad: fake, production" in out and "that every run has" not in out
    row = next(line for line in out.splitlines() if line.startswith("math"))
    assert row.split() == ["math", "4/4", "0/4"]
    assert model_evals.main(["show", str(tmp_path / "good"), str(tmp_path / "fewer")]) == 0
    out = capsys.readouterr().out
    assert "cover the 2 items" in out and ["math", "2/2", "0/2"] in [line.split() for line in out.splitlines()]
    assert model_evals.main(["show", str(tmp_path / "good"), str(tmp_path / "more")]) == 0
    out = capsys.readouterr().out
    assert "cover the 4 items" in out and "code" not in out
    assert next(line for line in out.splitlines() if line.startswith("all")).split() == ["all", "4/4", "0/4"]
    assert model_evals.main(["show", str(tmp_path / "good"), str(tmp_path / "code")]) == 2
    assert model_evals.main(["show", str(tmp_path / "missing")]) == 2


@needs_bwrap
@pytest.mark.parametrize("status", [400, 500])
def test_vision_is_left_out_only_when_nobody_asked_for_it(service, tmp_path, capsys, status):
    def text_only(body):
        pictures = any(isinstance(message["content"], list) for message in body["messages"])
        return (status, {}, "") if pictures else (200, {"content": "#### 1"}, "stop")

    service.answer = text_only
    root = f"http://127.0.0.1:{service.server_port}"
    everything = ["run", "--base-url", root, "--model", "fake", "--limit", "1", "--output"]
    assert model_evals.main([*everything, str(tmp_path / "all")]) == 0
    assert "vision left out" in capsys.readouterr().err
    run = json.loads((tmp_path / "all" / "run.json").read_text())
    assert "vision" in run["skipped"] and "vision" not in run["settings"]["tasks"]
    assert _cli(service, tmp_path / "asked", tasks="vision") == 2
    assert f"HTTP {status}" in capsys.readouterr().err

    service.answer = lambda body: (200, {"content": "Red."}, "stop")
    assert model_evals.main([*everything, str(tmp_path / "seeing")]) == 0
    assert "vision          1 of 1" in capsys.readouterr().out


def test_one_run_never_mixes_two_profiles(service, tmp_path, capsys):
    service.answer = lambda body: (500, {}, "")
    assert _cli(service, tmp_path / "run") == 1
    service.answer, service.profile = _answer_correctly, "strict"
    assert _cli(service, tmp_path / "run") == 2
    assert "other server" in capsys.readouterr().err
    service.profile = "production"
    assert _cli(service, tmp_path / "run") == 0


def test_unreachable_server_is_reported_at_once(service, tmp_path, capsys):
    service.shutdown()
    service.server_close()
    assert _cli(service, tmp_path / "run") == 2
    assert "cannot reach" in capsys.readouterr().err and not (tmp_path / "run").exists()


class _AppClient(ChatClient):
    """The real hipEngine server application, without a socket."""

    def __init__(self, llm):
        super().__init__("http://app")
        self._app = TestClient(create_app(ServerConfig(model="fake-path", served_model_name="fake"), llm=llm))

    def _open(self, path, body=None):
        response = self._app.get(path) if body is None else self._app.post(path, json=dict(body))
        if response.status_code >= 400:
            raise error.HTTPError(path, response.status_code, "", None, io.BytesIO(response.content))
        return response.json()


@pytest.mark.parametrize("reasoning", runner.REASONING_LEVELS)
def test_hipengine_accepts_every_request_shape(reasoning):
    client = _AppClient(FakeLLM(outputs=["#### 1"]))
    settings = runner.Settings("fake", tuple(TASKS), reasoning=reasoning)
    for task in TASKS.values():
        if task.optional:
            # The fake model is blind, and the server says so.
            assert "text only" in runner.refusal(client, settings, task.load()[0])
            continue
        for item in {item.category: item for item in task.load()}.values():
            assert isinstance(client.chat(settings.body(item)), Reply), (task.name, item.id)
    assert client.identity()["model"]["id"] == "fake"


def test_hipengine_tool_calls_reach_the_scorer():
    item = next(item for item in TASKS["tools"].load() if item.id == "followup_book_earliest_ja")
    text = '<tool_call>\n{"name": "book_slot", "arguments": {"slot_id": "%s"}}\n</tool_call>'
    for slot, reason in (("B7", ""), ("C2", "wrong_value")):
        reply = _AppClient(FakeLLM(outputs=[text % slot])).chat(runner.Settings("fake", ("tools",)).body(item))
        assert TASKS["tools"].score(item, reply).reason == reason


@needs_bwrap
def test_code_answers_run_in_the_sandbox():
    code_answers.preflight()
    item = next(iter(TASKS["code"].load()))
    name = item.check["entry_point"]
    good = f"TABLE = {[(test['args'], test['expected']) for test in item.check['tests']]!r}\n" \
           f"def {name}(*args):\n    return next(v for k, v in TABLE if k == list(args))"
    cases = {good: "", f"def {name}(*args):\n    return 'no'": "wrong_result",
             f"def {name}(*args):\n    raise ValueError": "exception",
             f"def {name}(*args):\n    while True: pass": None,
             "print('hello')": "no_function"}
    for source, reason in cases.items():
        verdict = code_answers.score(item, Reply(content=f"Here:\n```python\n{source}\n```"))
        assert verdict.passed is (reason == "")
        assert reason is None or verdict.reason == reason, source


@needs_bwrap
def test_code_answers_cannot_reach_host_files_or_network(tmp_path):
    secret = tmp_path / "secret"
    secret.write_text("x")
    source = f"def f():\n    return open({str(secret)!r}).read()"
    assert code_answers.run(source, "f", [{"args": [], "expected": "x"}])["status"] == "failed"
    with socket.create_server(("127.0.0.1", 0)) as server:
        address = server.getsockname()
        socket.create_connection(address).close()
        source = f"import socket\ndef f():\n    socket.create_connection({address!r}, 1)\n    return 1"
        assert code_answers.run(source, "f", [{"args": [], "expected": 1}])["failure"]["kind"] == "exception"
    # Any module of the standard library is allowed.
    source = "from numbers import Integral\ndef f():\n    return isinstance(1, Integral)"
    assert code_answers.run(source, "f", [{"args": [], "expected": True}])["status"] == "passed"
