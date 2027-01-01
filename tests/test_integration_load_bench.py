"""``scripts/load_bench.py`` against a small server that streams at a known speed."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time

import pytest

from scripts import load_bench

STEP = 0.004


@pytest.fixture
def server():
    state = {"now": 0, "most": 0, "bodies": [], "cut": 0, "fail": False, "calls": (), "leave_out": "", "finish": "length"}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            data = json.dumps({"data": [{"id": "fake"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with lock:
                state["bodies"].append(body)
                state["now"] += 1
                state["most"] = max(state["most"], state["now"])
            try:
                self.send_response(500 if state["fail"] else 200)
                self.end_headers()
                if state["fail"]:
                    return
                # Two tokens in each event, as from a drafting server.
                for _ in range(body["max_tokens"] // 2):
                    time.sleep(STEP)
                    self._event({"choices": [{"delta": {"content": "ab cd "}}]})
                for index, name, arguments in state["calls"]:  # The arguments come in pieces.
                    self._event({"choices": [{"delta": {"tool_calls": [
                        {"index": index, "id": f"c{index}", "function": {"name": name, "arguments": ""}}]}}]})
                    for piece in (arguments[:5], arguments[5:]):
                        self._event({"choices": [{"delta": {"tool_calls": [
                            {"index": index, "function": {"arguments": piece}}]}}]})
                if state["leave_out"] != "finish":
                    self._event({"choices": [{"delta": {}, "finish_reason": state["finish"]}]})
                if state["leave_out"] != "usage":
                    self._event({"choices": [], "usage": {
                        "prompt_tokens": 7, "completion_tokens": body["max_tokens"],
                        "completion_tokens_details": {"accepted_prediction_tokens": body["max_tokens"] // 2}}})
                if state["leave_out"] != "done":
                    self.wfile.write(b"data: [DONE]\n\n")
            except OSError:
                state["cut"] += 1
            finally:
                with lock:
                    state["now"] -= 1

        def _event(self, event):
            self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
            self.wfile.flush()

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    http.daemon_threads = True
    threading.Thread(target=http.serve_forever, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{http.server_port}"
    yield state
    http.shutdown()
    http.server_close()


def test_tokens_count_by_when_their_text_arrived():
    answer = {"marks": [(1.0, 10), (2.0, 20), (3.0, 40)], "tokens": 8}
    assert load_bench.delivered(answer, 0.0, 9.0) == 8
    assert load_bench.delivered(answer, 1.0, 2.5) == 2  # Characters 10 to 20 of 40.
    assert load_bench.delivered(answer, 3.0, 9.0) == 0
    assert load_bench.delivered({"marks": [], "tokens": 0}, 0.0, 1.0) == 0


def test_a_steady_cell_keeps_the_requests_in_flight_and_measures_the_window(server, tmp_path):
    client = load_bench.Client(server["url"])
    client.find_model()
    results, start, end = load_bench.steady(
        client, load_bench.Prompts(load_bench.PROMPTS, "mixed"), {"temperature": 0},
        requests=3, seconds=0.6, tokens=40, series=5)
    figures = load_bench.summary(results, start=start, end=end)
    assert server["most"] == 3 and end - start == pytest.approx(0.6)
    # The first answers have different lengths, so later ones do not start together.
    assert sorted(body["max_tokens"] for body in server["bodies"][:3]) == [16, 26, 40]
    # Each request gets two tokens per step, less the time between requests.
    assert 0.3 * 3 * 2 / STEP < figures["tokens_per_second"] < 1.02 * 3 * 2 / STEP
    assert figures["drafted_share"] == 0.5 and figures["empty_answers"] == 0
    # The order of the prompts is always the same, and every answer names its own.
    assert all(result["prompt"].split("-")[0] in load_bench.KINDS for result in results)
    texts = [body["messages"][0]["content"] for body in server["bodies"]]
    assert len(set(texts)) == len(texts) and all(text.startswith("Request 5-") for text in texts)


def test_a_wave_and_the_report(server, tmp_path):
    output = tmp_path / "out.json"
    assert load_bench.main([
        "--url", server["url"], "--output", str(output), "--pattern", "wave", "--kinds", "prose", "--requests", "1,2",
        "--tokens", "20", "--arm", "a={}", "--arm", 'b={"speculative_mtp": false}', "--repeat", "2"]) == 0
    report = json.loads(output.read_text())
    assert [(c["arm"], c["in_flight"], c["run"]) for c in report["cells"]] == [
        ("a", 1, 0), ("b", 1, 0), ("a", 2, 0), ("b", 2, 0), ("b", 1, 1), ("a", 1, 1), ("b", 2, 1), ("a", 2, 1)]
    assert all(c["requests"] == c["in_flight"] and len(c["answers"]) == c["in_flight"] for c in report["cells"])
    assert report["model"] == "fake" and report["inputs"]["file"] == "load-v1.json" and report["inputs"]["sha256"]
    assert [[answer["prompt"] for answer in c["answers"]] for c in report["cells"][:4]] == [
        ["prose-0"], ["prose-0"], ["prose-0", "prose-1"], ["prose-0", "prose-1"]]
    assert sum("speculative_mtp" in body for body in server["bodies"]) == 3 + 2 * 3


def test_the_speed_while_all_answer_leaves_out_prompts_and_the_end():
    def answer(first, last):
        return {"marks": [(first, 10), ((first + last) / 2, 20), (last, 30)], "start": 0.0, "end": last, "tokens": 30,
                "text": "x" * 30, "prompt_tokens": 7, "cached_tokens": 0, "accepted_drafts": 0}

    # The second one waits for the prompt of the first, and goes on alone at the end.
    figures = load_bench.summary([answer(1.0, 3.0), answer(2.0, 6.0)], start=0.0, end=6.0)
    assert figures["tokens_per_second"] == pytest.approx(60 / 6.0)
    assert figures["all_answering_tokens_per_second"] == pytest.approx(10.0)  # Of 10 tokens from 2 s to 3 s.
    # One after the other, as in the steady pattern: there is no such time.
    assert load_bench.summary([answer(1.0, 2.0), answer(3.0, 4.0)], start=0.0, end=4.0)[
        "all_answering_tokens_per_second"] is None


def test_an_agent_session_reports_its_own_inputs_and_the_calls_that_fit(server, tmp_path):
    output = tmp_path / "out.json"
    server["calls"] = [(0, "bash", '{"command": "ls"}'), (1, "bash", '{"timeout": 3}'), (2, "edit", '{"path": "a')]
    assert load_bench.main(["--url", server["url"], "--output", str(output), "--pattern", "agent", "--requests", "2",
                            "--turns", "3", "--tokens", "4"]) == 0
    report = json.loads(output.read_text())
    cell, = report["cells"]
    assert cell["requests"] == 6 and cell["tool_calls"] == 18 and cell["valid_tool_calls"] == 6
    assert cell["answers"][0]["tool_calls"] == ["bash", "bash", "edit"]
    assert report["inputs"]["file"] == load_bench.SESSION.name and report["inputs"]["turns"] == 3
    sent = [body for body in server["bodies"] if "tools" in body]
    assert report["inputs"]["tools"] == len(sent[0]["tools"]) and all(body["tools"] == sent[0]["tools"] for body in sent)


def test_the_inputs_change_with_what_is_sent(monkeypatch):
    prompts, session = load_bench.inputs("steady", 8), load_bench.inputs("agent", 8)
    assert prompts["sha256"] != session["sha256"] and session == load_bench.inputs("agent", 8)
    assert load_bench.inputs("agent", 2)["messages_sha256"] != session["messages_sha256"]
    build = load_bench.session_tools
    monkeypatch.setattr(load_bench, "session_tools", lambda fixture: build(fixture)[1:])
    other = load_bench.inputs("agent", 8)
    assert other["tools_sha256"] != session["tools_sha256"] and other["messages_sha256"] == session["messages_sha256"]


@pytest.mark.parametrize("name,arguments,right", [
    ("bash", '{"command": "ls"}', True), ("bash", '{"command": "ls", "timeout": 3}', True), ("bash", "{}", False),
    ("bash", '{"command": "ls", "shell": 1}', False), ("bash", '{"command": "l', False), ("bash", '["ls"]', False),
    ("bash", "", False), ("bush", '{"command": "ls"}', False),
])
def test_a_call_fits_its_tool(name, arguments, right):
    tools = [{"function": {"name": "bash", "parameters": {
        "properties": {"command": {}, "timeout": {}}, "required": ["command"]}}}]
    assert load_bench.fits({"name": name, "arguments": arguments}, tools) is right


def test_the_spread_of_a_figure():
    assert load_bench.spread([float(value) for value in range(1, 101)], p90=0.9, p99=0.99) == {
        "median": 50.5, "p90": 90.0, "p99": 99.0, "worst": 100.0}
    assert load_bench.spread([2.0], p90=0.9) == {"median": 2.0, "p90": 2.0, "worst": 2.0}


def test_a_failing_server_ends_the_run(server):
    server["fail"] = True
    client = load_bench.Client(server["url"], model="fake")
    with pytest.raises(RuntimeError, match="HTTP 500"):
        load_bench.steady(client, load_bench.Prompts(load_bench.PROMPTS, "code"), {}, requests=2, seconds=5, tokens=8, series=1)


@pytest.mark.parametrize("leave_out,finish,named", [
    ("finish", "", "a finish reason"), ("usage", "length", "count of tokens"), ("done", "length", "DONE"),
    ("", "cancelled", "got 'cancelled'"),
])
def test_an_answer_that_breaks_off_is_an_error(server, leave_out, finish, named):
    server.update(leave_out=leave_out, finish=finish)
    client = load_bench.Client(server["url"], model="fake")
    with pytest.raises(RuntimeError, match=f"after 24 characters without .*{named}"):
        client.chat({"messages": [], "max_tokens": 8})
    with pytest.raises(RuntimeError, match="without"):
        load_bench.steady(client, load_bench.Prompts(load_bench.PROMPTS, "code"), {}, requests=2, seconds=5, tokens=8, series=1)


def test_the_prompts_hold_together():
    sets = json.loads(load_bench.PROMPTS.read_text())["prompts"]
    assert set(sets) == set(load_bench.KINDS)
    for entries in sets.values():
        assert len({entry["text"] for entry in entries}) == len(entries) >= 8


def test_the_recorded_tools_have_the_arguments_of_their_calls():
    from hipengine.benchmark.session_replay import load_session_replay_fixture

    tools = {tool["function"]["name"]: tool["function"]["parameters"]
             for tool in load_bench.session_tools(load_session_replay_fixture(load_bench.SESSION))}
    assert tools["bash"]["properties"] == {"command": {"type": "string"}, "timeout": {"type": "integer"}}
    assert tools["bash"]["required"] == ["command"]
    assert tools["edit"]["properties"] == {"path": {"type": "string"}, "edits": {"type": "array"}}
