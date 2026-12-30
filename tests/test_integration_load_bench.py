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
    state = {"now": 0, "most": 0, "bodies": [], "cut": 0, "fail": False, "leave_out": "", "finish": "length"}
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
    assert report["model"] == "fake" and report["prompts_sha256"]
    assert [[answer["prompt"] for answer in c["answers"]] for c in report["cells"][:4]] == [
        ["prose-0"], ["prose-0"], ["prose-0", "prose-1"], ["prose-0", "prose-1"]]
    assert sum("speculative_mtp" in body for body in server["bodies"]) == 3 + 2 * 3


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
