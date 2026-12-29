"""`hipengine serve` end to end: real router, control socket and worker servers.

Only the engine and the GPU list are fake (``tests.support.router_process``).
"""

from __future__ import annotations

import http.client
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import pytest

from hipengine.router.cli import manage
from tests.support.router_process import REPO

KEY = "secret"


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"


def _until(check, *, timeout: float = 20.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = check()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError("condition was not reached in time")


class Router:
    def __init__(
        self, root: Path, *argv: str, gpus: int = 2, port: int | None = None,
        command: str = "serve",
    ) -> None:
        self.port = port or _free_port()
        self.journal = root / "journal"
        self.journal.touch()
        self.log = root / "log"
        self.env = {
            **{k: v for k, v in os.environ.items() if not k.startswith("HIPENGINE_")},
            "XDG_RUNTIME_DIR": str(root),
            "FAKE_GPUS": str(gpus),
            "FAKE_JOURNAL": str(self.journal),
            "HIPENGINE_API_KEY": KEY,
            "PYTHONPATH": str(REPO),
        }
        self.process = subprocess.Popen(
            [sys.executable, "-m", "tests.support.router_process", command, *argv,
             "--port", str(self.port), "--ready-file", str(root / "ready")],
            cwd=REPO, env=self.env, stdout=self.log.open("wb"), stderr=subprocess.STDOUT,
        )

    def wait_ready(self) -> Router:
        def ready() -> bool:
            assert self.process.poll() is None, self.log.read_text()
            return (self.journal.parent / "ready").exists()

        _until(ready, timeout=40)
        return self

    def http(self, method: str, path: str, payload=None, *, key: str | None = KEY):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=40)
        headers = {} if key is None else {"Authorization": f"Bearer {key}"}
        body = None
        if payload is not None:
            body = json.dumps(payload)
            headers["Content-Type"] = "application/json"
        connection.request(method, path, body, headers)
        response = connection.getresponse()
        return connection, response

    def json(self, method: str, path: str, payload=None, **options):
        connection, response = self.http(method, path, payload, **options)
        with closing(connection):
            return response.status, json.loads(response.read())

    def chat(self, model: str | None, text: str = "hi", **fields):
        payload = {"messages": [{"role": "user", "content": text}], **fields}
        if model is not None:
            payload["model"] = model
        return self.json("POST", "/v1/chat/completions", payload)

    def open_stream(self, model: str, text: str = "long"):
        connection, response = self.http("POST", "/v1/chat/completions", {
            "model": model, "stream": True, "messages": [{"role": "user", "content": text}],
        })
        assert response.status == 200, response.read()
        while b"tick" not in (line := response.readline()) and b"partial" not in line:
            assert line, "the stream ended before its first token"
        return connection, response

    def ps(self, capsys) -> dict[str, dict]:
        capsys.readouterr()
        assert self.manage("ps", "--json") == 0
        return {model["name"]: model for model in json.loads(capsys.readouterr().out)}

    def manage(self, command: str, *argv: str) -> int:
        return manage(command, [*argv, "--port", str(self.port)])

    def stop(self) -> int:
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGINT)
            try:
                self.process.wait(40)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
                raise
        return self.process.returncode


@pytest.fixture
def root(monkeypatch) -> Iterator[Path]:
    # Short: a Unix socket path may have at most 107 bytes.
    path = Path(tempfile.mkdtemp(prefix="hipr-", dir="/tmp"))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(path))
    for name in [name for name in os.environ if name.startswith("HIPENGINE_")]:
        monkeypatch.delenv(name)
    yield path
    shutil.rmtree(path)


@pytest.fixture
def start(root) -> Iterator:
    routers: list[Router] = []

    def launch(*argv: str, **options) -> Router:
        routers.append(Router(root, *argv, **options))
        return routers[-1]

    yield launch
    for router in routers:
        router.stop()


def test_one_model_behaves_like_a_plain_server(start, capsys) -> None:
    router = start("--model", "/m/one", "--max-context-tokens", "4096").wait_ready()

    status, body = router.chat("/m/one")
    assert (status, body["choices"][0]["message"]["content"]) == (200, "hello")
    assert router.chat(None)[0] == 200
    connection, response = router.http("POST", "/v1/chat/completions", {
        "model": "/m/one", "stream": True, "messages": [{"role": "user", "content": "hi"}],
    })
    with closing(connection):
        assert response.read().rstrip().endswith(b"data: [DONE]")

    status, body = router.chat("other")
    assert (status, body["error"]["code"]) == (404, "model_not_found")
    assert router.json("GET", "/v1/models", key=None)[0] == 401
    assert router.json("GET", "/v1/models", key="wrong")[0] == 401
    assert router.json("GET", "/health", key=None)[1]["model"] == "/m/one"
    # The worker's own readiness, with the fields clients already read.
    status, ready = router.json("GET", "/ready", key=None)
    assert (status, ready["context"]["effective_max_context_tokens"]) == (200, 4096)
    # A malformed body is still explained by the worker.
    connection, response = router.http("POST", "/v1/chat/completions", key=KEY)
    with closing(connection):
        assert response.status == 422

    pid = router.ps(capsys)["/m/one"]["pid"]
    assert router.stop() == 0
    assert "Traceback" not in router.log.read_text()
    assert not _alive(pid)
    assert not list((router.journal.parent / "hipengine" / str(router.port)).glob("*.sock"))


def test_add_unload_remove_and_the_merged_views(start, capsys) -> None:
    router = start("--model", "/m/one", "--served-model-name", "one").wait_ready()
    one_pid = router.ps(capsys)["one"]["pid"]
    assert router.manage("add", "/m/two", "--served-model-name", "two") == 0

    models = router.ps(capsys)
    assert (models["one"]["gpu"], models["two"]["gpu"]) == (0, 1)
    assert "load two gpu=1" in router.journal.read_text()
    assert router.chat("one")[0] == router.chat("two")[0] == 200
    status, body = router.chat(None)
    assert status == 400 and "one, two" in body["error"]["message"]

    _, listing = router.json("GET", "/v1/models")
    assert [m["id"] for m in listing["data"]] == ["one", "two"]
    assert all(m["hipengine"]["routing"]["multiple_models"] for m in listing["data"])
    _, catalog = router.json("GET", "/v1/jouzu/model-catalog")
    assert [o["modelId"] for o in catalog["modelOfferings"]] == ["one", "two"]
    assert router.json("GET", "/v1/hipengine/capabilities")[0] == 400
    _, capabilities = router.json("GET", "/v1/hipengine/capabilities?model=two")
    assert capabilities["model"]["id"] == "two"

    # A part of a name is enough, unless it fits several models.
    assert router.manage("unload", "o") == 1
    assert router.manage("unload", "tw") == 0
    assert router.ps(capsys)["two"]["state"] == "unloaded"
    _, after = router.json("GET", "/v1/jouzu/model-catalog")
    assert after["revision"] == catalog["revision"], "an unloaded model is still offered"
    assert router.json("GET", "/v1/hipengine/decode?model=two")[1]["error"]["code"] == (
        "model_not_loaded"
    )
    assert router.chat("two")[0] == 200, "a request loads an unloaded model"

    assert router.manage("remove", "two") == 0
    assert router.chat("two")[0] == 404
    assert router.ps(capsys)["one"]["pid"] == one_pid, "the other model never stopped"


def test_a_request_switches_models_only_when_nothing_is_interrupted(start, capsys) -> None:
    router = start("--model", "/m/one", "--served-model-name", "one", gpus=1).wait_ready()
    capsys.readouterr()
    assert router.manage("add", "/m/two", "--served-model-name", "two") == 1
    error = capsys.readouterr().err
    assert "GPU 0: one (ready)" in error and "--replace" in error
    assert router.manage("add", "/m/two", "--served-model-name", "two", "--no-eager-load") == 0

    connection, response = router.open_stream("one")
    with closing(connection):
        status, body = router.chat("two")
        assert (status, body["error"]["code"]) == (429, "engine_busy")
        assert "tick" in response.readline().decode() + response.readline().decode()
    _until(lambda: router.ps(capsys)["one"]["active_requests"] == 0)

    # Several requests share one load.
    results: list[int] = []
    threads = [
        threading.Thread(target=lambda: results.append(router.chat("two")[0])) for _ in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results == [200] * 4
    assert router.journal.read_text().count("load two") == 1
    assert router.ps(capsys)["one"]["state"] == "unloaded"

    assert router.manage("pin", "two") == 0
    status, body = router.chat("one")
    assert status == 429 and "pinned" in body["error"]["message"]
    # A person may still replace it, and both stay listed.
    assert router.manage("load", "one", "--replace") == 0
    assert {n: m["state"] for n, m in router.ps(capsys).items()} == {
        "one": "ready", "two": "unloaded",
    }


def test_a_model_that_cannot_load_changes_nothing(start, capsys) -> None:
    router = start("--model", "/m/one", "--served-model-name", "one", gpus=1).wait_ready()
    capsys.readouterr()
    assert router.manage("add", "/m/broken", "--served-model-name", "bad", "--replace") == 1
    assert "weights are damaged" in capsys.readouterr().err
    assert list(router.ps(capsys)) == ["one"]
    _until(lambda: router.ps(capsys)["one"]["state"] == "ready")
    # A model that was only listed fails at its first request, without details.
    assert router.manage("add", "/m/broken", "--served-model-name", "bad", "--no-eager-load") == 0
    status, body = router.chat("bad")
    assert (status, body["error"]["code"]) == (503, "model_load_failed")
    assert "damaged" not in body["error"]["message"]
    assert "damaged" in router.ps(capsys)["bad"]["error"]
    assert router.json("GET", "/ready")[0] == 503
    assert router.manage("add", "/m/x", "--gpu", "7") == 1
    assert router.manage("add", "/m/x", "--served-model-name", "one") == 1
    with pytest.raises(SystemExit):
        router.manage("add", "/m/x", "--api-key", "k")


def test_a_broken_model_on_the_command_line_ends_serve(start) -> None:
    router = start("--model", "/m/broken")
    assert router.process.wait(30) == 3
    assert "weights are damaged" in router.log.read_text()


def test_client_disconnect_cancels_generation(start, capsys) -> None:
    router = start("--model", "/m/one", "--served-model-name", "one").wait_ready()
    connection, response = router.open_stream("one")
    response.close()
    connection.close()
    line = _until(lambda: [x for x in router.journal.read_text().splitlines() if "stream-end" in x])
    assert int(line[0].split()[-1]) < 100
    _until(lambda: router.ps(capsys)["one"]["active_requests"] == 0)


def test_unload_drains_and_force_cancels(start, capsys) -> None:
    router = start("--model", "/m/one", "--served-model-name", "one").wait_ready()
    connection, response = router.open_stream("one")
    drain = threading.Thread(target=router.manage, args=("unload", "one"))
    drain.start()
    _until(lambda: router.ps(capsys)["one"]["state"] == "stopping")
    assert "tick" in response.readline().decode() + response.readline().decode()
    assert router.chat("one")[1]["error"]["code"] == "engine_busy"
    # A second command stops waiting for the stream.
    assert router.manage("unload", "one", "--force") == 0
    drain.join(20)
    with closing(connection):
        tail = response.read()
    assert b"was unloaded" in tail and b"[DONE]" not in tail
    assert router.ps(capsys)["one"]["state"] == "unloaded"


def test_a_crashed_worker_is_reported_and_reloaded(start, capsys) -> None:
    router = start("--model", "/m/one", "--served-model-name", "one").wait_ready()
    connection, response = router.open_stream("one", "crash")
    with closing(connection):
        tail = response.read()
    assert b"routing_failed" in tail and b"[DONE]" not in tail
    _until(lambda: router.ps(capsys)["one"]["state"] == "unloaded")
    status, ready = router.json("GET", "/ready")
    assert status == 503 and ready["models"][0]["state"] == "unloaded"
    assert "unexpectedly" in router.ps(capsys)["one"]["error"]
    assert router.chat("one")[0] == 200
    assert router.json("GET", "/ready")[0] == 200


def test_workers_do_not_outlive_a_killed_router(start, capsys, root) -> None:
    router = start("--model", "/m/one").wait_ready()
    pid = router.ps(capsys)["/m/one"]["pid"]
    router.process.kill()
    router.process.wait()
    _until(lambda: not _alive(pid))
    # What it left behind does not stop the next router.
    (root / "ready").unlink()
    again = start("--model", "/m/one")
    again.wait_ready()


def test_shutdown_during_a_load_ends_the_waiting_request(start) -> None:
    router = start().wait_ready()
    assert router.json("GET", "/v1/models")[1]["data"] == []
    assert router.chat("x")[0] == 404
    assert router.chat(None)[0] == 503
    assert router.manage("add", "/m/slowload", "--no-eager-load") == 0
    answers: list = []
    request = threading.Thread(target=lambda: answers.append(router.chat("/m/slowload")))
    request.start()
    _until(lambda: "load slowload" in router.journal.read_text())
    started = time.monotonic()
    router.stop()
    request.join(10)
    assert answers[0][0] == 429
    assert time.monotonic() - started < 10


def test_config_file_pins_places_and_defers_models(start, root, capsys) -> None:
    (root / "models.toml").write_text(
        '[[models]]\nmodel = "/m/a"\nname = "a"\nmax-context-tokens = 2048\n'
        '[[models]]\nmodel = "/m/b"\nname = "b"\ngpu = 0\npin = true\n'
        '[[models]]\nmodel = "/m/c"\nname = "c"\nload = false\n'
    )
    router = start("--config", str(root / "models.toml")).wait_ready()
    models = router.ps(capsys)
    assert list(models) == ["a", "b", "c"]
    assert [models[n]["gpu"] for n in "abc"] == [1, 0, None]
    assert models["b"]["pinned"] and models["c"]["state"] == "unloaded"
    # "c" has never described itself; the others can be offered.
    _, catalog = router.json("GET", "/v1/jouzu/model-catalog")
    assert catalog["extensions"]["hipengine"]["withheld"] == {"c": "model_not_loaded"}
    assert router.chat("c")[0] == 200
    assert {n: m["state"] for n, m in router.ps(capsys).items()} == {
        "a": "unloaded", "b": "ready", "c": "ready",
    }


def test_idle_models_unload_and_a_second_router_is_refused(start, capsys) -> None:
    router = start(
        "--model", "/m/one", "--served-model-name", "one", "--idle-unload-seconds", "0.5"
    ).wait_ready()
    _until(lambda: router.ps(capsys)["one"]["state"] == "unloaded")
    assert router.json("GET", "/ready")[0] == 200
    assert router.chat("one")[0] == 200
    second = subprocess.run(
        [sys.executable, "-m", "tests.support.router_process", "serve", "--port", str(router.port)],
        cwd=REPO, env=router.env, capture_output=True, text=True, timeout=30,
    )
    assert second.returncode == 1 and "cannot listen" in second.stderr


def test_shutdown_gives_running_requests_their_grace_and_no_more(start) -> None:
    router = start(
        "--model", "/m/one", "--served-model-name", "one", "--shutdown-grace-seconds", "1"
    ).wait_ready()
    connection, response = router.open_stream("one")
    started = time.monotonic()
    router.process.send_signal(signal.SIGTERM)
    with closing(connection):
        tail = response.read()
    assert b"tick" in tail and b"routing_failed" in tail
    router.process.wait(20)
    assert 1 <= time.monotonic() - started < 6
    assert not list(router.journal.parent.glob("hipengine/*/*.sock"))


def test_interrupting_the_first_load_ends_serve_and_its_workers(start, root) -> None:
    router = start("--model", "/m/slowload")
    _until(lambda: "load slowload" in router.journal.read_text())
    children = Path(f"/proc/{router.process.pid}/task/{router.process.pid}/children")
    workers = [int(pid) for pid in children.read_text().split()]
    started = time.monotonic()
    router.stop()
    assert time.monotonic() - started < 5
    assert workers and not any(map(_alive, workers))
    assert not (root / "ready").exists()


@pytest.mark.parametrize("command", ["serve", "worker"])
@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_a_signal_stops_the_server_cleanly(start, root, command, sig) -> None:
    server = start("--model", "/m/one", command=command).wait_ready()
    server.process.send_signal(sig)
    assert server.process.wait(20) == 0
    assert "Traceback" not in server.log.read_text()
    # The router stops its worker with SIGTERM, so this holds for both.
    assert server.journal.read_text().splitlines()[-2:] == ["close one", "exit handlers ran"]
    assert not (root / "ready").exists()


def test_a_worker_gives_streams_their_grace_and_no_more(start) -> None:
    worker = start(
        "--model", "/m/one", "--shutdown-grace-seconds", "1", command="worker"
    ).wait_ready()
    connection, response = worker.open_stream("/m/one")
    started = time.monotonic()
    worker.process.send_signal(signal.SIGINT)
    with closing(connection):
        tail = response.read()
    assert b"tick" in tail
    assert worker.process.wait(20) == 0
    assert 1 <= time.monotonic() - started < 5
    assert "Traceback" not in worker.log.read_text()


@pytest.mark.parametrize("command", ["serve", "worker"])
def test_a_second_interrupt_cancels_requests_but_still_closes_the_model(start, command) -> None:
    server = start(
        "--model", "/m/one", "--shutdown-grace-seconds", "60", command=command
    ).wait_ready()
    connection, response = server.open_stream("/m/one")
    started = time.monotonic()
    server.process.send_signal(signal.SIGINT)
    _until(lambda: "Waiting for connections to close" in server.log.read_text())
    assert server.process.poll() is None
    server.process.send_signal(signal.SIGINT)
    with closing(connection):
        response.read()
    assert server.process.wait(20) == 0
    assert time.monotonic() - started < 5
    assert "Traceback" not in server.log.read_text()
    assert server.journal.read_text().splitlines()[-2:] == ["close one", "exit handlers ran"]


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_a_signal_ends_a_loading_worker_at_once(start, root, sig) -> None:
    worker = start("--model", "/m/slowload", command="worker")
    _until(lambda: "load slowload" in worker.journal.read_text())
    started = time.monotonic()
    worker.process.send_signal(sig)
    assert worker.process.wait(20) == -sig
    assert time.monotonic() - started < 2
    assert "Traceback" not in worker.log.read_text()
    assert not (root / "ready").exists()


@pytest.mark.parametrize("interrupts", [1, 3])
def test_a_request_that_loads_the_model_cannot_hold_up_the_exit(start, interrupts) -> None:
    worker = start(
        "--model", "/m/endless", "--no-eager-load", "--shutdown-grace-seconds", "0.5",
        command="worker",
    ).wait_ready()
    connection = http.client.HTTPConnection("127.0.0.1", worker.port, timeout=40)
    with closing(connection):
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}]})
        connection.request("POST", "/v1/chat/completions", body, {
            "Authorization": f"Bearer {KEY}", "Content-Type": "application/json",
        })
        _until(lambda: "prepare endless" in worker.journal.read_text())
        started = time.monotonic()
        for _ in range(interrupts):
            worker.process.send_signal(signal.SIGINT)
            time.sleep(0.2)
        # The third Ctrl-C does not wait; one alone is given the grace, then a little more.
        assert worker.process.wait(20) == (-signal.SIGINT if interrupts == 3 else -signal.SIGTERM)
    assert time.monotonic() - started < (2 if interrupts == 3 else 9)
    # Without a real model file, starting up logs one of its own.
    assert "Traceback" not in worker.log.read_text().split("Application startup complete", 1)[1]
    assert "close endless" not in worker.journal.read_text()


def test_chat_client_picks_the_loaded_model(start, monkeypatch) -> None:
    from hipengine.chat_cli import _max_context, _resolve_model

    router = start("--model", "/m/one", "--served-model-name", "one", gpus=1).wait_ready()
    monkeypatch.setattr("hipengine.chat_cli._get_json", lambda url: router.json(
        "GET", url.removeprefix("http://r"))[1])
    assert router.manage("add", "/m/two", "--no-eager-load") == 0
    assert _resolve_model("http://r", None) == "one"
    assert _max_context("http://r", "one") == 131072
    assert router.manage("unload", "one") == 0
    with pytest.raises(RuntimeError, match="one, /m/two"):
        _resolve_model("http://r", None)


def test_the_port_is_reserved_while_the_first_model_loads(start, root) -> None:
    router = start("--model", "/m/slowload")
    _until(lambda: "load slowload" in router.journal.read_text())
    # As another user, so that only the port itself can stop it.
    (root / "other").mkdir()
    second = subprocess.run(
        [sys.executable, "-m", "tests.support.router_process", "serve", "--port", str(router.port)],
        cwd=REPO, env={**router.env, "XDG_RUNTIME_DIR": str(root / "other")},
        capture_output=True, text=True, timeout=30,
    )
    assert second.returncode == 1 and "cannot listen" in second.stderr
    router.wait_ready()
    assert router.json("GET", "/v1/models")[0] == 200
    router.stop()
    (root / "ready").unlink(missing_ok=True)
    again = start("--model", "/m/one", port=router.port).wait_ready()
    assert again.json("GET", "/v1/models")[0] == 200


def test_models_can_be_added_and_removed_while_the_first_ones_load(start, root, capsys) -> None:
    (root / "models.toml").write_text(
        '[[models]]\nmodel = "/m/slowload"\nname = "a"\ngpu = 0\n'
        '[[models]]\nmodel = "/m/c"\nname = "c"\nload = false\n'
    )
    router = start("--config", str(root / "models.toml"), gpus=2)
    _until(lambda: "load slowload" in router.journal.read_text())
    assert router.manage("add", "/m/b", "--served-model-name", "b") == 0
    assert router.manage("remove", "c") == 0
    assert not (root / "ready").exists(), "the first model must still be loading"
    router.wait_ready()
    assert {n: (m["state"], m["gpu"]) for n, m in router.ps(capsys).items()} == {
        "a": ("ready", 0), "b": ("ready", 1),
    }
    assert router.chat("b")[0] == 200
