"""A server that stops answering says by itself whether the GPU, the engine or a request is stuck."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from hipengine.core import hip
from hipengine.core.gpu_stall import StallGuard
from hipengine.generation.engine_service import DriverActivity, EngineService
from hipengine.server.api import create_app
from hipengine.server.config import ServerConfig
from hipengine.server.request_watch import RequestWatch
from tests.support.server_api_fakes import FakeLLM

LIMIT = 0.12


def _until(true, seconds=5.0):
    end = time.monotonic() + seconds
    while not true():
        assert time.monotonic() < end
        time.sleep(0.005)


@pytest.fixture(autouse=True)
def watched_to_the_end():
    """No watch goes on in the next test. What it logs last would be in the log of that one."""

    yield
    _until(lambda: not any(thread.name == "hipengine-request-watch" for thread in threading.enumerate()))


class Driver:
    """An engine whose next step or command waits for ``go``."""

    def __init__(self, guard=None):
        self.go, self.entered, self.guard = threading.Event(), threading.Event(), guard

    def step(self):
        self.entered.set()
        if self.guard is None:
            self.go.wait(10)
        else:
            with self.guard:
                self.go.wait(10)

    def poll(self, *, max_ticks=1):
        return ()


@pytest.fixture
def stuck():
    """Start a watched request around a service."""

    services = []

    def start(driver, guard):
        service = EngineService(driver, slow_command_warn_seconds=0.0)
        services.append((service, driver))
        watch = RequestWatch(lambda: SimpleNamespace(_text_generator=service), limit_s=LIMIT, guard=lambda: guard)
        return service, watch, watch.begin()

    yield start
    for service, driver in services:
        driver.go.set()
        service.close()


def _report(caplog):
    _until(lambda: "REQUEST_STUCK" in caplog.text)
    return next(record.getMessage() for record in caplog.records if "REQUEST_STUCK" in record.getMessage())


@pytest.mark.parametrize("remap, tried", [
    (None, "there is no queue recovery on this GPU"),
    (lambda: 1, "without effect"),
    (lambda: 0, "no queue could be remapped"),
])
def test_a_gpu_that_does_not_finish_is_named(stuck, caplog, remap, tried):
    guard = StallGuard(limit_s=0.05, remap=remap)
    if remap is None:
        guard.active = False
    driver = Driver(guard)
    service, watch, end = stuck(driver, guard)
    caller = threading.Thread(target=lambda: service._control("step"), daemon=True)
    caller.start()
    said = _report(caplog)
    assert "The GPU: thread hipengine-engine-service has waited" in said and tried in said
    assert "hipengine-engine-service: " in said and " step" in said
    driver.go.set()
    caller.join(5)
    _until(lambda: "REQUEST_STUCK is over" in caplog.text)
    end()


@pytest.mark.parametrize("on_gpu", [True, False])
def test_a_client_that_gives_up_does_not_end_the_hang(stuck, caplog, on_gpu):
    """The log said that it was over, and the engine stayed in the same wait."""
    guard = StallGuard(limit_s=0.05, remap=lambda: 1) if on_gpu else None
    driver = Driver(guard)
    service, watch, end = stuck(driver, guard)
    caller = threading.Thread(target=lambda: service._control("step"), daemon=True)
    caller.start()
    _report(caplog)
    end()
    _until(lambda: "with 0 request(s) running" in caplog.text)
    watch.begin()()  # Another one comes and gives up too.
    time.sleep(LIMIT)
    assert "is over" not in caplog.text and watch._thread is not None
    driver.go.set()
    caller.join(5)
    _until(lambda: "REQUEST_STUCK is over" in caplog.text and watch._thread is None)


def test_an_engine_that_is_busy_without_the_gpu_is_named(stuck, caplog):
    guard = StallGuard(remap=lambda: 1)
    driver = Driver()
    service, _, end = stuck(driver, guard)
    caller = threading.Thread(target=lambda: service._control("step"), daemon=True)
    caller.start()
    said = _report(caplog)
    assert "The engine: its thread has been in _process_command_inner (generation/engine_service.py:" in said
    assert "does not wait for the GPU" in said
    driver.go.set()
    caller.join(5)
    end()


def test_a_request_the_engine_does_not_know_is_named(stuck, caplog):
    _, _, end = stuck(Driver(), StallGuard(remap=lambda: 1))
    assert "The request itself: the engine has no work for it." in _report(caplog)
    end()
    _until(lambda: "REQUEST_STUCK is over" in caplog.text)


@pytest.mark.parametrize("activity, said", [
    (DriverActivity(1, False, 0.0, 0, 1, 0), "The engine: its thread has ended."),
    (DriverActivity(1, True, 0.0, 7, 2, 1), "gets nothing done for 2 active request(s) and 1 waiting command(s)"),
])
def test_an_engine_that_ended_or_runs_idle_is_named(caplog, activity, said):
    llm = SimpleNamespace(_text_generator=SimpleNamespace(driver_activity=lambda: activity))
    end = RequestWatch(lambda: llm, limit_s=LIMIT, guard=lambda: StallGuard(remap=lambda: 1)).begin()
    assert said in _report(caplog)
    end()


def test_a_model_without_its_own_thread_is_watched_too(caplog):
    guard, go = StallGuard(limit_s=9, remap=lambda: 1), threading.Event()

    def wait():
        with guard:
            go.wait(10)

    caller = threading.Thread(target=wait, name="caller", daemon=True)
    caller.start()
    end = RequestWatch(lambda: SimpleNamespace(_text_generator=object()), limit_s=LIMIT, guard=lambda: guard).begin()
    assert "The GPU: thread caller has waited" in _report(caplog)
    go.set()
    end()


@pytest.mark.parametrize("on_gpu", [True, False])
def test_a_slow_request_that_gets_on_is_not_reported(caplog, on_gpu):
    guard = StallGuard(limit_s=9, remap=lambda: 1) if on_gpu else None
    steps = iter(range(10**9))
    llm = SimpleNamespace(_text_generator=SimpleNamespace(
        driver_activity=lambda: DriverActivity(1, True, 0.0, next(steps), 1, 0)))
    end = RequestWatch(lambda: llm, limit_s=LIMIT, guard=lambda: guard).begin()
    for _ in range(40):
        if guard is not None:
            with guard:
                time.sleep(0.01)
        else:
            time.sleep(0.01)
    end()
    assert "REQUEST_STUCK" not in caplog.text


def test_reports_get_rarer_and_the_watch_ends_with_the_last_request(caplog):
    watch = RequestWatch(lambda: None, limit_s=LIMIT, guard=lambda: None)
    first, second = watch.begin(), watch.begin()
    time.sleep(LIMIT * 6)
    assert caplog.text.count("REQUEST_STUCK: ") in (2, 3)
    first()
    first()
    assert len(watch._running) == 1 and watch._thread is not None
    second()
    _until(lambda: watch._thread is None)
    watch.begin()()  # The next request starts it again.
    _until(lambda: watch._thread is None)


def test_a_report_that_fails_costs_nothing(caplog, monkeypatch):
    monkeypatch.setattr(RequestWatch, "report", lambda *_: 1 / 0)
    watch = RequestWatch(lambda: None, limit_s=LIMIT, guard=lambda: None)
    end = watch.begin()
    _until(lambda: "could not report a stuck request" in caplog.text)
    end()
    _until(lambda: watch._thread is None)


def test_looking_for_the_runtime_never_loads_it(monkeypatch):
    monkeypatch.setattr(hip, "_DEFAULT_RUNTIME", None)
    monkeypatch.setattr(hip.HipRuntime, "load", lambda *_: pytest.fail("the GPU was opened"))
    assert hip.loaded_hip_runtime() is None


@pytest.mark.parametrize("stream", [False, True])
def test_a_server_watches_each_request_until_its_response_is_over(stream):
    seen = []

    class Looking(FakeLLM):
        def _look(self):
            seen.append(len(app.state.hipengine_request_watch._running))

        def generate_detailed(self, *args, **kwargs):
            self._look()
            return super().generate_detailed(*args, **kwargs)

        def stream(self, *args, **kwargs):
            for part in super().stream(*args, **kwargs):
                self._look()
                yield part

    app = create_app(ServerConfig(model="fake-path", served_model_name="fake-model", eager_load=False), llm=Looking())
    answer = TestClient(app).post("/v1/completions", json={
        "model": "fake-model", "prompt": "hi", "max_tokens": 4, "stream": stream})
    assert answer.status_code == 200 and seen and set(seen) == {1}
    assert not app.state.hipengine_request_watch._running
