"""Which models are listed, which are loaded, and on which GPU.

Runs on one event loop. A decision (choose a GPU, take a lease, start a drain)
never awaits between reading the state and changing it, so none needs a lock.
One GPU holds one model.
"""

from __future__ import annotations

import asyncio
import itertools
import time
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any

from hipengine.router.forward import Exchange, WorkerGone, get_json
from hipengine.router.gpus import GpuSet, process_vram_bytes
from hipengine.router.spec import ModelSpec
from hipengine.router.worker import Worker, WorkerFailed
from hipengine.server.config import _LOGGER


class State(str, Enum):
    UNLOADED = "unloaded"
    LOADING = "loading"
    READY = "ready"
    STOPPING = "stopping"
    FAILED = "failed"


class Refusal(str, Enum):
    NOT_FOUND = "not_found"
    CONFLICT = "conflict"
    BUSY = "busy"
    NOT_LOADED = "not_loaded"
    LOAD_FAILED = "load_failed"


class PoolRefused(Exception):
    """The pool cannot do what was asked; nothing that was running changed."""

    def __init__(self, refusal: Refusal, message: str) -> None:
        super().__init__(message)
        self.refusal = refusal


@dataclass(eq=False)
class Model:
    spec: ModelSpec
    state: State = State.UNLOADED
    # The GPU it holds, or held last: a reload goes back there if it can.
    gpu: int | None = None
    worker: Worker | None = None
    error: str | None = None
    exchanges: set[Exchange] = field(default_factory=set)
    # Requests that wait for this model to load.
    waiting: int = 0
    last_used: float = 0.0
    idle: asyncio.Event = field(default_factory=asyncio.Event)
    # Ends when a load or an unload has settled the state; never cancelled.
    transition: asyncio.Task[None] | None = None
    # The part of a load that may be cancelled.
    bring_up: asyncio.Task[Any] | None = None
    # What the model said about itself when it last loaded.
    entry: dict[str, Any] | None = None
    capabilities: dict[str, Any] | None = None

    @property
    def holds_gpu(self) -> bool:
        return self.state in (State.LOADING, State.READY, State.STOPPING)

    @property
    def evictable(self) -> bool:
        return (
            self.state is State.READY
            and not self.exchanges
            and not self.waiting
            and not self.spec.pinned
        )


class ModelPool:
    def __init__(
        self,
        gpus: GpuSet,
        *,
        directory: Path,
        api_key: str | None = None,
        log_args: tuple[str, ...] = (),
        idle_unload_seconds: float | None = None,
    ) -> None:
        self.gpus = gpus
        self.models: dict[str, Model] = {}
        self.closing = False
        self._directory = directory
        self._api_key = api_key
        self._log_args = log_args
        self._idle_unload_seconds = idle_unload_seconds
        self._labels = itertools.count(1)
        self._tasks: set[asyncio.Task[Any]] = set()

    # -- lookup ---------------------------------------------------------------

    def get(self, name: str) -> Model:
        model = self.models.get(name)
        if model is None:
            listed = ", ".join(self.models) or "none"
            raise PoolRefused(
                Refusal.NOT_FOUND, f"model {name!r} is not listed by this router (listed: {listed})"
            )
        return model

    def find(self, text: str) -> Model:
        """A listed model by exact name, or by a part of it that fits only one."""

        if text in self.models:
            return self.models[text]
        matches = [name for name in self.models if text.lower() in name.lower()]
        if len(matches) > 1:
            raise PoolRefused(Refusal.CONFLICT, f"{text!r} matches {', '.join(matches)}")
        return self.get(matches[0] if matches else text)

    def _holder(self, gpu: int) -> Model | None:
        return next(
            (model for model in self.models.values() if model.holds_gpu and model.gpu == gpu), None
        )

    def _candidates(self, model: Model) -> list[int]:
        if model.spec.gpu is not None:
            return [model.spec.gpu]
        # Back to the last GPU first: another one may be too small for it.
        return sorted(self.gpus.indices, key=lambda gpu: gpu != model.gpu)

    def _free_gpu(self, model: Model) -> int | None:
        return next((gpu for gpu in self._candidates(model) if self._holder(gpu) is None), None)

    def _idle_holder(self, model: Model) -> Model | None:
        """The model to unload for ``model``: the one unused for longest."""

        holders = [self._holder(gpu) for gpu in self._candidates(model)]
        idle = [holder for holder in holders if holder is not None and holder.evictable]
        return min(idle, key=lambda holder: holder.last_used, default=None)

    def _occupancy(self, model: Model) -> str:
        parts = []
        for gpu in self._candidates(model):
            holder = self._holder(gpu)
            if holder is not None:
                detail = ", pinned" if holder.spec.pinned else ""
                count = len(holder.exchanges)
                if count:
                    detail += f", {count} active request{'s' if count > 1 else ''}"
                parts.append(f"GPU {gpu}: {holder.spec.name} ({holder.state.value}{detail})")
        return "; ".join(parts)

    # -- requests -------------------------------------------------------------

    async def acquire(self, name: str, *, autoload: bool) -> tuple[Model, Exchange]:
        """Take a loaded model for one request, loading it if that needs no force.

        The caller must pass the exchange to :meth:`release`.
        """

        model = self.get(name)
        while model.state is not State.READY:
            if self.closing:
                raise PoolRefused(Refusal.BUSY, "the router is shutting down")
            if model.state is State.FAILED:
                # The cause may name local paths, so clients do not get it.
                raise PoolRefused(
                    Refusal.LOAD_FAILED,
                    f"model {name!r} failed to load; `hipengine ps` and the server log say why",
                )
            if model.state is State.STOPPING:
                raise PoolRefused(Refusal.BUSY, f"model {name!r} is being unloaded")
            if model.state is State.UNLOADED:
                if not autoload:
                    raise PoolRefused(Refusal.NOT_LOADED, f"model {name!r} is not loaded")
                self._start_load(model)
            assert model.transition is not None
            model.waiting += 1
            try:
                await asyncio.shield(model.transition)
            finally:
                model.waiting -= 1
            if model.state is State.UNLOADED:
                raise PoolRefused(
                    Refusal.BUSY, f"model {name!r} was unloaded before it could serve the request"
                )
        exchange = Exchange()
        model.exchanges.add(exchange)
        model.idle.clear()
        return model, exchange

    def release(self, model: Model, exchange: Exchange) -> None:
        model.exchanges.discard(exchange)
        model.last_used = time.monotonic()
        if not model.exchanges:
            model.idle.set()

    # -- transitions ----------------------------------------------------------

    def _spawn(self, coroutine: Any) -> asyncio.Task[Any]:
        task = asyncio.ensure_future(coroutine)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def _start_load(self, model: Model, *, replace_holder: bool = False) -> Model | None:
        """Begin loading ``model``; return the model it takes the GPU from."""

        gpu, victim = self._free_gpu(model), None
        if gpu is None:
            victim = self._idle_holder(model)
            if victim is None and replace_holder:
                victim = self._holder(self._replaced_gpu(model))
                if victim is not None and victim.state is not State.READY:
                    victim = None
            if victim is None:
                raise PoolRefused(
                    Refusal.BUSY, f"no GPU is free for {model.spec.name!r} ({self._occupancy(model)})"
                )
            gpu = victim.gpu
        drained = None if victim is None else self._start_stop(victim)
        model.state, model.gpu, model.error = State.LOADING, gpu, None
        model.bring_up = self._spawn(self._bring_up(model, drained))
        model.transition = self._spawn(self._load(model, model.bring_up))
        return victim

    def _replaced_gpu(self, model: Model) -> int:
        candidates = self._candidates(model)
        if len(candidates) > 1:
            raise PoolRefused(
                Refusal.CONFLICT,
                f"say which model to replace with --gpu ({self._occupancy(model)})",
            )
        return candidates[0]

    async def _bring_up(
        self, model: Model, drained: asyncio.Task[None] | None
    ) -> tuple[Worker, dict[str, Any], dict[str, Any]]:
        """Start the worker and read what its model says about itself."""

        spec, gpu = model.spec, model.gpu
        assert gpu is not None
        if drained is not None:
            await asyncio.shield(drained)
        _LOGGER.info("ROUTER: loading model=%s gpu=%d", spec.name, gpu)
        worker = await Worker.start(
            spec,
            directory=self._directory,
            label=f"worker-{next(self._labels)}",
            gpu_env=self.gpus.worker_env(gpu),
            api_key=self._api_key,
            log_args=self._log_args,
        )
        try:
            await worker.wait_ready()
            described = []
            for target in ("/v1/models", "/v1/hipengine/capabilities"):
                status, payload = await get_json(worker.socket_path, target, api_key=self._api_key)
                if status != 200:
                    raise WorkerFailed(f"the worker cannot describe its model: {payload}")
                described.append(payload)
        except BaseException:
            # It serves nothing yet, so there is nothing to drain.
            worker.kill()
            await worker.stop(grace_seconds=0)
            raise
        listing, capabilities = described
        return worker, dict(listing["data"][0]), dict(capabilities)

    async def _load(self, model: Model, bring_up: asyncio.Task[Any]) -> None:
        """Settle a load as READY or FAILED, or as UNLOADED when it was cancelled."""

        started = time.monotonic()
        await asyncio.wait((bring_up,))
        if bring_up.cancelled():
            model.state = State.UNLOADED
            return
        exc = bring_up.exception()
        if exc is not None:
            model.state, model.error = State.FAILED, str(exc) or type(exc).__name__
            expected = isinstance(exc, (WorkerFailed, WorkerGone))
            _LOGGER.error(
                "ROUTER: model=%s failed to load: %s", model.spec.name, model.error,
                exc_info=None if expected else exc,
            )
            return
        worker, model.entry, model.capabilities = bring_up.result()
        model.worker, model.state, model.last_used = worker, State.READY, time.monotonic()
        model.idle.set()
        _LOGGER.info(
            "ROUTER: ready model=%s gpu=%s load_s=%.1f",
            model.spec.name, model.gpu, time.monotonic() - started,
        )
        self._spawn(self._watch(model, worker))

    async def _watch(self, model: Model, worker: Worker) -> None:
        """Notice a worker that dies on its own, so the next request reloads it."""

        code = await worker.wait()
        if model.worker is worker and model.state is State.READY:
            model.worker, model.state = None, State.UNLOADED
            model.error = f"the worker stopped unexpectedly (exit code {code})"
            _LOGGER.error("ROUTER: model=%s: %s", model.spec.name, model.error)
            await worker.stop(grace_seconds=0)

    def _start_stop(self, model: Model, *, force: bool = False) -> asyncio.Task[None]:
        model.state = State.STOPPING
        model.transition = self._spawn(self._stop(model))
        if force:
            self._abort_exchanges(model)
        return model.transition

    @staticmethod
    def _abort_exchanges(model: Model) -> None:
        for exchange in tuple(model.exchanges):
            exchange.abort()

    async def _stop(self, model: Model) -> None:
        worker = model.worker
        assert worker is not None
        _LOGGER.info(
            "ROUTER: unloading model=%s active_requests=%d", model.spec.name, len(model.exchanges)
        )
        exited = asyncio.ensure_future(worker.wait())
        drained = asyncio.ensure_future(model.idle.wait())
        await asyncio.wait((exited, drained), return_when=asyncio.FIRST_COMPLETED)
        drained.cancel()
        await worker.stop(grace_seconds=model.spec.shutdown_grace_seconds)
        await exited
        model.worker, model.state = None, State.UNLOADED
        _LOGGER.info("ROUTER: unloaded model=%s gpu=%s", model.spec.name, model.gpu)

    # -- commands -------------------------------------------------------------

    async def add(self, spec: ModelSpec, *, replace_holder: bool = False) -> Model:
        """List a model and load it; a model that cannot load is not listed."""

        if self.closing:
            raise PoolRefused(Refusal.BUSY, "the router is shutting down")
        if spec.name in self.models:
            raise PoolRefused(
                Refusal.CONFLICT,
                f"model {spec.name!r} is already listed; choose a --served-model-name",
            )
        if spec.gpu is not None and spec.gpu not in self.gpus.indices:
            usable = ", ".join(map(str, self.gpus.indices))
            raise PoolRefused(
                Refusal.CONFLICT, f"GPU {spec.gpu} is not usable by this router (usable: {usable})"
            )
        model = Model(spec)
        if not spec.load:
            self.models[spec.name] = model
            return model
        if self._free_gpu(model) is None and not replace_holder:
            raise PoolRefused(
                Refusal.BUSY,
                f"no GPU is free for {spec.name!r} ({self._occupancy(model)}); "
                "unload a model first, or use --replace",
            )
        if replace_holder and self._free_gpu(model) is None:
            # Name one GPU before anything stops, even if an idle one exists.
            self._replaced_gpu(model)
        victim = self._start_load(model, replace_holder=replace_holder)
        self.models[spec.name] = model
        await self._finish(model)
        if model.state is not State.READY:
            self.models.pop(spec.name, None)
            message = f"model {spec.name!r} failed to load: {model.error or 'cancelled'}"
            if victim is not None and victim.state is State.UNLOADED and not self.closing:
                try:
                    self._start_load(victim)
                    message += f" ({victim.spec.name} is loading again)"
                except PoolRefused:
                    pass
            raise PoolRefused(Refusal.LOAD_FAILED, message)
        return model

    async def _finish(self, model: Model) -> None:
        while model.state in (State.LOADING, State.STOPPING):
            assert model.transition is not None
            await asyncio.shield(model.transition)

    async def load(self, name: str, *, replace_holder: bool = False) -> Model:
        model = self.find(name)
        await self._finish(model)
        if model.state is not State.READY:
            self._start_load(model, replace_holder=replace_holder)
            await self._finish(model)
        if model.state is not State.READY:
            raise PoolRefused(
                Refusal.LOAD_FAILED,
                f"model {model.spec.name!r} failed to load: {model.error or 'cancelled'}",
            )
        return model

    async def unload(self, name: str, *, force: bool = False) -> Model:
        """Free the model's GPU once its requests finish, or now with ``force``."""

        model = self.find(name)
        if model.state is State.LOADING:
            assert model.bring_up is not None
            model.bring_up.cancel()
        elif model.state is State.READY:
            self._start_stop(model, force=force)
        elif model.state is State.STOPPING and force:
            self._abort_exchanges(model)
        await self._finish(model)
        if model.state is State.FAILED:
            model.state = State.UNLOADED
        return model

    async def remove(self, name: str, *, force: bool = False) -> Model:
        model = await self.unload(name, force=force)
        if model.holds_gpu:
            raise PoolRefused(
                Refusal.BUSY, f"model {model.spec.name!r} was loaded again by a request"
            )
        self.models.pop(model.spec.name, None)
        return model

    def pin(self, name: str, pinned: bool) -> Model:
        model = self.find(name)
        model.spec = replace(model.spec, pinned=pinned)
        return model

    def describe(self) -> list[dict[str, Any]]:
        now = time.monotonic()
        return [
            {
                "name": model.spec.name,
                "state": model.state.value,
                "gpu": model.gpu if model.holds_gpu else None,
                "pinned": model.spec.pinned,
                "active_requests": len(model.exchanges),
                "waiting_requests": model.waiting,
                "idle_seconds": (
                    round(now - model.last_used, 1)
                    if model.state is State.READY and not model.exchanges
                    else None
                ),
                "pid": None if model.worker is None else model.worker.pid,
                "vram_bytes": (
                    None if model.worker is None else process_vram_bytes(model.worker.pid)
                ),
                "error": model.error,
            }
            for model in self.models.values()
        ]

    # -- lifetime -------------------------------------------------------------

    async def start(self, specs: list[ModelSpec]) -> None:
        """Load the models named at startup, all or nothing."""

        if self._idle_unload_seconds is not None:
            self._spawn(self._unload_idle(self._idle_unload_seconds))
        # Models with a fixed GPU choose first, so the others see what is left.
        fixed_first = sorted(specs, key=lambda spec: spec.gpu is None)
        try:
            await asyncio.gather(*map(self.add, fixed_first))
        except PoolRefused:
            if not self.closing:
                raise
        else:
            # List them as given. Commands may have added or removed others meanwhile.
            given = {s.name: self.models[s.name] for s in specs if s.name in self.models}
            self.models = given | self.models

    async def _unload_idle(self, limit: float) -> None:
        while not self.closing:
            await asyncio.sleep(min(limit, 5.0))
            now = time.monotonic()
            for model in tuple(self.models.values()):
                if model.evictable and now - model.last_used >= limit:
                    self._start_stop(model)

    def begin_close(self, *, cancel: bool = False) -> float:
        """Refuse new work, give up loads, and return when the last request ends.

        Running requests keep their model's shutdown grace, unless ``cancel``.
        """

        longest = 0.0
        for model in self.models.values():
            if model.state is State.LOADING and model.bring_up is not None:
                model.bring_up.cancel()
            elif cancel:
                self._abort_exchanges(model)
            elif model.exchanges and not self.closing:
                grace = model.spec.shutdown_grace_seconds
                longest = max(longest, grace)
                asyncio.get_running_loop().call_later(grace, self._abort_exchanges, model)
        self.closing = True
        return longest

    async def close(self) -> None:
        self.begin_close()
        for model in self.models.values():
            if model.state is State.READY:
                self._start_stop(model, force=True)
            elif model.state is State.STOPPING:
                self._abort_exchanges(model)
        await asyncio.gather(*(self._finish(model) for model in self.models.values()))
        for task in tuple(self._tasks):
            task.cancel()
