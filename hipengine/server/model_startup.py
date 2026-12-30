"""Load the model, prove it can serve, and publish that it is ready."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, NoReturn

from starlette.concurrency import run_in_threadpool

from hipengine import SamplingParams
from hipengine.generation import FinishDetails, GenerationCancellationToken
from hipengine.server.admission import _validate_context_budget
from hipengine.server.config import (
    ServerConfig,
    _LOGGER,
    _chat_default_max_tokens_label,
    _model_chat_protocol_target,
    _resolved_generation_surfaces,
    _startup_generation_surfaces,
)
from hipengine.server.engine_probes import _engine_supports_speculative_mtp, _independent_provider_is_loaded
from hipengine.server.error_payloads import _resident_prepare_guidance
from hipengine.server.generation_service import GenerationService
from hipengine.server.load_progress import model_weight_bytes
from hipengine.server.metrics_collection import _engine_service_health
from hipengine.server.prompt_tokens import _count_tokens_for_admission
from hipengine.server.ready_file import clear_ready_file, publish_ready_file
from hipengine.server.resident_context import ResidentContext
from hipengine.server.schemas import ChatCompletionRequest, ChatMessage
from hipengine.server.songs import _song_generator
from hipengine.server.speculation_intent import SpeculationIntent
from hipengine.server.speculation_routing import _generation_route_for_request
from hipengine.server.startup import (
    StartupFailure,
    _ReadinessState,
    _STARTUP_MTP_SMOKE_MAX_TOKENS,
    _device_memory_snapshot,
    _format_bytes,
    _log_kv_capacity_summary,
    _log_pending_mtp_config,
    _log_pretty_startup_summary,
    _log_startup_memory_summary,
    _record_startup_memory_snapshot,
    _startup_free_memory_guard,
    _startup_max_prompt_tokens,
    _startup_memory_summary,
    _startup_mtp_smoke_prompt,
    _startup_probe_width_reduction,
    _warmup_realized_route,
)
from hipengine.server.thinking import _reasoning_control_spec_for_target

_READY_FILE_GUIDANCE = "Check the --ready-file path and its directory permissions."
# Published for every startup; a stage that did not run stays ``None``.
_STARTUP_TIMINGS = (
    "engine_create_s", "resident_prepare_s", "warmup_s", "scratch_probe_s",
    "chat_smoke_s", "mtp_smoke_s", "startup_total_s",
)


class ModelStartup:
    """The startup stages and shutdown of the one served model."""

    def __init__(
        self,
        config: ServerConfig,
        state: Any,
        *,
        context: ResidentContext,
        service: GenerationService,
        ready_file_path: Path | None,
    ) -> None:
        self.config = config
        self.state = state
        self._context = context
        self._service = service
        self._ready_file_path = ready_file_path

    async def start(self) -> None:
        """Run every startup stage, or end startup at the one that failed."""

        self._started = time.perf_counter()
        self._timings: dict[str, float] = {}
        self._memory: dict[str, Any] = {}
        self._checks: dict[str, Any] = {}
        readiness = self._readiness
        readiness.status = "starting"
        readiness.ready = not bool(self.config.eager_load)
        readiness.startup_error = None
        readiness.last_startup_memory = self._memory
        readiness.last_startup_checks = self._checks
        _record_startup_memory_snapshot(self._memory, "startup_begin")
        try:
            clear_ready_file(self._ready_file_path)
        except OSError as exc:
            self._fail("ready_file", exc, guidance=_READY_FILE_GUIDANCE)
        if not self.config.eager_load:
            self._start_lazily()
            return
        sampling = SamplingParams(
            max_tokens=max(1, int(self.config.eager_load_max_tokens)),
            temperature=0.0,
            top_p=1.0,
            ignore_eos=True,
            kv_storage=self.config.kv_storage,
            kv_scale_dtype=self.config.kv_scale_dtype,
            kv_scale_granularity=self.config.kv_scale_granularity,
        )
        async with self._service.preparation_lock:
            engine = await self._create_engine()
            surfaces = _resolved_generation_surfaces(engine)
            self.state.hipengine_generation_surfaces = surfaces
            if "text" not in surfaces:
                await self._start_song_pipeline(engine, surfaces)
                return
            _LOGGER.info(
                "SURFACES: model=%s surfaces=%s", self.config.model_id, ",".join(surfaces),
            )
            max_context = await self._prepare_context(engine, sampling)
        _record_startup_memory_snapshot(self._memory, "after_resident_prepare")
        await self._warm_up(engine, sampling, max_context)
        mtp_requested = str(self.config.speculative_mtp_serving) != "off"
        mtp_route = mtp_requested and _engine_supports_speculative_mtp(engine)
        await self._probe_scratch(
            engine,
            replace(sampling, speculative_mtp=mtp_requested),
            max_context,
            mtp_route=mtp_route,
        )
        # A configured independent provider loads its drafter and captures its
        # graphs on first use, so it is warmed at startup like the MTP route.
        speculative_route = mtp_route or _independent_provider_is_loaded(self.config, engine)
        self._announce_smoke_checks(mtp_route=speculative_route)
        self._check_free_memory()
        self._become_ready()
        self._log_ready(engine)
        if self.config.startup_chat_smoke:
            smoke_task = asyncio.create_task(self._run_deferred_smoke(engine, mtp_route=speculative_route))
            self.state.hipengine_startup_tasks.add(smoke_task)
            self._service.batcher.startup_smoke = smoke_task
            smoke_task.add_done_callback(self.state.hipengine_startup_tasks.discard)
            # Let the deferred task enqueue its first smoke item before the
            # lifespan returns, so it is ordered before a client request that
            # arrives as soon as the port opens.
            await asyncio.sleep(0)

    @property
    def _readiness(self) -> _ReadinessState:
        return self.state.hipengine_readiness

    def _record_time(self, name: str, started: float) -> None:
        self._timings[name] = round(time.perf_counter() - started, 6)

    def _published_timings(self) -> dict[str, float | None]:
        self._record_time("startup_total_s", self._started)
        return {**dict.fromkeys(_STARTUP_TIMINGS), **self._timings}

    def _mark_failed(self, stage: str, exc: BaseException, *, guidance: str, warmup_complete: bool) -> None:
        readiness = self._readiness
        readiness.ready = False
        readiness.status = "error"
        readiness.model_loaded = self.state.hipengine_llm is not None
        readiness.warmup_complete = warmup_complete
        readiness.startup_error = {
            "stage": stage,
            "type": type(exc).__name__,
            "message": f"startup {stage} failed",
            "guidance": guidance,
        }
        readiness.last_startup_timings = self._published_timings()

    def _fail(self, stage: str, exc: BaseException, *, guidance: str) -> NoReturn:
        """Record the failed stage, then end startup instead of serving 503s.

        The recorded diagnosis still reaches ``/ready`` for the stages that
        recover, and the log carries it for this one; what it must not do is
        leave a process listening with nothing behind it.
        """

        self._mark_failed(stage, exc, guidance=guidance, warmup_complete=False)
        failure = StartupFailure(stage, guidance, exc)
        # The public payload stays redacted; the process that started this one
        # may report the cause.
        self.state.hipengine_startup_failure = failure
        raise failure from exc

    def _fail_check(self, stage: str, exc: BaseException, **details: Any) -> None:
        self._checks[stage] = {**details, "status": "failed", "exception_type": type(exc).__name__}

    def _become_ready(self) -> None:
        readiness = self._readiness
        readiness.ready = True
        readiness.status = "ready"
        readiness.model_loaded = self.state.hipengine_llm is not None
        readiness.warmup_complete = True
        readiness.last_startup_checks = dict(self._checks)
        readiness.last_startup_memory = dict(self._memory)
        readiness.last_startup_timings = self._published_timings()
        try:
            publish_ready_file(self._ready_file_path)
        except OSError as exc:
            self._fail("ready_file", exc, guidance=_READY_FILE_GUIDANCE)
        if self._ready_file_path is not None:
            _LOGGER.info("READY_FILE: path=%s", self._ready_file_path)

    def _log_config(self, max_context: str) -> None:
        _LOGGER.info(
            "Config: model=%s served_model=%s max_context_tokens=%s "
            "chat_default_max_tokens=%s kv_storage=%s kv_scale_dtype=%s "
            "kv_scale_granularity=%s eager_load=%s",
            self.config.model,
            self.config.model_id,
            max_context,
            _chat_default_max_tokens_label(self.config),
            self.config.kv_storage,
            self.config.kv_scale_dtype,
            self.config.kv_scale_granularity,
            bool(self.config.eager_load),
        )

    def _start_lazily(self) -> None:
        configured = self._context.configured_max_tokens()
        self._log_config("auto" if configured is None else str(configured))
        self.state.hipengine_generation_surfaces = _startup_generation_surfaces(self.config)
        _LOGGER.info(
            "SURFACES: model=%s surfaces=%s",
            self.config.model_id,
            ",".join(self.state.hipengine_generation_surfaces),
        )
        self._become_ready()
        _LOGGER.info(
            "LOAD_TIMING: eager_load=False startup_total_s=%.3f", self._timings["startup_total_s"],
        )
        _log_pending_mtp_config(self.config)
        _LOGGER.info("hipEngine is ready (lazy load).")

    async def _create_engine(self) -> Any:
        started = time.perf_counter()
        model_size = model_weight_bytes(self.config.model)
        _LOGGER.info(
            "MODEL_LOAD: loading model=%s size=%s backend=%s quant=%s",
            self.config.model,
            "unknown" if model_size is None else _format_bytes(model_size),
            self.config.backend,
            self.config.quant,
        )
        try:
            load_task = asyncio.create_task(asyncio.to_thread(self._service.engine))
            while not load_task.done():
                try:
                    await asyncio.wait_for(asyncio.shield(load_task), timeout=10.0)
                except asyncio.TimeoutError:
                    live_memory = _device_memory_snapshot()
                    memory_suffix = (
                        ""
                        if live_memory is None
                        else (
                            f" gpu_used={_format_bytes(int(live_memory['used_bytes']))}"
                            f"/{_format_bytes(int(live_memory['total_bytes']))}"
                        )
                    )
                    _LOGGER.info(
                        "MODEL_LOAD: still loading model=%s elapsed=%.1fs%s",
                        self.config.model,
                        time.perf_counter() - started,
                        memory_suffix,
                    )
            engine = await load_task
        except Exception as exc:
            self._record_time("engine_create_s", started)
            self._fail_check("engine_create", exc)
            _LOGGER.exception("STARTUP_ENGINE_CREATE: failed")
            self._fail(
                "engine_create",
                exc,
                guidance="Check the configured model path, backend, quantization, and server logs.",
            )
        self._record_time("engine_create_s", started)
        _LOGGER.info(
            "MODEL_LOAD: engine created elapsed=%.1fs; preparing weights, "
            "KV pool, and runtime workspace",
            self._timings["engine_create_s"],
        )
        return engine

    async def _start_song_pipeline(self, engine: Any, surfaces: Sequence[str]) -> None:
        """Finish startup for a model that declares no text surface.

        It has no resident chat context, no warmup prompt, and no chat smoke to
        run. It has a pipeline, and building that pipeline here is what makes
        readiness mean the request this server advertises can be served.
        """

        _LOGGER.info(
            "MODEL_LOAD: surfaces=%s; building the generation pipeline", ",".join(surfaces),
        )
        started = time.perf_counter()
        try:
            generator = _song_generator(engine)
            await asyncio.to_thread(generator.session)
        except Exception as exc:
            self._record_time("song_session_s", started)
            self._fail_check("song_session", exc)
            _LOGGER.exception("STARTUP_SONG_SESSION: failed")
            self._fail(
                "song_session",
                exc,
                guidance=(
                    "Check the model directory and its qwen.tiktoken asset, "
                    "the decoder checkpoint passed as --vae-model, and the "
                    "server logs."
                ),
            )
        self._record_time("song_session_s", started)
        self._checks["song_session"] = {
            "enabled": True,
            "status": "passed",
            "seconds": self._timings["song_session_s"],
            "surfaces": list(surfaces),
        }
        _record_startup_memory_snapshot(self._memory, "after_song_session")
        self._check_free_memory()
        self._become_ready()
        _LOGGER.info(
            "LOAD_TIMING: model=%s surfaces=%s song_session_s=%.3f startup_total_s=%.3f",
            self.config.model_id,
            ",".join(surfaces),
            self._timings["song_session_s"],
            self._timings["startup_total_s"],
        )
        _LOGGER.info("hipEngine is ready (%s generation).", ",".join(surfaces))

    async def _prepare_context(self, engine: Any, sampling: SamplingParams) -> int | None:
        started = time.perf_counter()
        try:
            max_context = await self._context.ensure(engine, sampling, phase="startup")
        except Exception as exc:
            self._record_time("resident_prepare_s", started)
            self._fail_check("resident_prepare", exc)
            self._fail("resident_prepare", exc, guidance=_resident_prepare_guidance(exc))
        self._record_time("resident_prepare_s", started)
        self._log_config("unknown" if max_context is None else str(max_context))
        _log_kv_capacity_summary(engine)
        _validate_context_budget(max_context, engine, (self.config.eager_load_prompt,), sampling)
        return max_context

    async def _warm_up(
        self, engine: Any, sampling: SamplingParams, max_context: int | None,
    ) -> None:
        max_tokens = int(sampling.max_tokens)
        _LOGGER.info(
            "WARMUP: prompt_tokens<=%s max_tokens=%d",
            "unknown" if max_context is None else str(max_context),
            max_tokens,
        )
        started = time.perf_counter()
        try:
            await run_in_threadpool(engine.generate, (self.config.eager_load_prompt,), sampling)
        except Exception as exc:
            self._record_time("warmup_s", started)
            self._fail_check("raw_warmup", exc, max_tokens=max_tokens)
            _LOGGER.exception("WARMUP: failed during eager startup")
            self._fail(
                "raw_warmup",
                exc,
                guidance="Check backend generation logs and lower --eager-load-max-tokens if needed.",
            )
        self._record_time("warmup_s", started)
        self._checks["raw_warmup"] = {"status": "passed", "max_tokens": max_tokens}
        _record_startup_memory_snapshot(self._memory, "after_raw_warmup")

    async def _probe_scratch(
        self, engine: Any, sampling: SamplingParams, max_context: int | None, *, mtp_route: bool,
    ) -> None:
        started = time.perf_counter()
        if self.config.startup_scratch_probe:
            self._checks["scratch_probe"] = await self._scratch_probe_result(
                engine, sampling, _startup_max_prompt_tokens(max_context),
                mtp_route=mtp_route, started=started,
            )
        else:
            self._checks["scratch_probe"] = {"enabled": False, "status": "disabled"}
        self._record_time("scratch_probe_s", started)
        _record_startup_memory_snapshot(self._memory, "after_scratch_probe")

    async def _scratch_probe_result(
        self,
        engine: Any,
        sampling: SamplingParams,
        max_prompt_tokens: int | None,
        *,
        mtp_route: bool,
        started: float,
    ) -> dict[str, Any]:
        """Allocate the widest request scratch once, retrying at width 1."""

        prompt_tokens = 64 if max_prompt_tokens is None else int(max_prompt_tokens)
        width = max(1, int(self.config.max_active_requests or 1))
        plain_ar_limit = getattr(engine, "server_plain_ar_max_active_requests", None)
        if not mtp_route and plain_ar_limit is not None:
            if int(plain_ar_limit) < 1:
                raise ValueError("server_plain_ar_max_active_requests must be positive")
            width = min(width, int(plain_ar_limit))
        requested_width = width
        reduction = None
        if width > 1:
            reduction = _startup_probe_width_reduction(
                engine, width=width, max_prompt_tokens=prompt_tokens,
            )
            if reduction is not None:
                _LOGGER.warning(
                    "STARTUP_SCRATCH_PROBE: width %d reduced to 1; %s", width, reduction["detail"],
                )
                width = 1
        if max_prompt_tokens is None and width <= 1:
            return {"enabled": True, "status": "skipped", "reason": "unknown_context"}
        prepare = getattr(engine, "prepare_request_scratch", None)
        if not callable(prepare):
            _LOGGER.warning(
                "STARTUP_SCRATCH_PROBE: skipped; backend does not expose prepare_request_scratch"
            )
            return {"enabled": True, "status": "skipped", "reason": "backend_hook_unavailable"}
        _LOGGER.info(
            "STARTUP_SCRATCH_PROBE: max_prompt_tokens=%s probe_prompt_tokens=%d max_new_tokens=0 "
            "max_batch_size=%d release_after_probe=True",
            "unknown" if max_prompt_tokens is None else str(max_prompt_tokens),
            prompt_tokens,
            width,
        )
        check: dict[str, Any] = {
            "enabled": True,
            "status": "passed",
            "max_prompt_tokens": max_prompt_tokens,
            "probe_prompt_tokens": prompt_tokens,
            "context_unknown": max_prompt_tokens is None,
            "requested_max_batch_size": requested_width,
        }
        failed_attempts: list[dict[str, Any]] = []
        while True:
            try:
                result = await run_in_threadpool(
                    prepare,
                    max_prompt_tokens=prompt_tokens,
                    max_new_tokens=0,
                    sampling_params=sampling,
                    max_batch_size=width,
                    release_after_probe=True,
                )
                break
            except Exception as exc:
                failed_attempts.append(
                    {"max_batch_size": width, "exception_type": type(exc).__name__}
                )
                if width > 1:
                    # Every probe slot is its own resident session, so a wider probe
                    # can fail to allocate while one slot fits. Retry at the narrowest
                    # width before treating the failure as fatal.
                    _LOGGER.warning(
                        "STARTUP_SCRATCH_PROBE: width %d failed to allocate (%s); "
                        "retrying at width 1",
                        width,
                        exc,
                    )
                    width = 1
                    continue
                self._record_time("scratch_probe_s", started)
                self._fail_check(
                    "scratch_probe", exc,
                    **{**check, "max_batch_size": width, "failed_attempts": failed_attempts},
                )
                guidance = "Try a lower --max-context-tokens or a higher scratch/headroom reserve."
                _LOGGER.error(
                    "STARTUP_SCRATCH_PROBE: failed at probe_prompt_tokens=%d: %s. %s",
                    prompt_tokens,
                    exc,
                    guidance,
                )
                self._fail("scratch_probe", exc, guidance=guidance)
        if result is None and not failed_attempts:
            _LOGGER.info("STARTUP_SCRATCH_PROBE: skipped; backend has no scratch probe")
            return {"enabled": True, "status": "skipped", "reason": "backend_hook_unavailable"}
        check |= {"max_batch_size": width, "result": result}
        if reduction is not None:
            check |= {
                "status": "reduced",
                "width_reduction": reduction,
                "width_reduction_detail": reduction["detail"],
            }
        if failed_attempts:
            last = failed_attempts[-1]
            check |= {
                "status": "reduced",
                "failed_attempts": failed_attempts,
                "width_reduction_detail": (
                    f"width {last['max_batch_size']} failed to allocate ({last['exception_type']})"
                ),
            }
        return check

    def _announce_smoke_checks(self, *, mtp_route: bool) -> None:
        disabled = {"enabled": False, "status": "disabled"}
        pending = {"enabled": True, "status": "pending"}
        smoke = self.config.startup_chat_smoke
        self._checks["chat_smoke"] = dict(pending if smoke else disabled)
        self._checks["mtp_smoke"] = dict(pending if smoke and mtp_route else disabled)
        if smoke and not mtp_route:
            self._checks["mtp_smoke"]["reason"] = "mtp_route_disabled"

    def _check_free_memory(self) -> None:
        guard = _device_memory_snapshot()
        if guard is not None:
            self._memory["guard"] = guard
        _log_startup_memory_summary(self._memory, self._checks)
        _startup_free_memory_guard(memory=guard, min_free_mib=self.config.startup_min_free_mib)

    def _log_ready(self, engine: Any) -> None:
        def smoke_label(name: str) -> str:
            return "deferred" if self._checks[name]["status"] == "pending" else "skipped"

        timings = self._timings
        _LOGGER.info(
            "LOAD_TIMING: model=%s engine_create_s=%.3f resident_prepare_s=%.3f warmup_s=%.3f "
            "scratch_probe_s=%.3f chat_smoke_s=%s mtp_smoke_s=%s startup_total_s=%.3f",
            self.config.model_id,
            timings["engine_create_s"],
            timings["resident_prepare_s"],
            timings["warmup_s"],
            timings["scratch_probe_s"],
            smoke_label("chat_smoke"),
            smoke_label("mtp_smoke"),
            timings["startup_total_s"],
        )
        _log_pretty_startup_summary(
            self.config,
            engine=engine,
            memory=_startup_memory_summary(self._memory, self._checks),
            effective_context_tokens=self._context.effective_max_tokens(engine),
        )
        # Normally silent: the resolved line was already emitted when the model
        # became resident. Kept so eager startup reports the effective state on
        # every path that reaches readiness.
        self._context.log_effective_mtp_once(self.state.hipengine_llm)
        _LOGGER.info("hipEngine is ready.")

    # Smoke checks run after readiness, ahead of queued client requests.

    def _update_check(self, name: str, payload: dict[str, Any]) -> None:
        self._checks[name] = {"enabled": True, **payload}
        self._readiness.last_startup_checks = dict(self._checks)

    def _update_smoke_time(self, name: str, started: float) -> None:
        self._record_time(f"{name}_s", started)
        self._readiness.last_startup_timings = {
            **self._readiness.last_startup_timings, f"{name}_s": self._timings[f"{name}_s"],
        }

    def _fail_after_ready(self, stage: str, exc: BaseException, *, guidance: str) -> None:
        self._service.batcher.startup_failed_stage = stage
        _LOGGER.error("STARTUP_SMOKE: %s failed after readiness: %s", stage, exc)
        for name in ("mtp_smoke", "chat_smoke"):
            if self._checks.get(name, {}).get("status") == "pending":
                self._update_check(name, {"status": "skipped", "reason": f"{stage}_failed"})
        self._mark_failed(stage, exc, guidance=guidance, warmup_complete=True)
        clear_ready_file(self._ready_file_path)

    async def _run_deferred_smoke(self, engine: Any, *, mtp_route: bool) -> None:
        try:
            # Warm the speculative route first: it is the long pole on
            # production models, and queueing it ahead of user requests keeps
            # a first MTP request from paying the warmup a second time.
            if mtp_route and not await self._run_smoke("mtp_smoke", engine, self._smoke_mtp):
                return
            if not await self._run_smoke("chat_smoke", engine, self._smoke_chat):
                return
            if self.config.startup_min_free_mib is None or self.state.hipengine_shutdown_requested:
                return
            guard = _device_memory_snapshot()
            if guard is not None:
                self._memory["guard"] = guard
                self._readiness.last_startup_memory = dict(self._memory)
            try:
                _startup_free_memory_guard(
                    memory=guard, min_free_mib=self.config.startup_min_free_mib,
                )
            except Exception as exc:
                self._fail_after_ready(
                    "startup_free_memory",
                    exc,
                    guidance="Lower --startup-min-free-mib or free GPU memory.",
                )
        finally:
            _LOGGER.info(
                "STARTUP_SMOKE: model=%s chat_smoke_s=%s mtp_smoke_s=%s",
                self.config.model_id,
                *(
                    f"{self._timings[name]:.3f}" if name in self._timings else "skipped"
                    for name in ("chat_smoke_s", "mtp_smoke_s")
                ),
            )
            _log_startup_memory_summary(self._memory, self._checks)

    async def _run_smoke(
        self,
        name: str,
        engine: Any,
        smoke: Callable[[Any, GenerationCancellationToken], Awaitable[dict[str, Any]]],
    ) -> bool:
        """Run one smoke request; return whether startup work may continue."""

        cancelled = {"status": "cancelled", "reason": "server_shutdown"}
        if self.state.hipengine_shutdown_requested:
            self._update_check(name, cancelled)
            return False
        started = time.perf_counter()
        token = GenerationCancellationToken()
        self.state.hipengine_startup_smoke_tokens.add(token)
        try:
            details = await smoke(engine, token)
        except Exception as exc:
            self._update_smoke_time(name, started)
            if self.state.hipengine_shutdown_requested:
                self._update_check(name, cancelled)
                return False
            self._update_check(name, {"status": "failed", "exception_type": type(exc).__name__})
            return self._smoke_failure_is_survivable(name, engine, exc)
        finally:
            self.state.hipengine_startup_smoke_tokens.discard(token)
        self._update_smoke_time(name, started)
        self._update_check(name, {"status": "passed", **details})
        _record_startup_memory_snapshot(self._memory, f"after_{name}")
        self._readiness.last_startup_memory = dict(self._memory)
        return True

    def _smoke_failure_is_survivable(self, name: str, engine: Any, exc: Exception) -> bool:
        if name == "chat_smoke":
            _LOGGER.exception("WARMUP_CHAT: failed after readiness")
            self._fail_after_ready(
                name, exc, guidance="Check the chat template/tokenizer and server logs.",
            )
            return False
        # A speculative warmup failure is not a serving failure: the route has
        # its own decline-and-fall-back path, and the request that would have
        # paid this cost still runs. Report it and stay ready unless the engine
        # actually closed.
        health = _engine_service_health(engine)
        if health is None or bool(health.get("accepting_requests", True)):
            _LOGGER.warning("WARMUP_SPECULATIVE_MTP: failed; serving continues", exc_info=True)
            return True
        _LOGGER.error("WARMUP_SPECULATIVE_MTP: failed and closed the engine: %s", exc)
        self._fail_after_ready(
            name,
            exc,
            guidance=(
                "Lower --max-context-tokens or --max-active-requests, "
                "or pass --speculative-mtp-serving off."
            ),
        )
        return False

    def _prepare_smoke(
        self,
        engine: Any,
        token: GenerationCancellationToken,
        *,
        content: str,
        max_tokens: int,
        **fields: Any,
    ) -> tuple[str, SamplingParams, SpeculationIntent, int]:
        """Admit a smoke request as a served one is; hold the preparation lock."""

        request = ChatCompletionRequest(
            model=self.config.model_id,
            messages=[ChatMessage(role="user", content=content)],
            temperature=0.0,
            top_p=1.0,
            max_tokens=max_tokens,
            **fields,
        )
        prompt = self._service.chat_prompt(request, engine)
        intent = self._service.speculation_intent(request, engine)
        sampling = replace(
            self._service.sampling_params(request, (prompt,), engine, intent=intent),
            cancellation_token=token,
        )
        prompt_tokens = int(_count_tokens_for_admission(engine, prompt))
        _validate_context_budget(
            self._context.effective_max_tokens(engine), engine, (prompt,), sampling,
        )
        return prompt, sampling, intent, prompt_tokens

    async def _smoke_mtp(self, engine: Any, token: GenerationCancellationToken) -> dict[str, Any]:
        fields: dict[str, Any] = {"speculative_mtp": True}
        if _independent_provider_is_loaded(self.config, engine):
            fields = {"speculative": True}
            # Providers that verify only raw argmax refuse a thinking budget, so the
            # warmup asks for a plain answer where the model can give one.
            spec = _reasoning_control_spec_for_target(_model_chat_protocol_target(engine))
            if spec is None or spec.supports_off:
                fields["chat_template_kwargs"] = {"enable_thinking": False}
        async with self._service.preparation_lock:
            prompt, sampling, intent, prompt_tokens = self._prepare_smoke(
                engine,
                token,
                content=_startup_mtp_smoke_prompt(self.config.eager_load_prompt),
                max_tokens=_STARTUP_MTP_SMOKE_MAX_TOKENS,
                **fields,
            )
            # Resolve the route exactly as a served request does, so the warmup
            # runs the route an explicit MTP request would take here -- and so a
            # route this server would refuse fails the warmup the same way.
            route, route_decision = _generation_route_for_request(
                self.config, intent, engine=engine, sampling=sampling, prompts=(prompt,),
            )
        _LOGGER.info(
            "WARMUP_SPECULATIVE_MTP: route=%s prompt_tokens=%d max_tokens=%d",
            route,
            prompt_tokens,
            int(sampling.max_tokens),
        )
        result = await self._service.batcher.submit(
            (prompt,),
            sampling,
            detailed=True,
            include_batch_metadata=True,
            route=route,
            route_decision=route_decision,
            intent=intent,
            thinking_policy=intent.thinking_policy(self.config.speculative_mtp_thinking, engine),
        )
        return {
            "route": str(route),
            "realized_route": _warmup_realized_route(result),
            "prompt_tokens": prompt_tokens,
            "max_tokens": int(sampling.max_tokens),
        }

    async def _smoke_chat(self, engine: Any, token: GenerationCancellationToken) -> dict[str, Any]:
        async with self._service.preparation_lock:
            prompt, sampling, _intent, prompt_tokens = self._prepare_smoke(
                engine, token, content="hello",
                max_tokens=max(1, int(self.config.eager_load_max_tokens)),
            )
        _LOGGER.info(
            "WARMUP_CHAT: prompt_tokens=%d max_tokens=%d", prompt_tokens, int(sampling.max_tokens),
        )
        await self._service.batcher.submit((prompt,), sampling, detailed=True)
        return {"prompt_tokens": prompt_tokens, "max_tokens": int(sampling.max_tokens)}

    async def stop(self) -> None:
        readiness: _ReadinessState = self.state.hipengine_readiness
        self.state.hipengine_shutdown_requested = True
        clear_ready_file(self._ready_file_path)
        for token in tuple(self.state.hipengine_startup_smoke_tokens):
            token.cancel(FinishDetails(reason="cancelled", cancelled=True))
        shutdown_result = await self._service.lifecycle.shutdown(
            readiness=readiness,
            generation_batcher=self._service.batcher,
            engine_getter=lambda: getattr(self.state, "hipengine_llm", None),
            close_runner=run_in_threadpool,
        )
        startup_tasks = tuple(self.state.hipengine_startup_tasks)
        if startup_tasks:
            _done, pending = await asyncio.wait(startup_tasks, timeout=1.0)
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
        self.state.hipengine_shutdown = shutdown_result
        self._service.lifecycle.mark_stopped(readiness)
