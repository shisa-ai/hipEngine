"""The loaded model's prepared context: its size, and preparing it when needed."""

from __future__ import annotations

import asyncio
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

from hipengine import ResidentPreparationError, SamplingParams
from hipengine.runtime.memory_admission import MemoryAdmissionRefused
from hipengine.server.config import ServerConfig, _LOGGER
from hipengine.server.error_payloads import _resident_prepare_guidance
from hipengine.server.schemas import ChatCompletionRequest, CompletionRequest
from hipengine.server.startup import (
    _device_memory_snapshot,
    _log_effective_mtp_config,
    _log_kv_capacity_summary,
    _prepared_context_tokens,
    _show_model_load_progress,
)


class ResidentContext:
    """Resolve the context length and prepare the engine for it."""

    def __init__(self, config: ServerConfig, state: Any) -> None:
        self.config = config
        self.state = state
        self._mtp_state_logged = False

    def log_effective_mtp_once(self, engine: Any) -> None:
        """Emit the resolved MTP state once, the first time an engine resolves.

        Exactly one line states the effective state per process: whichever call
        first sees a prepared generator emits it, and later calls stay silent so
        a request never repeats what the model load already reported.
        """

        if not self._mtp_state_logged and _log_effective_mtp_config(self.config, engine=engine):
            self._mtp_state_logged = True

    def configured_max_tokens(self) -> int | None:
        if self.config.max_context_tokens is None:
            return None
        return max(1, int(self.config.max_context_tokens))

    def effective_max_tokens(self, engine: Any) -> int | None:
        configured = self.configured_max_tokens()
        if configured is not None:
            return configured
        cached = getattr(self.state, "hipengine_effective_max_context_tokens", None)
        if cached is not None:
            return max(1, int(cached))
        prepared = _prepared_context_tokens(engine)
        if prepared is not None:
            self.state.hipengine_effective_max_context_tokens = prepared
            return prepared
        return None

    def preparation_sampling(self, request: CompletionRequest | ChatCompletionRequest | None = None) -> SamplingParams:
        return SamplingParams(
            max_tokens=1,
            temperature=0.0,
            top_p=1.0,
            ignore_eos=True,
            kv_storage=(request.kv_storage if request is not None and request.kv_storage else self.config.kv_storage),
            kv_scale_dtype=(
                request.kv_scale_dtype if request is not None and request.kv_scale_dtype else self.config.kv_scale_dtype
            ),
            kv_scale_granularity=(
                request.kv_scale_granularity
                if request is not None and request.kv_scale_granularity
                else self.config.kv_scale_granularity
            ),
        )

    async def ensure(
        self,
        engine: Any,
        sampling: SamplingParams,
        *,
        phase: str,
    ) -> int | None:
        requested_context = self.configured_max_tokens()
        prepared = _prepared_context_tokens(engine)
        if prepared is not None and (requested_context is None or prepared >= requested_context):
            self.state.hipengine_effective_max_context_tokens = prepared
            self.log_effective_mtp_once(engine)
            return self.effective_max_tokens(engine)
        preparer = getattr(engine, "prepare", None)
        if not callable(preparer):
            return self.effective_max_tokens(engine)
        prepare_started = time.perf_counter()
        prepare_memory_start = _device_memory_snapshot()
        model_size = None
        try:
            model_size = Path(self.config.model).stat().st_size
        except OSError:
            pass
        prepare_task: asyncio.Task | None = None
        previous_sigint = None
        try:
            prepare_task = asyncio.create_task(
                asyncio.to_thread(
                    preparer,
                    max_sequence_length=requested_context,
                    sampling_params=sampling,
                )
            )
            if threading.current_thread() is threading.main_thread():
                loop = asyncio.get_running_loop()
                previous_sigint = signal.getsignal(signal.SIGINT)

                def interrupt_startup(signum, frame) -> None:
                    del frame
                    loop.call_soon_threadsafe(prepare_task.cancel)
                    if callable(previous_sigint):
                        previous_sigint(signum, None)

                signal.signal(signal.SIGINT, interrupt_startup)
            while not prepare_task.done():
                try:
                    await asyncio.wait_for(asyncio.shield(prepare_task), timeout=10.0)
                except asyncio.TimeoutError:
                    live_memory = _device_memory_snapshot()
                    _show_model_load_progress(
                        self.config.model,
                        model_size=model_size,
                        start_memory=prepare_memory_start,
                        live_memory=live_memory,
                        interactive=sys.stderr.isatty() and "NO_COLOR" not in os.environ,
                    )
            prepared_result = await prepare_task
        except asyncio.CancelledError:
            if prepare_task is not None and not prepare_task.done():
                prepare_task.cancel()
            _LOGGER.warning(
                "MODEL_LOAD: startup cancelled during %s after %.1fs",
                phase,
                time.perf_counter() - prepare_started,
            )
            raise
        except MemoryAdmissionRefused:
            # A priced overload refusal is a capacity answer with its own error
            # code, not an operator misconfiguration: it is raised before any
            # allocation, and the same request fits once consumers shrink.
            raise
        except MemoryError as exc:
            guidance = (
                "Try a lower --max-context-tokens or --kv-storage int8_per_token_head."
            )
            _LOGGER.error(
                "hipEngine %s failed to allocate resident KV cache: %s. %s",
                phase,
                exc,
                guidance,
            )
            raise ResidentPreparationError(str(exc)) from exc
        except ResidentPreparationError as exc:
            _LOGGER.error(
                "hipEngine %s failed to prepare resident session/KV cache: %s. %s",
                phase,
                exc,
                _resident_prepare_guidance(exc.__cause__ or exc),
            )
            raise
        except Exception as exc:
            # Log the remedy the operator would need, but do not relabel the
            # fault. A closed service, an admission refusal, or an unexpected
            # server fault each has its own public error code, and wrapping
            # them all as a resident-preparation refusal hides that code from
            # the client. Only a refusal the prepare layer raises as
            # ``ResidentPreparationError`` is a resident-preparation failure.
            _LOGGER.error(
                "hipEngine %s failed to prepare resident session/KV cache: %s. %s",
                phase,
                exc,
                _resident_prepare_guidance(exc),
            )
            raise
        finally:
            if previous_sigint is not None:
                signal.signal(signal.SIGINT, previous_sigint)
            if prepare_memory_start is not None and sys.stderr.isatty():
                print(file=sys.stderr)
        if prepared_result is not None:
            self.state.hipengine_effective_max_context_tokens = max(1, int(prepared_result))
        else:
            prepared = _prepared_context_tokens(engine)
            if prepared is not None:
                self.state.hipengine_effective_max_context_tokens = prepared
        effective = self.effective_max_tokens(engine)
        _LOGGER.info(
            "LOAD_TIMING: phase=%s resident_prepare_s=%.3f max_context_tokens=%s",
            phase,
            time.perf_counter() - prepare_started,
            "unknown" if effective is None else str(effective),
        )
        # Reports the resolved context, the KV policy, and the capacity headroom
        # on the logger the server already configures, so an automatic context
        # selection is visible without extra flags.
        _log_kv_capacity_summary(engine)
        # The generator is prepared by now, so the MTP route is resolvable: this
        # is where eager startup and the first lazy request report it.
        self.log_effective_mtp_once(engine)
        return effective
