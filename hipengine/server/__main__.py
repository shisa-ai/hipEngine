"""Command-line entry point for the hipEngine OpenAI-compatible server."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import signal
import socket
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from types import FrameType

import uvicorn

from hipengine.execution_profiles import EXECUTION_PROFILE_ENV, ExecutionProfile
from hipengine.kvcache import (
    PREFIX_CACHE_CHOICES,
    PREFIX_CACHE_DEFAULT,
)
from hipengine.kvcache.dms_config import DMSConfig
from hipengine.server.api import create_app
from hipengine.server.batcher import _GenerationBatcher
from hipengine.server.config import ServerConfig
from hipengine.server.http_server import HTTPServer
from hipengine.server.log_style import COLOR_MODES, build_log_config
from hipengine.server.ready_file import clear_ready_file
from hipengine.speculative.candidate_budget import resolve_explicit_candidate_budget_env

_LOGGER = logging.getLogger("uvicorn.error")  # The server's own log.


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be >= 1")
    return parsed


def _nonnegative_float(value: str) -> float:
    parsed = float(value)
    if parsed < 0.0:
        raise argparse.ArgumentTypeError("value must be >= 0")
    return parsed


def _env_positive_int(name: str) -> int | None:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return None
    return _positive_int(raw)


def _candidate_budget_env() -> int | None:
    """Read the shared candidate-depth setting and its deprecated alias."""

    try:
        return resolve_explicit_candidate_budget_env()
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be >= 0")
    return parsed


def _env_optional_nonnegative_int(name: str) -> int | None:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return None
    return _nonnegative_int(raw)


def _chat_default_max_tokens(value: str) -> int | None:
    if value.strip().lower() in {"auto", "remaining", "context"}:
        return None
    return _positive_int(value)


def _env_chat_default_max_tokens(name: str, default: str = "4096") -> int | None:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        raw = default
    return _chat_default_max_tokens(raw)


def _env_nonnegative_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return float(default)
    return _nonnegative_float(raw)


def _env_optional_nonnegative_float(name: str) -> float | None:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return None
    return _nonnegative_float(raw)


def _env_speculative_mtp_serving(name: str, default: str = "auto") -> str:
    raw = os.environ.get(name)
    mode = default if raw is None or raw == "" else raw
    return mode.strip().lower().replace("-", "_")


def _env_speculative_mtp_thinking(name: str, default: str = "auto") -> str:
    raw = os.environ.get(name)
    mode = default if raw is None or raw == "" else raw
    return mode.strip().lower().replace("-", "_")


class _CandidateBudgetParser(argparse.ArgumentParser):
    """Resolve the candidate-depth env only when the flag was omitted.

    ``argparse`` evaluates an argument's ``default`` while building the parser,
    before it knows whether the flag was supplied.  Resolving the environment
    there makes an explicit CLI value unable to override an unusable env.  Do
    it after parsing instead, but keep ``build_parser().parse_args(...)``
    behavior for callers that rely on the environment as the omitted default.
    """

    def parse_known_args(
        self,
        args: Sequence[str] | None = None,
        namespace: argparse.Namespace | None = None,
    ) -> tuple[argparse.Namespace, list[str]]:
        parsed, extras = super().parse_known_args(args, namespace)
        if parsed.speculative_candidate_budget is None:
            try:
                parsed.speculative_candidate_budget = _candidate_budget_env()
            except argparse.ArgumentTypeError as exc:
                self.error(str(exc))
        return parsed, extras


def build_parser() -> argparse.ArgumentParser:
    parser = _CandidateBudgetParser(
        description="Run the hipEngine OpenAI-compatible server"
    )
    parser.add_argument("--model", required=True, help="Path or model id served by hipEngine")
    parser.add_argument(
        "--backend",
        default="auto",
        help=(
            "Kernel backend key (default: auto-detect gfx1100/gfx1151; "
            "use HIPENGINE_BACKEND or this flag to force)"
        ),
    )
    parser.add_argument(
        "--quant",
        default="auto",
        help="Quantization key (default: model plugin selection)",
    )
    parser.add_argument(
        "--execution-profile",
        choices=tuple(profile.value for profile in ExecutionProfile),
        default=os.environ.get(EXECUTION_PROFILE_ENV),
        help=(
            "Execution profile; omitted selects production for models with a "
            f"certified plan and the migration path otherwise (env {EXECUTION_PROFILE_ENV})"
        ),
    )
    parser.add_argument(
        "--ar-packed-decode",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Select packed AR decode explicitly; disable both packed and stream decode for serial comparison",
    )
    parser.add_argument(
        "--ar-stream-decode",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Select AR stream decode explicitly; disable both stream and packed decode for serial comparison",
    )
    parser.add_argument("--served-model-name", help="Public model id exposed by /v1/models")
    parser.add_argument(
        "--api-key",
        default=os.environ.get("HIPENGINE_API_KEY"),
        help="Optional bearer token; defaults to HIPENGINE_API_KEY",
    )
    parser.add_argument(
        "--ready-file",
        default=os.environ.get("HIPENGINE_READY_FILE") or None,
        help=(
            "Atomically create this path once the server is ready and remove it "
            "on shutdown (env HIPENGINE_READY_FILE; default: disabled)"
        ),
    )
    parser.add_argument(
        "--eager-load",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("HIPENGINE_EAGER_LOAD", True),
        help="Warm the model/session during server startup (default: true)",
    )
    parser.add_argument(
        "--eager-load-prompt",
        default=os.environ.get("HIPENGINE_EAGER_LOAD_PROMPT", "one two three four"),
        help="Prompt used for startup warmup",
    )
    parser.add_argument(
        "--eager-load-max-tokens",
        type=_positive_int,
        default=int(os.environ.get("HIPENGINE_EAGER_LOAD_MAX_TOKENS", "1")),
        help="Generated tokens used for startup warmup (default: 1)",
    )
    parser.add_argument(
        "--max-context-tokens",
        type=_positive_int,
        default=_env_positive_int("HIPENGINE_MAX_CONTEXT_TOKENS"),
        help=(
            "Resident session/KV context tokens preallocated at startup "
            "(default: auto = min(model max context, estimated allocatable KV context))"
        ),
    )
    parser.add_argument(
        "--startup-chat-smoke",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("HIPENGINE_STARTUP_CHAT_SMOKE", True),
        help=(
            "Run bounded production-shaped chat requests during eager startup, "
            "including one on the speculative MTP route when it is enabled "
            "(env HIPENGINE_STARTUP_CHAT_SMOKE; default: true)"
        ),
    )
    parser.add_argument(
        "--startup-scratch-probe",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("HIPENGINE_STARTUP_SCRATCH_PROBE", True),
        help=(
            "Ask the backend to allocate max-context request scratch during eager startup "
            "without decoding to the output limit (env HIPENGINE_STARTUP_SCRATCH_PROBE; default: true)"
        ),
    )
    parser.add_argument(
        "--startup-min-free-mib",
        type=_nonnegative_int,
        default=_env_optional_nonnegative_int("HIPENGINE_STARTUP_MIN_FREE_MIB"),
        help=(
            "Optional minimum free GPU memory after startup warmup/probes; below this, startup fails "
            "(env HIPENGINE_STARTUP_MIN_FREE_MIB; default: disabled)"
        ),
    )
    parser.add_argument(
        "--chat-default-max-tokens",
        type=_chat_default_max_tokens,
        default=_env_chat_default_max_tokens("HIPENGINE_CHAT_DEFAULT_MAX_TOKENS"),
        metavar="N|auto",
        help=(
            "Default max_tokens for chat requests that omit it; use 'auto' for remaining context "
            "(env HIPENGINE_CHAT_DEFAULT_MAX_TOKENS; default: 4096)"
        ),
    )
    parser.add_argument("--dms-metadata", help="External DMS sidecar metadata for single-request compact BF16 KV")
    parser.add_argument("--dms-prefill-mode", choices=("dense_pool", "layer_outer"), default="dense_pool")
    parser.add_argument(
        "--kv-storage",
        default=os.environ.get("HIPENGINE_KV_STORAGE", "auto"),
        help=(
            "Server-wide KV storage: auto, bf16, or int8_per_token_head "
            "(default: auto, which is BF16 for dense KV and the model's own "
            "format where it has one, such as Hy4's FP32 latent KV). With --dms-metadata-path, selects the compact DMS "
            "codec; otherwise selects dense KV storage. BF16 uses higher-precision "
            "payloads. INT8 uses per-token/head scales; requested and effective "
            "storage are reported in diagnostics."
        ),
    )
    parser.add_argument(
        "--dms-metadata-path",
        help="DMS sidecar for singleton compact BF16/INT8 KV, DMS-owned prefix caching, and compatible MTP providers; do not combine with --dms-metadata",
    )
    parser.add_argument(
        "--kv-scale-dtype",
        default=os.environ.get("HIPENGINE_KV_SCALE_DTYPE", "fp32"),
        help=(
            "INT8 KV scale dtype: fp16 or fp32 (default: fp32). "
            "The selected implementation resolves the effective dtype; compact "
            "DMS INT8 uses fp32 scales."
        ),
    )
    parser.add_argument(
        "--kv-scale-granularity",
        default=os.environ.get("HIPENGINE_KV_SCALE_GRANULARITY", "per_token_head"),
        help="INT8 KV scale granularity (default: per_token_head)",
    )
    parser.add_argument(
        "--generation-batch-window-ms",
        type=_nonnegative_float,
        default=_env_nonnegative_float("HIPENGINE_GENERATION_BATCH_WINDOW_MS", 0.0),
        help="Milliseconds to opt into cold-path coalescing for compatible requests (default: 0 = off)",
    )
    parser.add_argument(
        "--stream-queue-max-chunks",
        type=_positive_int,
        default=int(os.environ.get("HIPENGINE_STREAM_QUEUE_MAX_CHUNKS", "16")),
        help=(
            "Maximum buffered token chunks per streaming HTTP request "
            "(env HIPENGINE_STREAM_QUEUE_MAX_CHUNKS; default: 16)"
        ),
    )
    parser.add_argument(
        "--shutdown-grace-seconds",
        type=_nonnegative_float,
        default=_env_nonnegative_float("HIPENGINE_SHUTDOWN_GRACE_SECONDS", 5.0),
        help=(
            "Seconds to drain generation before cooperative forced cancellation "
            "(env HIPENGINE_SHUTDOWN_GRACE_SECONDS; default: 5.0)"
        ),
    )
    parser.add_argument(
        "--max-queued-requests",
        type=_positive_int,
        default=_env_positive_int("HIPENGINE_MAX_QUEUED_REQUESTS"),
        help=(
            "Optional OpenAI server generation queue cap before 429 engine_busy "
            "(env HIPENGINE_MAX_QUEUED_REQUESTS; default: unlimited)"
        ),
    )
    parser.add_argument(
        "--max-active-requests",
        type=_positive_int,
        default=_env_positive_int("HIPENGINE_MAX_ACTIVE_REQUESTS"),
        help=(
            "Optional active backend request cap for one generation batch "
            "(env HIPENGINE_MAX_ACTIVE_REQUESTS; default: unlimited)"
        ),
    )
    parser.add_argument(
        "--max-chat-sessions",
        type=_positive_int,
        default=_env_positive_int("HIPENGINE_MAX_CHAT_SESSIONS"),
        help=(
            "Optional app-local chat session cap before 429 engine_busy "
            "(env HIPENGINE_MAX_CHAT_SESSIONS; default: unlimited)"
        ),
    )
    parser.add_argument(
        "--request-timeout-ms",
        type=_nonnegative_float,
        default=_env_optional_nonnegative_float("HIPENGINE_REQUEST_TIMEOUT_MS"),
        help="Default request deadline in milliseconds; omitted disables the default (env HIPENGINE_REQUEST_TIMEOUT_MS)",
    )
    parser.add_argument(
        "--speculative-mtp-serving",
        choices=("off", "opt_in", "auto", "enabled"),
        default=_env_speculative_mtp_serving("HIPENGINE_SPECULATIVE_MTP_SERVING"),
        help=(
            "GGUF MTP serving policy: off, opt_in via request speculative_mtp=true, "
            "auto with exact-AR fallback until an exact/default MTP route is admitted, "
            "or enabled to route compatible requests through exact dense MTP by default "
            "(env HIPENGINE_SPECULATIVE_MTP_SERVING; default: auto)"
        ),
    )
    parser.add_argument(
        "--speculative-mtp-thinking",
        choices=("auto", "hint", "hard"),
        default=_env_speculative_mtp_thinking("HIPENGINE_SPECULATIVE_MTP_THINKING"),
        help=(
            "MTP thinking policy: hint keeps the thinking hints in the prompt but "
            "relaxes host-sampler thinking-budget enforcement so thinking requests "
            "can use the exact raw-argmax MTP route; hard keeps full enforcement, "
            "served on MTP where the route can apply the budget and on AR otherwise; "
            "auto is hard where the loaded MTP provider verifies the budget itself "
            "and hint elsewhere. A request that names its own thinking limit "
            "is held to it unless it also asks for hint "
            "(env HIPENGINE_SPECULATIVE_MTP_THINKING; default: auto)"
        ),
    )
    parser.add_argument(
        "--speculative-provider",
        default=os.environ.get("HIPENGINE_SPECULATIVE_PROVIDER"),
        help=(
            "Generic speculative provider key; requires --draft-model. The "
            "provider decides whether requests that do not name it use it "
            "(env HIPENGINE_SPECULATIVE_PROVIDER)"
        ),
    )
    parser.add_argument(
        "--draft-model",
        default=os.environ.get("HIPENGINE_DRAFT_MODEL"),
        help=(
            "Draft-model or MTP-head path. With --speculative-provider it pins "
            "that provider's draft; alone, the model plugin's declared MTP "
            "provider loads it. A model whose plugin finds its MTP head beside "
            "the target needs neither flag (env HIPENGINE_DRAFT_MODEL)"
        ),
    )
    parser.add_argument(
        "--vision-model",
        default=os.environ.get("HIPENGINE_VISION_MODEL"),
        help=(
            "Optional Qwen4Exp mmproj GGUF for bounded HTTP multimodal input "
            "(env HIPENGINE_VISION_MODEL)"
        ),
    )
    parser.add_argument(
        "--vae-model",
        default=os.environ.get("HIPENGINE_YUE2_VAE_DIR"),
        help=(
            "Companion decoder checkpoint for a model that needs one (YuE2 "
            "decodes with m-a-p/YuE2-Vae; env HIPENGINE_YUE2_VAE_DIR)"
        ),
    )
    parser.add_argument(
        "--vision-max-pixels",
        type=_positive_int,
        default=(
            None
            if os.environ.get("HIPENGINE_VISION_MAX_PIXELS") is None
            else _positive_int(os.environ["HIPENGINE_VISION_MAX_PIXELS"])
        ),
        help=(
            "Decoded-pixel bound for HTTP vision input; default takes the "
            "engine's declared vision_max_pixels, or 1 MP for the Qwen4Exp "
            "scope (env HIPENGINE_VISION_MAX_PIXELS)"
        ),
    )
    parser.add_argument(
        "--vision-max-image-bytes",
        type=_positive_int,
        default=(
            None
            if os.environ.get("HIPENGINE_VISION_MAX_IMAGE_BYTES") is None
            else _positive_int(os.environ["HIPENGINE_VISION_MAX_IMAGE_BYTES"])
        ),
        help=(
            "Compressed base64 PNG payload bound for HTTP vision input; "
            "default scales with the pixel bound "
            "(env HIPENGINE_VISION_MAX_IMAGE_BYTES)"
        ),
    )
    parser.add_argument(
        "--mtp-hot-vocab",
        default=None,
        help=(
            "GGUF MTP proposal vocabulary: auto for the packaged map, off for "
            "the full head, or a JSON map path. Omission uses the profile default."
        ),
    )
    parser.add_argument(
        "--speculative-candidate-budget",
        type=_positive_int,
        default=None,
        help=(
            "Candidate depth for the speculative owner. When omitted, use "
            "the environment setting or resolve from the loaded model's "
            "serving evidence (env HIPENGINE_SPECULATIVE_CANDIDATE_BUDGET). "
            "An explicit value bypasses those settings."
        ),
    )
    parser.add_argument(
        "--metrics",
        choices=("off", "prometheus"),
        default=os.environ.get("HIPENGINE_METRICS", "off"),
        help="Metrics endpoint mode (env HIPENGINE_METRICS; default: off)",
    )
    # HTTP uses the engine loop's radix default. HIPENGINE_PREFIX_CACHE is an
    # explicit override; request-level capability decisions remain in the owner.
    parser.add_argument(
        "--prefix-cache",
        choices=PREFIX_CACHE_CHOICES,
        default=os.environ.get("HIPENGINE_PREFIX_CACHE"),
        help=(
            f"Prefix-cache mode (env HIPENGINE_PREFIX_CACHE; default: "
            f"{PREFIX_CACHE_DEFAULT}): a prompt that begins like an earlier one reads only the rest"
        ),
    )
    parser.add_argument(
        "--info",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("HIPENGINE_INFO", False),
        help=(
            "Log one per-request summary at completion: tokens in/out, prefill and "
            "decode rates, time to first token, wall time, and KV memory "
            "(env HIPENGINE_INFO; default: false)"
        ),
    )
    parser.add_argument(
        "--debug",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("HIPENGINE_DEBUG", False),
        help="Log full HTTP request/response payloads and extra server diagnostics (default: false)",
    )
    parser.add_argument(
        "--replay-dir",
        default=os.environ.get("HIPENGINE_REPLAY_DIR"),
        help=(
            "Opt-in directory for failed-request replay artifacts "
            "(env HIPENGINE_REPLAY_DIR; default: disabled)"
        ),
    )
    parser.add_argument(
        "--replay-redaction",
        choices=("hash", "none"),
        default=os.environ.get("HIPENGINE_REPLAY_REDACTION", "hash"),
        help=(
            "Replay artifact string redaction mode "
            "(env HIPENGINE_REPLAY_REDACTION; default: hash)"
        ),
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8000, help="Bind port")
    # Set by the router (hipengine/router/worker.py), which owns this process.
    parser.add_argument("--uds", help=argparse.SUPPRESS)
    parser.add_argument("--supervisor-status", help=argparse.SUPPRESS)
    parser.add_argument("--log-level", default="info", help="uvicorn log level")
    parser.add_argument(
        "--log-color",
        choices=COLOR_MODES,
        default=os.environ.get("HIPENGINE_LOG_COLOR", "auto"),
        help=(
            "ANSI color for server logs: auto styles a TTY only (honoring NO_COLOR "
            "and FORCE_COLOR), always styles redirected output such as a tee'd "
            "pane, never disables styling "
            "(env HIPENGINE_LOG_COLOR; default: auto)"
        ),
    )
    return parser


def _exit_with_supervisor(grace_seconds: float) -> None:
    """Stop this process once its supervisor is gone, however that happened.

    The supervisor holds the other end of stdin and never writes to it, so end of
    file means it exited. A worker that outlived it would keep its GPU memory
    with nothing left to serve or stop it.
    """

    def watch() -> None:
        while os.read(0, 4096):
            pass
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(grace_seconds + 10.0)
        os._exit(1)

    threading.Thread(target=watch, name="supervisor-watch", daemon=True).start()


# How long a cancelled request may take to close its connection.
_CANCELLED_SECONDS = 5.0


class _ModelServer(HTTPServer):
    """Serves one loaded model."""

    def __init__(
        self,
        config: uvicorn.Config,
        ready_file: Path | None,
        *,
        batcher: _GenerationBatcher,
        grace_seconds: float,
    ) -> None:
        super().__init__(config, ready_file)
        self._batcher = batcher
        self._grace_seconds = grace_seconds

    def handle_exit(self, sig: int, frame: FrameType | None) -> None:
        if not self.started:
            # It serves nothing yet, so there is nothing to finish, and a model
            # load cannot be interrupted any other way.
            self.die(sig)
        super().handle_exit(sig, frame)

    async def shutdown(self, sockets: list[socket.socket] | None = None) -> None:
        # uvicorn tells the application to stop only once every connection has closed,
        # and a stream keeps its connection open until it ends.
        ending = asyncio.create_task(self._end_requests())
        try:
            await super().shutdown(sockets=sockets)
        finally:
            ending.cancel()

    async def _end_requests(self) -> None:
        deadline = time.monotonic() + self._grace_seconds
        while not self.hurried and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        await self._batcher.shutdown(grace_seconds=0)
        await asyncio.sleep(_CANCELLED_SECONDS)
        if self.server_state.connections:
            # The client stopped reading, or the request is still loading the model,
            # which cannot be interrupted. Closing a model that loads is not safe.
            _LOGGER.warning("Requests did not end after they were cancelled; exiting anyway")
            self.die(signal.SIGTERM)


def _report_failure(path: str, failure: BaseException) -> None:
    """Tell the supervisor why this worker never started serving."""

    message = str(failure) or type(failure).__name__
    payload = {"message": message, "guidance": getattr(failure, "guidance", None)}
    Path(path).write_text(json.dumps(payload), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.supervisor_status is None:
        try:
            return _run(args)
        except KeyboardInterrupt:  # Ctrl-C before the server handles it.
            return 130
    _exit_with_supervisor(args.shutdown_grace_seconds)
    try:
        return _run(args)
    except Exception as exc:
        _report_failure(args.supervisor_status, exc)
        raise


def _run(args: argparse.Namespace) -> int:
    config = ServerConfig(
        model=args.model,
        backend=args.backend,
        quant=args.quant,
        execution_profile=args.execution_profile,
        ar_packed_decode=args.ar_packed_decode,
        ar_stream_decode=args.ar_stream_decode,
        served_model_name=args.served_model_name,
        api_key=args.api_key,
        ready_file=args.ready_file,
        eager_load=args.eager_load,
        eager_load_prompt=args.eager_load_prompt,
        eager_load_max_tokens=args.eager_load_max_tokens,
        startup_chat_smoke=args.startup_chat_smoke,
        startup_scratch_probe=args.startup_scratch_probe,
        startup_min_free_mib=args.startup_min_free_mib,
        max_context_tokens=args.max_context_tokens,
        chat_default_max_tokens=args.chat_default_max_tokens,
        dms=(DMSConfig(
            args.dms_metadata, prefill_mode=args.dms_prefill_mode
        ) if args.dms_metadata else None),
        kv_storage=args.kv_storage,
        dms_metadata_path=args.dms_metadata_path,
        kv_scale_dtype=args.kv_scale_dtype,
        kv_scale_granularity=args.kv_scale_granularity,
        generation_batch_window_ms=args.generation_batch_window_ms,
        stream_queue_max_chunks=args.stream_queue_max_chunks,
        shutdown_grace_seconds=args.shutdown_grace_seconds,
        request_timeout_ms=args.request_timeout_ms,
        metrics=args.metrics,
        prefix_cache=args.prefix_cache,
        info=args.info,
        debug=args.debug,
        replay_dir=args.replay_dir,
        replay_redaction=args.replay_redaction,
        max_queued_requests=args.max_queued_requests,
        max_active_requests=args.max_active_requests,
        max_chat_sessions=args.max_chat_sessions,
        speculative_mtp_serving=args.speculative_mtp_serving,
        speculative_mtp_thinking=args.speculative_mtp_thinking,
        speculative_provider=args.speculative_provider,
        draft_model=args.draft_model,
        speculative_candidate_budget=args.speculative_candidate_budget,
        mtp_hot_vocab=args.mtp_hot_vocab,
        vision_model=args.vision_model,
        vae_model=args.vae_model,
        vision_max_pixels=args.vision_max_pixels,
        vision_max_image_bytes=args.vision_max_image_bytes,
    )
    ready_file_path = None if not config.ready_file else Path(config.ready_file).expanduser()
    clear_ready_file(ready_file_path)
    app = create_app(config, manage_ready_file=False)
    server_config = uvicorn.Config(
        app,
        host=args.host,
        port=args.port,
        uds=args.uds,
        # Only the router can reach the socket, and it names the real client.
        forwarded_allow_ips=None if args.uds is None else "*",
        log_level=args.log_level,
        log_config=build_log_config(mode=args.log_color),
    )
    server = _ModelServer(
        server_config,
        ready_file_path,
        batcher=app.state.hipengine_generation_batcher,
        grace_seconds=config.shutdown_grace_seconds,
    )
    try:
        server.run()
    finally:
        clear_ready_file(ready_file_path)
        failure = getattr(app.state, "hipengine_startup_failure", None)
        if args.supervisor_status is not None and failure is not None:
            _report_failure(args.supervisor_status, failure)
    if not server.started:
        raise SystemExit(3)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
