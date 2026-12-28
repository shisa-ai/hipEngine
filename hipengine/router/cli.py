"""The commands that run a router and change what it serves."""

from __future__ import annotations

import argparse
import asyncio
import errno
import json
import math
import os
import socket
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import FrameType
from typing import Any

import uvicorn

from hipengine.router.app import RouterApp
from hipengine.router.control import ControlServer, NoRouter, RouterDirectory, request
from hipengine.router.gpus import usable_gpus
from hipengine.router.pool import ModelPool
from hipengine.router.spec import (
    ModelSpec,
    add_model_options,
    load_config,
    model_spec,
    reject_router_options,
)
from hipengine.server.log_style import COLOR_MODES, build_log_config
from hipengine.server.ready_file import clear_ready_file, publish_ready_file


def _positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be > 0")
    return parsed


def _serve_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hipengine serve",
        add_help=False,
        usage="hipengine serve [--model MODEL [model options] | --config FILE] [router options]",
        description=(
            "Run the OpenAI-compatible server. Without a model it starts empty; "
            "`hipengine add` lists more models while it runs."
        ),
    )
    parser.add_argument("-h", "--help", action="store_true", help="Show this help and exit")
    parser.add_argument("--config", metavar="FILE", help="TOML file with one [[models]] table per model")
    add_model_options(parser)
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8000, help="Bind port")
    parser.add_argument(
        "--api-key", default=os.environ.get("HIPENGINE_API_KEY"),
        help="Optional bearer token; defaults to HIPENGINE_API_KEY",
    )
    parser.add_argument(
        "--ready-file", default=os.environ.get("HIPENGINE_READY_FILE") or None,
        help="Create this path once the server is ready and remove it on shutdown "
        "(env HIPENGINE_READY_FILE)",
    )
    parser.add_argument(
        "--idle-unload-seconds", type=_positive_float, metavar="S",
        help="Unload an unpinned model after this long without a request (default: never)",
    )
    parser.add_argument("--log-level", default="info", help="uvicorn log level")
    parser.add_argument(
        "--log-color", choices=COLOR_MODES, default=os.environ.get("HIPENGINE_LOG_COLOR", "auto"),
        help="ANSI color for server logs (env HIPENGINE_LOG_COLOR; default: auto)",
    )
    return parser


def _print_help(parser: argparse.ArgumentParser) -> None:
    from hipengine.server.__main__ import build_parser

    parser.print_help()
    # The worker owns the model options; leave out the ones the router takes over.
    taken = {option for action in parser._actions for option in action.option_strings}
    formatter = argparse.HelpFormatter(prog=parser.prog)
    formatter.start_section("model options")
    formatter.add_arguments(
        action for action in build_parser()._actions if not taken & set(action.option_strings)
    )
    formatter.end_section()
    print("\n" + formatter.format_help(), end="")


def _bind(host: str, port: int) -> socket.socket:
    """Reserve the address before a long model load, without accepting yet.

    Two sockets that both allow reuse can bind one address until one of them
    listens, so the reservation must not allow it. Only what an earlier server
    left behind (connections in TIME_WAIT) makes reuse necessary.
    """

    family, kind, proto, _, address = socket.getaddrinfo(
        host, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE
    )[0]
    bound = socket.socket(family, kind, proto)
    try:
        try:
            bound.bind(address)
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
            bound.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            bound.bind(address)
    except OSError:
        bound.close()
        raise
    return bound


class _RouterServer(uvicorn.Server):
    def __init__(self, config: uvicorn.Config, pool: ModelPool, ready_file: Path | None) -> None:
        super().__init__(config)
        self._pool = pool
        self._ready_file = ready_file
        self._loop = asyncio.get_running_loop()

    def handle_exit(self, sig: int, frame: FrameType | None) -> None:
        super().handle_exit(sig, frame)
        # Requests that wait for a load would otherwise hold up the shutdown.
        self._loop.call_soon_threadsafe(self._begin_close)

    def _begin_close(self) -> None:
        grace = self._pool.begin_close()
        # Only for a client that stopped reading; others end with their request.
        self.config.timeout_graceful_shutdown = math.ceil(grace) + 5

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        await super().startup(sockets=sockets)
        for listening in sockets or ():
            # Lets the next server take the port right after this one.
            listening.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if self.started and not self.should_exit:
            publish_ready_file(self._ready_file)

    async def shutdown(self, sockets: list[socket.socket] | None = None) -> None:
        try:
            await super().shutdown(sockets=sockets)
        finally:
            clear_ready_file(self._ready_file)


def serve(argv: Sequence[str]) -> int:
    parser = _serve_parser()
    args, worker_argv = parser.parse_known_args(list(argv))
    if args.help:
        _print_help(parser)
        return 0
    specs: list[ModelSpec] = []
    if args.config is not None:
        if worker_argv or args.gpu is not None or args.pin or args.served_model_name:
            parser.error("--config names the models and their options; pass no model options with it")
        try:
            specs = load_config(args.config)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    elif worker_argv:
        specs = [model_spec(
            worker_argv, name=args.served_model_name, gpu=args.gpu, pinned=args.pin,
            prog=parser.prog,
        )]
    elif args.gpu is not None or args.pin or args.served_model_name:
        parser.error("--gpu, --pin and --served-model-name need a --model")
    try:
        bound = _bind(args.host, args.port)
    except OSError as exc:
        print(f"hipengine serve: cannot listen on {args.host}:{args.port}: {exc}", file=sys.stderr)
        return 1
    port = bound.getsockname()[1]
    try:
        directory = RouterDirectory(port)
    except RuntimeError as exc:
        bound.close()
        print(f"hipengine serve: {exc}", file=sys.stderr)
        return 1
    ready_file = None if not args.ready_file else Path(args.ready_file).expanduser()
    clear_ready_file(ready_file)
    try:
        asyncio.run(_serve(args, specs, bound, port, directory, ready_file))
    except KeyboardInterrupt:
        pass  # Ctrl-C is how to stop it; uvicorn repeats the signal afterwards.
    finally:
        clear_ready_file(ready_file)
        directory.close()
    return 0


async def _serve(
    args: argparse.Namespace,
    specs: list[ModelSpec],
    bound: socket.socket,
    port: int,
    directory: RouterDirectory,
    ready_file: Path | None,
) -> None:
    pool = ModelPool(
        usable_gpus(),
        directory=directory.path,
        api_key=args.api_key,
        log_args=("--log-level", args.log_level, "--log-color", args.log_color),
        idle_unload_seconds=args.idle_unload_seconds,
    )
    control = ControlServer(pool, directory.control_path)
    app = RouterApp(
        pool, port=port, api_key=args.api_key, specs=specs, on_shutdown=control.close
    )
    config = uvicorn.Config(
        app,
        log_level=args.log_level,
        log_config=build_log_config(mode=args.log_color),
        # Workers log the requests they serve.
        access_log=False,
        lifespan="on",
    )
    await control.start()
    try:
        await _RouterServer(config, pool, ready_file).serve(sockets=[bound])
    finally:
        await pool.close()
        await control.close()


# -- commands to a running router ----------------------------------------------


def manage(command: str, argv: Sequence[str]) -> int:
    payload, port, waiting_for = _management_request(command, list(argv))
    try:
        reply = _request_with_progress(port, payload, waiting_for)
    except NoRouter as exc:
        print(f"hipengine {command}: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(
            f"\nhipengine {command}: stopped waiting; the router goes on (see `hipengine ps`)",
            file=sys.stderr,
        )
        return 130
    if "error" in reply:
        print(f"hipengine {command}: {reply['error']}", file=sys.stderr)
        return 1
    if command == "ps":
        _print_models(reply["models"], as_json=payload["json"])
    else:
        print(_outcome(command, reply))
    return 0


def _management_request(
    command: str, argv: list[str]
) -> tuple[dict[str, Any], int | None, str | None]:
    parser = argparse.ArgumentParser(prog=f"hipengine {command}")
    parser.add_argument("--port", type=int, help="Port of the router (default: the only one running)")
    if command == "add":
        parser.usage = "hipengine add MODEL [--gpu N] [--pin] [--replace] [model options]"
        parser.description = (
            "List a model and load it. Takes the model options of `hipengine serve --help`."
        )
        add_model_options(parser)
        parser.add_argument(
            "--replace", action="store_true",
            help="Unload the model that holds the GPU, once its requests finish",
        )
        args, worker_argv = parser.parse_known_args(argv)
        if worker_argv and not worker_argv[0].startswith("-"):
            worker_argv = ["--model", *worker_argv]
        reject_router_options(parser, worker_argv)
        spec = model_spec(
            worker_argv, name=args.served_model_name, gpu=args.gpu, pinned=args.pin,
            prog=parser.prog,
        )
        payload = {"command": "add", "spec": spec.to_json(), "replace": args.replace}
        return payload, args.port, f"loading {spec.name}" if spec.load else None
    if command == "ps":
        parser.add_argument("--json", action="store_true", help="Print the full state as JSON")
        args = parser.parse_args(argv)
        return {"command": "ps", "json": args.json}, args.port, None
    parser.add_argument("name", help="Listed model name, or a part of it that fits only one")
    if command == "load":
        parser.add_argument(
            "--replace", action="store_true",
            help="Unload the model that holds the GPU even if it is pinned or busy, once its "
            "requests finish",
        )
        args = parser.parse_args(argv)
        payload = {"command": "load", "name": args.name, "replace": args.replace}
        return payload, args.port, f"loading {args.name}"
    if command in ("unload", "remove"):
        parser.add_argument(
            "--force", action="store_true", help="Cancel the model's requests instead of waiting"
        )
        args = parser.parse_args(argv)
        payload = {"command": command, "name": args.name, "force": args.force}
        return payload, args.port, f"unloading {args.name}"
    args = parser.parse_args(argv)
    return {"command": "pin", "name": args.name, "pinned": command == "pin"}, args.port, None


def _request_with_progress(
    port: int | None, payload: Mapping[str, Any], waiting_for: str | None
) -> dict[str, Any]:
    """Show how long a slow command has been running when a person is watching."""

    if waiting_for is None or not sys.stderr.isatty():
        return request(port, payload)
    done = threading.Event()
    started = time.monotonic()

    def show() -> None:
        while not done.wait(0.5):
            print(f"\r{waiting_for}: {time.monotonic() - started:.0f}s", end="", file=sys.stderr)

    thread = threading.Thread(target=show, daemon=True)
    thread.start()
    try:
        return request(port, payload)
    finally:
        done.set()
        thread.join()
        print("\r\033[K", end="", file=sys.stderr, flush=True)


def _outcome(command: str, reply: Mapping[str, Any]) -> str:
    name = reply["name"]
    model = next((model for model in reply["models"] if model["name"] == name), None)
    if command in ("add", "load"):
        if model is None:
            return f"{name} was loaded, and removed by another command"
        if model["state"] != "ready":
            return f"{name} is listed; its first request loads it"
        return f"{name} is ready on GPU {model['gpu']}"
    return {
        "unload": f"{name} is unloaded; a request loads it again",
        "remove": f"{name} is removed",
        "pin": f"{name} is pinned",
        "unpin": f"{name} is no longer pinned",
    }[command]


def _print_models(models: Sequence[Mapping[str, Any]], *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(models, indent=2))
        return
    if not models:
        print("no models; list one with `hipengine add MODEL`")
        return
    rows = [("MODEL", "GPU", "STATE", "VRAM", "REQUESTS")]
    for model in models:
        vram = model["vram_bytes"]
        rows.append((
            model["name"] + (" (pinned)" if model["pinned"] else ""),
            "-" if model["gpu"] is None else str(model["gpu"]),
            model["state"],
            "-" if vram is None else f"{vram / 1024**3:.1f} GiB",
            str(model["active_requests"] + model["waiting_requests"]),
        ))
    widths = [max(len(row[column]) for row in rows) for column in range(len(rows[0]))]
    for row in rows:
        print("  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip())
    for model in models:
        if model["error"]:
            print(f"\n{model['name']}: {model['error']}")
