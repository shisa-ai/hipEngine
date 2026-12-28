"""What the user asked to serve: one model, its worker options and its GPU."""

from __future__ import annotations

import argparse
import os
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from hipengine.server.config import ServerConfig

# Settings of the one public endpoint, so they belong to the router.
_ROUTER_ONLY = ("host", "api_key", "ready_file", "log_level", "log_color")
_ROUTER_ONLY_ENV = frozenset({"HIPENGINE_API_KEY", "HIPENGINE_READY_FILE", "HIPENGINE_LOG_COLOR"})


@dataclass(frozen=True)
class ModelSpec:
    """One listed model and everything needed to start its worker again."""

    name: str
    # Options for ``python -m hipengine.server``, already validated.
    worker_args: tuple[str, ...]
    # HIPENGINE_* settings of the shell that listed the model.
    env: Mapping[str, str]
    # Where relative paths in ``worker_args`` start.
    cwd: str
    gpu: int | None = None
    pinned: bool = False
    load: bool = True
    shutdown_grace_seconds: float = 5.0

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> ModelSpec:
        return cls(**{**payload, "worker_args": tuple(payload["worker_args"])})


def add_model_options(parser: argparse.ArgumentParser) -> None:
    """The options of a listed model that its worker does not see."""

    parser.add_argument(
        "--gpu", type=int, metavar="N",
        help="GPU to run the model on, numbered as HIP_VISIBLE_DEVICES does (default: a free one)",
    )
    parser.add_argument(
        "--pin", action="store_true",
        help="Never unload this model to make room for a request to another one",
    )
    parser.add_argument("--served-model-name", help="Model name in the API (default: file name)")


def reject_router_options(parser: argparse.ArgumentParser, argv: Sequence[str]) -> None:
    """Refuse endpoint settings where only a model's own settings make sense."""

    probe = argparse.ArgumentParser(add_help=False, argument_default=argparse.SUPPRESS)
    for name in _ROUTER_ONLY:
        probe.add_argument(f"--{name.replace('_', '-')}")
    given = vars(probe.parse_known_args(argv)[0])
    if given:
        option = next(iter(given)).replace("_", "-")
        parser.error(f"--{option} is a setting of the router; pass it to `hipengine serve`")


def model_spec(
    worker_argv: Sequence[str],
    *,
    name: str | None,
    gpu: int | None,
    pinned: bool,
    prog: str,
    cwd: str | None = None,
) -> ModelSpec:
    """Validate one model's worker options as the worker itself will."""

    from hipengine.server.__main__ import build_parser

    parser = build_parser()
    parser.prog = prog
    args = parser.parse_args(list(worker_argv))
    cwd = os.getcwd() if cwd is None else cwd
    if name is None:
        # ``ServerConfig`` owns the default name; an existing path must be
        # looked up from the model's own directory.
        path = Path(cwd, args.model)
        name = ServerConfig(model=str(path) if path.exists() else args.model).model_id
    return ModelSpec(
        name=name,
        worker_args=tuple(worker_argv),
        env={
            key: value
            for key, value in os.environ.items()
            if key.startswith("HIPENGINE_") and key not in _ROUTER_ONLY_ENV
        },
        cwd=cwd,
        gpu=gpu,
        pinned=pinned,
        # A worker that waits for its first request would hold a GPU without a
        # model, so the router starts it on that request instead.
        load=bool(args.eager_load),
        shutdown_grace_seconds=float(args.shutdown_grace_seconds),
    )


_CONFIG_KEYS = {"model", "name", "gpu", "pin", "load"}


def load_config(path: str | Path) -> list[ModelSpec]:
    """Read the ``[[models]]`` tables of a ``serve --config`` file.

    ``model``, ``name``, ``gpu``, ``pin`` and ``load`` are the router's; every
    other key is a ``hipengine serve`` model option without its dashes.
    """

    path = Path(path).expanduser().resolve()
    with path.open("rb") as stream:
        document = tomllib.load(stream)
    tables = document.pop("models", None)
    if document:
        raise ValueError(f"{path}: unknown key {next(iter(document))!r}; expected [[models]] tables")
    if not isinstance(tables, list) or not tables:
        raise ValueError(f"{path}: expected at least one [[models]] table")
    specs = []
    for index, table in enumerate(tables, 1):
        if not isinstance(table.get("model"), str):
            raise ValueError(f"{path}: [[models]] table {index} needs a model")
        if "load" in table and "eager-load" in table:
            raise ValueError(f"{path}: [[models]] table {index} sets both load and eager-load")
        argv = ["--model", table["model"]]
        for key, value in table.items():
            if key in _CONFIG_KEYS:
                continue
            option = key.replace("_", "-")
            if option in {"port", "uds", *(name.replace("_", "-") for name in _ROUTER_ONLY)}:
                raise ValueError(f"{path}: {key!r} is a router setting, not a model setting")
            if isinstance(value, bool):
                argv.append(f"--{option}" if value else f"--no-{option}")
            else:
                argv += [f"--{option}", str(value)]
        if "load" in table:
            argv.append("--eager-load" if table["load"] else "--no-eager-load")
        specs.append(
            model_spec(
                argv,
                name=table.get("name"),
                gpu=table.get("gpu"),
                pinned=bool(table.get("pin", False)),
                prog=f"{path.name}, model {index}",
                cwd=str(path.parent),
            )
        )
    return specs
