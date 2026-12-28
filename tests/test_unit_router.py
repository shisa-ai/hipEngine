"""Router pieces that need no process: options, config files, GPU choice."""

from __future__ import annotations

import pytest

from hipengine.router import gpus
from hipengine.router.cli import _management_request
from hipengine.router.gpus import GpuSet, usable_gpus
from hipengine.router.spec import ModelSpec, load_config


def _add_spec(*argv: str) -> ModelSpec:
    return ModelSpec.from_json(_management_request("add", list(argv))[0]["spec"])


def test_add_separates_router_options_from_worker_options(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HIPENGINE_API_KEY", "secret")
    monkeypatch.setenv("HIPENGINE_KV_STORAGE", "bf16")
    spec = _add_spec("--gpu", "1", "org/m", "--pin", "--max-context-tokens", "4096")
    assert spec.name == "org/m"
    assert spec.worker_args == ("--model", "org/m", "--max-context-tokens", "4096")
    assert (spec.gpu, spec.pinned, spec.load, spec.cwd) == (1, True, True, str(tmp_path))
    assert spec.env["HIPENGINE_KV_STORAGE"] == "bf16"
    assert "HIPENGINE_API_KEY" not in spec.env
    assert not _add_spec("org/m", "--no-eager-load").load


@pytest.mark.parametrize("argv", [
    ["m", "--no-such-option"], ["m", "--host", "0.0.0.0"], ["m", "--ready-file=x"], [],
])
def test_add_refuses_what_the_worker_would_refuse(argv, capsys) -> None:
    with pytest.raises(SystemExit):
        _add_spec(*argv)


def test_config_resolves_paths_from_its_own_directory(tmp_path) -> None:
    (tmp_path / "models.toml").write_text(
        '[[models]]\nmodel = "./a.gguf"\nmax_context_tokens = 10\nar-stream-decode = false\n'
    )
    (tmp_path / "a.gguf").touch()
    [spec] = load_config(tmp_path / "models.toml")
    assert spec.cwd == str(tmp_path)
    assert spec.worker_args == (
        "--model", "./a.gguf", "--max-context-tokens", "10", "--no-ar-stream-decode",
    )


@pytest.mark.parametrize(("text", "message"), [
    ("", "at least one"),
    ("port = 1\n", "unknown key 'port'"),
    ('[[models]]\nname = "a"\n', "needs a model"),
    ('[[models]]\nmodel = "a"\napi-key = "k"\n', "router setting"),
])
def test_config_errors_name_the_problem(tmp_path, text, message) -> None:
    (tmp_path / "models.toml").write_text(text)
    with pytest.raises(ValueError, match=message):
        load_config(tmp_path / "models.toml")


@pytest.mark.parametrize(("arches", "env", "expected"), [
    (("gfx1100", "gfx1100"), {}, GpuSet((0, 1), True)),
    # An integrated GPU without a backend is never chosen by itself.
    (("gfx1100", "gfx1036"), {}, GpuSet((0,), True)),
    (("gfx1100", "gfx1100"), {"HIP_VISIBLE_DEVICES": "1"}, GpuSet((1,), True)),
    (("gfx1100", "gfx1100"), {"ROCR_VISIBLE_DEVICES": "1"}, GpuSet((0,), False)),
    (("gfx1151",), {}, GpuSet((0,), False)),
    ((), {}, GpuSet((0,), False)),
])
def test_usable_gpus(monkeypatch, arches, env, expected) -> None:
    monkeypatch.setattr(gpus, "detect_hip_physical_device_arches", lambda: arches)
    assert usable_gpus(env) == expected
