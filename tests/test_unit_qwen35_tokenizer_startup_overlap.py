"""Tokenizer construction overlaps GGUF weight loading without hiding errors."""

from __future__ import annotations

import time
from types import MethodType

import pytest

from hipengine.generation import qwen35_gguf


def _generator(monkeypatch, *, build, load_runner):
    monkeypatch.setattr(qwen35_gguf, "resolve_backend", lambda backend: backend)
    monkeypatch.setattr(qwen35_gguf.Qwen35GGUFTokenizer, "from_gguf_info", build)
    generator = qwen35_gguf.Qwen35GGUFBringupGenerator(
        model_path="unused",
        weight_index=None,
        model_plugin=None,
        backend="hip_gfx1151",
    )
    generator._prepare_kv_policy = lambda params: None
    generator._get_shared_runner = MethodType(load_runner, generator)
    return generator


def test_tokenizer_build_overlaps_weight_loading(monkeypatch) -> None:
    marker = object()

    def build(_info):
        time.sleep(0.25)
        return marker

    def load_runner(self):
        time.sleep(0.25)
        return marker

    started = time.perf_counter()
    generator = _generator(monkeypatch, build=build, load_runner=load_runner)
    generator.prepare()
    elapsed = time.perf_counter() - started
    assert generator.tokenizer is marker
    assert elapsed < 0.45, elapsed


def test_tokenizer_build_error_surfaces_from_prepare(monkeypatch) -> None:
    def build(_info):
        raise ValueError("bad tokenizer")

    def load_runner(self):
        return object()

    generator = _generator(monkeypatch, build=build, load_runner=load_runner)
    with pytest.raises(ValueError, match="bad tokenizer"):
        generator.prepare()
    with pytest.raises(ValueError, match="bad tokenizer"):
        _ = generator.tokenizer


def test_object_new_tokenizer_assignment_still_works() -> None:
    generator = object.__new__(qwen35_gguf.Qwen35GGUFBringupGenerator)
    marker = object()
    generator.tokenizer = marker
    assert generator.tokenizer is marker
