"""The default context is the model's length, bounded by memory and never by a round number."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from hipengine.runtime import context_length as module

GIB = 1 << 30


def _memory(monkeypatch, free):
    monkeypatch.setattr(module, "get_hip_runtime", lambda: SimpleNamespace(mem_get_info=lambda: (free, 128 * GIB)))


@pytest.mark.parametrize(
    ("free", "expected"),
    [
        (120 * GIB, 1 << 20),  # room for the model's whole length
        (44 * GIB, 10 * GIB // 50_000),  # half of what weights and scratch leave
        (20 * GIB, 4096),  # short of memory: the family's minimum
    ],
)
def test_default_follows_memory(monkeypatch, free, expected):
    _memory(monkeypatch, free)
    got = module.default_context_length(1 << 20, 50_000 if free < 120 * GIB else 8_000, 20 * GIB, at_least=4096)
    assert got == expected


def test_the_minimum_never_exceeds_the_model(monkeypatch):
    _memory(monkeypatch, 0)
    assert module.default_context_length(2048, 50_000, 0, at_least=4096) == 2048


def test_without_a_device_the_model_length_is_used(monkeypatch):
    def missing():
        raise RuntimeError("no HIP")

    monkeypatch.setattr(module, "get_hip_runtime", missing)
    assert module.default_context_length(131072, 50_000, 0) == 131072


def test_weight_files_of_directories_shards_and_single_files(tmp_path):
    for name, size in (("a.safetensors", 3), ("b.safetensors", 4), ("notes.txt", 100)):
        (tmp_path / name).write_bytes(bytes(size))
    assert module.weight_file_bytes(tmp_path) == 7
    shards = tmp_path / "gguf"
    shards.mkdir()
    for index, size in ((1, 5), (2, 6)):
        (shards / f"m-{index:05d}-of-00002.gguf").write_bytes(bytes(size))
    (shards / "other.gguf").write_bytes(bytes(50))
    assert module.weight_file_bytes(shards / "m-00001-of-00002.gguf") == 11
    assert module.weight_file_bytes(shards / "other.gguf") == 50


def test_muse_glimmer_chooses_a_context_by_itself(monkeypatch):
    """What nobody names has to be found, also after another model's constant moved."""

    from hipengine.generation import muse_glimmer_gguf as muse

    generator = object.__new__(muse.MuseGlimmerGGUFGenerator)
    generator.config = SimpleNamespace(n_layers=2, kv_dim=1000)
    generator.model_path = "model.gguf"
    generator.weight_index = SimpleNamespace(metadata={"muse-glimmer.context_length": 1 << 20})
    monkeypatch.setattr(muse, "weight_file_bytes", lambda path: 20 * GIB)
    for free, expected in ((44 * GIB, 10 * GIB // 8000), (0, muse._DEFAULT_CONTEXT)):
        _memory(monkeypatch, free)
        assert generator._default_context() == min(1 << 20, expected)
