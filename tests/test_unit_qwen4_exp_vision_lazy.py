from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.generation.qwen4_exp_gguf import Qwen4ExpGGUFTextGenerator
from hipengine.loading.qwen4_exp_vision_materialize import (
    QWEN4_EXP_VISION_MAX_PATCH_TOKENS,
    qwen4_exp_vision_resident_device_bytes,
    qwen4_exp_vision_scratch_bytes,
    qwen4_exp_vision_streaming_device_bytes,
)
from hipengine.runtime.qwen4_exp_vision import Qwen4ExpVisionFeatures
from tests._fake_streaming import StreamsByDecode


class _Tokenizer(StreamsByDecode):
    eos_token_id = 99

    def encode(self, text):
        return [ord(char) % 32 + 1 for char in str(text)]

    def decode(self, ids, *, skip_special=False):
        del skip_special
        return ":".join(str(value) for value in ids)


class _Runtime:
    def __init__(self, free_bytes: int):
        self.free_bytes = free_bytes
        self.total_bytes = max(free_bytes, 1 << 30)

    def mem_get_info(self):
        return self.free_bytes, self.total_bytes


class _TextRunner:
    max_sequence_length = 1024
    prefill_chunk_size = 8

    def __init__(self, runtime: _Runtime):
        self.runtime = runtime
        self.closed = False

    def close(self):
        self.closed = True


class _FakeVisionRunner:
    instances = []

    def __init__(self, resident, **kwargs):
        del kwargs
        self.resident = resident
        self.closed = False
        self.encoded = []
        _FakeVisionRunner.instances.append(self)

    def encode_image(self, image):
        self.encoded.append(image)
        return Qwen4ExpVisionFeatures(
            np.zeros((1, 2560), dtype=np.float32), (1, 2, 2), "image"
        )

    def close(self):
        self.closed = True


class _FakeVisionWeights:
    def __init__(self, plan, runtime):
        self.plan = plan
        self.runtime = runtime
        self.closed = False

    def close(self):
        self.closed = True


def _fake_vision_plan():
    layer_spec = SimpleNamespace(device_nbytes=30_000_000)
    nonlayer_spec = SimpleNamespace(device_nbytes=4_000_000)
    return SimpleNamespace(
        config=SimpleNamespace(norm_epsilon=1e-5),
        weight_specs={
            "layers.0.ln1.weight": layer_spec,
            "post_norm.weight": nonlayer_spec,
        },
        device_weight_bytes=900_000_000,
    )


def _make_generator(monkeypatch, *, free_bytes: int):
    plan = _fake_vision_plan()
    reader = SimpleNamespace(
        info=object(),
        tensor_data=lambda name: np.zeros((1,), dtype=np.float32),
    )
    monkeypatch.setattr(
        "hipengine.generation.qwen4_exp_gguf.discover_gguf_files",
        lambda path: [Path(path)],
    )
    monkeypatch.setattr(
        "hipengine.generation.qwen4_exp_gguf.GGUFReader",
        lambda path: reader,
    )
    monkeypatch.setattr(
        "hipengine.loading.qwen4_exp_vision_gguf.build_qwen4_exp_vision_gguf_map",
        lambda infos: SimpleNamespace(validation=SimpleNamespace(passed=True)),
    )
    monkeypatch.setattr(
        "hipengine.loading.qwen4_exp_vision_materialize.plan_qwen4_exp_vision_residency",
        lambda model_map: plan,
    )
    monkeypatch.setattr(
        "hipengine.runtime.qwen4_exp_vision.Qwen4ExpVisionRunner",
        _FakeVisionRunner,
    )
    calls = []

    def fake_resident(readers, *, plan, backend, runtime):
        calls.append("resident")
        return _FakeVisionWeights(plan, runtime)

    def fake_streaming(readers, *, plan, backend, runtime):
        calls.append("streaming")
        return _FakeVisionWeights(plan, runtime)

    monkeypatch.setattr(
        "hipengine.loading.qwen4_exp_vision_materialize.materialize_qwen4_exp_vision_weights",
        fake_resident,
    )
    monkeypatch.setattr(
        "hipengine.loading.qwen4_exp_vision_materialize.materialize_qwen4_exp_vision_streaming_weights",
        fake_streaming,
    )
    runtime = _Runtime(free_bytes)
    runner = _TextRunner(runtime)
    generator = Qwen4ExpGGUFTextGenerator(
        model_path="unused.gguf",
        weight_index=SimpleNamespace(),
        model_plugin=SimpleNamespace(),
        tokenizer=_Tokenizer(),
        runner=runner,
        vision_model_path="fake-mmproj.gguf",
    )
    return generator, plan, runtime, calls


@pytest.fixture(autouse=True)
def _reset_fake_vision_instances():
    _FakeVisionRunner.instances.clear()


def test_text_only_never_materializes_attached_vision_tower(monkeypatch) -> None:
    generator, plan, runtime, calls = _make_generator(
        monkeypatch, free_bytes=10**12
    )
    try:
        assert generator.supports_vision
        assert generator._vision_runner is None
        assert generator._vision_resident is None
        assert calls == []
        generator.close()
        assert calls == []
        assert generator.runner.closed is True
    finally:
        generator.close()


def test_first_image_materializes_once_and_reuses_runner(monkeypatch) -> None:
    generator, plan, runtime, calls = _make_generator(
        monkeypatch, free_bytes=10**12
    )
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    try:
        first = generator._encode_multimodal_input(image)
        second = generator._encode_multimodal_input(image)
        assert len(first) == len(second) == 1
        assert calls == ["resident"]
        assert len(_FakeVisionRunner.instances) == 1
        assert len(_FakeVisionRunner.instances[0].encoded) == 2
        assert generator._vision_resident.closed is False
    finally:
        runner = generator._vision_runner
        resident = generator._vision_resident
        generator.close()
        assert runner.closed is True
        assert resident.closed is True


def test_tight_memory_selects_streaming_and_reports_capability_error(monkeypatch) -> None:
    plan = _fake_vision_plan()
    streaming_bytes = qwen4_exp_vision_streaming_device_bytes(
        plan, max_patch_tokens=QWEN4_EXP_VISION_MAX_PATCH_TOKENS
    )
    resident_bytes = qwen4_exp_vision_resident_device_bytes(
        plan, max_patch_tokens=QWEN4_EXP_VISION_MAX_PATCH_TOKENS
    )
    assert streaming_bytes < resident_bytes
    generator, plan, runtime, calls = _make_generator(
        monkeypatch, free_bytes=streaming_bytes + 1
    )
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    try:
        generator._encode_multimodal_input(image)
        assert calls == ["streaming"]
    finally:
        generator.close()

    generator, plan, runtime, calls = _make_generator(
        monkeypatch, free_bytes=streaming_bytes - 1
    )
    try:
        with pytest.raises(MemoryError, match="close other GPU sessions"):
            generator._encode_multimodal_input(image)
        assert calls == []
    finally:
        generator.close()


def test_scratch_sizes_are_positive_and_peak_matches_runner_contract() -> None:
    scratch = qwen4_exp_vision_scratch_bytes(256)
    assert scratch == 21_268_480
    with pytest.raises(ValueError):
        qwen4_exp_vision_scratch_bytes(255)
