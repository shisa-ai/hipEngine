"""The vision towers of the Qwen4 family with their real weights."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
import pytest

from hipengine.loading.gguf import GGUFReader
from hipengine.loading.qwen4_exp_vision_gguf import build_qwen4_exp_vision_gguf_map
from hipengine.loading.qwen4_exp_vision_materialize import (
    materialize_qwen4_exp_vision_streaming_weights, materialize_qwen4_exp_vision_weights,
    plan_qwen4_exp_vision_residency, qwen4_exp_vision_resident_device_bytes, qwen4_exp_vision_scratch_bytes,
    qwen4_exp_vision_streaming_device_bytes,
)
from hipengine.runtime.qwen4_exp_vision import Qwen4ExpVisionRunner

FILES = [Path("/models/gguf/unsloth-Qwen4-35B-A3B-UD-Q4_K_XL/mmproj-BF16.gguf"),
         Path("/models/gguf/Qwen3.8-Flash-Next-mmproj/Qwen3.8-Flash-Next-BF16.gguf")]


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


pytestmark = pytest.mark.skipif(not _hip_available(), reason="HIP unavailable")


@pytest.fixture(params=FILES, ids=lambda path: path.parent.name)
def tower(request, loom_backend):
    if not request.param.exists():
        pytest.skip("local mmproj unavailable")
    from hipengine.core.hip import get_hip_runtime

    reader = GGUFReader(request.param)
    plan = plan_qwen4_exp_vision_residency(build_qwen4_exp_vision_gguf_map((reader.info,)))
    opened = []

    def make(materialize=materialize_qwen4_exp_vision_weights):
        weights = materialize((reader,), plan=plan, backend=loom_backend, runtime=get_hip_runtime())
        opened.insert(0, weights)
        opened.insert(0, runner := Qwen4ExpVisionRunner(
            weights, patch_weight0=reader.tensor_data("v.patch_embd.weight"),
            patch_weight1=reader.tensor_data("v.patch_embd.weight.1"), patch_bias=reader.tensor_data("v.patch_embd.bias"),
            position_embedding=reader.tensor_data("v.position_embd.weight"), max_patch_tokens=1024))
        return runner

    make.plan, make.reader = plan, reader
    yield make
    for owner in opened:
        owner.close()


def _pictures(height: int = 256, width: int = 256) -> tuple[np.ndarray, np.ndarray]:
    black = np.zeros((height, width, 3), np.uint8)
    pattern = black.copy()
    pattern[:height // 2, :width // 2, 0] = pattern[height // 2:, width // 2:, 1] = 255
    return black, pattern


def _exact(runner, reader, picture: np.ndarray) -> np.ndarray:
    """The rows of a picture in FP32 on the CPU, from its patches on."""

    def weight(name):
        array = np.asarray(reader.tensor_data(name))
        return (array.astype(np.uint32) << 16).view(np.float32) if array.dtype == np.uint16 else array.astype(np.float32)

    def linear(x, name):
        return x @ weight(name + ".weight").T + weight(name + ".bias")

    def norm(x, name):
        x = x - x.mean(-1, keepdims=True)
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) * weight(name + ".weight") + weight(name + ".bias")

    def gelu(x):
        return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))

    x, rows, columns, _ = runner.preprocess_temporal_pair(picture, None)
    count, heads, width = len(x), 16, 72
    pace = 1 / (10_000 ** (np.arange(0, 36, 2) / 36))
    angles = np.concatenate([rows[:, None] * pace, columns[:, None] * pace], 1)
    cosine, sine = np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)

    def turn(x):
        first, second = x[..., :36], x[..., 36:]
        return np.concatenate([first * cosine - second * sine, second * cosine + first * sine], -1)

    for layer in range(27):
        block = f"v.blk.{layer}."
        query, key, value = (part.reshape(count, heads, width).transpose(1, 0, 2)
                             for part in np.split(linear(norm(x, block + "ln1"), block + "attn_qkv"), 3, -1))
        scores = turn(query) @ turn(key).transpose(0, 2, 1) / np.sqrt(width)
        scores = np.exp(scores - scores.max(-1, keepdims=True))
        mixed = scores / scores.sum(-1, keepdims=True) @ value
        x = x + linear(mixed.transpose(1, 0, 2).reshape(count, -1).astype(np.float32), block + "attn_out")
        x = x + linear(gelu(linear(norm(x, block + "ln2"), block + "ffn_up")), block + "ffn_down")
    return linear(gelu(linear(norm(x, "v.post_ln").reshape(count // 4, -1), "mm.0")), "mm.2")


def test_the_rows_are_those_of_an_fp32_calculation(tower) -> None:
    runner = tower()
    noise = np.random.default_rng(3).integers(0, 256, (8, 12, 3), np.uint8).repeat(32, 0).repeat(32, 1)
    for picture in (_pictures()[1], noise):
        rows, exact = runner.encode(picture), _exact(runner, tower.reader, picture)
        assert np.linalg.norm(rows - exact) < 0.01 * np.linalg.norm(exact)
        cosines = np.sum(rows * exact, 1) / np.linalg.norm(rows, axis=1) / np.linalg.norm(exact, axis=1)
        assert cosines.min() > 0.999


def test_a_picture_gives_the_same_finite_rows_each_time_and_another_one_others(tower) -> None:
    runner, width = tower(), tower.plan.config.output_size
    black, pattern = _pictures()
    first, again, other = runner.encode(black), runner.encode(black), runner.encode(pattern)
    assert first.shape == (64, width) and np.isfinite(first).all() and not np.array_equal(first, other)
    np.testing.assert_array_equal(first, again)
    wide = runner.encode_image(_pictures(256, 512)[1])
    assert wide.grid_thw == (1, 16, 32) and wide.embeddings.shape == (128, width)
    video = runner.encode_video(np.stack((black, pattern, black)))
    assert video.grid_thw == (2, 16, 16) and video.embeddings.shape == (128, width)
    # An image is two equal frames, of which it adds the weights beforehand.
    np.testing.assert_allclose(video.embeddings[64:], first, atol=2e-3)


def test_a_picture_between_the_layers_of_another_one_changes_neither(tower) -> None:
    runner = tower()
    black, pattern = _pictures()
    alone = [runner.encode(picture) for picture in (black, pattern)]
    one = runner.begin(black, key="black")
    assert [one.step() for _ in range(3)] == [26, 25, 24] and runner.begin(black, key="black") is one
    two = runner.begin(pattern, key="pattern")
    assert one.features is not None and one.step() == 0 and two.step() == 26
    for encoding, expected in zip((one, two), alone, strict=True):
        np.testing.assert_array_equal(encoding.finish().embeddings, expected)
    left = runner.begin(np.stack((black, pattern, black)), video=True)
    assert [left.step() for _ in range(52)] == [*range(52, 26, -1), *range(26, 0, -1)] and left.step() == 0
    abandoned = runner.begin(black)
    abandoned.step()
    del abandoned  # Whoever asked for it is gone, so the next one does not finish it.
    np.testing.assert_array_equal(runner.encode(pattern), alone[1])


def test_weights_streamed_from_the_host_give_the_same_rows_in_less_memory(tower) -> None:
    plan, scratch = tower.plan, qwen4_exp_vision_scratch_bytes(output_size=tower.plan.config.output_size)
    assert qwen4_exp_vision_resident_device_bytes(plan) == plan.device_weight_bytes + scratch
    assert scratch < qwen4_exp_vision_streaming_device_bytes(plan) < plan.device_weight_bytes // 4 + scratch
    black, pattern = _pictures()
    film = np.stack((black, pattern, black))
    expected = [(runner := tower()).encode(pattern), runner.encode_video(film).embeddings]
    streaming = tower(materialize_qwen4_exp_vision_streaming_weights)
    for rows, wanted in zip((streaming.encode(pattern), streaming.encode_video(film).embeddings), expected, strict=True):
        np.testing.assert_array_equal(rows, wanted)
