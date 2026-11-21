from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.kernels.cpu_reference.hy4 import engram_delta, mla_attend, pool_key, rope, select_experts, selected_positions
from hipengine.loading.gguf import GGUFModelInfo
from hipengine.loading.hy4_gguf import hy4_shards


def test_hy4_sliding_and_sparse_reference_maths():
    np.testing.assert_allclose(rope(np.array([1, 0, 0, 1], dtype=np.float32), 1, 4),
                               [np.cos(1), np.sin(1), -np.sin(.5), np.cos(.5)], atol=1e-7)
    q = np.array([[1.0, 0.0], [2.0, 0.0]])
    keys = np.array([[0.0, 0.0], [1.0, 0.0]])
    v = np.array([[3.0], [1.0]])
    np.testing.assert_allclose(mla_attend(q, keys, v, np.array([1., 2.]), 1.),
                               [[(3 + np.e) / (1 + 2 * np.e)], [(3 + np.e**2) / (1 + 2 * np.e**2)]])
    # Top 4 with pools of two reserves the unfinished tail; the most recent
    # full group only becomes eligible after its final token leaves the tail.
    pools = np.array([[1.], [2.], [10.]])
    assert selected_positions(3, 2, 4, pools, np.array([[1.]]), np.array([1.])) == slice(0, 4)
    np.testing.assert_array_equal(selected_positions(5, 2, 4, pools, np.array([[1.]]), np.array([1.])), [2, 3, 4, 5])
    values = np.array([[2., 10.], [6., 2.]])
    ape = np.log(np.array([[1., 3.], [3., 1.]]))
    np.testing.assert_allclose(pool_key(values, np.zeros_like(ape), ape, 1., 0.), [5/np.sqrt(44.5), 8/np.sqrt(44.5)])


def test_hy4_engram_value_gate_and_router_selection_bias():
    streams = np.array([[1., 1.], [1., -1.]])
    projected = np.array([[1., 1.], [-1., 1.], [3., 3.]])
    delta = engram_delta(streams, projected, np.ones_like(streams), np.ones(2), np.zeros_like(streams))
    positive = 1 / (1 + np.exp(-np.sqrt(np.sqrt(2))))
    np.testing.assert_allclose(delta, [[positive, positive], [1-positive, 1-positive]], atol=3e-7)
    # Bias selects expert zero instead of expert one; combine weights must not
    # include that bias.
    ids, weights = select_experts(np.array([0., 1., 2.]), np.array([.4, 0., .1]), 2, 4.)
    np.testing.assert_array_equal(ids, [2, 0])
    baseline = np.array([1 / (1 + np.exp(-2)), .5])
    np.testing.assert_allclose(weights, 4 * baseline / baseline.sum())


def test_hy4_requires_finished_shards(tmp_path):
    first = tmp_path / "test-00001-of-00003.gguf"
    first.touch()
    (tmp_path / "test-00002-of-00003.gguf").touch()
    (tmp_path / "test-00003-of-00003.gguf.part").touch()
    info = GGUFModelInfo(first, 3, 32, {"general.architecture": "hy_v4_flash", "split.count": 3}, (), 32)
    with pytest.raises(FileNotFoundError, match="test-00003-of-00003.gguf"):
        hy4_shards(tmp_path, info)
    with pytest.raises(ValueError, match="first GGUF shard"):
        hy4_shards(tmp_path, replace(info, path=tmp_path / "test-00002-of-00003.gguf"))


def test_hy4_weight_placement_prices_tail_padding_and_large_owners():
    from hipengine.runtime.hy4_weights import _ARENA_BYTES, _placement

    sizes = [128, _ARENA_BYTES + 1, _ARENA_BYTES - 4096, 1, 8193]
    owners, assignment = _placement(sizes)
    assert owners == [_ARENA_BYTES, _ARENA_BYTES + 4096, 16384]
    assert assignment == [0, 1, 0, 2, 2]


def test_hy4_generator_keeps_prompt_history_and_stops_without_advancing(monkeypatch):
    from threading import RLock

    from hipengine.generation import hy4_gguf
    from hipengine.generation.registry import GenerationRequest

    calls = []

    class Session:
        def __init__(self, config, weights, engram, needed):
            assert needed == 5

        def step(self, token, *, logits=True):
            calls.append((token, logits))
            return np.array([0., 1., 2., 3.]) if logits else None

    monkeypatch.setattr(hy4_gguf, "Hy4Session", Session)
    g = object.__new__(hy4_gguf.Hy4GGUFGenerator)
    g.model = SimpleNamespace(config=SimpleNamespace(vocab=4))
    g.weights = g.engram = None
    g._lock = RLock()
    g.max_sequence_length = 8
    g.prepare = lambda: None
    g.tokenizer = SimpleNamespace(eos_token_id=3, decode=lambda ids, **_: str(tuple(ids)),
                                  incremental_decoder=lambda: SimpleNamespace(feed=lambda _: ""))
    out, = g.generate_detailed(GenerationRequest(((1, 2),), 4, 0., 1., False))
    assert calls == [(1, False), (2, True)]
    assert out.generated_token_ids == (3,)
    assert out.text == "()"
    assert out.finish_details.reason == "eos"
    assert out.prompt_tokens == 2
