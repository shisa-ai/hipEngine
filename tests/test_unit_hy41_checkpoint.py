"""Hy4.1 Flash safetensors mapping on a synthetic checkpoint."""
from __future__ import annotations

import ctypes
import mmap

import numpy as np
import pytest

from hipengine.loading.hy4_engram import ENGRAM_TABLE
from hipengine.loading.hy4_safetensors import (
    Hy4CheckpointError, build_hy4_checkpoint, e4m3_round_trip, quantize_q8_0,
)
from hipengine.loading.safetensors import MissingTensorError, load_weight_index
from hipengine.quant.gguf import GGMLQuantizationType as Q, dequantize_gguf_data
from hipengine.quant.int4_g128 import INT4_G128, dequantize_expert, expert_bytes, quantize_nibbles
from hipengine.quant.mxfp import E4M3_VALUES
from tests._hy41_checkpoint import FF, HC, HIDDEN, SIZES, checkpoint, config

@pytest.fixture
def loaded(tmp_path):
    truth = checkpoint(tmp_path)
    model = build_hy4_checkpoint(load_weight_index(tmp_path))
    yield model, truth
    model.files.close()


def values(model, name):
    _, t = model.weights[name]
    raw = t.payload()
    assert raw.nbytes == t.nbytes
    if t.codec == INT4_G128.name:
        e, n, k = t.shape
        return np.stack([dequantize_expert(r, n, k) for r in raw.reshape(e, expert_bytes(n, k))])
    if t.codec is Q.F32:
        return raw.view("<f4").reshape(t.shape)
    if t.codec is Q.BF16:
        return dequantize_gguf_data(raw.view("<u2"), Q.BF16).reshape(t.shape)
    return dequantize_gguf_data(raw.reshape(*t.shape[:-1], -1), t.codec)


def assert_q8(actual, expected):
    """Q8_0 rounding is half a step of each block's peak, plus the FP16 scale."""
    peak = np.abs(expected.reshape(-1, 32)).max(1, keepdims=True)
    error = np.abs(actual.reshape(-1, 32) - expected.reshape(-1, 32))
    assert (error <= peak * (.5 / 127 + 1e-3)).all()


def test_experts_split_gate_and_up_and_keep_codes_exact(loaded):
    model, truth = loaded
    for i in (1, 2):
        fused = truth[f"model.layers.{i}.mlp.experts.gate_up_proj"]
        np.testing.assert_array_equal(values(model, f"blk.{i}.ffn_gate_exps.weight"), fused[:, :FF])
        np.testing.assert_array_equal(values(model, f"blk.{i}.ffn_up_exps.weight"), fused[:, FF:])
        np.testing.assert_array_equal(values(model, f"blk.{i}.ffn_down_exps.weight"),
                                      truth[f"model.layers.{i}.mlp.experts.down_proj"])


def test_dense_projections_cover_bf16_and_fp8_block_scales(loaded):
    model, truth = loaded
    for i in (0, 1, 2):
        for ours, theirs in (("attn_gate", "linear_gate"), ("attn_output", "o_proj"), ("attn_q_b", "q_b_proj")):
            assert_q8(values(model, f"blk.{i}.{ours}.weight"), truth[f"model.layers.{i}.self_attn.{theirs}.weight"])
    np.testing.assert_array_equal(values(model, "output.weight"), truth["lm_head.weight"])
    np.testing.assert_array_equal(values(model, "blk.1.ffn_gate_inp.weight"), truth["model.layers.1.mlp.gate.weight"])


def test_kv_projection_is_split_per_head_with_transposed_keys(loaded):
    model, truth = loaded
    for i, heads in ((1, 2), (2, 4)):
        fused = truth[f"model.layers.{i}.self_attn.kv_b_proj.weight"].reshape(heads, 96, 128)
        k, v = values(model, f"blk.{i}.attn_k_b.weight"), values(model, f"blk.{i}.attn_v_b.weight")
        assert_q8(v, fused[:, 32:])
        assert_q8(k, np.ascontiguousarray(fused[:, :32].transpose(0, 2, 1)))


def test_engram_operands_and_sandwich_norms(loaded):
    model, truth = loaded
    g = "model.layers.1.engram_layer."
    kv = values(model, "blk.1.engram_kv.weight")
    assert_q8(kv[HIDDEN:2 * HIDDEN], truth[g + "key_projs.1.weight"])
    assert_q8(kv[HC * HIDDEN:], truth[g + "value_proj.weight"])
    np.testing.assert_array_equal(values(model, "blk.1.engram_kv_b.weight")[HC], truth[g + "value_proj.bias"])
    np.testing.assert_array_equal(values(model, "blk.1.engram_gate.weight")[1],
                                  truth[g + "norm_key.1.weight"] * truth[g + "norm_query.1.weight"])
    np.testing.assert_array_equal(values(model, "blk.0.post_ffw_norm.weight"), truth["model.layers.0.mlp.post_fc2_norm.weight"])
    np.testing.assert_array_equal(values(model, "blk.1.post_ffw_norm.weight"),
                                  truth["model.layers.1.mlp.combine_output_norm.weight"])
    assert ENGRAM_TABLE not in model.weights


def test_engram_hash_matches_the_reference_definition(loaded):
    model, truth = loaded
    layout = model.config.engram
    table = np.arange(62) // 2
    mult = np.random.default_rng(10007 * 2).integers(0, max(1, (2**63 - 1) // 31 // 2), size=3, dtype=np.int64) * 2 + 1
    tokens = [5, 9, 60, 11, 63, 3, 20]  # image token, ID past the map, padding
    ids, valid = layout.hash_rows(1, tokens)
    assert valid.tolist() == [True, True, False, True, True, False, True]
    padded = [3, 3, *tokens]
    compress = [int(table[t] if t < 62 else table[3]) for t in padded]
    for t in range(len(tokens)):
        w = [compress[t + 2 - j] * int(mult[j]) for j in range(3)]
        expected, base = [], 0
        for order, sizes in enumerate(SIZES["2"]):
            mixed = w[0] ^ w[1] if order == 0 else w[0] ^ w[1] ^ w[2]
            for size in sizes:
                expected.append(base + mixed % size)
                base += size
        assert ids[t].tolist() == expected
    # Chunk boundaries keep the masked token as history.
    np.testing.assert_array_equal(layout.hash_rows(1, tokens[3:], history=tokens[1:3])[0], ids[3:])


def test_engram_reader_round_trips_selected_rows(loaded):
    model, truth = loaded
    table = truth["model.layers.1.engram_layer.multi_head_embedding.embedding.weight"]
    ids = np.random.default_rng(3).integers(0, 36, (40, 4))
    valid = np.ones(40, bool)
    valid[7] = False
    with model.open_engram() as reader:
        rows = reader.read_rows(ids, valid)
        assert not rows[7].any()
        np.testing.assert_array_equal(rows[valid], e4m3_round_trip(table)[ids[valid]])
        with pytest.raises(IndexError):
            reader.read_rows(np.full((1, 4), 36))
    with pytest.raises(RuntimeError, match="closed"):
        reader.read_rows(ids)


def test_engram_read_ahead_asks_for_every_page_of_the_rows_once(tmp_path, monkeypatch):
    from hipengine.loading import hy4_safetensors as module

    page, size = mmap.PAGESIZE, 192
    path = tmp_path / "table"
    path.write_bytes(bytes(3000 * page))
    rows = np.memmap(path, dtype=f"V{size}", mode="r")
    ids = np.unique(np.concatenate(([0, len(rows) - 1], np.random.default_rng(5).integers(0, len(rows), 4000))))
    calls, real = [], module._system_call

    def record(number, *arguments):
        result = real(number, *arguments)
        if number == module._PROCESS_MADVISE:
            _, at, count, advice, _ = arguments
            spans = np.ctypeslib.as_array((ctypes.c_int64 * (2 * count)).from_address(at)).reshape(-1, 2).copy()
            calls.append((spans, advice, result))
        return result

    monkeypatch.setattr(module, "_system_call", record)
    module._read_ahead(rows.ctypes.data + ids * size, size)
    if not calls or calls[0][2] < 0:
        pytest.skip("this kernel takes no batched advice about its own process")
    spans = np.concatenate([c[0] for c in calls])
    want = {(rows.ctypes.data + int(i) * size + end) // page for i in ids for end in (0, size - 1)}
    assert len(calls) > 1 and all(len(c[0]) <= 1024 and c[1] == mmap.MADV_WILLNEED for c in calls)
    assert [c[2] for c in calls] == [len(c[0]) * page for c in calls]  # Accepted in full.
    assert spans[:, 0].tolist() == [n * page for n in sorted(want)] and (spans[:, 1] == page).all()


def test_e4m3_round_trip_picks_the_nearest_representable_value():
    x = np.random.default_rng(1).standard_normal((50, 96)).astype("f4") * np.logspace(-6, 0, 96, dtype="f4")
    x[0] = 0
    grid = np.unique(E4M3_VALUES[np.isfinite(E4M3_VALUES)]).astype("f8")
    scale = np.maximum(np.abs(x).max(1, keepdims=True), 1e-12) / 448
    target = (x / scale).astype("f8")
    best = np.abs(target[..., None] - grid).min(-1)
    actual = (e4m3_round_trip(x) / scale).astype("f8")
    assert np.abs(np.abs(actual - target) - best).max() < 1e-4
    ties = np.array([448, 8.5, 9.5, 17, 19], "f4")
    np.testing.assert_array_equal(e4m3_round_trip(ties), [448, 8, 10, 16, 20])


def test_q8_0_encoder_decodes_with_the_gguf_codec():
    x = np.random.default_rng(0).standard_normal((5, 96)).astype("f4")
    x[1, :32] = 0
    assert_q8(dequantize_gguf_data(quantize_q8_0(x), Q.Q8_0), x)


def test_nibbles_reject_out_of_range():
    with pytest.raises(ValueError):
        quantize_nibbles(np.array([8, 0]))


def test_incomplete_or_unsupported_checkpoints_fail_by_name(tmp_path):
    checkpoint(tmp_path, drop=("model.layers.2.mlp.gate.weight",))
    with pytest.raises(MissingTensorError, match="layers.2.mlp.gate"):
        build_hy4_checkpoint(load_weight_index(tmp_path))
    bad = config()
    bad["text_config"]["gated_mla"] = False
    checkpoint(tmp_path, bad)
    with pytest.raises(Hy4CheckpointError, match="gated_mla"):
        build_hy4_checkpoint(load_weight_index(tmp_path))
    checkpoint(tmp_path)
    shard = tmp_path / "model-1.safetensors"
    shard.write_bytes(shard.read_bytes()[:-8])
    with pytest.raises(Hy4CheckpointError, match="truncated"):
        build_hy4_checkpoint(load_weight_index(tmp_path))
