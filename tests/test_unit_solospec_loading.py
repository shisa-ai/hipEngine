"""SoloSpec adapter GGUF: layout, and files that must not load."""

from __future__ import annotations

from types import SimpleNamespace as NS

import numpy as np
import pytest

from hipengine.loading import solospec_gguf
from hipengine.loading.muse_glimmer_gguf import norm_to_neox_row_permutation
from tests._nemochonk_gguf_tiny import write_gguf

CONFIG = NS(n_layers=2, n_embd=8, qkv_dim=16, kv_dim=8, n_heads=4, n_kv_heads=2, head_dim=4,
            vocab_size=50, swa_pattern=(True, False))
RANK = 3
SHAPES = {"attn_q": (8, 16), "attn_k": (8, 8), "attn_v": (8, 8), "attn_output": (16, 8)}


@pytest.fixture
def device(monkeypatch):
    memory = {}

    def malloc(nbytes, *, runtime):
        buffer = NS(ptr=len(memory) + 1, nbytes=nbytes)
        memory[buffer.ptr] = None
        return buffer

    monkeypatch.setattr(solospec_gguf, "malloc", malloc)
    monkeypatch.setattr(solospec_gguf, "copy_host_array_to_device",
                        lambda buffer, value, *, runtime: memory.__setitem__(buffer.ptr, value.copy()))
    monkeypatch.setattr(solospec_gguf, "free", lambda buffer, *, runtime: memory.pop(buffer.ptr))
    return memory


def _tensors():
    rng = np.random.default_rng(0)
    return {f"blk.{layer}.{name}.weight.lora_{side}": rng.normal(
        size=(RANK, inputs) if side == "a" else (outputs, RANK)).astype(np.float16)
        for layer in range(2) for name, (inputs, outputs) in SHAPES.items() for side in "ab"}


def _write(path, tensors, **metadata):
    write_gguf(path, {"general.architecture": "muse-glimmer", "general.type": "adapter", "adapter.type": "lora",
                      "adapter.lora.alpha": 6.0, "adapter.solospec.mask_token_id": 49, "adapter.solospec.width": 12,
                      **metadata}, {name: (1, value.shape[::-1], value.tobytes()) for name, value in tensors.items()})
    return path


def test_factors_follow_the_target_row_order(device, tmp_path):
    tensors = _tensors()
    adapter = solospec_gguf.load_solospec_adapter(_write(tmp_path / "a.gguf", tensors), CONFIG, runtime=None)
    assert (adapter.rank, adapter.scale, adapter.mask_token_id, adapter.draft_width) == (RANK, 2.0, 49, 12)
    assert adapter.nbytes == sum(t.nbytes for t in tensors.values())
    for index, layer in enumerate(adapter.layers):
        prefix = f"blk.{index}."
        np.testing.assert_array_equal(device[layer.qkv_a], np.concatenate(
            [tensors[f"{prefix}{name}.weight.lora_a"] for name in ("attn_q", "attn_k", "attn_v")]))
        for pointer, name, heads in zip(layer.qkv_b, ("attn_q", "attn_k", "attn_v"), (4, 2, None)):
            rows = tensors[f"{prefix}{name}.weight.lora_b"]
            if heads and CONFIG.swa_pattern[index]:
                rows = rows[norm_to_neox_row_permutation(heads, 4)]
            np.testing.assert_array_equal(device[pointer], rows)
        np.testing.assert_array_equal(device[layer.out_b], tensors[f"{prefix}attn_output.weight.lora_b"])
    adapter.close(runtime=None)
    assert not device


def _drop(tensors):
    del tensors["blk.1.attn_k.weight.lora_b"]


def _extra(tensors):
    tensors["blk.0.ffn_up.weight.lora_a"] = np.zeros((RANK, 8), np.float16)


def _shape(tensors):
    tensors["blk.1.attn_v.weight.lora_b"] = np.zeros((8, RANK + 1), np.float16)


def _infinite(tensors):
    tensors["blk.1.attn_output.weight.lora_b"][0, 0] = np.inf


@pytest.mark.parametrize("change,metadata,message", [
    (_drop, {}, "missing.*attn_k"),
    (_extra, {}, "unsupported.*ffn_up"),
    (_shape, {}, "attn_v.*expected"),
    (_infinite, {}, "not finite"),
    (None, {"adapter.solospec.mask_token_id": 50}, "mask token"),
    (None, {"adapter.type": "control"}, "not a LoRA adapter"),
])
def test_a_wrong_adapter_names_its_problem_and_holds_nothing(device, tmp_path, change, metadata, message):
    tensors = _tensors()
    if change:
        change(tensors)
    with pytest.raises(ValueError, match=message):
        solospec_gguf.load_solospec_adapter(_write(tmp_path / "a.gguf", tensors, **metadata), CONFIG, runtime=None)
    assert not device


def test_the_draft_file_selects_the_provider(tmp_path):
    from hipengine.models.muse_glimmer import MUSE_GLIMMER_GGUF

    adapter = _write(tmp_path / "a.gguf", _tensors())
    drafter = _write(tmp_path / "b.gguf", _tensors(), **{"general.type": "model"})
    assert MUSE_GLIMMER_GGUF.speculative_provider_for(str(adapter)) == "solospec"
    assert MUSE_GLIMMER_GGUF.speculative_provider_for(str(drafter)) == "dflash"
    assert MUSE_GLIMMER_GGUF.speculative_provider_for(str(tmp_path / "missing.gguf")) == "dflash"
