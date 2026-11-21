"""Public Hy4 path on the pinned Nace artifact; opt in with HIPENGINE_HY4_MODEL."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np
import pytest

from hipengine import LLM, SamplingParams
from hipengine.kernels.backends import selected_device_arches
from hipengine.loading.gguf import scan_gguf
from hipengine.loading.hy4_engram import ENGRAM_TABLE
from hipengine.runtime.hy4_runner import Hy4Session


@pytest.fixture
def hy4_model(monkeypatch):
    path = os.environ.get("HIPENGINE_HY4_MODEL")
    if not path:
        pytest.skip("set HIPENGINE_HY4_MODEL to the first Nace Hy4 Q4_K_M shard")
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError as exc:
        pytest.skip(f"HIP unavailable: {exc}")
    if "gfx1151" not in selected_device_arches():
        pytest.skip("this Hy4 route requires a gfx1151 HIP device")
    info = scan_gguf(Path(path))
    table = info.tensor(ENGRAM_TABLE)
    file_id = info.path.stat()
    pread = os.pread
    offsets = []

    def observe(fd, size, offset):
        if table.data_offset <= offset < table.data_offset + table.nbytes:
            stat = os.fstat(fd)
            if (stat.st_dev, stat.st_ino) == (file_id.st_dev, file_id.st_ino):
                assert size == 54
                assert (offset - table.data_offset) % size == 0
                offsets.append(offset)
        return pread(fd, size, offset)

    monkeypatch.setattr(os, "pread", observe)
    return path, offsets


def test_hy4_nace_greedy_and_bounded_engram_reads(hy4_model):
    path, offsets = hy4_model
    llm = LLM(path, backend="hip_gfx1151", max_sequence_length=256)
    try:
        # Raw prompt and two greedy steps from llama.cpp PR #32517 at b7c3f5da.
        prompt = "The capital of France is"
        assert llm.tokenize(prompt) == (802, 8778, 299, 12749, 341)
        (out,) = llm.generate_detailed(prompt, SamplingParams(max_tokens=2, temperature=0))
        assert out.generated_token_ids == (5586, 23990)
        assert out.finish_details.sampler_mode == "greedy_fast"
        assert len(offsets) == 6 * 4 * 16
    finally:
        llm.close()


def test_hy4_nace_crosses_sliding_and_sparse_boundaries(hy4_model, monkeypatch):
    path, offsets = hy4_model
    # Both width-1 and width-512 llama.cpp agree at these teacher positions.
    checkpoints = {511: 491, 512: 32, 513: 48160, 2047: 269, 2048: 279, 2049: 1765}
    observed = {}
    wrapped = set()
    sparse = set()
    step, attention, indexer = Hy4Session.step, Hy4Session._attention, Hy4Session._update_indexer

    def check_step(self, token, *, logits=True):
        pos = self.position
        out = step(self, token, logits=logits or pos in checkpoints)
        if pos in checkpoints:
            assert np.isfinite(out).all()
            observed[pos] = int(out.argmax())
        return out if logits else None

    def check_attention(self, layer, x):
        if self.cfg.sliding[layer] and self.position >= self.cfg.window:
            assert len(self.keys[layer]) == self.cfg.window
            wrapped.add(layer)
        return attention(self, layer, x)

    def check_indexer(self, layer, x, qr, pos, base):
        active = indexer(self, layer, x, qr, pos, base)
        if not isinstance(active, slice):
            assert len(active) <= self.cfg.index_top_k
            assert np.unique(active).size == active.size
            assert active.min() >= 0 and active.max() == pos
            sparse.add(layer)
        return active

    monkeypatch.setattr(Hy4Session, "step", check_step)
    monkeypatch.setattr(Hy4Session, "_attention", check_attention)
    monkeypatch.setattr(Hy4Session, "_update_indexer", check_indexer)
    llm = LLM(path, backend="hip_gfx1151", max_sequence_length=2304)
    try:
        sentence = ("A lantern lit the path from the river to the old stone bridge. "
                    "The wind carried the sound of water through the pines.\n")
        suffix = llm.tokenize("\nThe capital city of Japan is")
        prefix = llm.tokenize(sentence * 110)
        ids = (*prefix[:2061 - len(suffix)], *suffix)
        assert len(ids) == 2061
        (out,) = llm.generate_detailed([ids], SamplingParams(max_tokens=3, temperature=0))
        assert observed == checkpoints
        assert len(wrapped) == 30 and len(sparse) == 12
        assert out.prompt_tokens == len(ids)
        assert len(out.generated_token_ids) == 3
        assert out.finish_details.sampler_mode == "greedy_fast"
        assert len(offsets) == (len(ids) + 2) * 4 * 16
    finally:
        llm.close()
