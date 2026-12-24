"""Sampled DFlash2 must draw each token from the target row that belongs to it."""

import os
from pathlib import Path

import numpy as np
import pytest

from hipengine import LLM, SamplingParams
from hipengine.runtime.verify_logits import VerifiedLogits
from tests.test_live_gguf_int8_mtp import _MODEL, _SCORE_BOUND, _hip_available, _step_scores

_SNAPSHOTS = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub")).joinpath(
    "models--z-lab--Qwen3.8-27B-DFlash2", "snapshots")
_DRAFTS = sorted(_SNAPSHOTS.glob("*/model.safetensors"))

pytestmark = pytest.mark.skipif(
    not _hip_available() or not _MODEL.is_file() or not _DRAFTS,
    reason="HIP, the GGUF model or the DFlash2 drafter is unavailable",
)


def test_sampled_rows_match_plain_decoding(monkeypatch):
    rows, sessions = [], []
    read = VerifiedLogits.read

    def recording(self, row, *, runtime):
        logits = read(self, row, runtime=runtime)
        rows.append((row, logits.copy()))
        sessions.append(self.session)
        return logits

    monkeypatch.setattr(VerifiedLogits, "read", recording)
    llm = LLM(model=str(_MODEL), speculative_provider="dflash2",
              draft_model=str(_DRAFTS[-1].parent), max_sequence_length=1024)
    try:
        prompt = "Write a Python function that merges two sorted lists, with one example.\n"
        output = llm.generate_speculative_detailed(
            [prompt], SamplingParams(temperature=0.8, seed=7, max_tokens=48, ignore_eos=True))[0]
        tokens = [int(token) for token in output.generated_token_ids]
        # The prefill draws the first token; every later one reads its own row.
        assert len(tokens) == 48 and len(rows) == 47
        assert max(row for row, _ in rows) >= 1, "no draft was accepted"

        session = sessions[0]
        prompt_ids = tuple(int(token) for token in llm.tokenize(prompt))
        session.reset()
        session.prefill(prompt_ids, use_bulk=True, return_logits=False)
        gaps, neighbours, previous = [], [], None
        for token, (_, logits) in zip(tokens, rows):
            expected = _step_scores(session, token)
            gaps.append(float(np.abs(logits - expected).max()))
            if previous is not None:
                neighbours.append(float(np.abs(logits - previous).max()))
            previous = expected
        print(f"own row {max(gaps):.3f}, neighbouring row at least {min(neighbours):.3f}")
        assert max(gaps) < _SCORE_BOUND < min(neighbours)
    finally:
        llm.close()
