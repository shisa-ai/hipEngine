"""Drafts that a Qwen GGUF request copies from its own text, on a real model."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from tests._rocm_guard import hip_runtime_available

MODELS = [Path(path) for path in os.environ.get(
    "HIPENGINE_TEST_COPY_MODELS",
    "/models/gguf/Qwen3.8-27B-Q4_K_M.gguf,/models/gguf/Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf",
).split(",")]
pytestmark = pytest.mark.skipif(not hip_runtime_available(), reason="needs a HIP device")
LINES = "\n".join(f"{i}. Shelf {i * 37 % 91} holds {i * 13 % 50} boxes of {('bolts', 'nuts', 'washers')[i % 3]}."
                  for i in range(1, 56))


@pytest.mark.parametrize("model", MODELS, ids=lambda path: path.stem)
def test_copied_drafts_keep_the_tokens_and_the_draft_layer(model, monkeypatch):
    """Greedy and sampled, across the 1,024-token step where the target changes its graph."""
    if not model.exists():
        pytest.skip(f"{model} is not here")
    from hipengine import LLM, SamplingParams
    from hipengine.core.hip import HipMemcpyKind
    from hipengine.core.memory import host_array_ptr
    from hipengine.generation.qwen35_gguf_mtp2 import Qwen35GGUFMTP2Adapter as Adapter

    copied, read, recover = [], Adapter._read_copied_tokens, Adapter.recover_cycle_failure
    failures = []

    def row(target, ptr):
        out = np.empty(int(target.runner.hidden_size), np.uint16)
        target.runtime.memcpy(host_array_ptr(out), ptr, out.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
        return out

    def checked(self, state, target, prepared, *, accepted_count):
        if prepared.native_device_accept_commit:
            rows = state.verifier.checked_hidden_rows(prepared)
            # The graph has committed the row of the last accepted token by now.
            np.testing.assert_array_equal(
                row(target, rows.ptr + accepted_count * rows.shape[-1] * 2), row(target, target.last_target_hidden.ptr))
        read(self, state, target, prepared, accepted_count=accepted_count)
        copied.append((int(state.proposal_context.root_positions[0]), accepted_count))

    monkeypatch.setattr(Adapter, "_read_copied_tokens", checked)
    monkeypatch.setattr(Adapter, "recover_cycle_failure",
                        lambda self, plan, error: failures.append(error) or recover(self, plan, error))
    built = Adapter._copied_proposal
    llm = LLM(str(model), max_sequence_length=4096, max_active_requests=1)
    try:
        prompt = llm._get_text_generator().render_chat_prompt(
            [{"role": "user", "content": f"Repeat this list word for word, nothing else.\n\n{LINES}"}],
            enable_thinking=False)
        for temperature in (0.0, 0.7):
            answers = []
            for copies in (True, False):
                monkeypatch.setattr(Adapter, "_copied_proposal", built if copies else lambda self, *args, **kwargs: None)
                copied.clear()
                output, = llm.generate_detailed([prompt], SamplingParams(
                    temperature=temperature, seed=3, max_tokens=256, ignore_eos=True, speculative_mtp=True))
                answers.append(output.generated_token_ids)
                if copies:
                    assert len(copied) >= 8 and sum(count for _at, count in copied) >= 6 * len(copied)
                    assert temperature or copied[0][0] < 1024 < copied[-1][0]  # The sampled answer leaves the list.
            assert answers[0] == answers[1]
        assert not failures
    finally:
        llm.close()


QWEN4 = [Path(path) for path in os.environ.get(
    "HIPENGINE_TEST_COPY_QWEN4_MODELS",
    "/models/gguf/unsloth-Qwen4-35B-A3B-UD-Q4_K_XL/UD-Q4_K_XL,"
    "/models/gguf/unsloth-Qwen3.8-Flash-Next-UD-Q4_K_XL/UD-Q4_K_XL",
).split(",")]


@pytest.mark.parametrize("model", QWEN4, ids=lambda path: path.parent.name)
def test_qwen4exp_copies_keep_the_tokens_and_the_draft_layer(model, monkeypatch):
    """The layer reads a checked copy in one pass, and has to end up as if it had read token by token."""
    if not model.exists():
        pytest.skip(f"{model} is not here")
    from hipengine import LLM, SamplingParams
    from hipengine.runtime.qwen4_exp_mtp import Qwen4ExpGGUFMTPDraftRunner as Draft

    read, copied = Draft.read_checked_tokens, []

    def last_row(draft):
        out = np.empty(draft.config.residual_width, np.uint16)
        copy_device_to_host(host_array_ptr(out), draft.last_hidden, out.nbytes, runtime=draft.runtime)
        return (out.astype(np.uint32) << 16).view(np.float32)

    def compared(self, tokens, rows, before):
        start = self.position
        for index, token in enumerate(tokens):
            self.forward(token, before if index == 0 else rows[index - 1], capture_logits=False,
                         capture_hidden_seed=False, capture_token_id=False, run_head=False)
        serial = last_row(self)
        self.trim(start)
        read(self, tokens, rows, before)
        batch = last_row(self)
        assert self.position == start + len(tokens)
        assert np.linalg.norm(batch - serial) <= 0.05 * np.linalg.norm(serial)
        copied.append(len(tokens))

    from hipengine.core.memory import copy_device_to_host, host_array_ptr
    llm = LLM(str(model), max_sequence_length=4096, max_active_requests=1)
    try:
        prompt = llm._get_text_generator().render_chat_prompt(
            [{"role": "user", "content": f"Repeat this list word for word, nothing else.\n\n{LINES}"}],
            enable_thinking=False)
        for temperature in (0.0, 0.7):
            answers = []
            for speculative in (True, False):
                monkeypatch.setattr(Draft, "read_checked_tokens", compared)
                copied.clear()
                output, = llm.generate_detailed([prompt], SamplingParams(
                    temperature=temperature, seed=3, max_tokens=128, ignore_eos=True, speculative_mtp=speculative))
                answers.append(output.generated_token_ids)
                assert not speculative or temperature or len(copied) >= 8 and max(copied) == 8
            assert temperature or answers[0] == answers[1]
    finally:
        llm.close()
