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
SHORT = "\n".join(LINES.splitlines()[:8])


@pytest.mark.parametrize("model", MODELS, ids=lambda path: path.stem)
def test_copied_drafts_keep_the_tokens_and_the_draft_layer(model, monkeypatch):
    """Greedy and sampled, across the 1,024-token step where the target changes its graph."""
    if not model.exists():
        pytest.skip(f"{model} is not here")
    from hipengine import LLM, SamplingParams
    from hipengine.core.hip import HipMemcpyKind
    from hipengine.core.memory import host_array_ptr
    from hipengine.generation.qwen35_gguf_mtp2 import Qwen35GGUFMTP2Adapter as Adapter

    copied, limits, read, recover = [], set(), Adapter._read_copied_tokens, Adapter.recover_cycle_failure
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
        limits.add(self.copied_drafts)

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
                    assert len(copied) >= 8 and sum(count for _at, count in copied) >= 0.85 * max(limits) * len(copied)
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
    from hipengine.generation.qwen4_exp_request_drafts import RequestDrafts
    from hipengine.loading.qwen4_exp_mtp_gguf import discover_qwen4_exp_mtp_sidecar
    from hipengine.runtime.qwen4_exp_mtp import Qwen4ExpGGUFMTPDraftRunner as Draft

    read, follow, copied, late = Draft.read_checked_tokens, RequestDrafts.follow, [], []

    def followed(self, root, checked, *, accepted, **rest):
        if self._offer.copied:
            copied.append(accepted)
        follow(self, root, checked, accepted=accepted, **rest)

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
        late.append(len(tokens))

    from hipengine.core.memory import copy_device_to_host, host_array_ptr
    def asked(self, *args, prepare=RequestDrafts.prepare, **where):
        self.resting = False  # Prose after the list may not be worth drafting for, and then nobody reads the copies.
        return prepare(self, *args, **where)

    monkeypatch.setattr(RequestDrafts, "follow", followed)
    monkeypatch.setattr(RequestDrafts, "prepare", asked)
    # DFlash2 can win automatic selection, but it has no MTP state to catch up.
    head = discover_qwen4_exp_mtp_sidecar(model)
    if head is None:
        pytest.skip(f"requires an MTP head for {model}")
    llm = LLM(str(model), draft_model=str(head), max_sequence_length=4096, max_active_requests=1)
    try:
        prompt = llm._get_text_generator().render_chat_prompt(
            [{"role": "user", "content": "Repeat this list word for word. Then explain in three sentences how a "
                                         f"shop could use it.\n\n{SHORT}"}], enable_thinking=False)
        listed = len(llm.tokenize(SHORT)) - 4  # A check rounds its sums like no step does, so prose may part at a tie.
        for temperature in (0.0, 0.7):
            answers = []
            for speculative in (True, False):
                monkeypatch.setattr(Draft, "read_checked_tokens", compared)
                copied.clear()
                late.clear()
                output, = llm.generate_detailed([prompt], SamplingParams(
                    temperature=temperature, seed=3, max_tokens=256, ignore_eos=True, speculative_mtp=speculative))
                answers.append(output.generated_token_ids)
                # The layer reads the copies together, once it is asked to draft again.
                if speculative and not temperature:
                    assert sum(copied) >= 64 and max(copied) > 8, copied
                    assert late and max(late) >= 64, late
            assert temperature or answers[0][:listed] == answers[1][:listed]
    finally:
        llm.close()
