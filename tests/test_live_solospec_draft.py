"""Live GPU checks for the SoloSpec draft block on Qwen3.8-27B GGUF.

Covers campaign items S1.2 (causal draft parity and state isolation) and S2.1
(bidirectional LoRA draft, state isolation, and rows=8/16 timing on/off).
"""

from __future__ import annotations

import ctypes
import os
import statistics
import time
from pathlib import Path

import numpy as np
import pytest

MODEL = Path("/models/gguf/cross-182329/dense/Qwen3.8-27B-Q4_K_M.gguf")
ADAPTER = Path("/models/solospec/Qwen3.8-27B-SoloSpec")
SEED = [1, 2, 13, 14, 198, 264, 374, 11, 323, 279, 304, 369, 429, 1, 13, 198]
BLOCK = [101, 202, 303, 404, 505, 606, 707, 808]
BLOCK16 = BLOCK + [909, 1010, 1111, 1212, 1313, 1414, 1515, 1616]
MASK_TOKEN_ID = 248063
STOP_IDS = frozenset((248044, 248046))


def _require_hip_arch() -> str:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        pytest.skip("HIP runtime is not available")
    from hipengine.kernels.backends import (
        HIP_TARGET_ARCH_BACKEND,
        detect_hip_target_arches,
    )

    for arch in detect_hip_target_arches():
        if arch in HIP_TARGET_ARCH_BACKEND:
            return arch
    pytest.skip("no supported HIP target arch detected")


@pytest.fixture(scope="module")
def session():
    if not MODEL.exists():
        pytest.skip(f"local GGUF fixture not found: {MODEL}")
    arch = _require_hip_arch()
    os.environ.setdefault("HIPENGINE_HIP_ARCH", arch)
    from hipengine.runtime.qwen35_gguf_runner import Qwen35GGUFResidentSession

    with Qwen35GGUFResidentSession(
        MODEL,
        max_sequence_length=128,
        target_verifier_production_q4_rowtile=True,
        target_verifier_prefill_gdn_capture=True,
    ) as resident:
        yield resident


def _assert_linear_state_matches_snapshot(session, snapshot) -> None:
    from hipengine.core.memory import DeviceBuffer, copy_device_to_host, host_array_ptr

    runtime = session.runtime
    for state, backup in snapshot:
        state_host = np.empty((int(state.nbytes),), dtype=np.uint8)
        backup_host = np.empty((int(backup.nbytes),), dtype=np.uint8)
        copy_device_to_host(
            host_array_ptr(state_host),
            DeviceBuffer(state.ptr, int(state.nbytes)),
            int(state.nbytes),
            runtime=runtime,
        )
        copy_device_to_host(
            host_array_ptr(backup_host),
            DeviceBuffer(backup.ptr, int(backup.nbytes)),
            int(backup.nbytes),
            runtime=runtime,
        )
        assert np.array_equal(state_host, backup_host)


def _assert_committed_position(session, expected: int) -> None:
    assert int(session._position) == expected
    assert int(session.scratch.position_host[0]) == expected
    assert int(session.scratch.context_host[0]) == expected + 1


def test_draft_block_causal_parity_and_state_isolation(session) -> None:
    session.prefill(SEED, return_logits=False, capture_hidden_seed_fp32=True)
    pos = int(session._position)
    snapshot = session._linear_state_snapshot()
    try:
        baseline = session.verify_target_block(
            BLOCK,
            capture_pre_output_norm_hidden=True,
            capture_lm_head_logits=True,
        )
        session._restore_linear_state_snapshot(snapshot, position=pos)

        draft = session.draft_block(
            BLOCK,
            bidirectional=False,
            capture_pre_output_norm_hidden=True,
            capture_lm_head_logits=True,
        )
        _assert_committed_position(session, pos)
        _assert_linear_state_matches_snapshot(session, snapshot)
        assert draft.token_ids == baseline.token_ids
        assert np.all(np.isfinite(draft.hidden_seeds))
        assert np.all(np.isfinite(draft.lm_head_logits_f32))
        assert np.array_equal(draft.hidden_seeds, baseline.hidden_seeds)
        assert np.array_equal(
            draft.pre_output_norm_hidden, baseline.pre_output_norm_hidden
        )
        assert np.array_equal(
            draft.lm_head_logits_f32, baseline.lm_head_logits_f32
        )
        hidden_max_diff = float(
            np.max(np.abs(draft.hidden_seeds - baseline.hidden_seeds))
        )
        pre_norm_max_diff = float(
            np.max(
                np.abs(
                    draft.pre_output_norm_hidden
                    - baseline.pre_output_norm_hidden
                )
            )
        )
        logits_max_diff = float(
            np.max(
                np.abs(
                    draft.lm_head_logits_f32 - baseline.lm_head_logits_f32
                )
            )
        )
        print(
            f"causal draft vs verify: tokens={draft.token_ids} "
            f"hidden_max_diff={hidden_max_diff:.6g} "
            f"pre_norm_max_diff={pre_norm_max_diff:.6g} "
            f"logits_max_diff={logits_max_diff:.6g}"
        )

        session._restore_linear_state_snapshot(snapshot, position=pos)
        after = session.verify_target_block(
            BLOCK,
            capture_pre_output_norm_hidden=True,
            capture_lm_head_logits=True,
        )
        assert after.token_ids == baseline.token_ids
        assert np.array_equal(after.hidden_seeds, baseline.hidden_seeds)
        assert np.array_equal(
            after.pre_output_norm_hidden, baseline.pre_output_norm_hidden
        )
        assert np.array_equal(
            after.lm_head_logits_f32, baseline.lm_head_logits_f32
        )
    finally:
        session._free_linear_state_snapshot(snapshot)


def test_draft_block_bidirectional_lora_and_state_isolation(session) -> None:
    session.prefill(SEED, return_logits=False, capture_hidden_seed_fp32=True)
    pos = int(session._position)
    snapshot = session._linear_state_snapshot()
    lora = None
    try:
        causal = session.draft_block(
            BLOCK,
            bidirectional=False,
            capture_lm_head_logits=True,
        )
        bidirectional = session.draft_block(
            BLOCK,
            bidirectional=True,
            capture_lm_head_logits=True,
        )
        _assert_committed_position(session, pos)
        _assert_linear_state_matches_snapshot(session, snapshot)
        assert np.all(np.isfinite(bidirectional.lm_head_logits_f32))
        assert not np.allclose(
            bidirectional.lm_head_logits_f32,
            causal.lm_head_logits_f32,
            atol=1e-5,
            rtol=1e-5,
        )
        assert not np.allclose(
            bidirectional.lm_head_logits_f32[0],
            causal.lm_head_logits_f32[0],
            atol=1e-5,
            rtol=1e-5,
        )

        lora = session.load_solospec_lora_state(ADAPTER, max_rows=32)
        with_lora = session.draft_block(
            BLOCK,
            bidirectional=True,
            lora_state=lora,
            capture_lm_head_logits=True,
        )
        _assert_committed_position(session, pos)
        _assert_linear_state_matches_snapshot(session, snapshot)
        assert np.all(np.isfinite(with_lora.lm_head_logits_f32))
        assert not np.allclose(
            with_lora.lm_head_logits_f32,
            bidirectional.lm_head_logits_f32,
            atol=1e-5,
            rtol=1e-5,
        )
        assert not np.allclose(
            with_lora.lm_head_logits_f32[0],
            bidirectional.lm_head_logits_f32[0],
            atol=1e-5,
            rtol=1e-5,
        )

        def _measure(rows_block, *, use_lora: bool) -> float:
            state = lora if use_lora else None
            session.draft_block(
                rows_block,
                bidirectional=True,
                lora_state=state,
                capture_lm_head_logits=False,
            )
            times = []
            for _ in range(5):
                session.runtime.device_synchronize()
                started = time.perf_counter()
                session.draft_block(
                    rows_block,
                    bidirectional=True,
                    lora_state=state,
                    capture_lm_head_logits=False,
                )
                times.append((time.perf_counter() - started) * 1000.0)
            return statistics.median(times)

        timings = {}
        for rows, rows_block in ((8, BLOCK), (16, BLOCK16)):
            off_ms = _measure(rows_block, use_lora=False)
            on_ms = _measure(rows_block, use_lora=True)
            timings[rows] = (off_ms, on_ms)
            print(f"bidirectional draft rows={rows}: off={off_ms:.3f} ms on={on_ms:.3f} ms")
        assert all(off > 0 and on > 0 for off, on in timings.values())
    finally:
        if lora is not None:
            lora.close()
        session._free_linear_state_snapshot(snapshot)


def _fixed_chat_prompts() -> tuple[list[int], ...]:
    from hipengine.loading.gguf import scan_gguf
    from hipengine.tokenization.gguf import Qwen35GGUFTokenizer

    tokenizer = Qwen35GGUFTokenizer.from_gguf_info(scan_gguf(MODEL))
    # Qwen3.8-27B SoloSpec training and evaluation use thinking off, which
    # renders an empty think block before the assistant content.
    texts = (
        "<|im_start|>user\nThe capital of France is<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "<|im_start|>user\nWrite a short poem about the sea.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "<|im_start|>user\nWrite a Python function named add that returns a + b:\n\ndef add(a, b):\n    return<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    )
    return tuple(tokenizer.encode(text, allow_special=True) for text in texts)


def _run_chain_acceptance(
    session, lora, prompt_ids: list[int], *, width: int, max_new_tokens: int
) -> dict[str, float]:
    prefill = session.prefill(
        prompt_ids, return_logits=False, capture_hidden_seed_fp32=True
    )
    pending = int(prefill.token_id)
    generated = 0
    cycles = 0
    proposed_draft_tokens = 0
    accepted_draft_tokens = 0
    checked_isolation = False
    while generated < max_new_tokens:
        pos = int(session._position)
        snapshot = session._linear_state_snapshot()
        try:
            proposal = session.propose_draft_block(
                pending,
                width=width,
                mask_token_id=MASK_TOKEN_ID,
                lora_state=lora,
            )
            assert proposal.input_token_ids == [pending] + [MASK_TOKEN_ID] * (width - 1)
            assert len(proposal.proposal_token_ids) == width - 1
            assert proposal.hidden_seeds.shape == (width - 1, session.runner.hidden_size)
            assert np.all(np.isfinite(proposal.hidden_seeds))
            assert MASK_TOKEN_ID not in proposal.proposal_token_ids
            if not checked_isolation:
                _assert_committed_position(session, pos)
                _assert_linear_state_matches_snapshot(session, snapshot)
                checked_isolation = True
            verify_input = [pending] + proposal.proposal_token_ids
            verified = session.verify_target_block(verify_input)
            accepted = 0
            for draft_token, target_token in zip(
                proposal.proposal_token_ids, verified.token_ids
            ):
                if draft_token != target_token:
                    break
                accepted += 1
            emitted = verify_input[: 1 + accepted]
            bonus = int(verified.token_ids[accepted])
            proposed_draft_tokens += width - 1
            accepted_draft_tokens += accepted
            cycles += 1
            terminal = next(
                (token for token in emitted if token in STOP_IDS), None
            )
            visible = emitted if terminal is None else emitted[: emitted.index(terminal)]
            generated += len(visible)
            session._restore_linear_state_snapshot(snapshot, position=pos)
            if visible:
                session.verify_target_block(visible, advance_state_only=True)
            pending = bonus
            if terminal is not None or pending in STOP_IDS:
                break
            if generated >= max_new_tokens:
                break
        finally:
            session._free_linear_state_snapshot(snapshot)
    return {
        "generated": generated,
        "cycles": cycles,
        "proposed_draft_tokens": proposed_draft_tokens,
        "accepted_draft_tokens": accepted_draft_tokens,
    }


def test_draft_proposals_and_chain_acceptance(session) -> None:
    prompts = _fixed_chat_prompts()
    lora = None
    try:
        prefill = session.prefill(
            SEED, return_logits=False, capture_hidden_seed_fp32=True
        )
        pending = int(prefill.token_id)
        pos = int(session._position)
        snapshot = session._linear_state_snapshot()
        try:
            lora = session.load_solospec_lora_state(ADAPTER, max_rows=32)
            width = 32
            input_tokens = [pending] + [MASK_TOKEN_ID] * (width - 1)
            full = session.draft_block(
                input_tokens,
                bidirectional=True,
                lora_state=lora,
                capture_lm_head_logits=True,
            )
            proposal = session.propose_draft_block(
                pending,
                width=width,
                mask_token_id=MASK_TOKEN_ID,
                lora_state=lora,
                capture_lm_head_logits=True,
            )
            _assert_committed_position(session, pos)
            _assert_linear_state_matches_snapshot(session, snapshot)
            assert proposal.input_token_ids == input_tokens
            assert proposal.lm_head_logits_f32 is not None
            assert proposal.lm_head_logits_f32.shape == (
                width - 1,
                session.runner.vocab_size,
            )
            assert np.array_equal(
                proposal.lm_head_logits_f32, full.lm_head_logits_f32[1:]
            )
            assert np.array_equal(proposal.hidden_seeds, full.hidden_seeds[1:])
            suppressed = proposal.lm_head_logits_f32.copy()
            suppressed[:, MASK_TOKEN_ID] = -np.inf
            expected = np.argmax(suppressed, axis=-1).tolist()
            assert proposal.proposal_token_ids == expected
            print(
                f"solospec chain proposals width={width}: "
                f"lm_head_rows={proposal.lm_head_logits_f32.shape[0]} "
                f"slice_parity=exact"
            )
        finally:
            if lora is not None:
                session._restore_linear_state_snapshot(snapshot, position=pos)
            session._free_linear_state_snapshot(snapshot)

        for prompt_index, prompt_ids in enumerate(prompts):
            stats = _run_chain_acceptance(
                session, lora, prompt_ids, width=32, max_new_tokens=48
            )
            rate = stats["accepted_draft_tokens"] / stats["proposed_draft_tokens"]
            accepted_per_cycle = stats["accepted_draft_tokens"] / stats["cycles"]
            tokens_per_cycle = stats["generated"] / stats["cycles"]
            print(
                f"solospec chain prompt={prompt_index} "
                f"generated={stats['generated']:.0f} cycles={stats['cycles']:.0f} "
                f"accepted={stats['accepted_draft_tokens']:.0f}/"
                f"{stats['proposed_draft_tokens']:.0f} "
                f"rate={rate:.4f} accepted_drafts_per_cycle={accepted_per_cycle:.3f} "
                f"tokens_per_cycle={tokens_per_cycle:.3f}"
            )
            assert stats["cycles"] > 0
            assert stats["generated"] > 0
            assert 0.0 <= rate <= 1.0
            # Regression guard for the GGUF GDN V-head remap: unpermuted GDN
            # LoRA A collapsed these prompts below 0.7 accepted drafts/cycle.
            assert accepted_per_cycle >= 1.0
            assert tokens_per_cycle >= 1.5
    finally:
        if lora is not None:
            lora.close()
