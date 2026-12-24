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
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.runtime import qwen35_gguf_solospec as solospec
from hipengine.speculative import solospec_cycle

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

        draft = solospec.draft_block(
            session,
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
        causal = solospec.draft_block(
            session,
            BLOCK,
            bidirectional=False,
            capture_lm_head_logits=True,
        )
        bidirectional = solospec.draft_block(
            session,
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

        lora = solospec.load_solospec_lora_state(session, ADAPTER, max_rows=32)
        with_lora = solospec.draft_block(
            session,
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
            solospec.draft_block(
                session,
                rows_block,
                bidirectional=True,
                lora_state=state,
                capture_lm_head_logits=False,
            )
            times = []
            for _ in range(5):
                session.runtime.device_synchronize()
                started = time.perf_counter()
                solospec.draft_block(
                    session,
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
            proposal = solospec.propose_draft_block(
                session,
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
            lora = solospec.load_solospec_lora_state(session, ADAPTER, max_rows=32)
            width = 32
            input_tokens = [pending] + [MASK_TOKEN_ID] * (width - 1)
            full = solospec.draft_block(
                session,
                input_tokens,
                bidirectional=True,
                lora_state=lora,
                capture_lm_head_logits=True,
            )
            proposal = solospec.propose_draft_block(
                session,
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


def _greedy_ar_tokens(
    session,
    prompt_ids,
    max_new_tokens: int,
    *,
    stop_ids=STOP_IDS,
    eos_token_id: int | None = 248046,
) -> list[int]:
    session.reset()
    prefill = session.prefill(
        prompt_ids, return_logits=False, capture_hidden_seed_fp32=True
    )
    pending = int(prefill.token_id)
    output: list[int] = []
    for _ in range(max_new_tokens):
        output.append(pending)
        if pending in stop_ids or (
            eos_token_id is not None and pending == int(eos_token_id)
        ):
            break
        pending = int(session.step(pending, return_logits=False).token_id)
    return output


def test_solospec_cycle_exact_greedy_parity_and_stop(session, monkeypatch) -> None:
    from hipengine.speculative.solospec_cycle import (
        iter_solospec_cycle,
        run_solospec_cycle,
    )

    prompts = _fixed_chat_prompts()
    lora = solospec.load_solospec_lora_state(session, ADAPTER, max_rows=32)
    try:
        # Real proposals on the capital and code prompts reach EOS inside the
        # first 32-row draft block; output must match greedy AR including the
        # stop token and finish reason.
        for prompt_index in (0, 2):
            prompt_ids = prompts[prompt_index]
            ar_tokens = _greedy_ar_tokens(session, prompt_ids, 48)
            session.reset()
            steps = iter_solospec_cycle(
                session,
                lora,
                prompt_ids=prompt_ids,
                max_new_tokens=48,
                width=32,
                mask_token_id=MASK_TOKEN_ID,
                stop_ids=STOP_IDS,
                eos_token_id=248046,
                ignore_eos=False,
            )
            assert next(steps) is None
            updates = list(steps)
            result = updates[-1]
            print(
                f"solospec cycle prompt={prompt_index} "
                f"tokens={result['output_ids']} cycles={result['draft_forwards']} "
                f"accepted={result['diagnostics']['accepted_draft_tokens']}/"
                f"{result['diagnostics']['proposed_draft_tokens']} finish={result['finish_reason']} "
                f"eos={result['eos_token_id']}"
            )
            assert result["finished"] is True
            assert result["finish_reason"] == "stop"
            assert result["eos_token_id"] in STOP_IDS
            assert result["output_ids"] == ar_tokens
            assert len(result["output_ids"]) < 32

        # Forced full acceptance, first-position rejection, and middle rejection
        # use synthetic proposals so each branch is deterministic while the
        # target verify/commit path remains real.
        ar = _greedy_ar_tokens(session, prompts[1], 8)
        assert len(ar) == 8 and ar[-1] not in STOP_IDS
        start_pos = len(prompts[1])
        commits: list[tuple[int, int]] = []
        original_commit = session._commit_verify_linear_state_row

        def recording_commit(row_index, *, position, stream=0):
            commits.append((int(row_index), int(position)))
            return original_commit(row_index, position=position, stream=stream)

        monkeypatch.setattr(
            session, "_commit_verify_linear_state_row", recording_commit
        )

        # Full acceptance: all B-1 drafts match and the block fills the length.
        width = 6
        full_drafts = ar[1:6]

        def full_proposal(pending, *, width, mask_token_id, lora_state):
            assert int(pending) == ar[0]
            return SimpleNamespace(proposal_token_ids=list(full_drafts))

        monkeypatch.setattr(
            solospec_cycle, "propose_draft_block",
            lambda _session, *args, **kwargs: full_proposal(*args, **kwargs))
        commits.clear()
        full = run_solospec_cycle(
            session,
            lora,
            prompt_ids=prompts[1],
            max_new_tokens=6,
            width=width,
            mask_token_id=MASK_TOKEN_ID,
        )
        assert full["output_ids"] == ar[:6]
        assert full["diagnostics"]["accepted_draft_tokens"] == width - 1
        assert full["draft_forwards"] == 1
        assert full["finish_reason"] == "length"
        assert commits == [(width - 1, start_pos + width)]

        # First-position rejection: every cycle emits only its pending token.
        width = 5
        first_index = 0

        def first_reject_proposal(pending, *, width, mask_token_id, lora_state):
            nonlocal first_index
            assert int(pending) == ar[first_index]
            wrong = 0 if ar[first_index + 1] != 0 else 1
            first_index += 1
            return SimpleNamespace(
                proposal_token_ids=[wrong] + [0] * (width - 2)
            )

        monkeypatch.setattr(
            solospec_cycle, "propose_draft_block",
            lambda _session, *args, **kwargs: first_reject_proposal(*args, **kwargs))
        commits.clear()
        first = run_solospec_cycle(
            session,
            lora,
            prompt_ids=prompts[1],
            max_new_tokens=4,
            width=width,
            mask_token_id=MASK_TOKEN_ID,
        )
        assert first["output_ids"] == ar[:4]
        assert first["diagnostics"]["accepted_draft_tokens"] == 0
        assert first["draft_forwards"] == 4
        assert first["finish_reason"] == "length"
        assert commits == [(0, start_pos + i + 1) for i in range(4)]

        # Middle rejection: accept two drafts, reject the third, then emit the
        # corrected bonus token in the next cycle.
        width = 6
        middle_calls = 0

        def middle_reject_proposal(pending, *, width, mask_token_id, lora_state):
            nonlocal middle_calls
            if middle_calls == 0:
                assert int(pending) == ar[0]
                wrong = 0 if ar[3] != 0 else 1
                drafts = [ar[1], ar[2], wrong] + [0] * (width - 4)
            else:
                assert int(pending) == ar[3]
                drafts = [0] * (width - 1)
            middle_calls += 1
            return SimpleNamespace(proposal_token_ids=drafts)

        monkeypatch.setattr(
            solospec_cycle, "propose_draft_block",
            lambda _session, *args, **kwargs: middle_reject_proposal(*args, **kwargs))
        commits.clear()
        middle = run_solospec_cycle(
            session,
            lora,
            prompt_ids=prompts[1],
            max_new_tokens=4,
            width=width,
            mask_token_id=MASK_TOKEN_ID,
        )
        assert middle["output_ids"] == ar[:4]
        assert middle["diagnostics"]["accepted_draft_tokens"] == 2
        assert middle["draft_forwards"] == 2
        assert middle["finish_reason"] == "length"
        assert commits == [(2, start_pos + 3), (0, start_pos + 4)]
    finally:
        if lora is not None:
            lora.close()


def _linear_state_bytes(session) -> list[np.ndarray]:
    from hipengine.core.memory import DeviceBuffer, copy_device_to_host, host_array_ptr

    snapshot = session._linear_state_snapshot()
    try:
        arrays = []
        for state, _ in snapshot:
            nbytes = int(state.nbytes)
            host = np.empty((nbytes,), dtype=np.uint8)
            copy_device_to_host(
                host_array_ptr(host),
                DeviceBuffer(state.ptr, nbytes),
                nbytes,
                runtime=session.runtime,
            )
            arrays.append(host)
        return arrays
    finally:
        session._free_linear_state_snapshot(snapshot)


def _live_kv_bytes(session) -> list[np.ndarray]:
    from hipengine.core.memory import DeviceBuffer, copy_device_to_host, host_array_ptr

    owner = session._target_scratch_owner
    assert owner is not None
    live = int(session.position)
    arrays = []
    for buffer in (*owner.full_key_caches, *owner.full_value_caches):
        if buffer is None:
            continue
        row_nbytes = int(buffer.nbytes) // int(owner.max_positions)
        nbytes = live * row_nbytes
        host = np.empty((nbytes,), dtype=np.uint8)
        copy_device_to_host(
            host_array_ptr(host),
            DeviceBuffer(buffer.ptr, nbytes),
            nbytes,
            runtime=session.runtime,
        )
        arrays.append(host)
    return arrays


def _probe_step_logits(session, token_id: int = 12345) -> tuple[int, np.ndarray]:
    result = session.step(int(token_id), return_logits=True)
    return int(result.token_id), np.asarray(result.logits, dtype=np.float32).copy()


def _assert_cycle_matches_fresh_ar_decode(
    session, prompt_ids, emitted: list[int], *, probe_token: int = 12345
) -> None:
    cycle_position = int(session.position)
    cycle_linear = _linear_state_bytes(session)
    cycle_kv = _live_kv_bytes(session)
    cycle_token, cycle_logits = _probe_step_logits(session, probe_token)

    def compare_baseline(label: str, setup) -> None:
        session.reset()
        setup()
        assert int(session.position) == cycle_position == len(prompt_ids) + len(emitted)
        fresh_linear = _linear_state_bytes(session)
        fresh_kv = _live_kv_bytes(session)
        fresh_token, fresh_logits = _probe_step_logits(session, probe_token)
        assert len(cycle_linear) == len(fresh_linear), label
        for left, right in zip(cycle_linear, fresh_linear, strict=True):
            np.testing.assert_array_equal(left, right)
        assert len(cycle_kv) == len(fresh_kv), label
        for left, right in zip(cycle_kv, fresh_kv, strict=True):
            np.testing.assert_array_equal(left, right)
        assert cycle_token == fresh_token, label
        np.testing.assert_array_equal(cycle_logits, fresh_logits)

    # Fresh AR reference: prefill the prompt, then decode the emitted tokens.
    def fresh_ar() -> None:
        session.prefill(
            list(prompt_ids), return_logits=False, capture_hidden_seed_fp32=True
        )
        for token in emitted:
            session.step(int(token), return_logits=False)

    compare_baseline("fresh AR decode", fresh_ar)

    # Fresh verifier reference with no draft pass and no rejected rows.
    def fresh_verify() -> None:
        session.prefill(
            list(prompt_ids), return_logits=False, capture_hidden_seed_fp32=True
        )
        start = int(session.position)
        session.verify_target_block(
            list(emitted),
            bulk_attention_mode="native",
            capture_linear_state_rows=True,
            defer_linear_state_commit=True,
        )
        session._commit_verify_linear_state_row(
            len(emitted) - 1, position=start + len(emitted)
        )

    compare_baseline("fresh verifier commit", fresh_verify)


def test_solospec_cycle_state_isolation_matches_fresh_ar(session, monkeypatch) -> None:
    from hipengine.speculative.solospec_cycle import run_solospec_cycle

    prompts = _fixed_chat_prompts()
    lora = solospec.load_solospec_lora_state(session, ADAPTER, max_rows=32)
    try:
        # A real stop cycle leaves 32-row draft/verify KV rows beyond the
        # committed cursor. Committed linear state, live KV, and next-token
        # logits must match a fresh AR run over the emitted prefix exactly.
        stopped = run_solospec_cycle(
            session,
            lora,
            prompt_ids=prompts[0],
            max_new_tokens=48,
            width=32,
            mask_token_id=MASK_TOKEN_ID,
            stop_ids=STOP_IDS,
            eos_token_id=248046,
            ignore_eos=False,
        )
        assert stopped["finish_reason"] == "stop"
        stopped_tokens = list(stopped["output_ids"])
        assert len(stopped_tokens) < 32
        _assert_cycle_matches_fresh_ar_decode(session, prompts[0], stopped_tokens)

        # Multi-cycle accept/reject/full-acceptance sequence on the code prompt.
        ar = _greedy_ar_tokens(session, prompts[2], 12)
        assert len(ar) == 12 and ar[-1] not in STOP_IDS
        calls = [0]

        def fake_proposal(pending, *, width, mask_token_id, lora_state):
            index = calls[0]
            calls[0] += 1
            if index == 0:
                assert int(pending) == ar[0]
                wrong = 0 if ar[3] != 0 else 1
                drafts = [ar[1], ar[2], wrong] + [0] * (width - 4)
            elif index == 1:
                assert int(pending) == ar[3]
                wrong = 0 if ar[4] != 0 else 1
                drafts = [wrong] + [0] * (width - 2)
            else:
                assert int(pending) == ar[4]
                drafts = ar[5:5 + (width - 1)]
            return SimpleNamespace(proposal_token_ids=drafts)

        monkeypatch.setattr(
            solospec_cycle, "propose_draft_block",
            lambda _session, *args, **kwargs: fake_proposal(*args, **kwargs))
        multi = run_solospec_cycle(
            session,
            lora,
            prompt_ids=prompts[2],
            max_new_tokens=10,
            width=6,
            mask_token_id=MASK_TOKEN_ID,
        )
        assert multi["output_ids"] == ar[:10]
        assert multi["draft_forwards"] == 3
        _assert_cycle_matches_fresh_ar_decode(session, prompts[2], ar[:10])

        # Single-shot AR prefill over the same prefix predicts the same next
        # token id (route arithmetic differs slightly from decode, as measured).
        session.reset()
        fresh_prefill = session.prefill(
            list(prompts[2]) + ar[:10],
            return_logits=False,
            capture_hidden_seed_fp32=True,
        )
        assert int(fresh_prefill.token_id) == ar[10]
        print(
            f"solospec state isolation: stopped_prefix={len(stopped_tokens)} "
            f"multi_cycle_prefix={len(ar[:10])} exact_state_kv_logits_vs_fresh_ar_decode"
        )
    finally:
        if lora is not None:
            lora.close()
