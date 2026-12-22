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
