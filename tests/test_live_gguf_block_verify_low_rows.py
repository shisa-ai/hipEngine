"""GPU exactness gate for B1/B2 block verify (--target-block-min-rows 2).

verify_target_block must be bit-exact vs the trusted serial-exact reference at
rows 2 and 3 (below the historical ssm_conv_kernel=4 gate) before block verify is
allowed at small budgets. Skips without HIP or the local 35B MoE GGUF fixture.
"""
from __future__ import annotations

import ctypes
from pathlib import Path

import pytest

MODEL = Path("/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf")
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason=f"local GGUF fixture not found: {MODEL}")

SEED = [1, 2, 13, 14, 198, 264, 374, 11, 323, 279, 304, 369, 429, 1, 13, 198]


def test_block_verify_matches_serial_exact_below_conv_kernel(
    monkeypatch: pytest.MonkeyPatch,
    hip_test_target_arch: str,
) -> None:
    monkeypatch.setenv("HIPENGINE_GGUF_DECODE_REPACK", "1")
    monkeypatch.setenv("HIPENGINE_HIP_ARCH", hip_test_target_arch)
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        pytest.skip("HIP runtime is not available")

    from hipengine.runtime.qwen35_gguf_runner import Qwen35GGUFResidentSession
    # Re-assert kernel registrations (idempotent) so this full-verify test is robust
    # to running after other GPU tests in the same process that may have perturbed
    # the module-global kernel registry.
    from hipengine.kernels.hip_gfx1100.moe.router import register_qwen35_router_kernels
    register_qwen35_router_kernels()

    with Qwen35GGUFResidentSession(MODEL, use_wmma_prefill=True, use_gemv_decode=True) as session:
        session.prefill(SEED, return_logits=False, capture_hidden_seed_fp32=True)
        last = SEED[-1]
        gen = []
        for _ in range(20):
            r = session.step(last, return_logits=False, capture_hidden_seed_fp32=True)
            last = int(r.token_id)
            gen.append(last)
        pos = int(session._position)
        pool = [last] + gen[-6:]
        snap = session._linear_state_snapshot()
        failures = []
        try:
            for rows in (2, 3, 4):
                block_inputs = pool[:rows]
                session._restore_linear_state_snapshot(snap, position=pos)
                ref = [int(t) for t in session.verify_target_block_serial_exact(block_inputs).token_ids]
                for mode in ("bulk", "native"):
                    session._restore_linear_state_snapshot(snap, position=pos)
                    got = [
                        int(t)
                        for t in session.verify_target_block(
                            block_inputs, bulk_attention_mode=mode, use_wmma_prefill=False
                        ).token_ids
                    ]
                    if got != ref:
                        failures.append(f"rows={rows} mode={mode}: block {got} != serial-exact {ref}")
        finally:
            session._free_linear_state_snapshot(snap)

    assert not failures, "; ".join(failures)


def test_block_verify_goes_on_past_1024_tokens(hip_test_target_arch: str) -> None:
    """A block that ends beyond 1,023 tokens takes another attention route."""
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        pytest.skip("HIP runtime is not available")

    from hipengine.loading.gguf import GGUFReader
    from hipengine.runtime.qwen35_gguf_runner import Qwen35GGUFResidentSession
    from hipengine.tokenization.gguf import Qwen35GGUFTokenizer

    text = (Path(__file__).parents[1] / "docs/ARCHITECTURE.md").read_text(encoding="utf-8")
    tokens = Qwen35GGUFTokenizer.from_gguf_info(GGUFReader(MODEL).info).encode(text)[:1506]
    with Qwen35GGUFResidentSession(MODEL, use_wmma_prefill=True, use_gemv_decode=True,
                                   max_sequence_length=2048) as session:
        for start in (1016, 1020, 1500):
            session.reset()
            session.prefill(tokens[:start], return_logits=False)
            block = tokens[start:start + 6]
            snapshot = session._linear_state_snapshot()
            try:
                want = session.verify_target_block_serial_exact(block).token_ids
                session._restore_linear_state_snapshot(snapshot, position=start)
                got = session.verify_target_block(block, bulk_attention_mode="bulk").token_ids
            finally:
                session._free_linear_state_snapshot(snapshot)
            assert [int(t) for t in got] == [int(t) for t in want], start
