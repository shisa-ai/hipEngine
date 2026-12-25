from __future__ import annotations

import ctypes
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.quant.gguf import bf16_to_float32
from hipengine.runtime.qwen35_gguf_state import LinearRowCopies
from hipengine.runtime.qwen35_gguf_runner import (
    Qwen35GGUFFullStackRunner,
    Qwen35GGUFOneLayerProbe,
    Qwen35GGUFResidentSession,
)

MODEL = Path("/models/gguf/Qwen3.5-0.8B-Q4_K_M.gguf")
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason=f"local GGUF fixture not found: {MODEL}")


def test_fused_state_pair_upload_and_reuse_on_real_decode_state() -> None:
    if not _hip_available():
        pytest.skip("HIP runtime is not available")
    from hipengine.core.memory import copy_device_to_host, free, host_array_ptr, malloc

    with Qwen35GGUFResidentSession(MODEL, max_sequence_length=64) as session:
        if not session._fused_linear_state_transfer_enabled():
            pytest.skip("backend does not enable fused state transfer")
        session.prefill([760, 4087, 369], return_logits=False)
        pairs = [(conv, rec) for conv, rec in zip(
            session.scratch.layer_conv_states, session.scratch.layer_recurrent_states,
            strict=True) if conv is not None and rec is not None]  # one slot's import
        runtime = session.runtime
        destinations = []

        def read(buffer):
            host = np.empty(buffer.nbytes, dtype=np.uint8)
            copy_device_to_host(host_array_ptr(host), buffer, runtime=runtime)
            return host

        try:
            for conv, rec in pairs:
                destinations.append(malloc(conv.nbytes, runtime=runtime))
                destinations.append(malloc(rec.nbytes, runtime=runtime))
            conv, rec = pairs[0]
            captured = [malloc(2 * size, runtime=runtime) for size in (conv.nbytes, rec.nbytes)]
            destinations += captured
            for sources in (pairs, pairs[::-1], pairs):
                # A commit of row 1 leaves its row in the tables the import then uses.
                commit = [(captured[0].ptr, destinations[0].ptr, captured[1].ptr,
                           destinations[1].ptr, conv.nbytes, rec.nbytes)] * len(pairs)
                session._launch_linear_row_copies(
                    LinearRowCopies.of(commit), row=1, runtime=runtime, stream=0)
                copies = []
                for i, (conv, rec) in enumerate(sources):
                    dst_conv, dst_rec = destinations[2 * i:2 * i + 2]
                    runtime.memset_async(dst_conv.ptr, 255, dst_conv.nbytes, 0)
                    runtime.memset_async(dst_rec.ptr, 255, dst_rec.nbytes, 0)
                    copies.append((conv.ptr, dst_conv.ptr, rec.ptr, dst_rec.ptr,
                                   conv.nbytes, rec.nbytes))
                assert session._fused_linear_state_pair_copy(copies, runtime=runtime, stream=0)
                for source, destination in zip(
                    [buffer for pair in sources for buffer in pair],
                    destinations[:2 * len(pairs)], strict=True,
                ):
                    np.testing.assert_array_equal(read(destination), read(source))
        finally:
            for buffer in reversed(destinations):
                free(buffer, runtime=runtime)


def _kl_divergence(reference_logits: np.ndarray, candidate_logits: np.ndarray) -> float:
    ref = reference_logits.astype(np.float64, copy=False)
    cand = candidate_logits.astype(np.float64, copy=False)
    ref_exp = np.exp(ref - float(np.max(ref)))
    cand_exp = np.exp(cand - float(np.max(cand)))
    ref_prob = ref_exp / float(np.sum(ref_exp))
    cand_prob = cand_exp / float(np.sum(cand_exp))
    return float(np.sum(ref_prob * (np.log(ref_prob + 1.0e-30) - np.log(cand_prob + 1.0e-30))))


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


def test_qwen35_gguf_one_layer_probe_runs_finite_deterministic_hidden() -> None:
    if not _hip_available():
        pytest.skip("HIP runtime is not available")
    with Qwen35GGUFOneLayerProbe(MODEL, layer_id=0) as probe:
        first = probe.run_token(760)
        second = probe.run_token(760)
        sample1 = probe.sample_next_token(760)
        sample2 = probe.sample_next_token(760)

    assert first.shape == (1, 1024)
    assert first.dtype == np.uint16
    assert np.array_equal(first, second)
    f32 = bf16_to_float32(first)
    assert np.all(np.isfinite(f32))
    assert int(np.count_nonzero(f32)) > 0
    assert sample1.logits.shape == (1, 248320)
    assert np.all(np.isfinite(sample1.logits))
    assert sample1.token_id == sample2.token_id
    assert sample1.logit == sample2.logit


def test_qwen35_gguf_full_stack_runs_finite_deterministic_hidden() -> None:
    if not _hip_available():
        pytest.skip("HIP runtime is not available")
    with Qwen35GGUFFullStackRunner(MODEL) as runner:
        first = runner.run_prompt_hidden([760, 4087, 369])
        second = runner.run_prompt_hidden([760, 4087, 369])

    assert first.shape == (1, 1024)
    assert first.dtype == np.uint16
    assert np.array_equal(first, second)
    f32 = bf16_to_float32(first)
    assert np.all(np.isfinite(f32))
    assert int(np.count_nonzero(f32)) > 0


def test_qwen35_gguf_resident_session_can_allocate_benchmark_length_cache() -> None:
    if not _hip_available():
        pytest.skip("HIP runtime is not available")
    with Qwen35GGUFResidentSession(MODEL, max_sequence_length=512 + 128 + 1) as session:
        assert session.scratch is not None
        assert session.scratch.max_positions >= 512 + 128 + 1
        assert session.scratch.block_table_tensor.numel >= 3


def test_qwen35moe_prefill_default_selects_fast_bulk_with_native_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    session = object.__new__(Qwen35GGUFResidentSession)
    session.runner = SimpleNamespace(
        weights=SimpleNamespace(
            config=SimpleNamespace(
                is_moe=True,
                ssm_conv_kernel=4,
            )
        )
    )
    calls: list[tuple[list[int], str, bool]] = []

    def fake_bulk_prefill(
        self: Qwen35GGUFResidentSession,
        token_ids: list[int] | tuple[int, ...],
        *,
        bulk_attention_mode: str,
        return_logits: bool,
    ) -> SimpleNamespace:
        _ = self
        calls.append((list(token_ids), bulk_attention_mode, return_logits))
        return SimpleNamespace(token_id=42, logit=1.0, logits=None)

    monkeypatch.setattr(Qwen35GGUFResidentSession, "_run_bulk_prefill_and_sample", fake_bulk_prefill)
    monkeypatch.setattr(
        Qwen35GGUFResidentSession,
        "_q8_mmq_prefill_context",
        lambda _self: nullcontext(),
    )
    monkeypatch.setattr(
        Qwen35GGUFResidentSession,
        "_t16_f16_rocblas_prefill_context",
        lambda _self, **_kwargs: nullcontext(),
    )
    monkeypatch.setattr(
        Qwen35GGUFResidentSession,
        "_iq_dense_mmq_context",
        lambda _self: nullcontext(),
    )

    default = session.prefill([760, 4087, 369, 220], return_logits=False)
    native = session.prefill([760, 4087, 369, 220], bulk_attention_mode="native", return_logits=True)
    session.default_bulk_attention_mode = "native"
    plugin_default = session.prefill([760, 4087, 369, 220], return_logits=False)

    assert default.token_id == native.token_id == plugin_default.token_id == 42
    assert calls == [
        ([760, 4087, 369, 220], "bulk", False),
        ([760, 4087, 369, 220], "native", True),
        ([760, 4087, 369, 220], "native", False),
    ]


def test_qwen35_gguf_bulk_prefill_matches_serial_for_conv_length_prompt() -> None:
    if not _hip_available():
        pytest.skip("HIP runtime is not available")
    prompt_ids = [760, 4087, 369, 220]
    with Qwen35GGUFResidentSession(MODEL, max_sequence_length=16) as serial:
        serial_first = serial.prefill(prompt_ids, use_bulk=False)
    with Qwen35GGUFResidentSession(MODEL, max_sequence_length=16) as bulk:
        bulk_first = bulk.prefill(prompt_ids, use_bulk=True)

    assert bulk_first.token_id == serial_first.token_id
    assert bulk_first.logits.shape == serial_first.logits.shape == (1, 248320)
    assert np.all(np.isfinite(bulk_first.logits))
    assert _kl_divergence(serial_first.logits.reshape(-1), bulk_first.logits.reshape(-1)) <= 0.05
    assert float(np.max(np.abs(bulk_first.logits - serial_first.logits))) <= 0.2


@pytest.mark.parametrize("block_rows", [1, 2, 3, 4])
def test_qwen35_gguf_target_block_verify_matches_eager_steps(block_rows: int) -> None:
    if not _hip_available():
        pytest.skip("HIP runtime is not available")
    prompt_ids = [760, 4087, 369, 220]
    with Qwen35GGUFResidentSession(MODEL, max_sequence_length=32) as eager:
        first = eager.prefill(prompt_ids, use_bulk=True, return_logits=False)
        block_inputs: list[int] = []
        expected_tokens: list[int] = []
        current = int(first.token_id)
        for _ in range(block_rows):
            block_inputs.append(current)
            result = eager.step(current, return_logits=False, capture_hidden_seed_fp32=True)
            expected_tokens.append(int(result.token_id))
            current = int(result.token_id)
        eager_after = eager.step(current, return_logits=False)

    with Qwen35GGUFResidentSession(MODEL, max_sequence_length=32) as block_session:
        block_first = block_session.prefill(prompt_ids, use_bulk=True, return_logits=False)
        assert int(block_first.token_id) == int(first.token_id)
        hidden_size = int(block_session.runner.hidden_size)
        block_result = block_session.verify_target_block(block_inputs)
        block_after = block_session.step(block_result.token_ids[-1], return_logits=False)
        final_position = int(block_session.position)

    assert block_result.start_position == len(prompt_ids)
    assert block_result.input_token_ids == block_inputs
    assert block_result.token_ids == expected_tokens
    assert block_result.hidden_seeds.shape == (block_rows, hidden_size)
    assert block_result.hidden_seeds.dtype == np.float32
    assert np.all(np.isfinite(block_result.hidden_seeds))
    assert final_position == len(prompt_ids) + len(block_inputs) + 1
    assert int(block_after.token_id) == int(eager_after.token_id)
