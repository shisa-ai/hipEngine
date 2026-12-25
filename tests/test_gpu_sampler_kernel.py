from __future__ import annotations

import os
import pathlib
from types import MethodType, SimpleNamespace

import numpy as np
import pytest

from hipengine.kernels.hip_gfx1100.sampling import (
    apply_grammar_mask_f32_rows,
    apply_processors_f32_rows,
    apply_processors_inplace_f32_rows,
    plan_sampler_build,
    restore_processors_inplace_f32_rows,
    register_sampler_kernels,
    sample_temperature_f32_rows_i32,
    sample_temperature_top_logprobs_f32_rows_i32,
    sample_top_p_temperature_f32_rows_i32,
    sample_topk_temperature_f32_rows_i32,
    topk_sampler_scratch_bytes,
)
from hipengine.kernels.registry import resolve


_NEG_INF = np.float32(-3.4028234663852886e38)
_MASK64 = (1 << 64) - 1
_SPLITMIX_INC = 0x9E3779B97F4A7C15
_SPLITMIX_MUL1 = 0xBF58476D1CE4E5B9
_SPLITMIX_MUL2 = 0x94D049BB133111EB


def _has_gfx1100() -> bool:
    try:
        from hipengine.core.hip import get_hip_runtime
    except Exception:
        return False
    try:
        get_hip_runtime()
        return True
    except Exception:
        return False


def test_sampler_build_plan_uses_native_arch(monkeypatch) -> None:
    monkeypatch.setenv("HIPENGINE_HIP_ARCH", "gfx1151")

    plan = plan_sampler_build(compiler_version="hipcc:test")

    assert "--offload-arch=gfx1151" in plan.command
    assert plan.target_arch == "gfx1151"
    assert plan.output_path.name == "sampler.so"


def test_sampler_registers_for_gfx1151_alias() -> None:
    from hipengine.kernels.hip_gfx1151 import register_gfx1151_kernels

    register_sampler_kernels(replace=True)
    register_gfx1151_kernels(replace=True)

    assert (
        resolve(backend="hip_gfx1151", layer="sampler", quant="f32", variant="processors_rows")
        is apply_processors_f32_rows
    )
    assert (
        resolve(backend="hip_gfx1151", layer="sampler", quant="f32", variant="temperature_rows_i32")
        is sample_temperature_f32_rows_i32
    )
    assert (
        resolve(backend="hip_gfx1151", layer="sampler", quant="f32", variant="temperature_top_logprobs_rows_i32")
        is sample_temperature_top_logprobs_f32_rows_i32
    )
    assert (
        resolve(backend="hip_gfx1151", layer="sampler", quant="f32", variant="top_p_temperature_rows_i32")
        is sample_top_p_temperature_f32_rows_i32
    )
    assert (
        resolve(backend="hip_gfx1151", layer="sampler", quant="f32", variant="topk_temperature_rows_i32")
        is sample_topk_temperature_f32_rows_i32
    )
    assert (
        resolve(backend="hip_gfx1100", layer="mtp_draft_topk", quant="w4_gguf", variant="topk_device")
        is sample_topk_temperature_f32_rows_i32
    )
    assert (
        resolve(backend="hip_gfx1151", layer="mtp_draft_topk", quant="w4_gguf", variant="topk_device")
        is sample_topk_temperature_f32_rows_i32
    )


def test_sampler_mtp_topk_key_satisfies_runtime_optimization_preflight() -> None:
    from hipengine.kernels.hip_gfx1151 import register_gfx1151_kernels
    from hipengine.speculative import Qwen35GGUFMTPRuntimeKernelPlan

    register_sampler_kernels(replace=True)
    register_gfx1151_kernels(replace=True)

    for backend in ("hip_gfx1100", "hip_gfx1151"):
        plan = Qwen35GGUFMTPRuntimeKernelPlan.from_registry(backend=backend)
        assert plan.optimization_kernels_ready is True
        assert plan.missing_optimization_keys == ()
        assert plan.native_runtime_kernels_ready is False


def test_sampler_wrapper_validates_shapes_before_loading_hip() -> None:
    with pytest.raises(ValueError, match="rows"):
        apply_processors_f32_rows(0, 0, 0, None, None, 0, None, None, 0, 0, 0, rows=0, vocab_size=16)
    with pytest.raises(ValueError, match="rows"):
        apply_processors_inplace_f32_rows(0, 0, None, None, None, 0, None, None, None, 0, 0, 0, rows=0, vocab_size=16)
    with pytest.raises(ValueError, match="vocab_size"):
        apply_processors_inplace_f32_rows(0, 0, None, None, None, 0, None, None, None, 0, 0, 0, rows=1, vocab_size=0)
    with pytest.raises(ValueError, match="threads"):
        apply_processors_inplace_f32_rows(0, 0, None, None, None, 0, None, None, None, 0, 0, 0, rows=1, vocab_size=16, threads=256)
    with pytest.raises(ValueError, match="rows"):
        restore_processors_inplace_f32_rows(0, 0, None, None, 0, None, None, rows=0, vocab_size=16)
    with pytest.raises(ValueError, match="vocab_size"):
        restore_processors_inplace_f32_rows(0, 0, None, None, 0, None, None, rows=1, vocab_size=0)
    with pytest.raises(ValueError, match="threads"):
        restore_processors_inplace_f32_rows(0, 0, None, None, 0, None, None, rows=1, vocab_size=16, threads=256)
    with pytest.raises(ValueError, match="grammar_mask_words_per_row"):
        apply_grammar_mask_f32_rows(0, 0, rows=1, vocab_size=16, grammar_mask_words_per_row=0)
    with pytest.raises(ValueError, match="rows"):
        apply_grammar_mask_f32_rows(0, 0, rows=0, vocab_size=16, grammar_mask_words_per_row=1)
    with pytest.raises(ValueError, match="vocab_size"):
        apply_grammar_mask_f32_rows(0, 0, rows=1, vocab_size=0, grammar_mask_words_per_row=1)
    with pytest.raises(ValueError, match="cover the vocabulary"):
        apply_grammar_mask_f32_rows(0, 0, rows=1, vocab_size=96, grammar_mask_words_per_row=2)
    with pytest.raises(ValueError, match="vocab_size"):
        apply_processors_f32_rows(0, 0, 0, None, None, 0, None, None, 0, 0, 0, rows=1, vocab_size=0)
    with pytest.raises(ValueError, match="threads"):
        apply_processors_f32_rows(0, 0, 0, None, None, 0, None, None, 0, 0, 0, rows=1, vocab_size=16, threads=256)
    with pytest.raises(ValueError, match="rows"):
        sample_temperature_f32_rows_i32(0, 0, 0, 0, None, rows=0, vocab_size=16)
    with pytest.raises(ValueError, match="vocab_size"):
        sample_temperature_f32_rows_i32(0, 0, 0, 0, None, rows=1, vocab_size=0)
    with pytest.raises(ValueError, match="threads"):
        sample_temperature_f32_rows_i32(0, 0, 0, 0, None, rows=1, vocab_size=16, threads=256)
    with pytest.raises(ValueError, match="step_index"):
        sample_temperature_f32_rows_i32(0, 0, 0, 0, None, rows=1, vocab_size=16, step_index=-1)
    with pytest.raises(ValueError, match="top_logprobs"):
        sample_temperature_top_logprobs_f32_rows_i32(0, 0, 0, 0, rows=1, vocab_size=16, top_logprobs=0)
    with pytest.raises(ValueError, match="top_logprobs"):
        sample_temperature_top_logprobs_f32_rows_i32(0, 0, 0, 0, rows=1, vocab_size=16, top_logprobs=65)
    with pytest.raises(ValueError, match="rows"):
        sample_top_p_temperature_f32_rows_i32(0, 0, 0, 0, 0, 0, None, None, rows=0, vocab_size=16)
    with pytest.raises(ValueError, match="vocab_size"):
        sample_top_p_temperature_f32_rows_i32(0, 0, 0, 0, 0, 0, None, None, rows=1, vocab_size=0)
    with pytest.raises(ValueError, match="threads"):
        sample_top_p_temperature_f32_rows_i32(0, 0, 0, 0, 0, 0, None, None, rows=1, vocab_size=16, threads=256)
    with pytest.raises(ValueError, match="step_index"):
        sample_top_p_temperature_f32_rows_i32(0, 0, 0, 0, 0, 0, None, None, rows=1, vocab_size=16, step_index=-1)
    with pytest.raises(ValueError, match="rows"):
        sample_topk_temperature_f32_rows_i32(0, 0, 0, 0, None, None, None, rows=0, vocab_size=16, top_k=4)
    with pytest.raises(ValueError, match="vocab_size"):
        sample_topk_temperature_f32_rows_i32(0, 0, 0, 0, None, None, None, rows=1, vocab_size=0, top_k=4)
    with pytest.raises(ValueError, match="top_k"):
        sample_topk_temperature_f32_rows_i32(0, 0, 0, 0, None, None, None, rows=1, vocab_size=16, top_k=0)
    with pytest.raises(ValueError, match="top_k"):
        sample_topk_temperature_f32_rows_i32(0, 0, 0, 0, None, None, None, rows=1, vocab_size=16, top_k=65)
    with pytest.raises(ValueError, match="threads"):
        sample_topk_temperature_f32_rows_i32(0, 0, 0, 0, None, None, None, rows=1, vocab_size=16, top_k=4, threads=256)
    with pytest.raises(ValueError, match="step_index"):
        sample_topk_temperature_f32_rows_i32(0, 0, 0, 0, None, None, None, rows=1, vocab_size=16, top_k=4, step_index=-1)
    with pytest.raises(ValueError, match="scratch_ptr"):
        sample_topk_temperature_f32_rows_i32(
            0, 0, 0, 0, None, None, None, rows=1, vocab_size=16, top_k=4,
            scratch_ptr=1, scratch_bytes=topk_sampler_scratch_bytes(1, 16, 4),
        )
    with pytest.raises(ValueError, match="scratch_bytes"):
        sample_topk_temperature_f32_rows_i32(
            0, 0, 0, 0, None, None, None, rows=1, vocab_size=16, top_k=4,
            scratch_ptr=8, scratch_bytes=topk_sampler_scratch_bytes(1, 16, 4) - 1,
        )


def test_native_sampler_route_falls_back_to_host_for_forced_tokens() -> None:
    from hipengine.generation.sampling import RowSamplingState
    from hipengine.runtime.qwen35_paro_runner import Qwen35ParoResidentSession

    session = object.__new__(Qwen35ParoResidentSession)
    state = RowSamplingState(forced_tokens_pending=(7,), forced_token_reason="grammar")
    params = _request_params(temperature=0.7)
    hidden = SimpleNamespace(ptr=123)
    calls: list[tuple[object, object, RowSamplingState]] = []

    def fake_host_sample(self, hidden_arg, params_arg, state_arg):
        calls.append((hidden_arg, params_arg, state_arg))
        return SimpleNamespace(token_id=7)

    session._native_sampling_params = params
    session._native_sampling_state = state
    session._host_sampling_params = None
    session._host_sampling_state = None
    session._host_sampling_states_by_slot = None
    session._sample_from_hidden_host = MethodType(fake_host_sample, session)

    result = session._sample_from_hidden(hidden)

    assert result.token_id == 7
    assert calls == [(hidden, params, state)]


def test_native_sampler_rows_route_by_slot_and_clear_host_state() -> None:
    from hipengine.generation.sampling import RowSamplingState
    from hipengine.runtime.qwen35_paro_runner import Qwen35ParoResidentSession

    session = object.__new__(Qwen35ParoResidentSession)
    params = _request_params(temperature=0.7)
    hidden = SimpleNamespace(ptr=456)
    native_state = RowSamplingState(prompt_tokens=(1,), generated_tokens=(4,), seed=9)
    host_state = RowSamplingState(prompt_tokens=(2,), generated_tokens=(5,), seed=10)
    calls: list[tuple[str, object, object | None, RowSamplingState | None]] = []

    def fake_native_sample(self, hidden_arg, params_arg, state_arg):
        calls.append(("native", hidden_arg, params_arg, state_arg))
        return SimpleNamespace(token_id=4)

    def fake_host_sample(self, hidden_arg, params_arg, state_arg):  # pragma: no cover - should be cleared
        calls.append(("host", hidden_arg, params_arg, state_arg))
        return SimpleNamespace(token_id=5)

    def fake_argmax_sample(self, hidden_arg):
        calls.append(("argmax", hidden_arg, None, None))
        return SimpleNamespace(token_id=6)

    session._sample_from_hidden_native = MethodType(fake_native_sample, session)
    session._sample_from_hidden_host = MethodType(fake_host_sample, session)
    session._sample_from_hidden = MethodType(fake_argmax_sample, session)
    session.configure_host_sampler_rows(params, {3: host_state})
    session.configure_native_sampler_rows(params, {3: native_state})

    result = session._sample_from_hidden_for_slot(hidden, 3)
    missing_slot_result = session._sample_from_hidden_for_slot(hidden, 4)
    session.configure_native_sampler_rows(None, None)

    assert result.token_id == 4
    assert missing_slot_result.token_id == 6
    assert session._native_sampling_params is None
    assert session._native_sampling_states_by_slot is None
    assert session._host_sampling_params is None
    assert session._host_sampling_states_by_slot is None
    assert calls == [
        ("native", hidden, params, native_state),
        ("argmax", hidden, None, None),
    ]


def _splitmix64(value: int) -> int:
    z = (value + _SPLITMIX_INC) & _MASK64
    z = ((z ^ (z >> 30)) * _SPLITMIX_MUL1) & _MASK64
    z = ((z ^ (z >> 27)) * _SPLITMIX_MUL2) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def _uniform01(row_seed: int, step_index: int, row: int) -> np.float32:
    row_component = (((row + 1) & _MASK64) * _SPLITMIX_MUL1) & _MASK64
    step_component = (((step_index + 1) & _MASK64) * _SPLITMIX_INC) & _MASK64
    bits = _splitmix64((int(row_seed) ^ row_component ^ step_component) & _MASK64)
    return min(np.float32((bits >> 11) * (1.0 / 9007199254740992.0)), np.float32(1.0 - 2.0**-24))


def _cpu_reference(
    logits: np.ndarray,
    temperatures: np.ndarray,
    seeds: np.ndarray,
    *,
    top_k: int,
    step_index: int,
    top_p: float = 1.0,
    min_p: float = 0.0,
):
    rows, _vocab = logits.shape
    selected = np.full((rows,), -1, dtype=np.int32)
    selected_logprobs = np.full((rows,), _NEG_INF, dtype=np.float32)
    top_indices = np.full((rows, top_k), -1, dtype=np.int32)
    top_logprobs = np.full((rows, top_k), _NEG_INF, dtype=np.float32)

    for row in range(rows):
        row_logits = logits[row]
        finite_ids = np.flatnonzero(np.isfinite(row_logits)).astype(np.int64, copy=False)
        order = np.lexsort((finite_ids, -row_logits[finite_ids]))
        candidates = finite_ids[order][: min(top_k, finite_ids.size)]
        if candidates.size == 0:
            continue
        top_indices[row, : candidates.size] = candidates.astype(np.int32)
        temp = np.float32(temperatures[row])
        if not np.isfinite(temp) or not (temp > np.float32(0.0)):
            selected[row] = np.int32(candidates[0])
            selected_logprobs[row] = np.float32(0.0)
            top_logprobs[row, 0] = np.float32(0.0)
            continue

        scaled = (row_logits[candidates].astype(np.float32) / temp).astype(np.float32)
        max_scaled = np.float32(scaled[0])
        weights = np.empty_like(scaled, dtype=np.float32)
        weight_sum = np.float32(0.0)
        for idx, value in enumerate(scaled):
            weight = np.float32(np.exp(np.float32(value - max_scaled)))
            weights[idx] = weight
            weight_sum = np.float32(weight_sum + weight)
        retained_count = candidates.size
        top_p_value = np.float32(top_p)
        if top_p_value < np.float32(1.0):
            if top_p_value <= np.float32(0.0):
                retained_count = 1
            else:
                target = np.float32(top_p_value * weight_sum)
                cumulative_full = np.float32(0.0)
                for idx, weight in enumerate(weights):
                    cumulative_full = np.float32(cumulative_full + weight)
                    if cumulative_full >= target:
                        retained_count = idx + 1
                        break
        min_p_value = np.float32(min_p)
        if min_p_value > np.float32(0.0):
            min_p_count = int(np.count_nonzero(weights[:retained_count] >= min_p_value))
            retained_count = min_p_count if min_p_count > 0 else 1
        retained_weights = weights[:retained_count]
        retained_sum = np.float32(retained_weights.sum(dtype=np.float32))
        log_denom = np.float32(np.log(retained_sum) + max_scaled)
        logprobs = (scaled[:retained_count] - log_denom).astype(np.float32)
        top_logprobs[row, :retained_count] = logprobs

        threshold = np.float32(_uniform01(int(seeds[row]), step_index, row) * retained_sum)
        cumulative = np.float32(0.0)
        selected_pos = retained_count - 1
        for idx, weight in enumerate(retained_weights):
            cumulative = np.float32(cumulative + weight)
            if threshold <= cumulative:
                selected_pos = idx
                break
        selected[row] = np.int32(candidates[selected_pos])
        selected_logprobs[row] = logprobs[selected_pos]

    return selected, selected_logprobs, top_indices, top_logprobs


def _cpu_process_reference(
    logits: np.ndarray,
    bias_offsets: np.ndarray,
    bias_token_ids: np.ndarray,
    bias_values: np.ndarray,
    history_offsets: np.ndarray,
    history_token_ids: np.ndarray,
    history_counts: np.ndarray,
    repetition_penalties: np.ndarray,
    presence_penalties: np.ndarray,
    frequency_penalties: np.ndarray,
    *,
    suppress_offsets: np.ndarray | None = None,
    suppress_token_ids: np.ndarray | None = None,
    min_tokens: np.ndarray | None = None,
    eos_token_ids: np.ndarray | None = None,
    step_indices: np.ndarray | None = None,
) -> np.ndarray:
    rows, vocab = logits.shape
    processed = logits.astype(np.float32, copy=True)
    processed[~np.isfinite(processed)] = -np.inf
    for row in range(rows):
        for item in range(int(bias_offsets[row]), int(bias_offsets[row + 1])):
            token = int(bias_token_ids[item])
            if 0 <= token < vocab:
                processed[row, token] = np.float32(processed[row, token] + np.float32(bias_values[item]))
        rep = np.float32(repetition_penalties[row])
        presence = np.float32(presence_penalties[row])
        frequency = np.float32(frequency_penalties[row])
        for item in range(int(history_offsets[row]), int(history_offsets[row + 1])):
            token = int(history_token_ids[item])
            if token < 0 or token >= vocab:
                continue
            value = np.float32(processed[row, token])
            if rep != np.float32(1.0):
                if value < np.float32(0.0):
                    value = np.float32(value * rep)
                else:
                    value = np.float32(value / rep)
            if presence != np.float32(0.0):
                value = np.float32(value - presence)
            if frequency != np.float32(0.0):
                value = np.float32(value - frequency * np.float32(history_counts[item]))
            processed[row, token] = value
        if suppress_offsets is not None and suppress_token_ids is not None:
            for item in range(int(suppress_offsets[row]), int(suppress_offsets[row + 1])):
                token = int(suppress_token_ids[item])
                if 0 <= token < vocab:
                    processed[row, token] = -np.inf
        if min_tokens is not None and eos_token_ids is not None and step_indices is not None:
            eos_token = int(eos_token_ids[row])
            if int(min_tokens[row]) > 0 and int(step_indices[row]) < int(min_tokens[row]) and 0 <= eos_token < vocab:
                processed[row, eos_token] = -np.inf
    return processed


@pytest.mark.skipif(not _has_gfx1100(), reason="gfx1100 HIP runtime not available")
def test_logits_processors_match_host_order(hip_test_target_arch) -> None:
    from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc
    from hipengine.kernels.backends import hip_target_arch_environment
    from hipengine.kernels.hip_gfx1100.sampling import build_sampler

    logits = np.array(
        [
            [2.0, -1.0, 0.5, np.nan, 4.0, -3.0, 0.0, 7.0],
            [1.0, 2.0, 3.0, 4.0, -5.0, np.inf, 0.25, -0.5],
            [-2.0, 0.0, 2.0, -4.0, 6.0, 8.0, 10.0, -np.inf],
        ],
        dtype=np.float32,
    )
    rows, vocab_size = logits.shape
    bias_offsets = np.array([0, 2, 2, 3], dtype=np.int32)
    bias_token_ids = np.array([0, 2, 4], dtype=np.int32)
    bias_values = np.array([1.5, -0.25, -3.0], dtype=np.float32)
    history_offsets = np.array([0, 3, 3, 6], dtype=np.int32)
    history_token_ids = np.array([0, 1, 99, 0, 4, 7], dtype=np.int32)
    history_counts = np.array([2, 1, 5, 3, 1, 2], dtype=np.int32)
    repetition_penalties = np.array([2.0, 1.0, 1.5], dtype=np.float32)
    presence_penalties = np.array([0.75, 0.0, -0.5], dtype=np.float32)
    frequency_penalties = np.array([0.25, 0.0, 0.1], dtype=np.float32)
    suppress_offsets = np.array([0, 1, 2, 2], dtype=np.int32)
    suppress_token_ids = np.array([7, 2], dtype=np.int32)
    min_tokens = np.array([1, 0, 3], dtype=np.int32)
    eos_token_ids = np.array([4, 0, 5], dtype=np.int32)
    step_indices = np.array([0, 0, 2], dtype=np.uint64)
    expected = _cpu_process_reference(
        logits,
        bias_offsets,
        bias_token_ids,
        bias_values,
        history_offsets,
        history_token_ids,
        history_counts,
        repetition_penalties,
        presence_penalties,
        frequency_penalties,
        suppress_offsets=suppress_offsets,
        suppress_token_ids=suppress_token_ids,
        min_tokens=min_tokens,
        eos_token_ids=eos_token_ids,
        step_indices=step_indices,
    )

    compiler_file = os.environ.get("HIPENGINE_COMPILER_VERSION_FILE")
    compiler_version = pathlib.Path(compiler_file).read_text(encoding="utf-8") if compiler_file else None
    with hip_target_arch_environment(hip_test_target_arch):
        lib = build_sampler(load=True, compiler_version=compiler_version)

    bufs = []

    def upload(array: np.ndarray):
        arr = np.ascontiguousarray(array)
        buf = malloc(max(arr.nbytes, 4))
        bufs.append(buf)
        copy_host_to_device(buf, host_array_ptr(arr), arr.nbytes)
        return buf

    def alloc(nbytes: int):
        buf = malloc(max(nbytes, 4))
        bufs.append(buf)
        return buf

    try:
        logits_d = upload(logits)
        processed_d = alloc(logits.nbytes)
        bias_offsets_d = upload(bias_offsets)
        bias_ids_d = upload(bias_token_ids)
        bias_values_d = upload(bias_values)
        history_offsets_d = upload(history_offsets)
        history_ids_d = upload(history_token_ids)
        history_counts_d = upload(history_counts)
        repetition_d = upload(repetition_penalties)
        presence_d = upload(presence_penalties)
        frequency_d = upload(frequency_penalties)
        suppress_offsets_d = upload(suppress_offsets)
        suppress_ids_d = upload(suppress_token_ids)
        min_tokens_d = upload(min_tokens)
        eos_token_ids_d = upload(eos_token_ids)
        step_indices_d = upload(step_indices)

        apply_processors_f32_rows(
            logits_d.ptr,
            processed_d.ptr,
            bias_offsets_d.ptr,
            bias_ids_d.ptr,
            bias_values_d.ptr,
            history_offsets_d.ptr,
            history_ids_d.ptr,
            history_counts_d.ptr,
            repetition_d.ptr,
            presence_d.ptr,
            frequency_d.ptr,
            rows,
            vocab_size,
            suppress_offsets_i32_ptr=suppress_offsets_d.ptr,
            suppress_token_ids_i32_ptr=suppress_ids_d.ptr,
            min_tokens_i32_ptr=min_tokens_d.ptr,
            eos_token_ids_i32_ptr=eos_token_ids_d.ptr,
            step_indices_u64_ptr=step_indices_d.ptr,
            threads=128,
            library=lib,
        )
        observed = np.empty_like(logits)
        copy_device_to_host(host_array_ptr(observed), processed_d, observed.nbytes)

        assert np.array_equal(np.isneginf(observed), np.isneginf(expected))
        finite = np.isfinite(expected)
        np.testing.assert_allclose(observed[finite], expected[finite], rtol=0, atol=1e-6)
    finally:
        for buf in reversed(bufs):
            free(buf)


@pytest.mark.skipif(not _has_gfx1100(), reason="gfx1100 HIP runtime not available")
def test_inplace_sparse_processors_match_copy_path_and_restore(hip_test_target_arch) -> None:
    from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc
    from hipengine.kernels.backends import hip_target_arch_environment
    from hipengine.kernels.hip_gfx1100.sampling import build_sampler
    from hipengine.kernels.hip_gfx1100.sampling.sampler import (
        fast_sampler_scratch_bytes,
        sample_sorted_f32_rows_i32,
    )

    rng = np.random.default_rng(20261221)
    rows, vocab_size = 3, 96
    logits = rng.standard_normal((rows, vocab_size)).astype(np.float32)
    # Overlap bias/history/suppress/eos and duplicate suppression entries.
    bias_offsets = np.array([0, 3, 3, 5], dtype=np.int32)
    bias_token_ids = np.array([0, 7, 11, 1, 4], dtype=np.int32)
    bias_values = np.array([1.5, -0.25, 0.5, 2.0, -1.0], dtype=np.float32)
    history_offsets = np.array([0, 4, 4, 8], dtype=np.int32)
    history_token_ids = np.array([0, 3, 7, 20, 1, 4, 9, 40], dtype=np.int32)
    history_counts = np.array([2, 1, 3, 1, 2, 1, 4, 1], dtype=np.int32)
    repetition_penalties = np.array([1.3, 1.0, 1.2], dtype=np.float32)
    presence_penalties = np.array([0.4, 0.0, -0.2], dtype=np.float32)
    frequency_penalties = np.array([0.1, 0.0, 0.3], dtype=np.float32)
    suppress_offsets = np.array([0, 3, 4, 7], dtype=np.int32)
    suppress_token_ids = np.array([7, 7, 11, 1, 4, 4, 9], dtype=np.int32)
    min_tokens = np.array([3, 0, 2], dtype=np.int32)
    eos_token_ids = np.array([4, 0, 7], dtype=np.int32)
    step_indices = np.array([1, 0, 0], dtype=np.uint64)
    expected = _cpu_process_reference(
        logits,
        bias_offsets,
        bias_token_ids,
        bias_values,
        history_offsets,
        history_token_ids,
        history_counts,
        repetition_penalties,
        presence_penalties,
        frequency_penalties,
        suppress_offsets=suppress_offsets,
        suppress_token_ids=suppress_token_ids,
        min_tokens=min_tokens,
        eos_token_ids=eos_token_ids,
        step_indices=step_indices,
    )
    compiler_file = os.environ.get("HIPENGINE_COMPILER_VERSION_FILE")
    compiler_version = pathlib.Path(compiler_file).read_text(encoding="utf-8") if compiler_file else None
    with hip_target_arch_environment(hip_test_target_arch):
        lib = build_sampler(load=True, compiler_version=compiler_version)
    bufs = []

    def upload(array: np.ndarray):
        arr = np.ascontiguousarray(array)
        buf = malloc(max(arr.nbytes, 4))
        bufs.append(buf)
        copy_host_to_device(buf, host_array_ptr(arr), arr.nbytes)
        return buf

    def alloc(nbytes: int):
        buf = malloc(max(int(nbytes), 4))
        bufs.append(buf)
        return buf

    try:
        logits_copy_d = upload(logits)
        processed_d = alloc(logits.nbytes)
        logits_inplace_d = upload(logits)
        bias_offsets_d = upload(bias_offsets)
        bias_ids_d = upload(bias_token_ids)
        bias_values_d = upload(bias_values)
        history_offsets_d = upload(history_offsets)
        history_ids_d = upload(history_token_ids)
        history_counts_d = upload(history_counts)
        repetition_d = upload(repetition_penalties)
        presence_d = upload(presence_penalties)
        frequency_d = upload(frequency_penalties)
        suppress_offsets_d = upload(suppress_offsets)
        suppress_ids_d = upload(suppress_token_ids)
        min_tokens_d = upload(min_tokens)
        eos_token_ids_d = upload(eos_token_ids)
        step_indices_d = upload(step_indices)
        saved_bias_d = alloc(bias_token_ids.nbytes)
        saved_history_d = alloc(history_token_ids.nbytes)
        saved_suppress_d = alloc(suppress_token_ids.nbytes)
        saved_eos_d = alloc(rows * 4)
        apply_processors_f32_rows(
            logits_copy_d.ptr,
            processed_d.ptr,
            bias_offsets_d.ptr,
            bias_ids_d.ptr,
            bias_values_d.ptr,
            history_offsets_d.ptr,
            history_ids_d.ptr,
            history_counts_d.ptr,
            repetition_d.ptr,
            presence_d.ptr,
            frequency_d.ptr,
            rows,
            vocab_size,
            suppress_offsets_i32_ptr=suppress_offsets_d.ptr,
            suppress_token_ids_i32_ptr=suppress_ids_d.ptr,
            min_tokens_i32_ptr=min_tokens_d.ptr,
            eos_token_ids_i32_ptr=eos_token_ids_d.ptr,
            step_indices_u64_ptr=step_indices_d.ptr,
            threads=128,
            library=lib,
        )
        apply_processors_inplace_f32_rows(
            logits_inplace_d.ptr,
            bias_offsets_d.ptr,
            bias_ids_d.ptr,
            bias_values_d.ptr,
            saved_bias_d.ptr,
            history_offsets_d.ptr,
            history_ids_d.ptr,
            history_counts_d.ptr,
            saved_history_d.ptr,
            repetition_d.ptr,
            presence_d.ptr,
            frequency_d.ptr,
            rows,
            vocab_size,
            suppress_offsets_i32_ptr=suppress_offsets_d.ptr,
            suppress_token_ids_i32_ptr=suppress_ids_d.ptr,
            saved_suppress_values_f32_ptr=saved_suppress_d.ptr,
            min_tokens_i32_ptr=min_tokens_d.ptr,
            eos_token_ids_i32_ptr=eos_token_ids_d.ptr,
            step_indices_u64_ptr=step_indices_d.ptr,
            saved_eos_values_f32_ptr=saved_eos_d.ptr,
            threads=128,
            library=lib,
        )
        observed_old = np.empty_like(logits)
        observed_inplace = np.empty_like(logits)
        copy_device_to_host(host_array_ptr(observed_old), processed_d, observed_old.nbytes)
        copy_device_to_host(host_array_ptr(observed_inplace), logits_inplace_d, observed_inplace.nbytes)
        np.testing.assert_array_equal(observed_old, expected)
        np.testing.assert_array_equal(observed_inplace, expected)

        temperatures = np.array([0.8, 1.0, 0.7], dtype=np.float32)
        top_ps = np.array([0.9, 0.85, 0.95], dtype=np.float32)
        min_ps = np.array([0.05, 0.0, 0.1], dtype=np.float32)
        seeds = np.array([11, 22, 33], dtype=np.uint64)
        temps_d = upload(temperatures)
        top_ps_d = upload(top_ps)
        min_ps_d = upload(min_ps)
        seeds_d = upload(seeds)
        scratch_bytes = fast_sampler_scratch_bytes(rows, vocab_size)
        scratch_d = alloc(scratch_bytes)
        old_out = [alloc(rows * 4) for _ in range(3)]
        new_out = [alloc(rows * 4) for _ in range(3)]
        old_commit_i = alloc(rows * 8)
        new_commit_i = alloc(rows * 8)
        old_commit_v = alloc(rows * 4)
        new_commit_v = alloc(rows * 4)
        old_top_i = alloc(rows * 5 * 4)
        new_top_i = alloc(rows * 5 * 4)
        old_top_v = alloc(rows * 5 * 4)
        new_top_v = alloc(rows * 5 * 4)
        for idx_d, logits_ptr in ((old_out, processed_d.ptr), (new_out, logits_inplace_d.ptr)):
            sample_sorted_f32_rows_i32(
                logits_ptr,
                temps_d.ptr,
                top_ps_d.ptr,
                min_ps_d.ptr,
                seeds_d.ptr,
                idx_d[0].ptr,
                idx_d[1].ptr,
                idx_d[2].ptr,
                rows,
                vocab_size,
                scratch_ptr=scratch_d.ptr,
                scratch_bytes=scratch_bytes,
                out_top_indices_i32_ptr=(old_top_i.ptr if idx_d is old_out else new_top_i.ptr),
                out_top_logprobs_f32_ptr=(old_top_v.ptr if idx_d is old_out else new_top_v.ptr),
                top_logprobs=5,
                out_indices_i64_ptr=(old_commit_i.ptr if idx_d is old_out else new_commit_i.ptr),
                out_values_f32_ptr=(old_commit_v.ptr if idx_d is old_out else new_commit_v.ptr),
                step_index=7,
                library=lib,
            )
        # Compare all sampler outputs exactly.
        for old_buf, new_buf, dtype, count in (
            (old_out[0], new_out[0], np.int32, rows),
            (old_out[1], new_out[1], np.float32, rows),
            (old_out[2], new_out[2], np.int32, rows),
            (old_commit_i, new_commit_i, np.int64, rows),
            (old_commit_v, new_commit_v, np.float32, rows),
            (old_top_i, new_top_i, np.int32, rows * 5),
            (old_top_v, new_top_v, np.float32, rows * 5),
        ):
            a = np.empty(count, dtype=dtype)
            b = np.empty(count, dtype=dtype)
            copy_device_to_host(host_array_ptr(a), old_buf, a.nbytes)
            copy_device_to_host(host_array_ptr(b), new_buf, b.nbytes)
            np.testing.assert_array_equal(a, b)

        restore_processors_inplace_f32_rows(
            logits_inplace_d.ptr,
            bias_offsets_d.ptr,
            bias_ids_d.ptr,
            saved_bias_d.ptr,
            history_offsets_d.ptr,
            history_ids_d.ptr,
            saved_history_d.ptr,
            rows,
            vocab_size,
            suppress_offsets_i32_ptr=suppress_offsets_d.ptr,
            suppress_token_ids_i32_ptr=suppress_ids_d.ptr,
            saved_suppress_values_f32_ptr=saved_suppress_d.ptr,
            min_tokens_i32_ptr=min_tokens_d.ptr,
            eos_token_ids_i32_ptr=eos_token_ids_d.ptr,
            step_indices_u64_ptr=step_indices_d.ptr,
            saved_eos_values_f32_ptr=saved_eos_d.ptr,
            threads=128,
            library=lib,
        )
        restored = np.empty_like(logits)
        copy_device_to_host(host_array_ptr(restored), logits_inplace_d, restored.nbytes)
        np.testing.assert_array_equal(restored.view(np.uint32), logits.view(np.uint32))
    finally:
        for buf in reversed(bufs):
            free(buf)


def _request_params(**overrides):
    values = {
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 0,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "logit_bias": (),
        "suppress_token_ids": (),
        "min_tokens": 0,
        "eos_token_id": None,
        "logprobs": True,
        "top_logprobs": 0,
        "stop_token_ids": (),
        "stop_token_sequences": (),
    }
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.skipif(not _has_gfx1100(), reason="gfx1100 HIP runtime not available")
def test_grammar_mask_kernel_and_native_sampler_match_host_masked_sampling(
    hip_test_target_arch,
) -> None:
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc
    from hipengine.generation.sampling import RowSamplingState, select_token
    from hipengine.kernels.backends import hip_target_arch_environment
    from hipengine.kernels.hip_gfx1100.sampling import build_sampler
    from hipengine.runtime.native_sampler import NativeSamplerWorkspace

    def pack_mask(allowed: np.ndarray) -> np.ndarray:
        packed = np.packbits(allowed != 0, bitorder="little")
        pad = (-int(packed.size)) % 4
        if pad:
            packed = np.pad(packed, (0, pad))
        return packed.view(np.uint32).copy()

    vocab_size = 96
    words_per_row = 3
    logits = np.asarray(
        [
            [2.0, 0.5, 1.5, -2.0, 4.0, 3.0, -1.0, 2.5, *([-0.25] * (vocab_size - 8))],
            [0.0, 3.0, 1.0, 2.0, -1.0, 4.0, 2.5, -2.0, *([-0.5] * (vocab_size - 8))],
            [1.0, -1.0, 2.0, 0.0, 1.0, -2.0, 3.0, 0.5, *([-0.75] * (vocab_size - 8))],
        ],
        dtype=np.float32,
    )
    allowed_a = np.zeros(vocab_size, dtype=np.uint8)
    allowed_a[[3, 7, 11, 20, 95]] = 1
    allowed_b = np.zeros(vocab_size, dtype=np.uint8)
    allowed_b[[1, 4, 6, 12, 33, 64, 88]] = 1
    masks = np.stack([pack_mask(allowed_a), pack_mask(allowed_b)], axis=0)
    assert masks.shape == (2, words_per_row)
    compiler_file = os.environ.get("HIPENGINE_COMPILER_VERSION_FILE")
    compiler_version = (
        pathlib.Path(compiler_file).read_text(encoding="utf-8")
        if compiler_file
        else None
    )
    with hip_target_arch_environment(hip_test_target_arch):
        sampler_library = build_sampler(load=True, compiler_version=compiler_version)
    runtime = get_hip_runtime()
    logits_buf = malloc(logits.nbytes, runtime=runtime)
    masks_buf = malloc(masks.nbytes, runtime=runtime)
    indices = np.asarray([1, -1, 0], dtype=np.int32)
    indices_buf = malloc(indices.nbytes, runtime=runtime)
    workspace = NativeSamplerWorkspace(
        runtime=runtime,
        vocab_size=vocab_size,
        sampler_library=sampler_library,
    )
    try:
        copy_host_to_device(logits_buf, host_array_ptr(logits), logits.nbytes, runtime=runtime)
        copy_host_to_device(masks_buf, host_array_ptr(masks), masks.nbytes, runtime=runtime)
        copy_host_to_device(indices_buf, host_array_ptr(indices), indices.nbytes, runtime=runtime)
        apply_grammar_mask_f32_rows(
            logits_buf.ptr,
            masks_buf.ptr,
            3,
            vocab_size,
            words_per_row,
            grammar_mask_indices_i32_ptr=indices_buf.ptr,
            library=sampler_library,
            runtime=runtime,
        )
        masked = np.empty_like(logits)
        copy_device_to_host(host_array_ptr(masked), logits_buf, masked.nbytes, runtime=runtime)
        for row, allowed in enumerate((allowed_b, np.ones(vocab_size, dtype=np.uint8), allowed_a)):
            np.testing.assert_array_equal(np.isfinite(masked[row]), allowed != 0)
            finite = allowed != 0
            np.testing.assert_array_equal(masked[row, finite], logits[row, finite])
            assert np.all(masked[row, ~finite] == -np.inf)

        # Workspace sampling: grammar mask plus processors, with input logits
        # left bit-identical because the mask runs on a workspace copy.
        copy_host_to_device(logits_buf, host_array_ptr(logits), logits.nbytes, runtime=runtime)
        params = _request_params(
            temperature=0.8,
            top_k=4,
            top_p=0.9,
            min_p=0.05,
            logit_bias=((7, 2.0), (20, -1.5)),
            suppress_token_ids=(95,),
            min_tokens=2,
            eos_token_id=11,
            repetition_penalty=1.15,
            presence_penalty=0.2,
            frequency_penalty=0.05,
            logprobs=True,
            top_logprobs=3,
        )
        host_state = RowSamplingState(
            prompt_tokens=(7, 20, 7),
            generated_tokens=(7,),
            seed=1234,
            step_index=2,
        )
        gpu_state = RowSamplingState(
            prompt_tokens=(7, 20, 7),
            generated_tokens=(7,),
            seed=1234,
            step_index=2,
        )
        host_logits = logits[0].copy()
        host_logits[allowed_a == 0] = -np.inf
        expected = select_token(host_logits, params, host_state)
        actual = workspace.sample(
            logits_buf.ptr,
            params,
            gpu_state,
            grammar_mask_words=pack_mask(allowed_a),
        )
        assert actual.token_id == expected.token_id
        np.testing.assert_allclose(actual.logit, expected.logit, rtol=0, atol=1e-6)
        np.testing.assert_allclose(actual.logprob, expected.logprob, rtol=0, atol=2e-5)
        assert gpu_state.generated_tokens == host_state.generated_tokens
        assert gpu_state.step_index == host_state.step_index == 3
        restored = np.empty_like(logits)
        copy_device_to_host(host_array_ptr(restored), logits_buf, restored.nbytes, runtime=runtime)
        np.testing.assert_array_equal(restored.view(np.uint32), logits.view(np.uint32))

        # Grammar mask without processors still preserves raw logits.
        plain = _request_params(temperature=0.7, logprobs=True)
        plain_state = RowSamplingState(prompt_tokens=(1,), seed=5, step_index=0)
        plain_logits = logits[0].copy()
        plain_logits[allowed_a == 0] = -np.inf
        plain_expected = select_token(
            plain_logits,
            plain,
            RowSamplingState(prompt_tokens=(1,), seed=5, step_index=0),
        )
        plain_actual = workspace.sample(
            logits_buf.ptr,
            plain,
            plain_state,
            grammar_mask_words=pack_mask(allowed_a),
        )
        assert plain_actual.token_id == plain_expected.token_id
        np.testing.assert_allclose(plain_actual.logit, plain_expected.logit, rtol=0, atol=1e-6)
        np.testing.assert_allclose(plain_actual.logprob, plain_expected.logprob, rtol=0, atol=2e-5)
        restored = np.empty_like(logits)
        copy_device_to_host(host_array_ptr(restored), logits_buf, restored.nbytes, runtime=runtime)
        np.testing.assert_array_equal(restored.view(np.uint32), logits.view(np.uint32))
        with pytest.raises(ValueError, match="cover the vocabulary"):
            workspace.sample(
                logits_buf.ptr,
                plain,
                RowSamplingState(prompt_tokens=(1,), seed=5, step_index=0),
                grammar_mask_words=np.asarray([1], dtype=np.uint32),
            )
    finally:
        workspace.close()
        for buf in (indices_buf, masks_buf, logits_buf):
            free(buf, runtime=runtime)


@pytest.mark.skipif(not _has_gfx1100(), reason="gfx1100 HIP runtime not available")
def test_gguf_native_sampler_workspace_batches_supported_rows_and_fails_closed(
    hip_test_target_arch,
) -> None:
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc
    from hipengine.generation.sampling import RowSamplingState, select_token
    from hipengine.kernels.backends import hip_target_arch_environment
    from hipengine.kernels.hip_gfx1100.sampling import build_sampler
    from hipengine.runtime.native_sampler import NativeSamplerWorkspace

    logits = np.asarray(
        [
            [2.0, 0.5, 1.5, -2.0, 4.0, 3.0, -1.0, 2.5],
            [0.0, 3.0, 1.0, 2.0, -1.0, 4.0, 2.5, -2.0],
        ],
        dtype=np.float32,
    )
    compiler_file = os.environ.get("HIPENGINE_COMPILER_VERSION_FILE")
    compiler_version = (
        pathlib.Path(compiler_file).read_text(encoding="utf-8")
        if compiler_file
        else None
    )
    with hip_target_arch_environment(hip_test_target_arch):
        sampler_library = build_sampler(
            load=True,
            compiler_version=compiler_version,
        )

    runtime = get_hip_runtime()
    logits_buf = malloc(logits.nbytes, runtime=runtime)
    workspace = NativeSamplerWorkspace(
        runtime=runtime,
        vocab_size=int(logits.shape[1]),
        sampler_library=sampler_library,
    )
    try:
        copy_host_to_device(
            logits_buf,
            host_array_ptr(logits),
            logits.nbytes,
            runtime=runtime,
        )
        sampled_params = _request_params(
            temperature=0.85,
            top_k=4,
            top_p=0.8,
            min_p=0.1,
            logprobs=True,
            top_logprobs=3,
        )
        first_states = (
            RowSamplingState(prompt_tokens=(1,), seed=91, step_index=3),
            RowSamplingState(prompt_tokens=(2,), seed=92, step_index=3),
        )
        second_states = (
            RowSamplingState(prompt_tokens=(1,), seed=91, step_index=3),
            RowSamplingState(prompt_tokens=(2,), seed=92, step_index=3),
        )
        first = workspace.sample_rows(
            logits_buf.ptr,
            (sampled_params, sampled_params),
            first_states,
        )
        second = workspace.sample_rows(
            logits_buf.ptr,
            (sampled_params, sampled_params),
            second_states,
        )
        assert [sample.token_id for sample in first] == [
            sample.token_id for sample in second
        ]
        assert [sample.logprob for sample in first] == [
            sample.logprob for sample in second
        ]
        assert [sample.top_logprobs for sample in first] == [
            sample.top_logprobs for sample in second
        ]
        assert all(sample.mode.value == "gpu_sample" for sample in first)
        assert all(len(sample.top_logprobs) <= 3 for sample in first)
        assert all(state.step_index == 4 for state in first_states)

        processed_params = _request_params(
            temperature=0.85,
            top_k=1,
            top_p=0.7,
            min_p=0.2,
            logit_bias=((1, 3.5), (4, -3.0)),
            suppress_token_ids=(5,),
            min_tokens=3,
            eos_token_id=4,
            repetition_penalty=1.2,
            presence_penalty=0.25,
            frequency_penalty=0.1,
        )
        expected_state = RowSamplingState(
            prompt_tokens=(1, 1, 4),
            generated_tokens=(2,),
            seed=17,
            step_index=1,
        )
        actual_state = RowSamplingState(
            prompt_tokens=(1, 1, 4),
            generated_tokens=(2,),
            seed=17,
            step_index=1,
        )
        expected = select_token(logits[0], processed_params, expected_state)
        actual = workspace.sample(
            logits_buf.ptr,
            processed_params,
            actual_state,
        )
        assert actual.token_id == expected.token_id
        np.testing.assert_allclose(actual.logit, expected.logit, rtol=0, atol=1e-6)
        np.testing.assert_allclose(actual.logprob, expected.logprob, rtol=0, atol=2e-5)
        assert actual_state.generated_tokens == expected_state.generated_tokens
        assert actual_state.step_index == expected_state.step_index == 2
        restored_logits = np.empty_like(logits)
        copy_device_to_host(host_array_ptr(restored_logits), logits_buf, restored_logits.nbytes)
        np.testing.assert_array_equal(restored_logits.view(np.uint32), logits.view(np.uint32))

        full_filter = _request_params(
            temperature=0.9,
            top_k=0,
            top_p=0.75,
            min_p=0.12,
            top_logprobs=4,
        )
        full_a = workspace.sample(
            logits_buf.ptr,
            full_filter,
            RowSamplingState(prompt_tokens=(1,), seed=111, step_index=2),
        )
        full_b = workspace.sample(
            logits_buf.ptr,
            full_filter,
            RowSamplingState(prompt_tokens=(1,), seed=111, step_index=2),
        )
        assert full_a == full_b

        unsupported_state = RowSamplingState(
            prompt_tokens=(1,),
            forced_tokens_pending=(6,),
        )
        with pytest.raises(NotImplementedError, match="supports_native_gpu_sampling"):
            workspace.sample(
                logits_buf.ptr,
                _request_params(temperature=0.0, logprobs=False),
                unsupported_state,
            )
        with pytest.raises(NotImplementedError, match="supports_native_gpu_sampling"):
            workspace.sample(
                logits_buf.ptr,
                _request_params(temperature=0.8, top_k=65),
                unsupported_state,
            )
        assert unsupported_state.step_index == 0
        assert unsupported_state.forced_tokens == (6,)
    finally:
        workspace.close()
        free(logits_buf, runtime=runtime)


@pytest.mark.skipif(not _has_gfx1100(), reason="gfx1100 HIP runtime not available")
def test_c1_paro_native_sampler_route_matches_cpu_reference_and_updates_state(
    hip_test_target_arch,
) -> None:
    from hipengine.core.dtype import DType
    from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc
    from hipengine.generation.sampling import RowSamplingState
    from hipengine.kernels.backends import hip_target_arch_environment
    from hipengine.kernels.hip_gfx1100.sampling import build_sampler
    from hipengine.runtime.qwen35_paro_runner import Qwen35ParoResidentSession

    logits = np.array(
        [[2.0, 0.5, 1.5, -np.inf, 4.0, 3.0, np.nan, 2.5, -1.0, 0.0, 1.0, 3.5]],
        dtype=np.float32,
    )
    vocab_size = int(logits.shape[1])
    compiler_file = os.environ.get("HIPENGINE_COMPILER_VERSION_FILE")
    compiler_version = pathlib.Path(compiler_file).read_text(encoding="utf-8") if compiler_file else None
    with hip_target_arch_environment(hip_test_target_arch):
        lib = build_sampler(load=True, compiler_version=compiler_version)

    runtime = None
    buffers = []

    def alloc(nbytes: int):
        buf = malloc(max(int(nbytes), 4), runtime=runtime)
        buffers.append(buf)
        return buf

    session = object.__new__(Qwen35ParoResidentSession)
    try:
        from hipengine.core.hip import get_hip_runtime

        runtime = get_hip_runtime()
        session.runtime = runtime
        session.vocab_size = vocab_size
        session.buffers = buffers
        session.lm_logits = alloc(logits.nbytes)
        session.lm_out_index = alloc(DType.INT64.itemsize)
        session.lm_out_value = alloc(DType.FP32.itemsize)
        session._native_sampler_library = lib
        session._native_sampling_params = None
        session._native_sampling_state = None
        session._host_sampling_params = None
        session._host_sampling_state = None
        session._host_sampling_states_by_slot = None
        session.tokenizer = SimpleNamespace(decode=lambda ids: f"T{int(ids[0])}")
        session._project_logits_device_from_hidden = MethodType(lambda self, hidden: None, session)

        def run_case(
            params,
            state,
            expected_id: int,
            expected_logprob: np.float32,
            expected_logit: np.float32,
            expected_top_logprobs: tuple[tuple[int, np.float32], ...] = (),
        ):
            copy_host_to_device(session.lm_logits, host_array_ptr(logits), logits.nbytes, runtime=runtime)
            session.configure_native_sampler(params, state)
            result = session._sample_from_hidden(SimpleNamespace())
            restored_logits = np.empty_like(logits)
            copy_device_to_host(host_array_ptr(restored_logits), session.lm_logits, restored_logits.nbytes, runtime=runtime)
            np.testing.assert_array_equal(restored_logits.view(np.uint32), logits.view(np.uint32))
            observed_index = np.empty((1,), dtype=np.int64)
            observed_value = np.empty((1,), dtype=np.float32)
            copy_device_to_host(host_array_ptr(observed_index), session.lm_out_index, runtime=runtime)
            copy_device_to_host(host_array_ptr(observed_value), session.lm_out_value, runtime=runtime)

            assert result.token_id == int(expected_id)
            assert result.token_text == f"T{int(expected_id)}"
            np.testing.assert_allclose(np.array([result.logprob], dtype=np.float32), np.array([expected_logprob], dtype=np.float32), rtol=0, atol=2e-5)
            np.testing.assert_allclose(np.array([result.logit], dtype=np.float32), np.array([expected_logit], dtype=np.float32), rtol=0, atol=1e-6)
            assert tuple(token_id for token_id, _logprob in result.top_logprobs) == tuple(
                int(token_id) for token_id, _logprob in expected_top_logprobs
            )
            np.testing.assert_allclose(
                np.array([logprob for _token_id, logprob in result.top_logprobs], dtype=np.float32),
                np.array([logprob for _token_id, logprob in expected_top_logprobs], dtype=np.float32),
                rtol=0,
                atol=2e-5,
            )
            assert int(observed_index[0]) == int(expected_id)
            np.testing.assert_allclose(observed_value, np.array([expected_logit], dtype=np.float32), rtol=0, atol=1e-6)
            assert state.generated_tokens[-1] == int(expected_id)
            return result

        seed = 0x100
        step_index = 4
        full_params = _request_params(temperature=0.9, top_k=0)
        full_state = RowSamplingState(prompt_tokens=(0, 1), seed=seed, step_index=step_index)
        full_expected = _cpu_full_vocab_reference(
            logits,
            np.array([0.9], dtype=np.float32),
            np.array([seed], dtype=np.uint64),
            step_index=step_index,
        )
        full_first = run_case(
            full_params,
            full_state,
            int(full_expected[0][0]),
            full_expected[1][0],
            logits[0, int(full_expected[0][0])],
        )
        full_second = run_case(
            full_params,
            RowSamplingState(prompt_tokens=(0, 1), seed=seed, step_index=step_index),
            int(full_expected[0][0]),
            full_expected[1][0],
            logits[0, int(full_expected[0][0])],
        )
        assert full_second.token_id == full_first.token_id
        assert full_state.step_index == step_index + 1

        full_top_seed = 0x170
        full_top_step = 3
        full_top_params = _request_params(temperature=0.9, top_k=0, top_logprobs=3)
        full_top_state = RowSamplingState(prompt_tokens=(0,), seed=full_top_seed, step_index=full_top_step)
        full_top_expected = _cpu_full_vocab_reference(
            logits,
            np.array([0.9], dtype=np.float32),
            np.array([full_top_seed], dtype=np.uint64),
            step_index=full_top_step,
        )
        full_top_expected_top = _cpu_full_vocab_top_logprobs_reference(
            logits,
            np.array([0.9], dtype=np.float32),
            3,
        )
        run_case(
            full_top_params,
            full_top_state,
            int(full_top_expected[0][0]),
            full_top_expected[1][0],
            logits[0, int(full_top_expected[0][0])],
            tuple(
                (int(token_id), np.float32(logprob))
                for token_id, logprob in zip(
                    full_top_expected_top[0][0],
                    full_top_expected_top[1][0],
                    strict=True,
                )
            ),
        )
        assert full_top_state.step_index == full_top_step + 1

        top_logprobs_seed = 0x180
        top_logprobs_step = 2
        top_logprobs_params = _request_params(temperature=0.85, top_k=4, top_logprobs=3)
        top_logprobs_state = RowSamplingState(prompt_tokens=(0,), seed=top_logprobs_seed, step_index=top_logprobs_step)
        top_logprobs_expected = _cpu_reference(
            logits,
            np.array([0.85], dtype=np.float32),
            np.array([top_logprobs_seed], dtype=np.uint64),
            top_k=4,
            step_index=top_logprobs_step,
        )
        run_case(
            top_logprobs_params,
            top_logprobs_state,
            int(top_logprobs_expected[0][0]),
            top_logprobs_expected[1][0],
            logits[0, int(top_logprobs_expected[0][0])],
            tuple(
                (int(token_id), np.float32(logprob))
                for token_id, logprob in zip(
                    top_logprobs_expected[2][0, :3],
                    top_logprobs_expected[3][0, :3],
                    strict=True,
                )
            ),
        )
        assert top_logprobs_state.step_index == top_logprobs_step + 1

        bounded_filter_seed = 0x190
        bounded_filter_step = 1
        bounded_filter_params = _request_params(
            temperature=0.85,
            top_k=5,
            top_p=0.75,
            min_p=0.12,
            top_logprobs=4,
        )
        bounded_filter_state = RowSamplingState(prompt_tokens=(0,), seed=bounded_filter_seed, step_index=bounded_filter_step)
        bounded_filter_expected = _cpu_reference(
            logits,
            np.array([0.85], dtype=np.float32),
            np.array([bounded_filter_seed], dtype=np.uint64),
            top_k=5,
            step_index=bounded_filter_step,
            top_p=0.75,
            min_p=0.12,
        )
        bounded_expected_pairs = tuple(
            (int(token_id), np.float32(logprob))
            for token_id, logprob in zip(
                bounded_filter_expected[2][0, :4],
                bounded_filter_expected[3][0, :4],
                strict=True,
            )
            if np.isfinite(logprob)
        )
        run_case(
            bounded_filter_params,
            bounded_filter_state,
            int(bounded_filter_expected[0][0]),
            bounded_filter_expected[1][0],
            logits[0, int(bounded_filter_expected[0][0])],
            bounded_expected_pairs,
        )
        assert bounded_filter_state.step_index == bounded_filter_step + 1

        proc_seed = 0x200
        proc_step = 3
        proc_params = _request_params(
            temperature=0.75,
            top_k=4,
            logit_bias=((1, 3.0), (4, -2.0)),
            suppress_token_ids=(5,),
            min_tokens=4,
            eos_token_id=4,
            repetition_penalty=1.2,
            presence_penalty=0.25,
            frequency_penalty=0.1,
        )
        proc_state = RowSamplingState(prompt_tokens=(4, 4, 8), generated_tokens=(1,), seed=proc_seed, step_index=proc_step)
        proc_logits = _cpu_process_reference(
            logits,
            np.array([0, 2], dtype=np.int32),
            np.array([1, 4], dtype=np.int32),
            np.array([3.0, -2.0], dtype=np.float32),
            np.array([0, 3], dtype=np.int32),
            np.array([1, 4, 8], dtype=np.int32),
            np.array([1, 2, 1], dtype=np.int32),
            np.array([1.2], dtype=np.float32),
            np.array([0.25], dtype=np.float32),
            np.array([0.1], dtype=np.float32),
            suppress_offsets=np.array([0, 1], dtype=np.int32),
            suppress_token_ids=np.array([5], dtype=np.int32),
            min_tokens=np.array([4], dtype=np.int32),
            eos_token_ids=np.array([4], dtype=np.int32),
            step_indices=np.array([proc_step], dtype=np.uint64),
        )
        proc_expected = _cpu_reference(
            proc_logits,
            np.array([0.75], dtype=np.float32),
            np.array([proc_seed], dtype=np.uint64),
            top_k=4,
            step_index=proc_step,
        )
        run_case(
            proc_params,
            proc_state,
            int(proc_expected[0][0]),
            proc_expected[1][0],
            proc_logits[0, int(proc_expected[0][0])],
        )
        assert proc_state.step_index == proc_step + 1

        top_p_seed = 0x300
        top_p_step = 5
        top_p_params = _request_params(temperature=1.0, top_p=0.7, top_k=0)
        top_p_state = RowSamplingState(prompt_tokens=(2,), seed=top_p_seed, step_index=top_p_step)
        top_p_expected = _cpu_top_p_reference(
            logits,
            np.array([1.0], dtype=np.float32),
            np.array([0.7], dtype=np.float32),
            np.array([0.0], dtype=np.float32),
            np.array([top_p_seed], dtype=np.uint64),
            step_index=top_p_step,
        )
        run_case(
            top_p_params,
            top_p_state,
            int(top_p_expected[0][0]),
            top_p_expected[1][0],
            logits[0, int(top_p_expected[0][0])],
        )
        assert top_p_state.step_index == top_p_step + 1
    finally:
        for buf in reversed(buffers):
            free(buf, runtime=runtime)


def _cpu_top_p_reference(
    logits: np.ndarray,
    temperatures: np.ndarray,
    top_ps: np.ndarray,
    min_ps: np.ndarray,
    seeds: np.ndarray,
    *,
    step_index: int,
    top_logprobs: int = 0,
):
    rows, _vocab = logits.shape
    selected = np.full((rows,), -1, dtype=np.int32)
    selected_logprobs = np.full((rows,), _NEG_INF, dtype=np.float32)
    retained_counts = np.zeros((rows,), dtype=np.int32)
    top_indices = np.full((rows, max(int(top_logprobs), 1)), -1, dtype=np.int32)
    top_logprob_values = np.full((rows, max(int(top_logprobs), 1)), _NEG_INF, dtype=np.float32)

    for row in range(rows):
        finite_ids = np.flatnonzero(np.isfinite(logits[row])).astype(np.int64, copy=False)
        if finite_ids.size == 0:
            continue
        order = np.lexsort((finite_ids, -logits[row, finite_ids]))
        sorted_ids = finite_ids[order]
        temp = np.float32(temperatures[row])
        if not np.isfinite(temp) or not (temp > np.float32(0.0)):
            selected[row] = np.int32(sorted_ids[0])
            selected_logprobs[row] = np.float32(0.0)
            retained_counts[row] = np.int32(1)
            if top_logprobs > 0:
                top_indices[row, 0] = np.int32(sorted_ids[0])
                top_logprob_values[row, 0] = np.float32(0.0)
            continue
        scaled = (logits[row, sorted_ids].astype(np.float32) / temp).astype(np.float32)
        max_scaled = np.float32(scaled[0])
        weights = np.exp((scaled - max_scaled).astype(np.float32)).astype(np.float32)
        full_sum = np.float32(weights.sum(dtype=np.float32))
        top_p = np.float32(top_ps[row])
        if top_p < np.float32(1.0):
            if top_p <= np.float32(0.0):
                keep_count = 1
            else:
                keep_count = int(np.searchsorted(np.cumsum(weights / full_sum, dtype=np.float32), top_p, side="left")) + 1
                keep_count = max(1, min(keep_count, sorted_ids.size))
            sorted_ids = sorted_ids[:keep_count]
            weights = weights[:keep_count]
        min_p = np.float32(min_ps[row])
        if min_p > np.float32(0.0):
            mask = weights >= min_p
            if np.any(mask):
                sorted_ids = sorted_ids[mask]
                weights = weights[mask]
            else:
                sorted_ids = sorted_ids[:1]
                weights = weights[:1]
        retained_counts[row] = np.int32(sorted_ids.size)
        retained_sum = np.float32(weights.sum(dtype=np.float32))
        if top_logprobs > 0:
            limit = min(int(top_logprobs), int(sorted_ids.size))
            top_indices[row, :limit] = sorted_ids[:limit].astype(np.int32)
            top_logprob_values[row, :limit] = np.log(
                (weights[:limit] / retained_sum).astype(np.float32)
            ).astype(np.float32)
        draw = np.float32(_uniform01(int(seeds[row]), step_index, row) * retained_sum)
        cumulative = np.cumsum(weights, dtype=np.float32)
        choice = int(np.searchsorted(cumulative, draw, side="right"))
        if choice >= sorted_ids.size:
            choice = sorted_ids.size - 1
        selected[row] = np.int32(sorted_ids[choice])
        selected_logprobs[row] = np.float32(np.log(np.float32(weights[choice] / retained_sum)))

    if top_logprobs <= 0:
        return selected, selected_logprobs, retained_counts
    return selected, selected_logprobs, retained_counts, top_indices[:, :top_logprobs], top_logprob_values[:, :top_logprobs]


@pytest.mark.skipif(not _has_gfx1100(), reason="gfx1100 HIP runtime not available")
def test_top_p_temperature_sampler_matches_cpu_reference_and_is_deterministic(
    hip_test_target_arch,
) -> None:
    from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc
    from hipengine.kernels.backends import hip_target_arch_environment
    from hipengine.kernels.hip_gfx1100.sampling import build_sampler

    logits = np.array(
        [
            [3.0, 2.0, 1.0, 0.0, -1.0, np.nan, -np.inf, 0.5],
            [4.0, 3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0],
            [3.0, 2.4, 1.0, 0.0, -2.0, 2.4, -np.inf, np.nan],
            [2.0, 2.0, 1.0, -1.0, 0.0, -np.inf, np.nan, 0.5],
        ],
        dtype=np.float32,
    )
    rows, vocab_size = logits.shape
    temperatures = np.array([1.0, 0.8, 1.0, 1.0], dtype=np.float32)
    top_ps = np.array([0.7, 0.0, 1.0, 0.8], dtype=np.float32)
    min_ps = np.array([0.0, 0.0, 0.5, 0.0], dtype=np.float32)
    seeds = np.array([0x101, 0x202, 0x303, 0x404], dtype=np.uint64)
    step_index = 13
    top_logprobs = 3
    expected = _cpu_top_p_reference(
        logits,
        temperatures,
        top_ps,
        min_ps,
        seeds,
        step_index=step_index,
        top_logprobs=top_logprobs,
    )

    compiler_file = os.environ.get("HIPENGINE_COMPILER_VERSION_FILE")
    compiler_version = pathlib.Path(compiler_file).read_text(encoding="utf-8") if compiler_file else None
    with hip_target_arch_environment(hip_test_target_arch):
        lib = build_sampler(load=True, compiler_version=compiler_version)

    bufs = []

    def upload(array: np.ndarray):
        arr = np.ascontiguousarray(array)
        buf = malloc(max(arr.nbytes, 4))
        bufs.append(buf)
        copy_host_to_device(buf, host_array_ptr(arr), arr.nbytes)
        return buf

    def alloc(nbytes: int):
        buf = malloc(max(nbytes, 4))
        bufs.append(buf)
        return buf

    def download(buf, shape, dtype):
        out = np.empty(shape, dtype=dtype)
        copy_device_to_host(host_array_ptr(out), buf, out.nbytes)
        return out

    try:
        logits_d = upload(logits)
        temperatures_d = upload(temperatures)
        top_ps_d = upload(top_ps)
        min_ps_d = upload(min_ps)
        seeds_d = upload(seeds)
        selected_d = alloc(rows * np.dtype(np.int32).itemsize)
        selected_logprobs_d = alloc(rows * np.dtype(np.float32).itemsize)
        retained_counts_d = alloc(rows * np.dtype(np.int32).itemsize)
        top_indices_d = alloc(rows * top_logprobs * np.dtype(np.int32).itemsize)
        top_logprobs_d = alloc(rows * top_logprobs * np.dtype(np.float32).itemsize)

        sample_top_p_temperature_f32_rows_i32(
            logits_d.ptr,
            temperatures_d.ptr,
            top_ps_d.ptr,
            min_ps_d.ptr,
            seeds_d.ptr,
            selected_d.ptr,
            selected_logprobs_d.ptr,
            retained_counts_d.ptr,
            rows,
            vocab_size,
            out_top_indices_i32_ptr=top_indices_d.ptr,
            out_top_logprobs_f32_ptr=top_logprobs_d.ptr,
            top_logprobs=top_logprobs,
            step_index=step_index,
            threads=128,
            library=lib,
        )
        first = (
            download(selected_d, (rows,), np.int32),
            download(selected_logprobs_d, (rows,), np.float32),
            download(retained_counts_d, (rows,), np.int32),
            download(top_indices_d, (rows, top_logprobs), np.int32),
            download(top_logprobs_d, (rows, top_logprobs), np.float32),
        )

        sample_top_p_temperature_f32_rows_i32(
            logits_d.ptr,
            temperatures_d.ptr,
            top_ps_d.ptr,
            min_ps_d.ptr,
            seeds_d.ptr,
            selected_d.ptr,
            selected_logprobs_d.ptr,
            retained_counts_d.ptr,
            rows,
            vocab_size,
            out_top_indices_i32_ptr=top_indices_d.ptr,
            out_top_logprobs_f32_ptr=top_logprobs_d.ptr,
            top_logprobs=top_logprobs,
            step_index=step_index,
            threads=128,
            library=lib,
        )
        second = (
            download(selected_d, (rows,), np.int32),
            download(selected_logprobs_d, (rows,), np.float32),
            download(retained_counts_d, (rows,), np.int32),
            download(top_indices_d, (rows, top_logprobs), np.int32),
            download(top_logprobs_d, (rows, top_logprobs), np.float32),
        )

        assert np.array_equal(first[0], expected[0])
        np.testing.assert_allclose(first[1], expected[1], rtol=0, atol=2e-5)
        assert np.array_equal(first[2], expected[2])
        assert np.array_equal(first[3], expected[3])
        np.testing.assert_allclose(first[4], expected[4], rtol=0, atol=2e-5)
        assert np.array_equal(first[0], second[0])
        np.testing.assert_allclose(first[1], second[1], rtol=0, atol=0)
        assert np.array_equal(first[2], second[2])
        assert np.array_equal(first[3], second[3])
        np.testing.assert_allclose(first[4], second[4], rtol=0, atol=0)
    finally:
        for buf in reversed(bufs):
            free(buf)


def _cpu_full_vocab_reference(logits: np.ndarray, temperatures: np.ndarray, seeds: np.ndarray, *, step_index: int):
    rows, vocab = logits.shape
    selected = np.full((rows,), -1, dtype=np.int32)
    selected_logprobs = np.full((rows,), _NEG_INF, dtype=np.float32)

    for row in range(rows):
        row_logits = logits[row]
        finite_ids = np.flatnonzero(np.isfinite(row_logits)).astype(np.int64, copy=False)
        if finite_ids.size == 0:
            continue
        finite_values = row_logits[finite_ids]
        order = np.lexsort((finite_ids, -finite_values))
        argmax_id = np.int32(finite_ids[order[0]])
        max_value = np.float32(row_logits[int(argmax_id)])
        temp = np.float32(temperatures[row])
        if not np.isfinite(temp) or not (temp > np.float32(0.0)):
            selected[row] = argmax_id
            selected_logprobs[row] = np.float32(0.0)
            continue

        weights_by_id = np.zeros((vocab,), dtype=np.float32)
        weight_sum = np.float32(0.0)
        max_scaled = np.float32(max_value / temp)
        for token_id in finite_ids:
            value = np.float32(row_logits[int(token_id)] / temp - max_scaled)
            weight = np.float32(np.exp(value))
            weights_by_id[int(token_id)] = weight
            weight_sum = np.float32(weight_sum + weight)
        log_denom = np.float32(np.log(weight_sum) + max_scaled)
        threshold = np.float32(_uniform01(int(seeds[row]), step_index, row) * weight_sum)
        cumulative = np.float32(0.0)
        selected_id = argmax_id
        for token_id in range(vocab):
            weight = weights_by_id[token_id]
            if weight == np.float32(0.0):
                continue
            cumulative = np.float32(cumulative + weight)
            if threshold <= cumulative:
                selected_id = np.int32(token_id)
                break
        selected[row] = selected_id
        selected_logprobs[row] = np.float32(row_logits[int(selected_id)] / temp - log_denom)

    return selected, selected_logprobs


def _cpu_full_vocab_top_logprobs_reference(logits: np.ndarray, temperatures: np.ndarray, top_logprobs: int):
    rows, vocab = logits.shape
    top_indices = np.full((rows, top_logprobs), -1, dtype=np.int32)
    top_logprob_values = np.full((rows, top_logprobs), _NEG_INF, dtype=np.float32)

    for row in range(rows):
        row_logits = logits[row]
        finite_ids = np.flatnonzero(np.isfinite(row_logits)).astype(np.int64, copy=False)
        if finite_ids.size == 0:
            continue
        finite_values = row_logits[finite_ids]
        order = np.lexsort((finite_ids, -finite_values))
        sorted_ids = finite_ids[order]
        limit = min(int(top_logprobs), int(sorted_ids.size))
        top_indices[row, :limit] = sorted_ids[:limit].astype(np.int32)
        temp = np.float32(temperatures[row])
        if not np.isfinite(temp) or not (temp > np.float32(0.0)):
            top_logprob_values[row, 0] = np.float32(0.0)
            continue
        scaled = (row_logits[finite_ids].astype(np.float32) / temp).astype(np.float32)
        max_scaled = np.float32(np.max(scaled))
        weights = np.exp((scaled - max_scaled).astype(np.float32)).astype(np.float32)
        weight_sum = np.float32(weights.sum(dtype=np.float32))
        log_denom = np.float32(np.log(weight_sum) + max_scaled)
        top_logprob_values[row, :limit] = (
            row_logits[sorted_ids[:limit]].astype(np.float32) / temp - log_denom
        ).astype(np.float32)

    return top_indices, top_logprob_values


@pytest.mark.skipif(not _has_gfx1100(), reason="gfx1100 HIP runtime not available")
def test_temperature_sampler_matches_cpu_reference_and_is_deterministic(
    hip_test_target_arch,
) -> None:
    from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc
    from hipengine.kernels.backends import hip_target_arch_environment
    from hipengine.kernels.hip_gfx1100.sampling import build_sampler

    rows = 3
    vocab_size = 257
    step_index = 11
    rng = np.random.default_rng(0x7109A11)
    logits = (rng.standard_normal((rows, vocab_size), dtype=np.float32) * np.float32(0.9)).astype(np.float32)
    logits[0, 3] = np.float32(8.0)
    logits[0, 7] = np.float32(8.0)  # Argmax tie: lower id wins for temp<=0 fallback only.
    logits[1, 20] = np.float32(5.0)
    logits[1, 21] = np.float32(4.75)
    logits[2, 4] = np.float32(np.nan)
    logits[2, 9] = np.float32(-np.inf)
    temperatures = np.array([0.65, 1.2, 2.0], dtype=np.float32)
    seeds = np.array([0xAAAA_1111, 0xBBBB_2222, 0xCCCC_3333_4444], dtype=np.uint64)
    top_logprobs = 5
    expected = _cpu_full_vocab_reference(logits, temperatures, seeds, step_index=step_index)
    expected_top = _cpu_full_vocab_top_logprobs_reference(logits, temperatures, top_logprobs)

    compiler_file = os.environ.get("HIPENGINE_COMPILER_VERSION_FILE")
    compiler_version = pathlib.Path(compiler_file).read_text(encoding="utf-8") if compiler_file else None
    with hip_target_arch_environment(hip_test_target_arch):
        lib = build_sampler(load=True, compiler_version=compiler_version)

    bufs = []

    def upload(array: np.ndarray):
        arr = np.ascontiguousarray(array)
        buf = malloc(max(arr.nbytes, 4))
        bufs.append(buf)
        copy_host_to_device(buf, host_array_ptr(arr), arr.nbytes)
        return buf

    def alloc(nbytes: int):
        buf = malloc(max(nbytes, 4))
        bufs.append(buf)
        return buf

    def download(buf, shape, dtype):
        out = np.empty(shape, dtype=dtype)
        copy_device_to_host(host_array_ptr(out), buf, out.nbytes)
        return out

    try:
        logits_d = upload(logits)
        temperatures_d = upload(temperatures)
        seeds_d = upload(seeds)
        selected_d = alloc(rows * np.dtype(np.int32).itemsize)
        selected_logprobs_d = alloc(rows * np.dtype(np.float32).itemsize)
        top_indices_d = alloc(rows * top_logprobs * np.dtype(np.int32).itemsize)
        top_logprobs_d = alloc(rows * top_logprobs * np.dtype(np.float32).itemsize)

        sample_temperature_f32_rows_i32(
            logits_d.ptr,
            temperatures_d.ptr,
            seeds_d.ptr,
            selected_d.ptr,
            selected_logprobs_d.ptr,
            rows,
            vocab_size,
            step_index=step_index,
            threads=128,
            library=lib,
        )
        sample_temperature_top_logprobs_f32_rows_i32(
            logits_d.ptr,
            temperatures_d.ptr,
            top_indices_d.ptr,
            top_logprobs_d.ptr,
            rows,
            vocab_size,
            top_logprobs,
            threads=128,
            library=lib,
        )
        first = (
            download(selected_d, (rows,), np.int32),
            download(selected_logprobs_d, (rows,), np.float32),
            download(top_indices_d, (rows, top_logprobs), np.int32),
            download(top_logprobs_d, (rows, top_logprobs), np.float32),
        )

        sample_temperature_f32_rows_i32(
            logits_d.ptr,
            temperatures_d.ptr,
            seeds_d.ptr,
            selected_d.ptr,
            selected_logprobs_d.ptr,
            rows,
            vocab_size,
            step_index=step_index,
            threads=128,
            library=lib,
        )
        sample_temperature_top_logprobs_f32_rows_i32(
            logits_d.ptr,
            temperatures_d.ptr,
            top_indices_d.ptr,
            top_logprobs_d.ptr,
            rows,
            vocab_size,
            top_logprobs,
            threads=128,
            library=lib,
        )
        second = (
            download(selected_d, (rows,), np.int32),
            download(selected_logprobs_d, (rows,), np.float32),
            download(top_indices_d, (rows, top_logprobs), np.int32),
            download(top_logprobs_d, (rows, top_logprobs), np.float32),
        )

        assert np.array_equal(first[0], expected[0])
        np.testing.assert_allclose(first[1], expected[1], rtol=0, atol=2e-5)
        assert np.array_equal(first[2], expected_top[0])
        np.testing.assert_allclose(first[3], expected_top[1], rtol=0, atol=2e-5)
        assert np.array_equal(first[0], second[0])
        np.testing.assert_allclose(first[1], second[1], rtol=0, atol=0)
        assert np.array_equal(first[2], second[2])
        np.testing.assert_allclose(first[3], second[3], rtol=0, atol=0)
    finally:
        for buf in reversed(bufs):
            free(buf)


@pytest.mark.skipif(not _has_gfx1100(), reason="gfx1100 HIP runtime not available")
def test_topk_temperature_sampler_matches_cpu_reference_and_is_deterministic(
    hip_test_target_arch,
) -> None:
    from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc
    from hipengine.kernels.backends import hip_target_arch_environment
    from hipengine.kernels.hip_gfx1100.sampling import build_sampler

    rows = 3
    vocab_size = 257
    top_k = 16  # Deliberately beyond the older lm_head top-k helper's k<=8 cap.
    step_index = 7
    rng = np.random.default_rng(0x5A6D1E)
    logits = (rng.standard_normal((rows, vocab_size), dtype=np.float32) * np.float32(1.25)).astype(np.float32)
    logits[0, 3] = np.float32(10.0)
    logits[0, 7] = np.float32(10.0)  # Tie: lower id must sort first.
    logits[0, 11] = np.float32(9.5)
    logits[1, 20] = np.float32(6.0)
    logits[1, 21] = np.float32(5.75)
    logits[2, 5] = np.float32(np.nan)  # Non-finite logits are ignored like the host sampler.
    logits[2, 6] = np.float32(-np.inf)
    temperatures = np.array([0.7, 1.0, 1.8], dtype=np.float32)
    seeds = np.array([0x1234_5678, 0xCAFE_BABE, 0xDEAD_BEEF_1234], dtype=np.uint64)
    expected = _cpu_reference(logits, temperatures, seeds, top_k=top_k, step_index=step_index)

    compiler_file = os.environ.get("HIPENGINE_COMPILER_VERSION_FILE")
    compiler_version = pathlib.Path(compiler_file).read_text(encoding="utf-8") if compiler_file else None
    with hip_target_arch_environment(hip_test_target_arch):
        lib = build_sampler(load=True, compiler_version=compiler_version)

    bufs = []

    def upload(array: np.ndarray):
        arr = np.ascontiguousarray(array)
        buf = malloc(max(arr.nbytes, 4))
        bufs.append(buf)
        copy_host_to_device(buf, host_array_ptr(arr), arr.nbytes)
        return buf

    def alloc(nbytes: int):
        buf = malloc(max(nbytes, 4))
        bufs.append(buf)
        return buf

    def download(buf, shape, dtype):
        out = np.empty(shape, dtype=dtype)
        copy_device_to_host(host_array_ptr(out), buf, out.nbytes)
        return out

    try:
        logits_d = upload(logits)
        temperatures_d = upload(temperatures)
        seeds_d = upload(seeds)
        selected_d = alloc(rows * np.dtype(np.int32).itemsize)
        selected_logprobs_d = alloc(rows * np.dtype(np.float32).itemsize)
        top_indices_d = alloc(rows * top_k * np.dtype(np.int32).itemsize)
        top_logprobs_d = alloc(rows * top_k * np.dtype(np.float32).itemsize)

        sample_topk_temperature_f32_rows_i32(
            logits_d.ptr,
            temperatures_d.ptr,
            seeds_d.ptr,
            selected_d.ptr,
            selected_logprobs_d.ptr,
            top_indices_d.ptr,
            top_logprobs_d.ptr,
            rows,
            vocab_size,
            top_k,
            step_index=step_index,
            threads=128,
            library=lib,
        )
        first = (
            download(selected_d, (rows,), np.int32),
            download(selected_logprobs_d, (rows,), np.float32),
            download(top_indices_d, (rows, top_k), np.int32),
            download(top_logprobs_d, (rows, top_k), np.float32),
        )

        # Same row seeds + step must be deterministic across launches.
        sample_topk_temperature_f32_rows_i32(
            logits_d.ptr,
            temperatures_d.ptr,
            seeds_d.ptr,
            selected_d.ptr,
            selected_logprobs_d.ptr,
            top_indices_d.ptr,
            top_logprobs_d.ptr,
            rows,
            vocab_size,
            top_k,
            step_index=step_index,
            threads=128,
            library=lib,
        )
        second = (
            download(selected_d, (rows,), np.int32),
            download(selected_logprobs_d, (rows,), np.float32),
            download(top_indices_d, (rows, top_k), np.int32),
            download(top_logprobs_d, (rows, top_k), np.float32),
        )

        assert np.array_equal(first[0], expected[0])
        np.testing.assert_allclose(first[1], expected[1], rtol=0, atol=2e-5)
        assert np.array_equal(first[2], expected[2])
        np.testing.assert_allclose(first[3], expected[3], rtol=0, atol=2e-5)
        for observed, repeated in zip(first, second, strict=True):
            if observed.dtype.kind in {"i", "u"}:
                assert np.array_equal(observed, repeated)
            else:
                np.testing.assert_allclose(observed, repeated, rtol=0, atol=0)
    finally:
        for buf in reversed(bufs):
            free(buf)

@pytest.mark.skipif(not _has_gfx1100(), reason="gfx1100 HIP runtime not available")
def test_topk_multiblock_matches_single_block_reference(hip_test_target_arch) -> None:
    from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc
    from hipengine.kernels.backends import hip_target_arch_environment
    from hipengine.kernels.hip_gfx1100.sampling import build_sampler

    compiler_file = os.environ.get("HIPENGINE_COMPILER_VERSION_FILE")
    compiler_version = pathlib.Path(compiler_file).read_text(encoding="utf-8") if compiler_file else None
    with hip_target_arch_environment(hip_test_target_arch):
        lib = build_sampler(load=True, compiler_version=compiler_version)

    rng = np.random.default_rng(0xB10C)
    for vocab_size in (257, 5000, 248320):
        rows, top_k, step_index = 3, 16, 11
        logits = (rng.standard_normal((rows, vocab_size), dtype=np.float32) * np.float32(1.5)).astype(np.float32)
        logits[0, 3] = np.float32(10.0)
        logits[0, 7] = np.float32(10.0)
        logits[1, 20] = np.float32(6.0)
        logits[2, 5] = np.float32(np.nan)
        logits[2, 6] = np.float32(-np.inf)
        temperatures = np.array([0.7, 1.0, 1.8], dtype=np.float32)
        seeds = np.array([0x1234_5678, 0xCAFE_BABE, 0xDEAD_BEEF_1234], dtype=np.uint64)
        top_ps = np.array([0.95, 0.8, 1.0], dtype=np.float32)
        min_ps = np.array([0.0, 0.02, 0.0], dtype=np.float32)
        scratch_bytes = topk_sampler_scratch_bytes(rows, vocab_size, top_k)
        assert scratch_bytes > 0
        bufs = []

        def upload(array: np.ndarray):
            arr = np.ascontiguousarray(array)
            buf = malloc(max(arr.nbytes, 4))
            bufs.append(buf)
            copy_host_to_device(buf, host_array_ptr(arr), arr.nbytes)
            return buf

        def alloc(nbytes: int):
            buf = malloc(max(nbytes, 4))
            bufs.append(buf)
            return buf

        def download(buf, shape, dtype):
            out = np.empty(shape, dtype=dtype)
            copy_device_to_host(host_array_ptr(out), buf, out.nbytes)
            return out

        try:
            logits_d = upload(logits)
            temperatures_d = upload(temperatures)
            seeds_d = upload(seeds)
            top_ps_d = upload(top_ps)
            min_ps_d = upload(min_ps)
            scratch = alloc(scratch_bytes)
            outputs = []
            for use_scratch in (False, True):
                selected_d = alloc(rows * np.dtype(np.int32).itemsize)
                selected_logprobs_d = alloc(rows * np.dtype(np.float32).itemsize)
                top_indices_d = alloc(rows * top_k * np.dtype(np.int32).itemsize)
                top_logprobs_d = alloc(rows * top_k * np.dtype(np.float32).itemsize)
                commit_indices_d = alloc(rows * np.dtype(np.int64).itemsize)
                commit_values_d = alloc(rows * np.dtype(np.float32).itemsize)
                sample_topk_temperature_f32_rows_i32(
                    logits_d.ptr,
                    temperatures_d.ptr,
                    seeds_d.ptr,
                    selected_d.ptr,
                    selected_logprobs_d.ptr,
                    top_indices_d.ptr,
                    top_logprobs_d.ptr,
                    rows,
                    vocab_size,
                    top_k,
                    top_ps_f32_ptr=top_ps_d.ptr,
                    min_ps_f32_ptr=min_ps_d.ptr,
                    out_indices_i64_ptr=commit_indices_d.ptr,
                    out_values_f32_ptr=commit_values_d.ptr,
                    scratch_ptr=scratch.ptr if use_scratch else None,
                    scratch_bytes=scratch_bytes if use_scratch else 0,
                    step_index=step_index,
                    threads=128,
                    library=lib,
                )
                outputs.append((
                    download(selected_d, (rows,), np.int32),
                    download(selected_logprobs_d, (rows,), np.float32),
                    download(top_indices_d, (rows, top_k), np.int32),
                    download(top_logprobs_d, (rows, top_k), np.float32),
                    download(commit_indices_d, (rows,), np.int64),
                    download(commit_values_d, (rows,), np.float32),
                ))
            for single, multi in zip(outputs[0], outputs[1], strict=True):
                if single.dtype.kind in {"i", "u"}:
                    assert np.array_equal(single, multi)
                else:
                    np.testing.assert_allclose(single, multi, rtol=0, atol=0, equal_nan=True)
        finally:
            for buf in reversed(bufs):
                free(buf)
