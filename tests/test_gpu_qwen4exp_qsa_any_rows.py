"""Pooling, scoring and selection for rows of any slots at any positions, with launches that do not depend on them."""
from __future__ import annotations

import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import copy_device_to_host, copy_host_array_to_device, free, host_array_ptr, malloc
from hipengine.kernels.hip_gfx1100.attention.qwen4_exp_qsa import (
    qwen4_exp_qsa_pool_norm_rope_f32, qwen4_exp_qsa_pool_rows_f32, qwen4_exp_qsa_score_f32,
    qwen4_exp_qsa_score_slots_h4_d128_f32, qwen4_exp_qsa_topk_expand_rows_f32_i64,
)
from tests.test_gpu_qwen4exp_qsa_h256_wave import hip_available

SLOTS, BLOCKS, RATIO, BUDGET, DIM = 5, 64, 4, 8, 128
STRIDE = BUDGET * RATIO + RATIO - 1


@pytest.mark.skipif(not hip_available(), reason="HIP unavailable")
@pytest.mark.parametrize("groups", [1, 3, 256, 1024])
def test_any_number_of_workgroups_scores_each_context_to_its_end(groups):
    """From one turn of eight blocks to several per workgroup, and nothing beyond a row's own context."""

    runtime, buffers, rng, blocks = get_hip_runtime(), [], np.random.default_rng(7), 5_000

    def up(array):
        buffers.append(malloc(array.nbytes, runtime=runtime))
        copy_host_array_to_device(buffers[-1], np.ascontiguousarray(array), array.nbytes, runtime=runtime)
        return buffers[-1]

    try:
        rows = [(0, 3), (1, 4 * 2_049 - 1), (0, 4 * 2_056 + 2), (1, 4 * 5_000 - 1), (0, 1)]  # (slot, position)
        keys = up(rng.normal(size=(2 * blocks, DIM)).astype(np.float32))
        queries = up(rng.normal(size=(len(rows), 4, DIM)).astype(np.float32))
        slots, positions = (up(np.array(column, dtype=np.int64)) for column in zip(*rows, strict=True))
        scores = up(np.full((len(rows), blocks), np.nan, np.float32))
        qwen4_exp_qsa_score_slots_h4_d128_f32(queries.ptr, keys.ptr, scores.ptr, positions.ptr, slots.ptr, len(rows),
                                              blocks, blocks, RATIO, groups=groups, runtime=runtime)
        got = np.empty((len(rows), blocks), np.float32)
        copy_device_to_host(host_array_ptr(got), scores, got.nbytes, runtime=runtime)
        for row, (slot, position) in enumerate(rows):
            live = (position + 1) // RATIO
            assert np.isnan(got[row, live:]).all()
            if live:
                alone, out = up(np.zeros(live, np.float32)), np.empty(live, np.float32)
                qwen4_exp_qsa_score_f32(queries.ptr + row * 4 * DIM * 4, keys.ptr + slot * blocks * DIM * 4, alone.ptr, 1,
                                        live, 4, DIM, runtime=runtime)
                copy_device_to_host(host_array_ptr(out), alone, out.nbytes, runtime=runtime)
                assert np.array_equal(got[row, :live], out)
    finally:
        for buffer in buffers:
            free(buffer, runtime=runtime)


@pytest.mark.skipif(not hip_available(), reason="HIP unavailable")
@pytest.mark.parametrize("rows", [
    # (slot, position): short, at the limit, just past it, long, and a chain that completes several blocks.
    [(0, 0), (3, 2), (1, 34), (4, 35), (2, 200)],
    [(2, 31), (0, 3), (4, 255)],
    [(1, 9)] + [(3, position) for position in range(30, 62)] + [(0, 130), (0, 131), (0, 132)],
])
@pytest.mark.parametrize("scored", [BLOCKS, 60])
def test_any_rows_match_the_kernels_for_one_slot(rows, scored):
    runtime, buffers, rng = get_hip_runtime(), [], np.random.default_rng(5)
    scored = max(scored, max(position + 1 for _, position in rows) // RATIO)

    def up(array):
        buffers.append(malloc(array.nbytes, runtime=runtime))
        copy_host_array_to_device(buffers[-1], np.ascontiguousarray(array), array.nbytes, runtime=runtime)
        return buffers[-1]

    def down(buffer, shape, dtype):
        out = np.empty(shape, dtype)
        copy_device_to_host(host_array_ptr(out), buffer, out.nbytes, runtime=runtime)
        return out

    try:
        # Each slot has its keys somewhere else.
        places = np.stack([rng.permutation(BLOCKS * RATIO) + slot * BLOCKS * RATIO for slot in range(SLOTS)])
        raw = up(rng.normal(size=(SLOTS * BLOCKS * RATIO, DIM)).astype(np.float32))
        members = up(places.astype(np.int32).reshape(-1, RATIO))
        starts = up(np.tile(np.arange(BLOCKS, dtype=np.int64) * RATIO, SLOTS))
        weight = up(rng.normal(1, 0.1, DIM).astype(np.float32))
        queries_host = rng.normal(size=(len(rows), 4, DIM)).astype(np.float32)
        queries = up(queries_host)
        slots, positions = (up(np.array(column, dtype=np.int64)) for column in zip(*rows, strict=True))
        whole = up(np.zeros((SLOTS * BLOCKS, DIM), np.float32))
        shape = dict(ratio=RATIO, index_dim=DIM, rotary_dim=64, theta=1e4, runtime=runtime)
        qwen4_exp_qsa_pool_norm_rope_f32(raw.ptr, members.ptr, starts.ptr, weight.ptr, whole.ptr, SLOTS * BLOCKS, **shape)
        pooled = up(np.full((SLOTS * BLOCKS, DIM), 7, np.float32))
        qwen4_exp_qsa_pool_rows_f32(raw.ptr, members.ptr, starts.ptr, weight.ptr, pooled.ptr, positions.ptr, slots.ptr,
                                    len(rows), BLOCKS, **shape)
        got, expected = down(pooled, (SLOTS * BLOCKS, DIM), np.float32), down(whole, (SLOTS * BLOCKS, DIM), np.float32)
        done = {slot * BLOCKS + (position + 1) // RATIO - 1 for slot, position in rows if (position + 1) % RATIO == 0}
        for block in range(SLOTS * BLOCKS):
            assert np.array_equal(got[block], expected[block] if block in done else np.full(DIM, 7, np.float32)), block

        scores = up(np.full((len(rows), BLOCKS), np.nan, np.float32))
        qwen4_exp_qsa_score_slots_h4_d128_f32(queries.ptr, whole.ptr, scores.ptr, positions.ptr, slots.ptr, len(rows),
                                              scored, BLOCKS, RATIO, runtime=runtime)
        selected, counts = up(np.zeros((len(rows), STRIDE), np.int64)), up(np.zeros(len(rows), np.int32))
        qwen4_exp_qsa_topk_expand_rows_f32_i64(scores.ptr, positions.ptr, selected.ptr, counts.ptr, len(rows), BLOCKS,
                                               STRIDE, RATIO, BUDGET, runtime=runtime)
        got, picks, sizes = down(scores, (len(rows), BLOCKS), np.float32), down(selected, (len(rows), STRIDE), np.int64), \
            down(counts, len(rows), np.int32)
        for row, (slot, position) in enumerate(rows):
            complete = (position + 1) // RATIO
            assert np.isnan(got[row, complete:]).all()
            blocks = np.arange(complete)
            if complete:
                alone = up(np.zeros(complete, np.float32))
                qwen4_exp_qsa_score_f32(queries.ptr + row * 4 * DIM * 4, whole.ptr + slot * BLOCKS * DIM * 4, alone.ptr,
                                        1, complete, 4, DIM, runtime=runtime)
                assert np.array_equal(got[row, :complete], down(alone, complete, np.float32))
                blocks = np.sort(np.argsort(-got[row, :complete], kind="stable")[:BUDGET])
            tail = np.arange(complete * RATIO, position + 1)
            right = np.concatenate([(blocks[:, None] * RATIO + np.arange(RATIO)).ravel(), tail])
            assert sizes[row] == len(right) and picks[row, :sizes[row]].tolist() == right.tolist()
            if complete <= BUDGET:
                assert right.tolist() == list(range(position + 1)), "a short context keeps all its positions"
    finally:
        for buffer in reversed(buffers):
            free(buffer, runtime=runtime)
