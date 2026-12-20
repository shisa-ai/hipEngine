"""Row-split GDN prefill recurrence against the column-warp owner.

The row-split kernel is not bit-identical to the column-warp owners: it decays
the state first, applies the key and query scales to the two dot products and
sums in a different order. The contract here is FP32 round-off agreement on
the unnormalized-then-gated output and on the final state, at every tail
shape, plus run-to-run determinism.
"""
import ctypes

import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import (
    copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc,
)
from hipengine.kernels.hip_gfx1100.linear_attn.qwen4_exp_gdn import (
    build_qwen4_exp_gdn_dpp,
    qwen4_exp_gdn_prefill_columnwarps_f32,
    qwen4_exp_gdn_prefill_rowsplit_f32,
)


def _hip_available():
    try:
        ctypes.CDLL("libamdhip64.so")
        return True
    except OSError:
        return False


pytestmark = pytest.mark.skipif(not _hip_available(), reason="HIP runtime unavailable")


@pytest.mark.parametrize('layers,rows,matrix,conv', [
    (1, 2, 16, 16), (3, 4, 4080, 32), (5, 8, 4096, 4112),
    (30, 3, 32 * 128 * 128 * 4, 8192 * 4 * 4),
])
def test_restore_verified_row_preserves_all_state_bits(layers, rows, matrix, conv):
    from hipengine.kernels.hip_gfx1100.linear_attn.qwen4_exp_gdn import (
        qwen4_exp_gdn_restore_row,
    )

    rt = get_hip_runtime()
    rng = np.random.default_rng(317)
    source = [rng.integers(256, size=(layers, rows, n), dtype=np.uint8)
              for n in (matrix, conv)]
    dest = [np.empty((layers, n), np.uint8) for n in (matrix, conv)]
    buffers = []
    stream = rt.stream_create()
    try:
        for host in (*dest, *source):
            buffers.append(malloc(host.nbytes, runtime=rt))
        for buf, host in zip(buffers[2:], source, strict=True):
            copy_host_to_device(buf, host_array_ptr(host), runtime=rt)
        for row in range(rows):
            qwen4_exp_gdn_restore_row(
                *(b.ptr for b in buffers), matrix, conv, rows, row, layers,
                runtime=rt, stream=stream,
            )
            rt.stream_synchronize(stream)
            for buf, got, expected in zip(buffers[:2], dest, source, strict=True):
                copy_device_to_host(host_array_ptr(got), buf, runtime=rt)
                np.testing.assert_array_equal(got, expected[:, row])
    finally:
        rt.stream_destroy(stream)
        for buf in buffers:
            free(buf, runtime=rt)


def _run(function, host, state0, rows, v_heads, library, runtime):
    k_heads, dim = 16, 128
    dev = [malloc(a.nbytes, runtime=runtime) for a in host]
    state = malloc(state0.nbytes, runtime=runtime)
    out = malloc(rows * v_heads * dim * 4, runtime=runtime)
    try:
        for d, a in zip(dev, host):
            copy_host_to_device(d, host_array_ptr(a), runtime=runtime)
        copy_host_to_device(state, host_array_ptr(state0), runtime=runtime)
        function(*[d.ptr for d in dev], state.ptr, out.ptr, rows, k_heads, v_heads,
                 dim, dim, library=library, runtime=runtime)
        runtime.device_synchronize()
        core = np.empty((rows, v_heads * dim), np.float32)
        final = np.empty_like(state0)
        copy_device_to_host(host_array_ptr(core), out, runtime=runtime)
        copy_device_to_host(host_array_ptr(final), state, runtime=runtime)
        return core, final
    finally:
        for buf in (*dev, state, out):
            free(buf, runtime=runtime)


@pytest.mark.parametrize(
    "v_heads,rows", [(48, 1), (48, 3), (48, 5), (48, 17), (32, 64), (48, 513)]
)
def test_rowsplit_matches_the_column_warp_owner_to_round_off(v_heads, rows):
    runtime = get_hip_runtime()
    library = build_qwen4_exp_gdn_dpp(multi_column=True)
    rng = np.random.default_rng(31 * v_heads + rows)
    k_heads, dim = 16, 128
    qkv_width = 2 * k_heads * dim + v_heads * dim
    host = [
        rng.normal(0.0, 0.05, (rows, qkv_width)).astype(np.float32),
        rng.normal(0.0, 0.5, (rows, v_heads * dim)).astype(np.float32),
        rng.normal(-0.2, 0.1, (rows, v_heads)).astype(np.float32),
        rng.normal(0.0, 0.2, (rows, v_heads)).astype(np.float32),
        rng.normal(-1.0, 0.1, v_heads).astype(np.float32),
        (-np.exp(rng.normal(-0.5, 0.1, v_heads))).astype(np.float32),
        rng.normal(1.0, 0.05, dim).astype(np.float32),
    ]
    state0 = rng.normal(0.0, 0.01, (v_heads, dim, dim)).astype(np.float32)
    parent, parent_state = _run(
        qwen4_exp_gdn_prefill_columnwarps_f32, host, state0, rows, v_heads,
        library, runtime)
    core, state = _run(
        qwen4_exp_gdn_prefill_rowsplit_f32, host, state0, rows, v_heads,
        library, runtime)
    repeat, repeat_state = _run(
        qwen4_exp_gdn_prefill_rowsplit_f32, host, state0, rows, v_heads,
        library, runtime)
    assert np.isfinite(core).all() and np.isfinite(state).all()
    np.testing.assert_array_equal(repeat.view(np.uint32), core.view(np.uint32))
    np.testing.assert_array_equal(repeat_state.view(np.uint32), state.view(np.uint32))
    assert np.linalg.norm(core - parent) <= 2e-6 * np.linalg.norm(parent)
    assert np.linalg.norm(state - parent_state) <= 2e-6 * np.linalg.norm(parent_state)
    assert np.abs(core - parent).max() <= 1e-5 * max(1.0, np.abs(parent).max())


def test_branch_checkpoint_preserves_rowsplit_window_phase():
    from types import SimpleNamespace
    from hipengine.generation.qwen4_exp_serving_prefix import Qwen4ExpServingPrefix

    row = SimpleNamespace(prefill_tokens_seen=0, prefix_last_capture=0,
                          prefix_targets=[(1, 769, 'divergence')])
    rows, heads, dim = 1295, 32, 128
    split = Qwen4ExpServingPrefix._prefix_chunk_length(row, rows)
    assert 0 < split <= 769
    rng = np.random.default_rng(412)
    inputs = [rng.normal(0, 0.1, (rows, k)).astype(np.float32)
              for k in (8192, heads * dim, heads, heads)]
    weights = [rng.normal(-1, 0.1, heads).astype(np.float32),
               -np.exp(rng.normal(-0.5, 0.1, heads)).astype(np.float32),
               rng.normal(1, 0.05, dim).astype(np.float32)]
    initial = rng.normal(0, 0.01, (heads, dim, dim)).astype(np.float32)
    library = build_qwen4_exp_gdn_dpp(multi_column=True)
    runtime = get_hip_runtime()

    def run(begin, end, state):
        return _run(qwen4_exp_gdn_prefill_rowsplit_f32,
                    [x[begin:end] for x in inputs] + weights, state,
                    end - begin, heads, library, runtime)

    full, expected = run(0, rows, initial)
    _, checkpoint = run(0, split, initial)
    suffix, final = run(split, rows, checkpoint)
    np.testing.assert_array_equal(suffix.view('u4'), full[split:].view('u4'))
    np.testing.assert_array_equal(final.view('u4'), expected.view('u4'))


def test_rowsplit_f16_image_is_the_cast_of_its_output():
    from hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_dense_wide import f32_to_f16

    runtime = get_hip_runtime()
    library = build_qwen4_exp_gdn_dpp(multi_column=True)
    rng = np.random.default_rng(99)
    rows, v_heads, k_heads, dim = 67, 48, 16, 128
    qkv_width = 2 * k_heads * dim + v_heads * dim
    host = [
        rng.normal(0.0, 0.05, (rows, qkv_width)).astype(np.float32),
        rng.normal(0.0, 0.5, (rows, v_heads * dim)).astype(np.float32),
        rng.normal(-0.2, 0.1, (rows, v_heads)).astype(np.float32),
        rng.normal(0.0, 0.2, (rows, v_heads)).astype(np.float32),
        rng.normal(-1.0, 0.1, v_heads).astype(np.float32),
        (-np.exp(rng.normal(-0.5, 0.1, v_heads))).astype(np.float32),
        rng.normal(1.0, 0.05, dim).astype(np.float32),
    ]
    state0 = rng.normal(0.0, 0.01, (v_heads, dim, dim)).astype(np.float32)
    plain, plain_state = _run(
        qwen4_exp_gdn_prefill_rowsplit_f32, host, state0, rows, v_heads,
        library, runtime)
    count = rows * v_heads * dim
    dev = [malloc(a.nbytes, runtime=runtime) for a in host]
    state = malloc(state0.nbytes, runtime=runtime)
    out = malloc(count * 4, runtime=runtime)
    image = malloc(count * 2, runtime=runtime)
    reference = malloc(count * 2, runtime=runtime)
    try:
        for d, a in zip(dev, host):
            copy_host_to_device(d, host_array_ptr(a), runtime=runtime)
        copy_host_to_device(state, host_array_ptr(state0), runtime=runtime)
        assert qwen4_exp_gdn_prefill_rowsplit_f32.publishes_f16_image
        qwen4_exp_gdn_prefill_rowsplit_f32(
            *[d.ptr for d in dev], state.ptr, out.ptr, rows, k_heads, v_heads,
            dim, dim, core_f16_ptr=image.ptr, library=library, runtime=runtime)
        f32_to_f16(out.ptr, reference.ptr, count, runtime=runtime)
        runtime.device_synchronize()
        core = np.empty((rows, v_heads * dim), np.float32)
        got = np.empty(count, np.uint16)
        want = np.empty(count, np.uint16)
        copy_device_to_host(host_array_ptr(core), out, runtime=runtime)
        copy_device_to_host(host_array_ptr(got), image, runtime=runtime)
        copy_device_to_host(host_array_ptr(want), reference, runtime=runtime)
    finally:
        for buf in (*dev, state, out, image, reference):
            free(buf, runtime=runtime)
    np.testing.assert_array_equal(core.view(np.uint32), plain.view(np.uint32))
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("rows", [2, 3, 4, 9])
@pytest.mark.parametrize('prefixes_only', [False, True])
def test_rowsplit_state_rows_are_each_prefix_final_state(rows, prefixes_only):
    """Per-token states equal the final state of the prefix run, bit for bit."""

    runtime = get_hip_runtime()
    library = build_qwen4_exp_gdn_dpp(multi_column=True)
    rng = np.random.default_rng(7 + rows)
    v_heads, k_heads, dim = 48, 16, 128
    qkv_width = 2 * k_heads * dim + v_heads * dim
    host = [
        rng.normal(0.0, 0.05, (rows, qkv_width)).astype(np.float32),
        rng.normal(0.0, 0.5, (rows, v_heads * dim)).astype(np.float32),
        rng.normal(-0.2, 0.1, (rows, v_heads)).astype(np.float32),
        rng.normal(0.0, 0.2, (rows, v_heads)).astype(np.float32),
        rng.normal(-1.0, 0.1, v_heads).astype(np.float32),
        (-np.exp(rng.normal(-0.5, 0.1, v_heads))).astype(np.float32),
        rng.normal(1.0, 0.05, dim).astype(np.float32),
    ]
    state0 = rng.normal(0.0, 0.01, (v_heads, dim, dim)).astype(np.float32)
    plain, plain_state = _run(
        qwen4_exp_gdn_prefill_rowsplit_f32, host, state0, rows, v_heads,
        library, runtime)
    dev = [malloc(a.nbytes, runtime=runtime) for a in host]
    state = malloc(state0.nbytes, runtime=runtime)
    out = malloc(rows * v_heads * dim * 4, runtime=runtime)
    rows_buf = malloc(rows * state0.nbytes, runtime=runtime)
    try:
        runtime.memset(rows_buf.ptr, 0xA5, rows_buf.nbytes)
        for d, a in zip(dev, host):
            copy_host_to_device(d, host_array_ptr(a), runtime=runtime)
        copy_host_to_device(state, host_array_ptr(state0), runtime=runtime)
        qwen4_exp_gdn_prefill_rowsplit_f32(
            *[d.ptr for d in dev], state.ptr, out.ptr, rows, k_heads, v_heads,
            dim, dim, state_rows_ptr=rows_buf.ptr, prefixes_only=prefixes_only,
            library=library, runtime=runtime)
        runtime.device_synchronize()
        core = np.empty((rows, v_heads * dim), np.float32)
        final = np.empty_like(state0)
        per_row = np.empty((rows, v_heads, dim, dim), np.float32)
        copy_device_to_host(host_array_ptr(core), out, runtime=runtime)
        copy_device_to_host(host_array_ptr(final), state, runtime=runtime)
        copy_device_to_host(host_array_ptr(per_row), rows_buf, runtime=runtime)
    finally:
        for buf in (*dev, state, out, rows_buf):
            free(buf, runtime=runtime)
    np.testing.assert_array_equal(core.view(np.uint32), plain.view(np.uint32))
    np.testing.assert_array_equal(final.view(np.uint32), plain_state.view(np.uint32))
    if prefixes_only:
        assert (per_row[-1].view(np.uint8) == 0xA5).all()
    for t in range(rows - int(prefixes_only)):
        prefix = [a[: t + 1] if a.ndim == 2 and a.shape[0] == rows else a for a in host]
        _, prefix_state = _run(
            qwen4_exp_gdn_prefill_rowsplit_f32, prefix, state0, t + 1, v_heads,
            library, runtime)
        np.testing.assert_array_equal(
            per_row[t].view(np.uint32), prefix_state.view(np.uint32))


@pytest.mark.parametrize("v_heads", [32, 48])
@pytest.mark.parametrize("rows", [2, 5])
def test_rowsplit_replay_records_rebuild_every_accepted_state_byte_exact(
    v_heads, rows
):
    """ReplaySSM records + one batched replay match snapshot rows bit for bit."""

    from hipengine.kernels.hip_gfx1100.linear_attn.qwen4_exp_gdn import (
        qwen4_exp_gdn_replay_rowsplit_f32,
    )

    runtime = get_hip_runtime()
    library = build_qwen4_exp_gdn_dpp(multi_column=True)
    layers, k_heads, dim = 2, 16, 128
    qkv_width = 2 * k_heads * dim + v_heads * dim
    record_stride = (k_heads + v_heads) * dim + 3 * v_heads
    rng = np.random.default_rng(701 + rows)
    layer_host = []
    layer_state0 = []
    for _ in range(layers):
        layer_host.append([
            rng.normal(0.0, 0.05, (rows, qkv_width)).astype(np.float32),
            rng.normal(0.0, 0.5, (rows, v_heads * dim)).astype(np.float32),
            rng.normal(-0.2, 0.1, (rows, v_heads)).astype(np.float32),
            rng.normal(0.0, 0.2, (rows, v_heads)).astype(np.float32),
            rng.normal(-1.0, 0.1, v_heads).astype(np.float32),
            (-np.exp(rng.normal(-0.5, 0.1, v_heads))).astype(np.float32),
            rng.normal(1.0, 0.05, dim).astype(np.float32),
        ])
        layer_state0.append(
            rng.normal(0.0, 0.01, (v_heads, dim, dim)).astype(np.float32)
        )
    state0 = np.stack(layer_state0)
    state_nbytes = state0[0].nbytes
    core_nbytes = rows * v_heads * dim * 4
    state = malloc(layers * state_nbytes, runtime=runtime)
    core = malloc(layers * core_nbytes, runtime=runtime)
    rows_buf = malloc(layers * rows * state_nbytes, runtime=runtime)
    records = malloc(layers * rows * record_stride * 4, runtime=runtime)
    dev_layers = []
    try:
        for host in layer_host:
            dev = [malloc(a.nbytes, runtime=runtime) for a in host]
            for d, a in zip(dev, host, strict=True):
                copy_host_to_device(d, host_array_ptr(a), runtime=runtime)
            dev_layers.append(dev)
        # Snapshot producer: per-token state rows for every layer.
        copy_host_to_device(state, host_array_ptr(state0), runtime=runtime)
        for layer, dev in enumerate(dev_layers):
            qwen4_exp_gdn_prefill_rowsplit_f32(
                *[d.ptr for d in dev], state.ptr + layer * state_nbytes,
                core.ptr + layer * core_nbytes, rows, k_heads, v_heads, dim,
                dim, state_rows_ptr=rows_buf.ptr + layer * rows * state_nbytes,
                library=library, runtime=runtime)
        runtime.device_synchronize()
        snapshot_core = np.empty((layers, rows, v_heads * dim), np.float32)
        snapshot_rows = np.empty((layers, rows, v_heads, dim, dim), np.float32)
        snapshot_final = np.empty_like(state0)
        copy_device_to_host(host_array_ptr(snapshot_core), core, runtime=runtime)
        copy_device_to_host(host_array_ptr(snapshot_rows), rows_buf, runtime=runtime)
        copy_device_to_host(host_array_ptr(snapshot_final), state, runtime=runtime)
        # Replay producer: same outputs, live state untouched, compact records.
        copy_host_to_device(state, host_array_ptr(state0), runtime=runtime)
        for layer, dev in enumerate(dev_layers):
            qwen4_exp_gdn_prefill_rowsplit_f32(
                *[d.ptr for d in dev], state.ptr + layer * state_nbytes,
                core.ptr + layer * core_nbytes, rows, k_heads, v_heads, dim,
                dim,
                replay_records_ptr=records.ptr
                + layer * rows * record_stride * 4,
                library=library, runtime=runtime)
        runtime.device_synchronize()
        replay_core = np.empty_like(snapshot_core)
        after_verify = np.empty_like(state0)
        copy_device_to_host(host_array_ptr(replay_core), core, runtime=runtime)
        copy_device_to_host(host_array_ptr(after_verify), state, runtime=runtime)
        np.testing.assert_array_equal(
            replay_core.view(np.uint32), snapshot_core.view(np.uint32))
        np.testing.assert_array_equal(
            after_verify.view(np.uint32), state0.view(np.uint32))
        for accepted in range(rows + 1):
            copy_host_to_device(state, host_array_ptr(state0), runtime=runtime)
            qwen4_exp_gdn_replay_rowsplit_f32(
                state.ptr, records.ptr, layers, rows, accepted, k_heads,
                v_heads, library=library, runtime=runtime)
            runtime.device_synchronize()
            got = np.empty_like(state0)
            copy_device_to_host(host_array_ptr(got), state, runtime=runtime)
            expected = (
                state0 if accepted == 0 else snapshot_rows[:, accepted - 1]
            )
            np.testing.assert_array_equal(
                got.view(np.uint32), expected.view(np.uint32))
        np.testing.assert_array_equal(
            snapshot_rows[:, -1].view(np.uint32),
            snapshot_final.view(np.uint32))
    finally:
        for dev in dev_layers:
            for buf in dev:
                free(buf, runtime=runtime)
        for buf in (state, core, rows_buf, records):
            free(buf, runtime=runtime)
