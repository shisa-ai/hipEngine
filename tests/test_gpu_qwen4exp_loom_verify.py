"""Direct checks for the gfx1100 Loom small-row verifier kernels."""
from contextlib import ExitStack
import ctypes

import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.loom import find_loom_compiler
from hipengine.core.memory import copy_host_array_to_device, free, host_array_ptr, malloc
from hipengine.kernels.hip_gfx1100.quant import qwen4_exp_routed_f16 as rf
from hipengine.kernels.hip_gfx1100.quant.loom_verify import (
    GATE_ROUNDED_VARIANT,
    GATE_VARIANT,
    LINEAR_VARIANT,
    LoomVerify,
)
from hipengine.kernels.registry import resolve
from hipengine.loading.materialize import float_array_to_bf16_bits
from tests._gguf_synthetic_weights import (
    make_q4_k_weight,
    make_q5_k_weight,
    make_q6_k_weight,
)


def _hip_available() -> bool:
    try:
        ctypes.CDLL('libamdhip64.so')
    except OSError:
        return False
    return True


def _rocm_available() -> bool:
    try:
        ctypes.CDLL('libamdhip64.so')
        ctypes.CDLL('libhsa-runtime64.so')
    except OSError:
        return False
    return True


def _tile_weight(make_weight, rows: int, in_features: int) -> np.ndarray:
    """Cycle 16 synthetic blocks so large expert tables build in milliseconds."""
    base = make_weight(16, 256)
    blocks = in_features // 256
    index = (np.arange(rows)[:, None] + np.arange(blocks)[None, :]) % len(base)
    return base[index].reshape(rows, blocks * base.shape[1])


def _selected_with_shared_expert(rng, rows: int, experts: int = 8) -> np.ndarray:
    selected = np.empty((rows, 8), np.int64)
    for row in range(rows):
        perm = rng.permutation(experts)
        zero = int(np.flatnonzero(perm == 0)[0])
        perm[zero], perm[0] = perm[0], perm[zero]
        selected[row] = perm
    return selected


def test_loom_verify_gate_and_down_are_bit_exact(hip_test_target_arch):
    if hip_test_target_arch != 'gfx1100' or not find_loom_compiler():
        pytest.skip('requires gfx1100 and loom-compile')
    runtime = get_hip_runtime()
    rng = np.random.default_rng(1407)
    experts = 8
    with ExitStack() as stack:
        def device(data):
            if isinstance(data, int):
                buf = malloc(data, runtime=runtime)
                stack.callback(free, buf, runtime=runtime)
                runtime.memset(buf.ptr, 0, data)
                return buf.ptr
            buf = malloc(data.nbytes, runtime=runtime)
            stack.callback(free, buf, runtime=runtime)
            copy_host_array_to_device(buf, np.ascontiguousarray(data), runtime=runtime)
            return buf.ptr

        def read(ptr, shape, dtype):
            out = np.empty(shape, dtype)
            runtime.memcpy(host_array_ptr(out), ptr, out.nbytes, 2)
            return out

        library = LoomVerify(backend='hip_gfx1100', runtime=runtime)
        stack.callback(library.close)
        weight_makers = {
            4: make_q4_k_weight,
            5: make_q5_k_weight,
            6: make_q6_k_weight,
        }
        cases = (
            (4, 5, GATE_VARIANT, False, rf.ROUTED_F16_GATE_UP_VARIANT),
            (4, 6, GATE_VARIANT, False, rf.ROUTED_F16_GATE_UP_VARIANT),
            (5, 5, GATE_VARIANT, False, rf.ROUTED_F16_GATE_UP_VARIANT),
            (5, 6, GATE_VARIANT, False, rf.ROUTED_F16_GATE_UP_VARIANT),
            (5, 5, GATE_ROUNDED_VARIANT, True, rf.Q5K_VERIFY_GATE_VARIANT),
            (5, 6, GATE_ROUNDED_VARIANT, True, rf.Q5K_VERIFY_GATE_VARIANT),
        )
        for gate_quant, down_quant, gate_variant, rounded, native_gate_variant in cases:
            gate_w = device(_tile_weight(weight_makers[gate_quant], experts * 512, 2048))
            up_w = device(_tile_weight(weight_makers[gate_quant], experts * 512, 2048))
            down_w = device(_tile_weight(weight_makers[down_quant], experts * 2048, 512))
            gate_op = resolve(
                backend='hip_gfx1100', layer='moe_linear',
                quant=f'gguf_q{gate_quant}_k', variant=gate_variant,
            )
            down_op = resolve(
                backend='hip_gfx1100', layer='moe_linear',
                quant=f'gguf_q{down_quant}_k', variant=LINEAR_VARIANT,
            )
            native_gate = resolve(
                backend='hip_gfx1100', layer='moe_linear',
                quant=f'gguf_q{gate_quant}_k', variant=native_gate_variant,
            )
            native_down = resolve(
                backend='hip_gfx1100', layer='moe_linear',
                quant=f'gguf_q{down_quant}_k', variant=rf.ROUTED_F16_LINEAR_VARIANT,
            )
            for rows in (2, 3, 4):
                compact = rows * 8
                x = float_array_to_bf16_bits(rng.normal(0, .3, (rows, 2048)).astype('f'))
                selected = _selected_with_shared_expert(rng, rows, experts)
                routing = rng.random((rows, 8), dtype=np.float32)
                dx = device(x)
                dselected = device(selected.ravel())
                drouting = device(routing.ravel())
                bounds = device(257 * 8)
                lanes = device(compact * 8)
                ids = device(compact * 8)
                sorted_weights = device(compact * 4)
                tiles = device(compact * 4)
                count = device(4)
                rf.qwen4_exp_routed_f16_verify_map(
                    dselected, drouting, bounds, lanes, ids, sorted_weights,
                    tiles, count, compact, runtime=runtime,
                )
                mid_native = device(compact * 512 * 2)
                down_native = device(compact * 2048 * 2)
                native_gate(
                    dx, bounds, tiles, count, gate_w, up_w, mid_native,
                    2048, 512, tile_rows=4, tile_capacity=compact,
                    row_lanes_ptr=lanes, top_k=8, runtime=runtime,
                )
                native_down(
                    mid_native, bounds, tiles, count, down_w, down_native,
                    512, 2048, tile_rows=16, tile_capacity=compact, runtime=runtime,
                )
                mid_loom = device(64 * 512 * 2)
                down_loom = device(64 * 2048 * 2)
                gate_op(
                    dx, dselected, lanes, gate_w, up_w, mid_loom, rows,
                    library=library, stream=0,
                )
                down_op(
                    mid_loom, dselected, lanes, down_w, down_loom, rows,
                    library=library, stream=0,
                )
                runtime.device_synchronize()
                expected_mid = read(mid_native, (compact, 512), 'u2')
                expected_down = read(down_native, (compact, 2048), 'u2')
                actual_mid = read(mid_loom, (64, 512), 'u2')[:compact]
                actual_down = read(down_loom, (64, 2048), 'u2')[:compact]
                np.testing.assert_array_equal(actual_mid, expected_mid)
                np.testing.assert_array_equal(actual_down, expected_down)


@pytest.mark.skipif(not _rocm_available(), reason='requires ROCm HIP and HSA runtimes')
def test_loom_verify_gate_pm4_module_graph(hip_test_target_arch):
    if hip_test_target_arch != 'gfx1100' or not find_loom_compiler():
        pytest.skip('requires gfx1100 and loom-compile')
    from hipengine.core.pm4 import NativePm4Context, inspect_hip_graph

    runtime = get_hip_runtime()
    rng = np.random.default_rng(811)
    rows = 2
    compact = rows * 8
    stream = runtime.stream_create(nonblocking=True)
    graph = 0
    graph_exec = 0
    context = None
    executable = None
    with ExitStack() as stack:
        stack.callback(runtime.stream_destroy, stream)

        def device(data):
            if isinstance(data, int):
                buf = malloc(data, runtime=runtime)
                stack.callback(free, buf, runtime=runtime)
                runtime.memset(buf.ptr, 0, data)
                return buf.ptr
            buf = malloc(data.nbytes, runtime=runtime)
            stack.callback(free, buf, runtime=runtime)
            copy_host_array_to_device(buf, np.ascontiguousarray(data), runtime=runtime)
            return buf.ptr

        def read(ptr, shape, dtype):
            out = np.empty(shape, dtype)
            runtime.memcpy(host_array_ptr(out), ptr, out.nbytes, 2)
            return out

        library = LoomVerify(backend='hip_gfx1100', runtime=runtime)
        stack.callback(library.close)
        x = float_array_to_bf16_bits(rng.normal(0, .3, (rows, 2048)).astype('f'))
        selected = _selected_with_shared_expert(rng, rows)
        routing = rng.random((rows, 8), dtype=np.float32)
        dx = device(x)
        dselected = device(selected.ravel())
        drouting = device(routing.ravel())
        bounds = device(257 * 8)
        lanes = device(compact * 8)
        ids = device(compact * 8)
        sorted_weights = device(compact * 4)
        tiles = device(compact * 4)
        count = device(4)
        rf.qwen4_exp_routed_f16_verify_map(
            dselected, drouting, bounds, lanes, ids, sorted_weights,
            tiles, count, compact, runtime=runtime,
        )
        gate_w = device(_tile_weight(make_q4_k_weight, 8 * 512, 2048))
        up_w = device(_tile_weight(make_q4_k_weight, 8 * 512, 2048))
        mid_ref = device(64 * 512 * 2)
        mid_hip = device(64 * 512 * 2)
        try:
            gate_op = resolve(
                backend='hip_gfx1100', layer='moe_linear',
                quant='gguf_q4_k', variant=GATE_VARIANT,
            )
            gate_op(
                dx, dselected, lanes, gate_w, up_w, mid_ref, rows,
                library=library, stream=0,
            )
            runtime.device_synchronize()
            runtime.stream_begin_capture(stream, 2)
            gate_op(
                dx, dselected, lanes, gate_w, up_w, mid_hip, rows,
                library=library, stream=stream,
            )
            graph = runtime.stream_end_capture(stream)
            manifest = inspect_hip_graph(
                runtime, graph, gfx_arch='gfx1100', stream=stream,
            )
            assert len(manifest.nodes) == 1
            node = manifest.nodes[0]
            assert node.name == 'q4_gate_0ulp_le15_q4k'
            assert node.loader_symbol == 'q4_gate_0ulp_le15_q4k.kd'
            assert node.grid_blocks == (16, rows, 8)
            assert node.block == (64, 1, 1)
            assert len(node.kernarg) == 56
            for index, pointer in enumerate(
                (dx, dselected, lanes, gate_w, up_w, mid_hip)
            ):
                assert int.from_bytes(
                    node.kernarg[index * 8:index * 8 + 8], 'little'
                ) == pointer
            assert int.from_bytes(node.kernarg[52:56], 'little') == rows
            assert node.hsaco.startswith(b'\x7fELF')
            assert node.target_id.endswith('gfx1100')

            expected = read(mid_ref, (64, 512), 'u2')
            graph_exec = runtime.graph_instantiate(graph)
            runtime.memset(mid_hip, 0, 64 * 512 * 2)
            runtime.graph_launch(graph_exec, 0)
            runtime.stream_synchronize(0)
            np.testing.assert_array_equal(read(mid_hip, (64, 512), 'u2'), expected)

            context = NativePm4Context.create(
                pci_bdf=runtime.device_pci_bus_id(), gfx_arch='gfx1100',
            )
            executable = context.instantiate(manifest)
            runtime.memset(mid_hip, 0, 64 * 512 * 2)
            # The clear runs on a HIP queue, which the PM4 queue does not wait for.
            runtime.device_synchronize()
            executable.launch('pm4')
            runtime.device_synchronize()
            np.testing.assert_array_equal(read(mid_hip, (64, 512), 'u2'), expected)
        finally:
            if executable is not None:
                executable.close()
            if context is not None:
                context.close()
            if graph_exec:
                runtime.graph_exec_destroy(graph_exec)
            if graph:
                runtime.graph_destroy(graph)
