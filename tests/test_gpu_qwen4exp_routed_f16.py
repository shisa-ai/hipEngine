"""The wide-tile routed-expert F16 WMMA GEMMs match the CPU reference.

The kernels read raw GGUF Q4_K / Q5_K / Q6_K / Q5_1 / Q8_0 expert tensors, decode to
F16 once per macro tile of grouped rows, and accumulate in F32. They change
arithmetic relative to the exact grouped owners, so the oracle is the F32 CPU
reference on fixture inputs: the outer safety floor plus a relative-error
bound tight enough to catch any layout or tiling defect.
"""

import ctypes

import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import (
    copy_device_to_host,
    copy_host_to_device,
    free,
    host_array_ptr,
    malloc,
)
from hipengine.kernels.cpu_reference import gguf_quant_gemv
from hipengine.kernels.hip_gfx1100.quant.qwen4_exp_routed_f16 import (
    build_qwen4_exp_routed_f16,
    qwen4_exp_q4_k_routed_f16_gate_up_silu_bf16_bf16_out,
    qwen4_exp_q4_k_routed_f16_linear_bf16_bf16_out,
    qwen4_exp_q5_1_routed_f16_linear_bf16_bf16_out,
    qwen4_exp_q5_k_routed_f16_gate_up_silu_bf16_bf16_out,
    qwen4_exp_q5_k_routed_f16_linear_bf16_bf16_out,
    qwen4_exp_q5_k_verify_gate_up,
    qwen4_exp_q5_1_routed_f16_linear_work_queue_bf16_bf16_out,
    qwen4_exp_q5_k_routed_f16_linear_work_queue_bf16_bf16_out,
    qwen4_exp_q6_k_routed_f16_linear_bf16_bf16_out,
    qwen4_exp_q6_k_routed_f16_linear_work_queue_bf16_bf16_out,
    qwen4_exp_q8_0_routed_f16_linear_bf16_bf16_out,
    qwen4_exp_q8_0_routed_f16_linear_work_queue_bf16_bf16_out,
    qwen4_exp_q4_k_routed_f16_linear_work_queue_bf16_bf16_out,
    qwen4_exp_routed_f16_tile_map,
    qwen4_exp_routed_f16_tile_map_ordered,
    qwen4_exp_routed_f16_verify_map,
    routed_f16_tile_capacity,
)
from hipengine.quant.gguf import GGMLQuantizationType, dequantize_gguf_data
from tests._gguf_synthetic_weights import (
    make_q4_k_weight,
    make_q5_k_weight,
    make_q5_1_weight,
    make_q6_k_weight,
    make_q8_0_weight,
)

_SENTINEL = np.uint16(0x7FC1)
# Buckets that are empty, shorter than one 16-row tile, exactly one tile, and
# longer than the widest macro tile, in an order that breaks any tile that
# straddles experts.
_COUNTS = [0, 5, 70, 16, 0, 131, 1, 48]


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


pytestmark = pytest.mark.skipif(
    not _hip_available(), reason="HIP runtime is not available"
)


def _to_bf16(arr: np.ndarray) -> np.ndarray:
    bits = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def _from_bf16(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def _inputs(rows: int, features: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    bits = _to_bf16(rng.standard_normal((rows, features)).astype(np.float32) * 0.5)
    return np.ascontiguousarray(bits), _from_bf16(bits)


def _expert_weights(make, experts: int, out_features: int, in_features: int) -> np.ndarray:
    base = make(out_features, in_features)
    return np.ascontiguousarray(
        np.stack([np.roll(base, shift=3 * e + 1, axis=0) for e in range(experts)])
    )


def _reference(x: np.ndarray, weights: np.ndarray, qtype, bounds: np.ndarray) -> np.ndarray:
    out = np.zeros((x.shape[0], weights.shape[1]), dtype=np.float32)
    for expert in range(weights.shape[0]):
        start, stop = int(bounds[expert]), int(bounds[expert + 1])
        if stop > start:
            out[start:stop] = gguf_quant_gemv(x[start:stop], weights[expert], qtype)
    return out


def _silu(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    return (x64 / (1.0 + np.exp(-x64))).astype(np.float32)


class _Device:
    def __init__(self) -> None:
        self.runtime = get_hip_runtime()
        self.library = build_qwen4_exp_routed_f16(load=True)
        self._buffers = []

    def upload(self, arr: np.ndarray):
        host = np.ascontiguousarray(arr)
        dev = malloc(host.nbytes, runtime=self.runtime)
        self._buffers.append(dev)
        copy_host_to_device(dev, host_array_ptr(host), runtime=self.runtime)
        return dev

    def download(self, dev, like: np.ndarray) -> np.ndarray:
        self.runtime.device_synchronize()
        host = np.empty_like(like)
        copy_device_to_host(host_array_ptr(host), dev, runtime=self.runtime)
        return host

    def close(self) -> None:
        for dev in reversed(self._buffers):
            free(dev, runtime=self.runtime)
        self._buffers.clear()


@pytest.fixture
def device():
    dev = _Device()
    try:
        yield dev
    finally:
        dev.close()


def _tile_map(
    device: _Device,
    bounds: np.ndarray,
    tile_rows: int,
    *,
    min_rows: int = 0,
    max_rows: int = 1 << 30,
    ordered: bool = False,
):
    experts = bounds.size - 1
    capacity = routed_f16_tile_capacity(int(bounds[-1]), experts, tile_rows)
    tiles_host = np.full(capacity + 4, -1, dtype=np.int32)
    count_host = np.full(2 if ordered else 1, -1, dtype=np.int32)
    if ordered:
        count_host[1] = 123
    bounds_dev = device.upload(bounds)
    tiles_dev = device.upload(tiles_host)
    count_dev = device.upload(count_host)
    build = (
        qwen4_exp_routed_f16_tile_map_ordered
        if ordered
        else qwen4_exp_routed_f16_tile_map
    )
    build(
        bounds_dev.ptr, tiles_dev.ptr, count_dev.ptr, experts,
        tile_rows=tile_rows, tile_capacity=capacity,
        min_rows=min_rows, max_rows=max_rows,
        library=device.library, runtime=device.runtime,
    )
    return bounds_dev, tiles_dev, count_dev, capacity, tiles_host, count_host


def _assert_close(actual: np.ndarray, reference: np.ndarray) -> None:
    assert np.isfinite(actual).all()
    error = np.linalg.norm(actual - reference) / np.linalg.norm(reference)
    # BF16 output rounding alone is about 2e-3 relative; F16 weight decode
    # adds less. A mis-tiled or mis-decoded block is O(1).
    assert error <= 6e-3
    # Outer safety floor on unit-variance logits: raw expert outputs are not
    # logits, and an unscaled softmax over them is a one-hot tie detector.
    scale = reference.astype(np.float64).std(axis=-1, keepdims=True) + 1e-12
    ref = reference.astype(np.float64) / scale
    cand = actual.astype(np.float64) / scale
    ref_logp = ref - ref.max(axis=-1, keepdims=True)
    cand_logp = cand - cand.max(axis=-1, keepdims=True)
    ref_logp -= np.log(np.exp(ref_logp).sum(axis=-1, keepdims=True))
    cand_logp -= np.log(np.exp(cand_logp).sum(axis=-1, keepdims=True))
    kl = np.sum(np.exp(ref_logp) * (ref_logp - cand_logp), axis=-1)
    assert float(kl.max()) <= 0.05
    assert np.mean(reference.argmax(axis=-1) == actual.argmax(axis=-1)) >= 0.9


@pytest.mark.parametrize('lanes', [1, 8, 16, 24, 31, 32])
@pytest.mark.parametrize('distinct', [1, 4, 256])
def test_verify_map_groups_lanes_and_emits_one_tile_per_expert(device, lanes, distinct):
    rng = np.random.default_rng(lanes + distinct)
    selected = rng.integers(0, distinct, lanes, dtype=np.int64)
    selected[-1] = distinct - 1
    weights = rng.normal(size=lanes).astype(np.float32)
    order = selected.argsort(kind='stable')
    expected = (
        np.searchsorted(selected[order], np.arange(257)), order, selected[order], weights[order],
    )
    outputs = [device.upload(np.empty_like(a)) for a in expected]
    tiles = np.full(lanes, -1, dtype=np.int32)
    count = np.zeros(1, dtype=np.int32)
    tile_dev, count_dev = device.upload(tiles), device.upload(count)
    qwen4_exp_routed_f16_verify_map(
        device.upload(selected).ptr, device.upload(weights).ptr, *(b.ptr for b in outputs),
        tile_dev.ptr, count_dev.ptr, lanes, library=device.library, runtime=device.runtime,
    )
    for buf, ref in zip(outputs, expected, strict=True):
        np.testing.assert_array_equal(device.download(buf, ref), ref)
    active = np.unique(selected)
    assert device.download(count_dev, count)[0] == len(active)
    tiles = device.download(tile_dev, tiles)
    np.testing.assert_array_equal(np.sort(tiles[:len(active)]), active)
    assert (tiles[len(active):] == -1).all()


@pytest.mark.parametrize('make,gate_up', [
    (make_q4_k_weight, qwen4_exp_q4_k_routed_f16_gate_up_silu_bf16_bf16_out),
    (make_q5_k_weight, qwen4_exp_q5_k_routed_f16_gate_up_silu_bf16_bf16_out),
    (make_q5_k_weight, qwen4_exp_q5_k_verify_gate_up),
])
@pytest.mark.parametrize('width', [65, 512])
def test_four_row_gate_matches_wide_tile(device, make, gate_up, width):
    # Distinct experts per token: one tile per active expert at either width.
    bounds = np.array([0, 4, 4, 6, 7, 10], dtype=np.int64)
    lanes = np.array([0, 3, 6, 9, 1, 7, 4, 2, 5, 11], dtype=np.int64)
    bits, _ = _inputs(4, 2048, seed=width)
    gate = _expert_weights(make, 5, width, 2048)
    b, tiles, count, capacity, _, _ = _tile_map(device, bounds, 64)
    outputs = []
    for tile_rows in (64, 4):
        host = np.full((12, width), _SENTINEL, dtype=np.uint16)
        out = device.upload(host)
        gate_up(
            device.upload(bits).ptr, b.ptr, tiles.ptr, count.ptr,
            device.upload(gate).ptr, device.upload(np.ascontiguousarray(gate[::-1])).ptr,
            out.ptr, 2048, width, tile_rows=tile_rows, tile_capacity=capacity,
            row_lanes_ptr=device.upload(lanes).ptr, top_k=3,
            library=device.library, runtime=device.runtime,
        )
        outputs.append(device.download(out, host))
    np.testing.assert_array_equal(*outputs)
    assert (outputs[1][10:] == _SENTINEL).all()


@pytest.mark.parametrize('rows', [1, 2, 3, 4, 7, 33, 63, 64, 65, 4096])
def test_q5_verify_gate_rounds_projections_before_silu(device, rows):
    k, n, top_k = (2048, 512, 8) if 2 <= rows <= 4 else (256, 70, 2)
    bounds = np.arange(top_k + 1, dtype=np.int64) * rows
    lanes = np.arange(rows * top_k, dtype=np.int64).reshape(rows, top_k).T.copy().ravel()
    bits, x = _inputs(rows, k, seed=rows)
    gate = _expert_weights(make_q5_k_weight, top_k, n, k)
    up = np.ascontiguousarray(gate[::-1])
    b, tiles, count, capacity, _, _ = _tile_map(device, bounds, 64)
    host = np.empty((rows * top_k, n), dtype=np.uint16)
    out = device.upload(host)
    qwen4_exp_q5_k_verify_gate_up(
        device.upload(bits).ptr, b.ptr, tiles.ptr, count.ptr,
        device.upload(gate).ptr, device.upload(up).ptr, out.ptr, k, n,
        tile_rows=64, tile_capacity=capacity, row_lanes_ptr=device.upload(lanes).ptr,
        top_k=top_k, library=device.library, runtime=device.runtime,
    )

    def projected(weights):
        # Synthetic scales are binary fractions exactly representable in F16.
        # Round each decoded weight to the WMMA operand before the F64 dot.
        activations = x.astype(np.float16).astype(np.float64)
        ref = np.concatenate([
            activations @ dequantize_gguf_data(w, GGMLQuantizationType.Q5_K).astype(np.float16).T
            for w in weights
        ])
        return _from_bf16(_to_bf16(ref)).astype(np.float64)

    g = projected(gate)
    reference = g / (1 + np.exp(-g)) * projected(up)
    actual = _from_bf16(device.download(out, host))
    error = np.linalg.norm(actual - reference) / np.linalg.norm(reference)
    assert error <= 2e-3, (rows, error, np.max(abs(actual - reference)))
    _assert_close(actual, reference)


@pytest.mark.parametrize("tile_rows", [16, 48, 64, 128])
def test_tile_map_expands_the_grouped_prefix(device, tile_rows) -> None:
    bounds = np.concatenate([[0], np.cumsum(_COUNTS)]).astype(np.int64)
    _, tiles_dev, count_dev, capacity, tiles_host, count_host = _tile_map(
        device, bounds, tile_rows
    )
    expected = [
        expert | (tile << 16)
        for expert, count in enumerate(_COUNTS)
        for tile in range((count + tile_rows - 1) // tile_rows)
    ]
    assert len(expected) <= capacity
    count = device.download(count_dev, count_host)
    tiles = device.download(tiles_dev, tiles_host)
    assert int(count[0]) == len(expected)
    assert tiles[: len(expected)].tolist() == expected
    assert (tiles[capacity:] == -1).all()


@pytest.mark.parametrize(
    "make,gate_up,qtype",
    [
        (make_q4_k_weight, qwen4_exp_q4_k_routed_f16_gate_up_silu_bf16_bf16_out,
         GGMLQuantizationType.Q4_K),
        (make_q5_k_weight, qwen4_exp_q5_k_routed_f16_gate_up_silu_bf16_bf16_out,
         GGMLQuantizationType.Q5_K),
    ],
)
@pytest.mark.parametrize("tile_rows", [64, 128])
@pytest.mark.parametrize("out_features", [64, 160, 150])
def test_gate_up_silu_matches_cpu_reference(
    device, make, gate_up, qtype, tile_rows, out_features
) -> None:
    in_features = 512
    bounds = np.concatenate([[0], np.cumsum(_COUNTS)]).astype(np.int64)
    rows = int(bounds[-1])
    experts = len(_COUNTS)
    x_bits, x = _inputs(rows, in_features, seed=out_features + tile_rows)
    gate = _expert_weights(make, experts, out_features, in_features)
    up = np.ascontiguousarray(gate[::-1])
    reference = _silu(_reference(x, gate, qtype, bounds)) * _reference(
        x, up, qtype, bounds
    )

    bounds_dev, tiles_dev, count_dev, capacity, _, _ = _tile_map(
        device, bounds, tile_rows
    )
    out_host = np.full((rows + 2, out_features), _SENTINEL, dtype=np.uint16)
    out_dev = device.upload(out_host)
    gate_up(
        device.upload(x_bits).ptr, bounds_dev.ptr, tiles_dev.ptr, count_dev.ptr,
        device.upload(gate).ptr, device.upload(up).ptr, out_dev.ptr,
        in_features, out_features,
        tile_rows=tile_rows, tile_capacity=capacity,
        library=device.library, runtime=device.runtime,
    )
    out = device.download(out_dev, out_host)
    assert (out[rows:] == _SENTINEL).all()
    _assert_close(_from_bf16(out[:rows]), reference)


@pytest.mark.parametrize(
    "make,gate_up,qtype",
    [
        (make_q4_k_weight, qwen4_exp_q4_k_routed_f16_gate_up_silu_bf16_bf16_out,
         GGMLQuantizationType.Q4_K),
        (make_q5_k_weight, qwen4_exp_q5_k_routed_f16_gate_up_silu_bf16_bf16_out,
         GGMLQuantizationType.Q5_K),
    ],
)
@pytest.mark.parametrize("tile_rows", [64, 128])
def test_gate_up_reads_token_rows_through_the_lane_map(
    device, make, gate_up, qtype, tile_rows
) -> None:
    """Token-major x plus a lane map gives the bits of the gathered copy."""

    del qtype
    in_features, out_features, top_k = 512, 160, 4
    bounds = np.concatenate([[0], np.cumsum(_COUNTS)]).astype(np.int64)
    rows = int(bounds[-1])
    tokens = (rows + top_k - 1) // top_k
    experts = len(_COUNTS)
    token_bits, _ = _inputs(tokens, in_features, seed=tile_rows + 5)
    rng = np.random.default_rng(tile_rows)
    lanes = rng.permutation(tokens * top_k)[:rows].astype(np.int64)
    grouped_bits = np.ascontiguousarray(token_bits[lanes // top_k])
    gate = _expert_weights(make, experts, out_features, in_features)
    up = np.ascontiguousarray(gate[::-1])
    bounds_dev, tiles_dev, count_dev, capacity, _, _ = _tile_map(
        device, bounds, tile_rows
    )
    gate_dev, up_dev = device.upload(gate), device.upload(up)
    outputs = []
    for x_host, lanes_ptr in (
        (grouped_bits, 0), (token_bits, device.upload(lanes).ptr),
    ):
        out_host = np.full((rows + 2, out_features), _SENTINEL, dtype=np.uint16)
        out_dev = device.upload(out_host)
        gate_up(
            device.upload(x_host).ptr, bounds_dev.ptr, tiles_dev.ptr, count_dev.ptr,
            gate_dev.ptr, up_dev.ptr, out_dev.ptr, in_features, out_features,
            tile_rows=tile_rows, tile_capacity=capacity,
            row_lanes_ptr=lanes_ptr, top_k=top_k,
            library=device.library, runtime=device.runtime,
        )
        outputs.append(device.download(out_dev, out_host))
    gathered, indexed = outputs
    np.testing.assert_array_equal(indexed, gathered)
    assert (indexed[rows:] == _SENTINEL).all()


@pytest.mark.parametrize(
    "make,linear,qtype,in_features,tile_rows_set",
    [
        (make_q5_1_weight, qwen4_exp_q5_1_routed_f16_linear_bf16_bf16_out,
         GGMLQuantizationType.Q5_1, 640, (16, 48, 64)),
        (make_q8_0_weight, qwen4_exp_q8_0_routed_f16_linear_bf16_bf16_out,
         GGMLQuantizationType.Q8_0, 640, (16, 48, 64)),
        (make_q4_k_weight, qwen4_exp_q4_k_routed_f16_linear_bf16_bf16_out,
         GGMLQuantizationType.Q4_K, 512, (16, 48)),
        (make_q5_k_weight, qwen4_exp_q5_k_routed_f16_linear_bf16_bf16_out,
         GGMLQuantizationType.Q5_K, 512, (16, 48)),
        (make_q6_k_weight, qwen4_exp_q6_k_routed_f16_linear_bf16_bf16_out,
         GGMLQuantizationType.Q6_K, 512, (16, 48, 64)),
    ],
)
@pytest.mark.parametrize("out_features", [128, 200, 257])
def test_linear_matches_cpu_reference(
    device, make, linear, qtype, in_features, tile_rows_set, out_features
) -> None:
    bounds = np.concatenate([[0], np.cumsum(_COUNTS)]).astype(np.int64)
    rows = int(bounds[-1])
    experts = len(_COUNTS)
    x_bits, x = _inputs(rows, in_features, seed=out_features)
    weights = _expert_weights(make, experts, out_features, in_features)
    reference = _reference(x, weights, qtype, bounds)
    x_dev = device.upload(x_bits)
    w_dev = device.upload(weights)
    for tile_rows in tile_rows_set:
        bounds_dev, tiles_dev, count_dev, capacity, _, _ = _tile_map(
            device, bounds, tile_rows
        )
        out_host = np.full((rows + 2, out_features), _SENTINEL, dtype=np.uint16)
        out_dev = device.upload(out_host)
        linear(
            x_dev.ptr, bounds_dev.ptr, tiles_dev.ptr, count_dev.ptr,
            w_dev.ptr, out_dev.ptr, in_features, out_features,
            tile_rows=tile_rows, tile_capacity=capacity,
            library=device.library, runtime=device.runtime,
        )
        out = device.download(out_dev, out_host)
        assert (out[rows:] == _SENTINEL).all(), tile_rows
        _assert_close(_from_bf16(out[:rows]), reference)


@pytest.mark.parametrize("tile_rows", [16, 48, 64, 128])
def test_ordered_tile_map_sorts_heaviest_first_and_resets_counter(
    device, tile_rows
) -> None:
    bounds = np.concatenate([[0], np.cumsum(_COUNTS)]).astype(np.int64)
    experts = len(_COUNTS)
    capacity = routed_f16_tile_capacity(int(bounds[-1]), experts, tile_rows)
    tiles_host = np.full(capacity + 4, -1, dtype=np.int32)
    count_host = np.array([-1, 123], dtype=np.int32)
    bounds_dev = device.upload(bounds)
    tiles_dev = device.upload(tiles_host)
    count_dev = device.upload(count_host)
    qwen4_exp_routed_f16_tile_map_ordered(
        bounds_dev.ptr, tiles_dev.ptr, count_dev.ptr, experts,
        tile_rows=tile_rows, tile_capacity=capacity,
        library=device.library, runtime=device.runtime,
    )
    order = sorted(range(experts), key=lambda e: (-_COUNTS[e], e))
    expected = [
        expert | (tile << 16)
        for expert in order
        for tile in range((_COUNTS[expert] + tile_rows - 1) // tile_rows)
    ]
    count = device.download(count_dev, count_host)
    tiles = device.download(tiles_dev, tiles_host)
    assert int(count[0]) == len(expected)
    assert int(count[1]) == 0
    assert tiles[: len(expected)].tolist() == expected
    assert (tiles[capacity:] == -1).all()


@pytest.mark.parametrize(
    "make,linear,work_queue,qtype,in_features,tile_rows_set",
    [
        (make_q5_1_weight, qwen4_exp_q5_1_routed_f16_linear_bf16_bf16_out,
         qwen4_exp_q5_1_routed_f16_linear_work_queue_bf16_bf16_out,
         GGMLQuantizationType.Q5_1, 640, (16, 48, 64)),
        (make_q8_0_weight, qwen4_exp_q8_0_routed_f16_linear_bf16_bf16_out,
         qwen4_exp_q8_0_routed_f16_linear_work_queue_bf16_bf16_out,
         GGMLQuantizationType.Q8_0, 640, (16, 48, 64)),
        (make_q4_k_weight, qwen4_exp_q4_k_routed_f16_linear_bf16_bf16_out,
         qwen4_exp_q4_k_routed_f16_linear_work_queue_bf16_bf16_out,
         GGMLQuantizationType.Q4_K, 512, (16, 48)),
        (make_q5_k_weight, qwen4_exp_q5_k_routed_f16_linear_bf16_bf16_out,
         qwen4_exp_q5_k_routed_f16_linear_work_queue_bf16_bf16_out,
         GGMLQuantizationType.Q5_K, 512, (16, 48)),
        (make_q6_k_weight, qwen4_exp_q6_k_routed_f16_linear_bf16_bf16_out,
         qwen4_exp_q6_k_routed_f16_linear_work_queue_bf16_bf16_out,
         GGMLQuantizationType.Q6_K, 512, (16, 48, 64)),
    ],
)
def test_linear_work_queue_matches_static_bit_exact(
    device, make, linear, work_queue, qtype, in_features, tile_rows_set
) -> None:
    del qtype
    bounds = np.concatenate([[0], np.cumsum(_COUNTS)]).astype(np.int64)
    rows = int(bounds[-1])
    experts = len(_COUNTS)
    out_features = 257
    x_bits, _ = _inputs(rows, in_features, seed=out_features)
    weights = _expert_weights(make, experts, out_features, in_features)
    x_dev = device.upload(x_bits)
    w_dev = device.upload(weights)
    for tile_rows in tile_rows_set:
        bounds_dev, tiles_dev, count_dev, capacity, _, _ = _tile_map(
            device, bounds, tile_rows
        )
        out_host = np.full((rows + 2, out_features), _SENTINEL, dtype=np.uint16)
        out_dev = device.upload(out_host)
        linear(
            x_dev.ptr, bounds_dev.ptr, tiles_dev.ptr, count_dev.ptr,
            w_dev.ptr, out_dev.ptr, in_features, out_features,
            tile_rows=tile_rows, tile_capacity=capacity,
            library=device.library, runtime=device.runtime,
        )
        static_out = device.download(out_dev, out_host)

        ordered_tiles = np.full(capacity + 4, -1, dtype=np.int32)
        ordered_count = np.array([-1, 123], dtype=np.int32)
        ordered_tiles_dev = device.upload(ordered_tiles)
        ordered_count_dev = device.upload(ordered_count)
        queue_host = np.full((rows + 2, out_features), _SENTINEL, dtype=np.uint16)
        queue_dev = device.upload(queue_host)
        for _ in range(2):
            # The ordered map resets the claim counter on every call, matching
            # the runner's per-launch tile-map build and graph replay.
            qwen4_exp_routed_f16_tile_map_ordered(
                bounds_dev.ptr, ordered_tiles_dev.ptr, ordered_count_dev.ptr,
                experts, tile_rows=tile_rows, tile_capacity=capacity,
                library=device.library, runtime=device.runtime,
            )
            count = device.download(ordered_count_dev, ordered_count)
            assert int(count[1]) == 0
            work_queue(
                x_dev.ptr, bounds_dev.ptr, ordered_tiles_dev.ptr,
                ordered_count_dev.ptr, w_dev.ptr, queue_dev.ptr,
                in_features, out_features,
                tile_rows=tile_rows, tile_capacity=capacity,
                persistent_ctas=16,
                library=device.library, runtime=device.runtime,
            )
            queue_out = device.download(queue_dev, queue_host)
            np.testing.assert_array_equal(queue_out, static_out)
        assert (queue_out[rows:] == _SENTINEL).all()


@pytest.mark.parametrize("tile_rows", [16, 48, 64, 128])
@pytest.mark.parametrize("min_rows,max_rows", [
    (0, 49),
    (49, 65),
    (65, 1 << 30),
    (17, 65),
    (1000, 1 << 30),
])
def test_tile_map_filters_row_count_cohorts(
    device, tile_rows, min_rows, max_rows
) -> None:
    bounds = np.concatenate([[0], np.cumsum(_COUNTS)]).astype(np.int64)
    experts = len(_COUNTS)
    _, tiles_dev, count_dev, capacity, tiles_host, count_host = _tile_map(
        device, bounds, tile_rows, min_rows=min_rows, max_rows=max_rows
    )
    included = [
        expert for expert, rows in enumerate(_COUNTS)
        if rows > 0 and min_rows <= rows < max_rows
    ]
    expected = [
        expert | (tile << 16)
        for expert in included
        for tile in range((_COUNTS[expert] + tile_rows - 1) // tile_rows)
    ]
    count = device.download(count_dev, count_host)
    tiles = device.download(tiles_dev, tiles_host)
    assert int(count[0]) == len(expected)
    assert tiles[: len(expected)].tolist() == expected
    assert (tiles[len(expected):capacity] == -1).all()
    assert (tiles[capacity:] == -1).all()
    del experts


@pytest.mark.parametrize("tile_rows", [48, 64])
def test_ordered_tile_map_filters_row_count_cohorts(device, tile_rows) -> None:
    bounds = np.concatenate([[0], np.cumsum(_COUNTS)]).astype(np.int64)
    experts = len(_COUNTS)
    min_rows, max_rows = 49, 1 << 30
    _, tiles_dev, count_dev, capacity, tiles_host, count_host = _tile_map(
        device, bounds, tile_rows, min_rows=min_rows, max_rows=max_rows, ordered=True
    )
    included = [
        expert for expert, rows in enumerate(_COUNTS)
        if min_rows <= rows < max_rows
    ]
    order = sorted(included, key=lambda e: (-_COUNTS[e], e))
    expected = [
        expert | (tile << 16)
        for expert in order
        for tile in range((_COUNTS[expert] + tile_rows - 1) // tile_rows)
    ]
    count = device.download(count_dev, count_host)
    tiles = device.download(tiles_dev, tiles_host)
    assert int(count[0]) == len(expected)
    assert int(count[1]) == 0
    assert tiles[: len(expected)].tolist() == expected
    assert (tiles[len(expected):capacity] == -1).all()
    del experts


@pytest.mark.parametrize(
    "make,gate_up,qtype",
    [
        (make_q4_k_weight, qwen4_exp_q4_k_routed_f16_gate_up_silu_bf16_bf16_out,
         GGMLQuantizationType.Q4_K),
        (make_q5_k_weight, qwen4_exp_q5_k_routed_f16_gate_up_silu_bf16_bf16_out,
         GGMLQuantizationType.Q5_K),
    ],
)
def test_gate_up_mixed_cohorts_match_uniform_bit_exact(
    device, make, gate_up, qtype
) -> None:
    del qtype
    in_features, out_features = 512, 160
    bounds = np.concatenate([[0], np.cumsum(_COUNTS)]).astype(np.int64)
    rows = int(bounds[-1])
    experts = len(_COUNTS)
    x_bits, _ = _inputs(rows, in_features, seed=99)
    gate = _expert_weights(make, experts, out_features, in_features)
    up = np.ascontiguousarray(gate[::-1])
    x_dev = device.upload(x_bits)
    gate_dev = device.upload(gate)
    up_dev = device.upload(up)

    def launch(cohorts):
        out_host = np.full((rows + 2, out_features), _SENTINEL, dtype=np.uint16)
        out_dev = device.upload(out_host)
        for min_rows, max_rows, tile_rows in cohorts:
            bounds_dev, tiles_dev, count_dev, capacity, _, _ = _tile_map(
                device, bounds, tile_rows, min_rows=min_rows, max_rows=max_rows
            )
            gate_up(
                x_dev.ptr, bounds_dev.ptr, tiles_dev.ptr, count_dev.ptr,
                gate_dev.ptr, up_dev.ptr, out_dev.ptr, in_features, out_features,
                tile_rows=tile_rows, tile_capacity=capacity,
                library=device.library, runtime=device.runtime,
            )
        out = device.download(out_dev, out_host)
        assert (out[rows:] == _SENTINEL).all()
        return out[:rows]

    uniform = launch(((0, 1 << 30, 64),))
    mixed = launch(((0, 65, 64), (65, 1 << 30, 128)))
    np.testing.assert_array_equal(mixed, uniform)


@pytest.mark.parametrize(
    "make,linear,work_queue,in_features",
    [
        (make_q5_1_weight, qwen4_exp_q5_1_routed_f16_linear_bf16_bf16_out,
         qwen4_exp_q5_1_routed_f16_linear_work_queue_bf16_bf16_out, 640),
        (make_q8_0_weight, qwen4_exp_q8_0_routed_f16_linear_bf16_bf16_out,
         qwen4_exp_q8_0_routed_f16_linear_work_queue_bf16_bf16_out, 640),
        (make_q6_k_weight, qwen4_exp_q6_k_routed_f16_linear_bf16_bf16_out,
         qwen4_exp_q6_k_routed_f16_linear_work_queue_bf16_bf16_out, 512),
    ],
)
def test_linear_mixed_cohorts_match_uniform_bit_exact(
    device, make, linear, work_queue, in_features
) -> None:
    bounds = np.concatenate([[0], np.cumsum(_COUNTS)]).astype(np.int64)
    rows = int(bounds[-1])
    experts = len(_COUNTS)
    out_features = 257
    x_bits, _ = _inputs(rows, in_features, seed=77)
    weights = _expert_weights(make, experts, out_features, in_features)
    x_dev = device.upload(x_bits)
    w_dev = device.upload(weights)

    def launch(cohorts, persistent):
        out_host = np.full((rows + 2, out_features), _SENTINEL, dtype=np.uint16)
        out_dev = device.upload(out_host)
        for min_rows, max_rows, tile_rows in cohorts:
            bounds_dev, tiles_dev, count_dev, capacity, _, _ = _tile_map(
                device, bounds, tile_rows, min_rows=min_rows, max_rows=max_rows,
                ordered=persistent,
            )
            if persistent:
                work_queue(
                    x_dev.ptr, bounds_dev.ptr, tiles_dev.ptr, count_dev.ptr,
                    w_dev.ptr, out_dev.ptr, in_features, out_features,
                    tile_rows=tile_rows, tile_capacity=capacity,
                    persistent_ctas=16,
                    library=device.library, runtime=device.runtime,
                )
            else:
                linear(
                    x_dev.ptr, bounds_dev.ptr, tiles_dev.ptr, count_dev.ptr,
                    w_dev.ptr, out_dev.ptr, in_features, out_features,
                    tile_rows=tile_rows, tile_capacity=capacity,
                    library=device.library, runtime=device.runtime,
                )
        out = device.download(out_dev, out_host)
        assert (out[rows:] == _SENTINEL).all()
        return out[:rows]

    uniform = launch(((0, 1 << 30, 64),), False)
    static_mixed = launch(((0, 49, 48), (49, 1 << 30, 64)), False)
    queue_mixed = launch(((0, 49, 48), (49, 1 << 30, 64)), True)
    np.testing.assert_array_equal(static_mixed, uniform)
    np.testing.assert_array_equal(queue_mixed, uniform)
