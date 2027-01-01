"""Numerical checks on declared operands, not token distributions."""

import numpy as np

from hipengine.quant.gguf import GGMLQuantizationType, dequantize_gguf_data, unpack_q4_k_scale_min
from scripts.wmma_output_reference import bf16_output_errors


# A correct sum may lie on the other side of a rounding boundary than the reference. One such value differs by a whole
# step of BF16, 0.4 to 0.8%, so finer bounds are checked against all sums that round to the stored value.
_BF16_STEP = 2.0**-8


def bf16_rounding_distance(stored, reference) -> np.ndarray:
    """How far each float64 ``reference`` lies from the nearest sum that is stored as the BF16 value ``stored``."""

    bits = np.asarray(stored, dtype=np.float32).view(np.uint32)
    assert not (bits & 0xFFFF).any(), "these are not stored BF16 values"
    size = (bits & 0x7FFFFFFF) >> 16

    def value(steps):
        return np.copysign((np.abs(steps).astype(np.uint32) << 16).view(np.float32).astype(np.float64), steps)

    steps = size.astype(np.int64)
    here, below, above = (value(steps + offset) for offset in (0, -1, 1))
    along = np.where(bits >> 31, -1.0, 1.0) * np.asarray(reference, dtype=np.float64)
    return np.maximum(np.maximum((below + here) / 2 - along, along - (here + above) / 2), 0.0)


def assert_operator_error(actual, reference, *, bound: float, bf16: bool = False) -> None:
    """Check the output boundary and include absolute error in failures."""
    actual = np.asarray(actual, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    assert actual.size and actual.shape == reference.shape
    assert np.isfinite(actual).all() and np.isfinite(reference).all()
    if bf16:
        errors = bf16_output_errors(actual, reference)
        if bound < _BF16_STEP / 2:
            distance, norm = np.linalg.norm(bf16_rounding_distance(actual, reference)), np.linalg.norm(reference)
            errors["relative_l2_to_stored"] = errors["relative_l2"]
            errors["relative_l2"] = float(distance / norm if norm else (np.inf if distance else 0.0))
    else:
        delta = actual - reference
        norm = np.linalg.norm(reference)
        relative = np.linalg.norm(delta) / norm if norm else (np.inf if delta.any() else 0.0)
        errors = {"relative_l2": float(relative), "max_abs": float(np.max(np.abs(delta)))}
    assert errors["relative_l2"] <= bound, errors


def assert_integer_projection(actual, reference, *, bf16: bool = False) -> None:
    """EXECUTION-PROFILES §4.1: Q8 activation quantization belongs in the oracle."""
    assert_operator_error(actual, reference, bound=1e-5, bf16=bf16)


def mmq_reference(packed: np.ndarray, weight: np.ndarray, *, quant: str = "q5") -> np.ndarray:
    """Float64 product from row-major CPU-packed DS4, D4S4, D8S8 or D8R8S8.

    Q4_K and Q5_K multiply the block minimum by the *stored original sum*,
    not by the sum of the reconstructed activations. Q6_K has no minimum.
    """
    rows, blocks, width = packed.shape
    assert packed.dtype == np.uint8 and width in (144, 160, 192, 352)
    groups = 4 if width in (144, 160) else 8
    shape = (rows, blocks * groups)

    def plane(values, scale):
        q = values.view(np.int8).reshape(*shape, 128 // groups)
        return q * scale.reshape(shape).astype(np.float64)[..., None]

    if width == 144:
        ds = packed[..., :16].copy().view(np.float16).reshape(*shape, 2)
        x, sums = plane(packed[..., 16:], ds[..., 0]), ds[..., 1]
    elif width == 352:
        scales, residual_scales, sums = np.split(packed[..., :96].copy().view(np.float32), 3, axis=-1)
        x = plane(packed[..., 96:224], scales) + plane(packed[..., 224:], residual_scales)
    else:
        scales, sums = np.split(packed[..., :-128].copy().view(np.float32), 2, axis=-1)
        x = plane(packed[..., -128:], scales)

    qtype = GGMLQuantizationType[quant.upper() + "_K"]
    w = dequantize_gguf_data(weight, qtype).astype(np.float64)
    product = x.reshape(rows, -1) @ w.T
    if quant != "q6":
        raw = weight.reshape(-1, {"q4": 144, "q5": 176}[quant])
        dmin = raw[:, 2:4].copy().view(np.float16).astype(np.float64)
        _, mins = unpack_q4_k_scale_min(raw[:, 4:16])
        minimum = (dmin * mins).reshape(weight.shape[0], -1)
        # Each minimum spans 32 entries, including both D8 halves.
        residual = x.sum(axis=-1) - sums.reshape(shape)
        product += residual.reshape(rows, -1, groups // 4).sum(axis=-1) @ minimum.T
    return product


def source_iq_activations(x, *, planes: int) -> np.ndarray:
    """Decode the source IQ kernel's one-plane DS4 or residual D4x2 inputs."""
    assert planes in (1, 2)
    return quantized_rows(x, storage='ds4' if planes == 1 else 'd4', planes=planes)


def quantized_rows(x, *, storage: str, planes: int) -> np.ndarray:
    """Reconstruct the sum of signed 32-value planes, including stored scales."""
    if storage not in ('q8_1', 'ds4', 'd4') or planes not in (1, 2, 3):
        raise ValueError('expected Q8_1, DS4 or D4 with one to three planes')
    residual = np.asarray(x, dtype=np.float32).reshape(len(x), -1, 32)
    total = np.zeros_like(residual, dtype=np.float64)
    for _ in range(planes):
        peak = np.max(np.abs(residual), axis=-1, keepdims=True)
        if storage == 'ds4':
            inverse = np.divide(127, peak, out=np.zeros_like(peak), where=peak != 0)
            scaled = residual * inverse
            scale = np.divide(1, inverse, out=np.zeros_like(peak), where=inverse != 0).astype(np.float16)
        else:
            scale = peak / np.float32(127)
            scaled = np.divide(residual, scale, out=np.zeros_like(residual), where=scale != 0)
            if storage == 'q8_1':
                scale = scale.astype(np.float16)
        # roundf breaks ties away from zero. The D4 producer subtracts with fmaf.
        q = np.copysign(np.floor(np.abs(scaled.astype(np.float64)) + 0.5), scaled)
        decoded = q * scale
        total += decoded
        residual = (residual - decoded).astype(np.float32)
    return total.reshape(x.shape)


def selected_product(x, weights, selected, quant, *, f16: bool = False) -> np.ndarray:
    """Apply each expert to its assigned rows. A shared input serves adjacent lanes."""
    selected = np.asarray(selected).reshape(-1)
    assert len(x) and len(selected) and len(selected) % len(x) == 0
    assert np.all((selected >= 0) & (selected < len(weights)))
    x = np.repeat(x, len(selected) // len(x), axis=0)
    if f16:
        x = x.astype(np.float16)
    out = np.empty((len(selected), weights.shape[1]), dtype=np.float64)
    for expert in np.unique(selected):
        rows = selected == expert
        w = dequantize_gguf_data(weights[expert], quant)
        if f16:
            w = w.astype(np.float16)
        out[rows] = x[rows].astype(np.float64) @ w.astype(np.float64).T
    return out


def selected_q5_accumulators(x, weights, selected, *, threads: int) -> tuple[np.ndarray, np.ndarray]:
    """Model the T16 Q5 DP4A fixture's FP32 reduction before its only store.

    The synthetic weights use binary scales. Each four-value dot is exact
    in float64, including the stored Q8_1 scale. The compiler may contract
    the scale multiply and lane accumulation. Return both whole schedules;
    callers check each against the independent float64 matrix product.
    """
    assert threads in (32, 64, 128) and x.shape[1] == 512
    selected = np.asarray(selected).reshape(-1)
    assert len(selected) and len(selected) % len(x) == 0
    assert np.all((selected >= 0) & (selected < len(weights)))
    rows = np.repeat(np.arange(len(x)), len(selected) // len(x))
    out = np.empty((2, len(selected), weights.shape[1]), dtype=np.float32)
    for expert in np.unique(selected):
        w = dequantize_gguf_data(weights[expert], GGMLQuantizationType.Q5_K).astype(np.float64)
        for row in np.unique(rows[selected == expert]):
            terms = (w * x[row]).reshape(len(w), -1, threads, 4).sum(axis=-1)
            keep = (selected == expert) & (rows == row)
            for index, dots in enumerate((terms, terms.astype(np.float32))):
                lanes = np.zeros((len(w), threads), dtype=np.float32)
                for group in dots.transpose(1, 0, 2):
                    lanes += group
                waves = lanes.reshape(len(w), -1, 32)
                for offset in (16, 8, 4, 2, 1):
                    waves[..., :offset] += waves[..., offset:2 * offset]
                out[index, keep] = np.add.accumulate(waves[..., 0], axis=-1)[:, -1]
    return out[0], out[1]


def selected_ds4_reference(fixture, *, quant: str) -> np.ndarray:
    """Compute gate and up from raw weights for each compact expert interval."""
    from hipengine.quant.gguf_q4_k import pack_q8_1_mmq_ds4_from_bf16

    packed = pack_q8_1_mmq_ds4_from_bf16(fixture.x_host)
    result = np.empty((fixture.compact_rows, fixture.out_features_a + fixture.out_features_b))
    for expert in range(fixture.num_experts):
        start, stop = fixture.expert_start_compact[expert:expert + 2]
        if start == stop:
            continue
        for weights, target in (
            (fixture.qweight_a, result[:, :fixture.out_features_a]),
            (fixture.qweight_b, result[:, fixture.out_features_a:]),
        ):
            target[start:stop] = mmq_reference(packed[start:stop], weights[expert], quant=quant)
    return result
