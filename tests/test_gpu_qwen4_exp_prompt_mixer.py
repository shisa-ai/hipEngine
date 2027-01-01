"""The three launches of the prompts' residual mixer, against float64 and against other numbers of rows."""
from __future__ import annotations

import numpy as np
import pytest

from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc
from hipengine.kernels.hip_gfx1100.fused import qwen4_exp_gr as separate
from hipengine.kernels.hip_gfx1100.fused import qwen4_exp_prompt_mixer as mixer
from hipengine.speculative.dflash2_native import _quantize_q8_0_raw, _to_bf16_bits
from tests.test_gpu_dflash2_native_forward import _from_bf16_bits, _has_gpu
from tests.test_gpu_qwen4_exp_mixer import _weights

pytestmark = pytest.mark.skipif(not _has_gpu(), reason="HIP runtime not available")
SHAPES = ((2048, 256), (2560, 320))
MOST = 1_200
STORED_INJECT = 3e-5  # A few sums of a stored residual lie so near the middle that FP32 and float64 round them apart.


def _stored(values):
    return _from_bf16_bits(_to_bf16_bits(values.astype(np.float32))).astype(np.float64)


class Case:
    def __init__(self, hidden: int, rank: int):
        from hipengine.core.hip import get_hip_runtime

        self.runtime, self.hidden, self.rank, self.width, self.buffers = get_hip_runtime(), hidden, rank, 4 * hidden, []
        rng = np.random.default_rng(hidden)
        down = _quantize_q8_0_raw(rng.normal(0, 0.02, (rank, self.width)).astype(np.float32))
        up = _quantize_q8_0_raw(rng.normal(0, 0.3, (self.width, rank)).astype(np.float32))
        gamma = rng.normal(1, 0.2, (4, hidden)).astype(np.float32)
        inject = rng.normal(0, 0.05, (4, self.width)).astype(np.float32)
        self.source = _to_bf16_bits(rng.normal(0, 2, (MOST, 4, hidden)).astype(np.float32))
        self.logits = rng.normal(0, 2, (MOST, 4)).astype(np.float32)
        self.added = rng.normal(0, 1, (MOST, hidden)).astype(np.float32)
        self.weights = [self.put(a) for a in (gamma, down, up, inject)]
        self.exact_weights = gamma, _weights(down, self.width), _weights(up, rank), inject

    def put(self, array):
        array = np.ascontiguousarray(array)
        self.buffers.append(malloc(array.nbytes, runtime=self.runtime))
        copy_host_to_device(self.buffers[-1], host_array_ptr(array), array.nbytes, runtime=self.runtime)
        return self.buffers[-1]

    def get(self, buffer, shape, dtype):
        out = np.empty(shape, dtype)
        self.runtime.device_synchronize()
        copy_device_to_host(host_array_ptr(out), buffer, out.nbytes, runtime=self.runtime)
        return out

    def run(self, rows, block, *, inject=True, hold=False):
        kept, gamma, down, up, weight = len(self.buffers), *self.weights
        try:
            source, logits = self.put(self.source[:rows]), self.put(self.logits[:rows])
            added = self.put(_to_bf16_bits(self.added[:rows]) if block == "bf16" else self.added[:rows])
            residual = self.put(np.zeros((rows, self.width), np.uint16))
            norm = self.put(np.full(mixer.norm_nbytes(rows, self.hidden), 9, np.uint8))
            codes = self.put(np.full(mixer.codes_nbytes(rows, self.hidden), 99, np.uint8))  # Nobody fills unused rows.
            new, low = self.put(np.zeros((rows, 4), np.float32)), self.put(np.zeros((rows, self.rank), np.float16))
            mixed = self.put(np.zeros((rows, self.hidden), np.float32))
            pitch = self.hidden + 64
            half = self.put(np.full((rows, pitch), 5, np.float16))
            mixer.qwen4_exp_prompt_combine(
                source.ptr, added.ptr if block else 0, logits.ptr, 0 if hold else residual.ptr, gamma.ptr, weight.ptr if inject else 0,
                norm.ptr, codes.ptr, new.ptr, rows=rows, hidden=self.hidden, eps=1e-6, block_bf16=block == "bf16",
                runtime=self.runtime)
            mixer.qwen4_exp_prompt_mixer_down(codes.ptr, down.ptr, low.ptr, rows=rows, width=self.width, rank=self.rank,
                                              runtime=self.runtime)
            mixer.qwen4_exp_prompt_mixer_up_mean(low.ptr, up.ptr, norm.ptr, mixed.ptr, half.ptr, rows=rows,
                                                 rank=self.rank, hidden=self.hidden, half_stride=pitch, runtime=self.runtime)
            out = {"norm": self.get(norm, (rows, self.width + mixer.NORM_PAD), np.float16)[:, :self.width],
                   "low": self.get(low, (rows, self.rank), np.float16), "inject": self.get(new, (rows, 4), np.float32),
                   "mixed": self.get(mixed, (rows, self.hidden), np.float32)}
            halves = self.get(half, (rows, pitch), np.float16)
            np.testing.assert_array_equal(halves[:, :self.hidden], out["mixed"].astype(np.float16))
            assert (halves[:, self.hidden:] == 5).all()
            if block:
                out["residual"] = self.get(residual, (rows, self.width), np.uint16)
                alone = self.put(np.zeros((rows, self.width), np.uint16))
                write = separate.qwen4_exp_gr_write_bf16_bf16 if block == "bf16" else separate.qwen4_exp_gr_write_bf16_f32
                write(source.ptr, added.ptr, logits.ptr, alone.ptr, rows, 4, self.hidden, runtime=self.runtime)
                if not hold:
                    np.testing.assert_array_equal(out["residual"], self.get(alone, (rows, self.width), np.uint16))
            return out
        finally:
            for buffer in self.buffers[kept:]:
                free(buffer, runtime=self.runtime)
            del self.buffers[kept:]

    def exact(self, rows, block, *, hold=False):
        """In float64, but for the BF16 of a residual that is stored: what follows reads that."""

        gamma, down, up, inject = self.exact_weights
        residual = _from_bf16_bits(self.source[:rows]).astype(np.float64)
        if block:
            added = self.added[:rows]
            seen = (_from_bf16_bits(_to_bf16_bits(added)) if block == "bf16" else added).astype(np.float64)
            residual = residual + (2 / (1 + np.exp(-self.logits[:rows].astype(np.float64) / 4)))[..., None] * seen[:, None]
            if not hold:
                residual = _stored(residual)
        norm = residual / np.sqrt((residual**2).mean(-1, keepdims=True) + 1e-6) * gamma
        x = norm.reshape(rows, self.width)
        quarter = x @ down.T / 4
        low = quarter / (1 + np.exp(-quarter))
        gate = (low @ up.T).reshape(rows, 4, self.hidden)
        return {"norm": x, "low": low, "inject": x @ inject.astype(np.float64).T, "mixed": (norm / (1 + np.exp(-gate))).mean(1)}


@pytest.fixture(params=SHAPES, ids=str)
def case(request):
    made = Case(*request.param)
    yield made
    for buffer in made.buffers:
        free(buffer, runtime=made.runtime)


def _error(got, exact):
    return float(np.linalg.norm(got - exact) / np.linalg.norm(exact))


@pytest.mark.parametrize("block", [None, "f32", "bf16"])
def test_the_mixer_matches_float64(case, block):
    got, exact = case.run(MOST, block), case.exact(MOST, block)
    bounds = {"norm": 4e-4, "inject": STORED_INJECT if block else 2e-6, "low": 6e-3, "mixed": 3e-3}  # Eight-bit codes.
    errors = {name: _error(got[name].astype(np.float64), exact[name]) for name in bounds}
    assert all(errors[name] < bounds[name] for name in bounds), errors


def test_a_row_does_not_depend_on_the_others(case):
    """Whole tiles, a last tile that is not full, and a few rows that another kernel takes."""

    full = case.run(MOST, "f32")
    for rows in (40, 65, 96, 128, 129, 144, 145, 261, 1_024, 1_025):
        some = case.run(rows, "f32")
        for name, values in some.items():
            np.testing.assert_array_equal(values, full[name][:rows], err_msg=f"{name}, {rows} rows")
    without = case.run(130, "f32", inject=False)
    assert not without["inject"].any()
    np.testing.assert_array_equal(without["mixed"], full["mixed"][:130])


def _settle(case, rows, *, prior=True, experts=True, norm=True, stride=0, seed=5):
    """One launch of the write that ends a layer, and what it should give."""

    rng, hidden = np.random.default_rng(seed), case.hidden
    stride = stride or hidden
    source, logits, held = case.source[:rows], case.logits[:rows], case.added[:rows]
    ends = rng.normal(0, 2, (MOST, 4)).astype(np.float32)[:rows]
    expert = _to_bf16_bits(rng.normal(0, 1, (MOST, 8, stride)).astype(np.float32))[:rows]
    share = rng.dirichlet(np.ones(8), MOST).astype(np.float32)[:rows]
    shared, gate = rng.normal(0, 1, (MOST, hidden)).astype(np.float32)[:rows], rng.normal(0, 1, MOST).astype(np.float32)[:rows]
    kept, gamma, inject = len(case.buffers), case.exact_weights[0].astype(np.float64), case.exact_weights[3]
    try:
        args = [case.put(a).ptr for a in (source, ends, np.zeros((rows, case.width), np.uint16))]
        residual = case.buffers[-1]
        outs = [case.put(np.full(n, 9, np.uint8)) for n in (mixer.norm_nbytes(rows, hidden), mixer.codes_nbytes(rows, hidden))]
        new = case.put(np.zeros((rows, 4), np.float32))
        if norm:
            args += [case.weights[0].ptr, case.weights[3].ptr, outs[0].ptr, outs[1].ptr, new.ptr]
        what = ({"experts": mixer.ExpertSum(*(case.put(a).ptr for a in (expert, share, shared, gate)), 8, stride)} if experts
                else {"block_ptr": case.put(expert[:, 0, :hidden]).ptr})
        if prior:
            what |= {"prior_ptr": case.put(held).ptr, "prior_logits_ptr": case.put(logits).ptr}
        mixer.qwen4_exp_prompt_settle(*args, rows=rows, hidden=hidden, eps=1e-6, runtime=case.runtime, **what)
        got = {"residual": case.get(residual, (rows, case.width), np.uint16)}
        if norm:
            got |= {"norm": case.get(outs[0], (rows, case.width + mixer.NORM_PAD), np.float16)[:, :case.width],
                    "codes": case.get(outs[1], (rows // 16, case.width // 32, 576), np.uint8),
                    "inject": case.get(new, (rows, 4), np.float32)}
    finally:
        for buffer in case.buffers[kept:]:
            free(buffer, runtime=case.runtime)
        del case.buffers[kept:]
    weight = lambda x: (2 / (1 + np.exp(-x.astype(np.float64) / 4)))[..., None]  # noqa: E731
    seen = _from_bf16_bits(expert[..., :hidden]).astype(np.float64)
    block = (seen * share[..., None]).sum(1) + shared / (1 + np.exp(-gate.astype(np.float64)))[:, None] if experts else seen[:, 0]
    exact = _from_bf16_bits(source).astype(np.float64) + weight(ends) * block[:, None]
    if prior:
        exact = exact + weight(logits) * held[:, None]
    kept = _stored(exact)
    normed = (kept / np.sqrt((kept**2).mean(-1, keepdims=True) + 1e-6) * gamma).reshape(rows, case.width)
    return got, {"residual": exact.reshape(rows, case.width), "norm": normed, "inject": normed @ inject.astype(np.float64).T}


@pytest.mark.parametrize("prior", [False, True])
@pytest.mark.parametrize("experts", [False, True])
def test_the_write_that_ends_a_layer_matches_float64(case, prior, experts):
    got, exact = _settle(case, 336, prior=prior, experts=experts, stride=case.hidden + 64 * prior)
    assert _error(_from_bf16_bits(got["residual"]), exact["residual"]) < 2.5e-3  # BF16 keeps eight bits.
    assert _error(got["norm"].astype(np.float64), exact["norm"]) < 4e-4
    assert _error(got["inject"], exact["inject"]) < STORED_INJECT
    codes = got["codes"].reshape(21, -1, 576)
    scale = codes[..., 512:].copy().view(np.float32)  # [tiles][blocks][16]
    values = codes[..., :512].reshape(21, -1, 2, 16, 16).transpose(0, 3, 1, 2, 4).reshape(336, -1, 32).view(np.int8)
    decoded = values * scale.transpose(0, 2, 1).reshape(336, -1, 1)
    assert _error(decoded.reshape(336, -1), exact["norm"]) < 6e-3
    some, _ = _settle(case, 97, prior=prior, experts=experts, stride=case.hidden + 64 * prior)
    alone, _ = _settle(case, 336, prior=prior, experts=experts, stride=case.hidden + 64 * prior, norm=False)
    np.testing.assert_array_equal(some["residual"], got["residual"][:97])
    np.testing.assert_array_equal(some["norm"], got["norm"][:97])
    np.testing.assert_array_equal(alone["residual"], got["residual"])


def test_a_held_write_gives_the_norm_and_leaves_the_residual(case):
    held, exact = case.run(300, "f32", hold=True), case.exact(300, "f32", hold=True)
    assert not held["residual"].any()
    for name, bound in {"norm": 4e-4, "inject": 2e-6, "low": 6e-3, "mixed": 3e-3}.items():
        assert _error(held[name].astype(np.float64), exact[name]) < bound, name


def test_a_write_has_the_same_norm_as_a_read_of_what_it_stored(case):
    """So that a prompt gets the same bits whether or not others run between two of its layers."""

    fused = case.run(200, "bf16")
    source, case.source = case.source, np.concatenate([fused["residual"].reshape(200, 4, -1), case.source[200:]])
    try:
        alone = case.run(200, None)
    finally:
        case.source = source
    for name in ("norm", "low", "inject", "mixed"):
        np.testing.assert_array_equal(fused[name], alone[name], err_msg=name)
