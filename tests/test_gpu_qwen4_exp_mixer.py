"""The residual mixer in one launch, against float64 and against itself at other widths."""
from __future__ import annotations

import numpy as np
import pytest

from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc
from hipengine.kernels.hip_gfx1100.fused import qwen4_exp_mixer as mixer
from hipengine.kernels.registry import resolve
from hipengine.speculative.dflash2_native import _quantize_q8_0_raw, _to_bf16_bits
from tests.test_gpu_dflash2_native_forward import _from_bf16_bits, _has_gpu

gpu = pytest.mark.skipif(not _has_gpu(), reason="HIP runtime not available")


def _weights(raw: np.ndarray, width: int) -> np.ndarray:
    blocks = raw.reshape(raw.shape[0], width // 32, 34)
    scale = blocks[..., :2].copy().view(np.float16).astype(np.float64)
    return (blocks[..., 2:].copy().view(np.int8) * scale).reshape(raw.shape[0], width)


class _Case:
    """Random weights of a shape on the device, and what eight rows of it should give."""

    def __init__(self, hidden: int, rank: int, block: str | None):
        from hipengine.core.hip import get_hip_runtime

        self.runtime, self.hidden, self.rank, self.block, self.buffers = get_hip_runtime(), hidden, rank, block, []
        rng, wide = np.random.default_rng(hidden), 4 * hidden
        down = _quantize_q8_0_raw(rng.normal(0, 0.02, (rank, wide)).astype(np.float32))
        up = _quantize_q8_0_raw(rng.normal(0, 0.3, (wide, rank)).astype(np.float32))
        norm = rng.normal(1, 0.2, (4, hidden)).astype(np.float32)
        inject = rng.normal(0, 0.05, (4, wide)).astype(np.float32)
        self.source = _to_bf16_bits(rng.normal(0, 2, (8, 4, hidden)).astype(np.float32))
        self.logits = rng.normal(0, 2, (8, 4)).astype(np.float32)
        added = rng.normal(0, 1, (8, hidden)).astype(np.float32)
        self.added = _to_bf16_bits(added) if block == "bf16" else added
        self.weights = [self.put(a) for a in (norm, down, up, inject)]
        self.state = self.put(np.zeros(mixer.STATE_BYTES, np.uint8))
        residual = _from_bf16_bits(self.source).astype(np.float64)
        if block:
            scale = 2 / (1 + np.exp(-self.logits.astype(np.float64) / 4))
            seen = (_from_bf16_bits(self.added) if block == "bf16" else added).astype(np.float64)
            residual = _from_bf16_bits(_to_bf16_bits(
                (residual + scale[..., None] * seen[:, None]).astype(np.float32))).astype(np.float64)
        self.residual, self.exact_weights = residual, (norm, _weights(down, wide), _weights(up, rank), inject)

    def exact(self, residual: np.ndarray) -> dict[str, np.ndarray]:
        """What follows from these rows of the residual, in float64."""

        norm, down, up, inject = self.exact_weights
        normalized = residual / np.sqrt((residual**2).mean(-1, keepdims=True) + 1e-6) * norm
        x = normalized.reshape(8, 4 * self.hidden)
        low = x @ down.T / 4
        gate = (low / (1 + np.exp(-low))) @ up.T
        return {"normalized": normalized, "inject": x @ inject.astype(np.float64).T,
                "mixed": (normalized / (1 + np.exp(-gate.reshape(8, 4, self.hidden)))).mean(1)}

    def put(self, array: np.ndarray):
        array = np.ascontiguousarray(array)
        self.buffers.append(malloc(array.nbytes, runtime=self.runtime))
        copy_host_to_device(self.buffers[-1], host_array_ptr(array), array.nbytes, runtime=self.runtime)
        return self.buffers[-1]

    def get(self, buffer, like: np.ndarray) -> np.ndarray:
        self.runtime.device_synchronize()
        out = np.empty_like(like)
        copy_device_to_host(host_array_ptr(out), buffer, out.nbytes, runtime=self.runtime)
        return out

    def run(self, rows: int, *, inject: bool = True, first: int = 0) -> dict[str, np.ndarray]:
        kept = len(self.buffers)
        at = slice(first, first + rows)
        norm, down, up, weight = self.weights
        blank = {
            "residual": np.full((rows, 4, self.hidden), 7, np.uint16),
            "normalized": np.full((rows, 4, self.hidden), 7, np.float32),
            "mixed": np.full((rows, self.hidden), 7, np.float32), "half": np.full((rows, self.hidden), 7, np.float16),
            "inject": np.full((rows, 4), 7, np.float32)}
        try:
            out = {name: self.put(array) for name, array in blank.items()}
            source, logits, added = (self.put(a[at]) for a in (self.source, self.logits, self.added))
            mixer.qwen4_exp_mixer(
                source.ptr, added.ptr if self.block else 0, logits.ptr, out["residual"].ptr, norm.ptr, down.ptr, up.ptr,
                weight.ptr if inject else 0, out["normalized"].ptr, out["mixed"].ptr, out["half"].ptr,
                out["inject"].ptr, self.state.ptr, rows=rows, hidden=self.hidden, rank=self.rank, eps=1e-6,
                block_bf16=self.block == "bf16", runtime=self.runtime)
            return {name: self.get(buffer, blank[name]) for name, buffer in out.items()}
        finally:
            for buffer in self.buffers[kept:]:
                free(buffer, runtime=self.runtime)
            del self.buffers[kept:]

    def close(self) -> None:
        for buffer in self.buffers:
            free(buffer, runtime=self.runtime)


@pytest.fixture(params=[(*shape, block) for shape in mixer.SHAPES for block in (None, "f32", "bf16")],
                ids=lambda p: f"{p[0]}-{p[1]}-{p[2]}")
def case(request):
    made = _Case(*request.param)
    yield made
    made.close()


@gpu
def test_a_mixer_matches_float64_at_every_width_and_leaves_its_counters_at_zero(case):
    full = case.run(8)
    if case.block:
        written = _from_bf16_bits(full["residual"]).astype(np.float64)
        assert (np.abs(written - case.residual) <= 2.0**-7 * np.abs(case.residual) + 1e-6).all()
        assert (written == case.residual).mean() > 0.999  # The rest are ties that float64 breaks otherwise.
    results = case.exact(written if case.block else case.residual)
    for name, bound in (("normalized", 1e-6), ("mixed", 2e-3), ("inject", 1e-4)):
        exact = results[name]
        assert np.abs(full[name] - exact).max() <= bound * np.abs(exact).max(), name
    np.testing.assert_array_equal(full["half"], full["mixed"].astype(np.float16))
    for rows, first in ((1, 0), (1, 5), (2, 3), (3, 1), (4, 4), (5, 2), (6, 0), (7, 1), (8, 0)):
        some = case.run(rows, first=first)
        for name in full:
            np.testing.assert_array_equal(some[name], full[name][first:first + rows], err_msg=f"{name}, {rows} rows")
        assert not case.get(case.state, np.empty(8, np.uint32)).any()


@gpu
def test_the_write_has_the_bits_of_a_launch_of_its_own(case):
    """Recorded passes leave a layer's last write to the next mixer, and others do not."""

    if not case.block:
        pytest.skip("nothing to write")
    from hipengine.kernels.hip_gfx1100.fused import qwen4_exp_gr as separate

    kept = len(case.buffers)
    source, added, logits = map(case.put, (case.source, case.added, case.logits))
    out = case.put(np.zeros_like(case.source))
    write = separate.qwen4_exp_gr_write_bf16_bf16 if case.block == "bf16" else separate.qwen4_exp_gr_write_bf16_f32
    write(source.ptr, added.ptr, logits.ptr, out.ptr, 8, 4, case.hidden, runtime=case.runtime)
    np.testing.assert_array_equal(case.run(8)["residual"], case.get(out, case.source))
    assert len(case.buffers) == kept + 4


@gpu
def test_without_an_inject_weight_the_logits_are_zero(case):
    some = case.run(3, inject=False)
    assert not some["inject"].any()
    np.testing.assert_array_equal(some["mixed"], case.run(3)["mixed"])


def test_what_it_cannot_do_is_refused_before_a_launch():
    for rows, hidden, rank in ((0, 2048, 256), (9, 2048, 256), (2, 2048, 320), (2, 1024, 256)):
        assert not mixer.supports(rows, 4, hidden, rank)
        with pytest.raises(ValueError):
            mixer.qwen4_exp_mixer(*[1] * 13, rows=rows, hidden=hidden, rank=rank, eps=1e-6)
    assert not mixer.supports(2, 2, 2048, 256)


def test_it_is_registered_for_gfx1151():
    assert resolve(backend="hip_gfx1151", layer="gr_mixer", quant="gguf_q8_0", variant=mixer.MIXER_VARIANT)
