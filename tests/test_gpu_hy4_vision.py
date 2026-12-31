"""Hy4.1 vision kernels and encoder against float64."""
from __future__ import annotations

from contextlib import closing

import numpy as np
import pytest

from hipengine.kernels.cpu_reference import hy4_vision as reference
from hipengine.loading.hy4_vision import Hy4Vision, Hy4VisionConfig, preprocess_image
from tests._rocm_guard import hip_runtime_available
from tests.test_gpu_hy4_expert_i8 import _alloc, _download, _upload

pytestmark = pytest.mark.skipif(not hip_runtime_available(), reason="HIP runtime unavailable")
GUARD = np.float32(-97013.5)


class Device:
    def __enter__(self):
        from hipengine.core.hip import get_hip_runtime

        self.rt, self.owned = get_hip_runtime(), []
        return self

    def __exit__(self, *_):
        from hipengine.core.memory import free

        for a in reversed(self.owned):
            free(a, runtime=self.rt)

    def up(self, a):
        return _upload(np.ascontiguousarray(a), self.rt, self.owned)

    def alloc(self, count, dtype=np.float32):
        return _alloc((count,), dtype, self.rt, self.owned)

    def guarded(self, rows, n):
        return self.up(np.full((rows + 1, n), GUARD, np.float32))

    def read(self, p, rows, n):
        self.rt.stream_synchronize(0)
        y = _download(p, (rows + 1, n), np.float32, self.rt)
        assert (y[rows] == GUARD).all()
        return y[:rows]


def rel_l2(y, ref):
    assert np.isfinite(y).all()
    return np.linalg.norm(y - ref) / np.linalg.norm(ref)


def _native():
    from hipengine.kernels.backends import hip_target_arch_for_backend, resolve_backend

    backend = resolve_backend("auto")
    return backend, hip_target_arch_for_backend(backend)


@pytest.mark.parametrize("rows,width,out,gelu", [(1, 16, 3, False), (129, 1152, 4304, True), (500, 4304, 1152, False),
                                                 (7, 4608, 3072, True), (4096, 1152, 1152, False)])
def test_linear(rows, width, out, gelu):
    from hipengine.kernels.hip_gfx1151.vision import hy4_vision as k

    _, arch = _native()
    rng = np.random.default_rng(rows)
    x, bias = rng.standard_normal((rows, width), "f4"), rng.standard_normal(out, "f4")
    w = rng.standard_normal((out, width), "f4") / np.float32(width ** .5)
    with Device() as d:
        packed, y = d.alloc(out * width, np.float16), d.guarded(rows, out)
        k.vision_pack(d.up(w), packed, out, width, runtime=d.rt, arch=arch)
        k.vision_linear(d.up(x), packed, d.up(bias), y, d.alloc(rows * width, np.float16), rows, width, out, gelu=gelu,
                        runtime=d.rt, arch=arch)
        got = d.read(y, rows, out)
    ref = x.astype("f8") @ w.astype("f8").T + bias
    assert rel_l2(got, reference.gelu(ref) if gelu else ref) < 1e-3


@pytest.mark.parametrize("rows,width,out,scale,add", [
    (1, 16, 3, 1, False), (129, 2048, 2048, 1, True), (127, 6144, 2048, 64, True), (300, 8192, 2048, 1, False), (31, 5632, 5632, 1, False)])
def test_product_of_packed_operands(rows, width, out, scale, add):
    from hipengine.kernels.hip_gfx1151.vision import hy4_vision as k

    _, arch = _native()
    rng = np.random.default_rng(rows)
    x, before = rng.standard_normal((rows, width), "f4"), rng.standard_normal((rows, out), "f4")
    w = rng.standard_normal((out, width), "f4") / np.float32(width ** .5)
    with Device() as d:
        px, pw = d.alloc(rows * width, np.float16), d.alloc(out * width, np.float16)
        y = d.up(np.concatenate([before, np.full((1, out), GUARD, np.float32)]))
        k.vision_pack(d.up(x), px, rows, width, runtime=d.rt, arch=arch)
        k.vision_pack(d.up(w), pw, out, width, runtime=d.rt, arch=arch)
        k.vision_product(px, pw, y, rows, width, out, scale=scale, add=add, runtime=d.rt, arch=arch)
        got = d.read(y, rows, out)
    ref = x.astype("f8") @ w.astype("f8").T * scale
    assert rel_l2(got, ref + before if add else ref) < 1e-3


@pytest.mark.parametrize("rows,width,out,gain", [(1, 16, 16, 1), (130, 2048, 6144, 1), (257, 256, 384, 300)])
def test_gated_hidden_rows_are_the_next_operand(rows, width, out, gain):
    """Values above the range of FP16 fit with the scale, and come back with the next product."""
    from hipengine.kernels.hip_gfx1151.vision import hy4_vision as k

    _, arch = _native()
    rng = np.random.default_rng(rows)
    x = rng.standard_normal((rows, width), "f4")
    gate, up = (rng.standard_normal((out, width), "f4") * np.float32(gain / width ** .5) for _ in range(2))
    down = rng.standard_normal((48, out), "f4") / np.float32(out ** .5)
    with Device() as d:
        px, pg, pu, pd, hidden = (d.alloc(count, np.float16) for count in (
            rows * width, out * width, out * width, 48 * out, rows * out))
        for a, packed, count in ((x, px, rows), (gate, pg, out), (up, pu, out)):
            k.vision_pack(d.up(a), packed, count, width, runtime=d.rt, arch=arch)
        k.vision_pack(d.up(down), pd, 48, out, runtime=d.rt, arch=arch)
        k.vision_gated(px, pg, pu, hidden, rows, width, out, scale=1 / 64, runtime=d.rt, arch=arch)
        y = d.guarded(rows, 48)
        k.vision_product(hidden, pd, y, rows, out, 48, scale=64, runtime=d.rt, arch=arch)
        got = d.read(y, rows, 48)
    g, u = (x.astype("f8") @ w.astype("f8").T for w in (gate, up))
    inner = g / (1 + np.exp(-g)) * u
    assert gain == 1 or np.abs(inner).max() > 65504
    assert rel_l2(got, inner @ down.astype("f8").T) < 2e-3


@pytest.mark.parametrize("rows,width,out", [(1, 16, 16), (130, 1152, 4304)])
def test_gated_gelu_hidden_rows_are_the_next_operand(rows, width, out):
    from hipengine.kernels.hip_gfx1151.vision import hy4_vision as k

    _, arch = _native()
    rng = np.random.default_rng(rows + 1)
    x = rng.standard_normal((rows, width), "f4")
    gate, up = (rng.standard_normal((out, width), "f4") / np.float32(width ** .5) for _ in range(2))
    down = rng.standard_normal((48, out), "f4") / np.float32(out ** .5)
    with Device() as d:
        px, pg, pu, pd, hidden = (d.alloc(count, np.float16) for count in (
            rows * width, out * width, out * width, 48 * out, rows * out))
        for a, packed, count in ((x, px, rows), (gate, pg, out), (up, pu, out)):
            k.vision_pack(d.up(a), packed, count, width, runtime=d.rt, arch=arch)
        k.vision_pack(d.up(down), pd, 48, out, runtime=d.rt, arch=arch)
        k.vision_gated(px, pg, pu, hidden, rows, width, out, gelu=True, runtime=d.rt, arch=arch)
        y = d.guarded(rows, 48)
        k.vision_product(hidden, pd, y, rows, out, 48, runtime=d.rt, arch=arch)
        got = d.read(y, rows, 48)
    g, u = (x.astype("f8") @ w.astype("f8").T for w in (gate, up))
    inner = .5 * g * (1 + np.tanh(np.sqrt(2 / np.pi) * (g + .044715 * g ** 3))) * u
    assert rel_l2(got, inner @ down.astype("f8").T) < 2e-3


@pytest.mark.parametrize("dim", [72, 128])
@pytest.mark.parametrize("tokens,gain", [(1, 1), (7, 1), (15, 1), (33, 4), (127, 1), (128, 1), (129, 4), (4096, 1), (1100, 2), (1100, 8)])
def test_attention(tokens, gain, dim):
    """``gain`` sharpens the softmax."""
    from hipengine.kernels.hip_gfx1151.vision import hy4_vision as k

    _, arch = _native()
    rng = np.random.default_rng(tokens)
    q, key, v = (rng.standard_normal((tokens, 16 * dim), "f4") for _ in range(3))
    q *= np.float32(gain)
    if tokens > 1000:  # Peaks far above anything in the key blocks the first sweep samples.
        key[[40, 700]] = q[[5, 900]] * 3
    with Device() as d:
        out = d.guarded(tokens, 16 * dim)
        k.vision_attention(d.up(q), d.up(key), d.up(v), out, d.alloc(k.attention_scratch_bytes(tokens, 16, dim), np.uint8),
                           tokens, 16, dim, runtime=d.rt, arch=arch)
        got = d.read(out, tokens, 16 * dim)
    # The operator gate compares with float64 on the same quantized operands: the
    # kernel packs q/k/v to FP16, so the reference rounds them the same way.
    rounded = reference.attention(*(a.astype("f2").astype("f8") for a in (q, key, v)), 16)
    assert rel_l2(got, rounded) < 2e-3


def test_encoder_matches_the_reference():
    c = Hy4VisionConfig(3, 144, 208, 2, 16, 2, 32, 96, 1e-5, 60)
    rng = np.random.default_rng(0)
    weights = {name: rng.standard_normal(shape).astype("f4") * np.float32(np.prod(shape[1:]) ** -.5 if shape[1:] else .5)
               for name, shape in c.shapes().items()}
    from hipengine.runtime.hy4_vision import Hy4VisionRunner

    backend, _ = _native()
    tower = Hy4Vision(c, weights.__getitem__)
    with closing(Hy4VisionRunner(tower, backend)) as runner:
        for shape in ((32, 32), (500, 730), (1100, 940)):
            image = preprocess_image(rng.integers(0, 256, (*shape, 3), dtype=np.uint8), c)
            got = runner.encode(image)
            assert got.shape == (image.rows(c.merge), c.out_hidden)
            assert rel_l2(got, reference.forward(tower, image, dtype=np.float64)) < 2e-3
            np.testing.assert_array_equal(got, runner.encode(image))
