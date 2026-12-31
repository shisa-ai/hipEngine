"""Hy4.1 Flash image encoder on gfx1151 and gfx1100."""
from __future__ import annotations

import numpy as np

from hipengine.core.hip import get_hip_runtime
from hipengine.core.runtime import MemcpyKind
from hipengine.kernels.registry import resolve
from hipengine.loading.hy4_vision import Hy4Image, Hy4Vision, position_rows

_MLP_ROWS = 2048  # Bounds the feed-forward intermediate of large images.


def _align(size):
    return (size + 255) // 256 * 256


class Hy4VisionRunner:
    """Resident tower weights: matrices packed as FP16, norms and biases in FP32."""

    def __init__(self, tower: Hy4Vision, backend: str, *, runtime=None):
        from hipengine.kernels.hip_gfx1151.vision.hy4_vision import (
            VARIANT, attention_scratch_bytes, attention_supports, register_hy4_vision_kernels,
        )

        c = self.config = tower.config
        if not attention_supports(c.head_dim) or any(k % 16 for k in (c.hidden, c.ff, 3 * c.patch ** 2)):
            raise NotImplementedError(f"no Hy4 vision kernel for {c.heads} heads of {c.head_dim}, hidden {c.hidden}, "
                                      f"feed-forward {c.ff} and patch {c.patch}")
        register_hy4_vision_kernels()
        self.runtime = runtime or get_hip_runtime()
        self._ops = {name: resolve(backend=backend, layer="vision_" + name, quant="fp16", variant=VARIANT)
                     for name in ("pack", "linear", "attention", "norm", "add", "merge")}
        self._attention_bytes = attention_scratch_bytes
        self._positions, self._newline = tower.read("position"), tower.read("newline")
        shapes = {n: s for n, s in c.shapes().items() if n not in ("position", "newline")}
        matrices = {n: (s[0], int(np.prod(s[1:]))) for n, s in shapes.items() if len(s) > 1}
        offsets, total = {}, 0
        for name, shape in shapes.items():
            offsets[name] = total
            total += _align(int(np.prod(shape)) * (2 if name in matrices else 4))
        self._arena = self.runtime.malloc(total)
        staging = 0
        try:
            staging = self.runtime.malloc(max(n * k for n, k in matrices.values()) * 4)
            for name in shapes:
                array = np.ascontiguousarray(tower.read(name), dtype=np.float32)
                target = staging if name in matrices else self._arena + offsets[name]
                self.runtime.memcpy(target, array.ctypes.data, array.nbytes, MemcpyKind.HOST_TO_DEVICE)
                if name in matrices:
                    self._ops["pack"](staging, self._arena + offsets[name], *matrices[name], runtime=self.runtime)
                    self.runtime.stream_synchronize(0)
        except BaseException:
            self.close()
            raise
        finally:
            if staging:
                self.runtime.free(staging)
        self._w = {name: self._arena + offset for name, offset in offsets.items()}

    def close(self):
        if self._arena:
            self.runtime.free(self._arena)
            self._arena = 0

    def encode(self, image: Hy4Image, *, check=None) -> np.ndarray:
        """Text-width embedding rows of one image, a newline row after each merged patch row."""
        if not self._arena:
            raise RuntimeError("Hy4 vision runner is closed")
        c, rt, w = self.config, self.runtime, self._w
        n, h = image.grid[0] * image.grid[1], c.hidden
        wide = h * c.merge ** 2
        blocks = n // c.merge ** 2
        sizes = {name: n * h * 4 for name in ("x", "y", "q", "k", "v", "a")}
        sizes.update(patches=image.patches.nbytes, wide=blocks * wide * 4, out=blocks * c.out_hidden * 4,
                     ff=min(n, _MLP_ROWS) * c.ff * 4,
                     scratch=max(self._attention_bytes(n, c.heads, c.head_dim), 2 * n * max(h, 3 * c.patch ** 2),
                                 2 * min(n, _MLP_ROWS) * c.ff))
        offsets, total = {}, 0
        for name, size in sizes.items():
            offsets[name] = total
            total += _align(size)
        arena = rt.malloc(total)
        try:
            b = {name: arena + offset for name, offset in offsets.items()}

            def op(name, *args, **kwargs):
                self._ops[name](*args, runtime=rt, **kwargs)

            def linear(name, x, y, rows, width, out, gelu=False):
                op("linear", x, w[name + ".weight"], w[name + ".bias"], y, b["scratch"], rows, width, out, gelu=gelu)

            for name, array in (("patches", image.patches), ("y", position_rows(self._positions, image.grid, c.edge))):
                array = np.ascontiguousarray(array, dtype=np.float32)
                rt.memcpy(b[name], array.ctypes.data, array.nbytes, MemcpyKind.HOST_TO_DEVICE)
            linear("patch", b["patches"], b["x"], n, 3 * c.patch ** 2, h)
            op("add", b["x"], b["y"], n, h)
            for i in range(c.layers):
                if check is not None:
                    rt.stream_synchronize(0)
                    check()
                op("norm", b["x"], w[f"{i}.ln1.weight"], w[f"{i}.ln1.bias"], b["y"], n, h, c.eps)
                for part in "qkv":
                    linear(f"{i}.{part}", b["y"], b[part], n, h, h)
                op("attention", b["q"], b["k"], b["v"], b["a"], b["scratch"], n, c.heads, c.head_dim)
                linear(f"{i}.o", b["a"], b["y"], n, h, h)
                op("add", b["x"], b["y"], n, h)
                op("norm", b["x"], w[f"{i}.ln2.weight"], w[f"{i}.ln2.bias"], b["y"], n, h, c.eps)
                for first in range(0, n, _MLP_ROWS):
                    rows, at = min(_MLP_ROWS, n - first), first * h * 4
                    linear(f"{i}.up", b["y"] + at, b["ff"], rows, h, c.ff, gelu=True)
                    linear(f"{i}.down", b["ff"], b["a"] + at, rows, c.ff, h)
                op("add", b["x"], b["a"], n, h)
            op("norm", b["x"], w["merge.norm"], 0, b["y"], n, h, c.eps)
            op("merge", b["y"], b["wide"], *image.grid, h, c.merge)
            linear("merge.0", b["wide"], b["x"], blocks, wide, wide, gelu=True)
            linear("merge.2", b["x"], b["out"], blocks, wide, c.out_hidden)
            rt.stream_synchronize(0)
            columns = image.grid[1] // c.merge
            rows = np.empty((blocks, c.out_hidden), dtype=np.float32)
            rt.memcpy(rows.ctypes.data, b["out"], rows.nbytes, MemcpyKind.DEVICE_TO_HOST)
        finally:
            rt.free(arena)
        if not np.isfinite(rows).all():
            raise FloatingPointError("Hy4 vision produced non-finite features")
        rows = rows.reshape(-1, columns, c.out_hidden)
        newline = np.broadcast_to(self._newline, (len(rows), 1, c.out_hidden))
        return np.concatenate((rows, newline), axis=1).reshape(-1, c.out_hidden)
