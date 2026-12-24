"""NumPy forward of the Hy4.1 Flash vision tower. ``dtype`` selects FP32 or a float64 reference."""
from __future__ import annotations

import math

import numpy as np

from hipengine.loading.hy4_vision import Hy4Image, Hy4Vision, position_rows

_erf = np.frompyfunc(math.erf, 1, 1)


def gelu(x):
    """Exact GELU."""
    # erf is tabulated: its slope is at most 1.13, so linear interpolation at 2^-10 is within 3e-7.
    grid = np.arange(-6 * 1024, 6 * 1024 + 1) / 1024
    if x.dtype == np.float64 and x.size < 1 << 20:
        return .5 * x * (1 + _erf(x / math.sqrt(2)).astype(np.float64))
    return (.5 * x * (1 + np.interp(x / math.sqrt(2), grid, _erf(grid).astype(np.float64)))).astype(x.dtype)


def attention(q, k, v, heads, *, block=256):
    """Bidirectional attention of token-major [tokens, hidden] projections."""
    n, hidden = q.shape
    dim = hidden // heads
    q, k, v = (x.reshape(n, heads, dim).transpose(1, 0, 2) for x in (q, k, v))
    out = np.empty_like(q)
    for lo in range(0, n, block):
        s = q[:, lo:lo + block] @ k.transpose(0, 2, 1) * q.dtype.type(dim ** -.5)
        s = np.exp(s - s.max(axis=-1, keepdims=True))
        out[:, lo:lo + block] = s / s.sum(axis=-1, keepdims=True) @ v
    return out.transpose(1, 0, 2).reshape(n, hidden)


def layer_norm(x, weight, bias, eps):
    x = x - x.mean(axis=-1, keepdims=True)
    return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + x.dtype.type(eps)) * weight + bias


def merge_patches(x, grid, merge):
    """[tokens, hidden] raster rows to [blocks, hidden * merge^2] in convolution order."""
    h, w = grid[0] // merge, grid[1] // merge
    x = x.reshape(h, merge, w, merge, -1).transpose(0, 2, 4, 1, 3)
    return x.reshape(h * w, -1)


def forward(tower: Hy4Vision, image: Hy4Image, *, dtype=np.float32, layers=None) -> np.ndarray:
    c = tower.config

    def w(name):
        return tower.read(name).astype(dtype)

    def linear(x, name):
        weight = w(name + ".weight")
        return x @ weight.reshape(len(weight), -1).T + w(name + ".bias")

    x = linear(image.patches.astype(dtype), "patch") + position_rows(tower.read("position"), image.grid, c.edge)
    for i in range(c.layers if layers is None else layers):
        y = layer_norm(x, w(f"{i}.ln1.weight"), w(f"{i}.ln1.bias"), c.eps)
        x = x + linear(attention(*(linear(y, f"{i}.{p}") for p in "qkv"), c.heads), f"{i}.o")
        y = layer_norm(x, w(f"{i}.ln2.weight"), w(f"{i}.ln2.bias"), c.eps)
        x = x + linear(gelu(linear(y, f"{i}.up")), f"{i}.down")
    x = x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + dtype(c.eps)) * w("merge.norm")
    x = linear(gelu(linear(merge_patches(x, image.grid, c.merge), "merge.0")), "merge.2")
    rows = x.reshape(image.grid[0] // c.merge, -1, c.out_hidden)
    newline = np.broadcast_to(w("newline"), (len(rows), 1, c.out_hidden))
    return np.concatenate((rows, newline), axis=1).reshape(-1, c.out_hidden)
