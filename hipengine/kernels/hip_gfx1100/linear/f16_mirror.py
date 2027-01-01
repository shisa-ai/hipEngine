"""A producer-declared F16 image of an FP32 activation buffer.

A kernel that writes an FP32 activation can write its F16 rounding next to
it for free. Declaring the pair here lets the F16-operand GEMM launchers read
the image instead of converting the FP32 buffer again. The image must hold
exactly ``half(value)`` for every FP32 value, so a launcher that uses it
feeds its kernel the bytes its own conversion would have produced.

The declaration is context-local and single-slot: a new declaration replaces
the previous one, and the producer's owner invalidates it before the FP32
buffer or the image can be rewritten.

The rows of an image may be padded. Rows of 2,048 or 4,096 halves start at
multiples of 4 KiB, so a tile that reads one column range of many rows finds
all of them in a few sets of the caches, and reads them from memory again and
again. ``ROW_PAD`` more halves per row spread them: the same product of 3,212
rows from 4,096 values to 2,048 took 1.5 ms instead of 4.9 on gfx1151
(2027-01-01). ``lookup_f16_mirror`` finds only an image without padding,
``lookup_f16_rows`` both kinds.
"""

from __future__ import annotations

import contextvars

ROW_PAD = 64

_mirror: contextvars.ContextVar[tuple[int, int, int, int, int] | None] = contextvars.ContextVar(
    "hipengine_f16_activation_mirror", default=None
)


def declare_f16_mirror(source_ptr: int, count: int, f16_ptr: int, *, width: int = 0, stride: int = 0) -> None:
    """Declare ``f16_ptr`` as the F16 image of ``source_ptr[0:count]``.

    With ``stride`` the image has rows of ``width`` values that start ``stride`` halves apart.
    """

    if source_ptr <= 0 or f16_ptr <= 0 or count <= 0:
        raise ValueError("F16 mirror needs positive pointers and count")
    if stride and (width <= 0 or count % width or stride < width):
        raise ValueError("padded rows need their width and a stride that holds it")
    _mirror.set((int(source_ptr), int(count), int(f16_ptr), int(width), int(stride)))


def invalidate_f16_mirror() -> None:
    _mirror.set(None)


def lookup_f16_mirror(source_ptr: int, count: int) -> int:
    """Return the pointer of an image without padding for exactly this buffer and extent, else 0."""

    mirror = _mirror.get()
    if mirror is None or mirror[:2] != (int(source_ptr), int(count)) or mirror[4] not in (0, mirror[3]):
        return 0
    return mirror[2]


def lookup_f16_rows(source_ptr: int, rows: int, width: int) -> tuple[int, int]:
    """The image of ``rows`` rows of ``width`` values and the halves from one row to the next, or two zeros."""

    mirror = _mirror.get()
    if mirror is None or mirror[:2] != (int(source_ptr), int(rows) * int(width)) or (
            mirror[4] and mirror[3] != int(width)):
        return 0, 0
    return mirror[2], mirror[4] or int(width)


__all__ = ["ROW_PAD", "declare_f16_mirror", "invalidate_f16_mirror", "lookup_f16_mirror", "lookup_f16_rows"]
