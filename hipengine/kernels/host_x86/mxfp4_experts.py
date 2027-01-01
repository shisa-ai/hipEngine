"""MXFP4 experts on the CPU, bit for bit what the small-row GPU kernels compute."""

from __future__ import annotations

import ctypes
import os
from functools import cache
from pathlib import Path

import numpy as np

from hipengine.core.build import build_hip

_V, _I, _I64, _U = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_uint32
_SIGNATURES = {
    "mail_bytes": (_I64, (_I, _I)),
    "flip": (_I, (_V, _I64, _I, _I, _I, _I)),
    "create": (_V, (_I, _I, _I, _I, _V)),
    "destroy": (None, (_V,)),
    "submit": (None, (_V,) * 6 + (_U, _I)),
    "submit_pairs": (None, (_V,) * 12 + (_U, _I)),
    "compute": (None, (_V,) * 9 + (_I,)),
    "stats": (None, (_V, _V)),
}


@cache
def host_supports_experts() -> bool:
    """Whether this host has AVX2, FMA and F16C."""
    try:
        with open("/proc/cpuinfo") as lines:
            flags = next((line.split(":", 1)[1].split() for line in lines if line.startswith("flags")), [])
    except OSError:
        return False
    return {"avx2", "fma", "f16c"} <= set(flags)


def supports_experts(latent: int, hidden: int, top_k: int) -> bool:
    return not (latent % 128 or hidden % 256) and latent <= 4096 and top_k <= 16 and host_supports_experts()


@cache
def physical_cores() -> int:
    """Cores this process may use, counting both threads of a core once."""
    cores = set()
    for cpu in os.sched_getaffinity(0):
        try:
            cores.add(Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text())
        except OSError:
            cores.add(cpu)
    return max(1, len(cores))


@cache
def _library() -> ctypes.CDLL:
    library = build_hip(
        sources=[Path(__file__).with_suffix(".cpp")],
        family="host_mxfp4_experts",
        # The sums must keep the GPU kernels' order and rounding.
        extra_flags=("-std=c++20", "-O3", "-mavx2", "-mfma", "-mf16c", "-ffp-contract=off", "-pthread"),
    )
    for name, (result, arguments) in _SIGNATURES.items():
        function = getattr(library, f"hipengine_host_experts_{name}")
        function.restype, function.argtypes = result, arguments
    return library


# Tokens one mailbox holds.
MAIL_TOKENS = 8


def mail_bytes(latent: int, top_k: int) -> int:
    return int(_library().hipengine_host_experts_mail_bytes(latent, top_k))


def flip_down(pointer: int, experts: int, latent: int, hidden: int, *, pack: bool) -> None:
    """Put a strip-major bank of second matrices into the column layout in place, or back."""
    if _library().hipengine_host_experts_flip(pointer, experts, latent, hidden, pack, physical_cores()):
        raise ValueError(f"cannot repack {experts} experts of {hidden} x {latent}")


class HostExperts:
    """Threads that answer a GPU pass's requests for experts it does not hold."""

    def __init__(self, *, latent: int, hidden: int, top_k: int, activation: np.ndarray, threads: int = 0) -> None:
        if not host_supports_experts():
            raise RuntimeError("experts on the CPU need AVX2, FMA and F16C")
        table = np.ascontiguousarray(activation, np.uint16)
        if table.size != 65536:
            raise ValueError("the activation table needs an entry for every BF16 value")
        self.threads = threads or physical_cores()
        self._handle = _library().hipengine_host_experts_create(
            latent, hidden, top_k, self.threads, table.ctypes.data)
        if not self._handle:
            raise ValueError(f"no CPU kernel for experts of {latent} x {hidden} with {top_k} per token")

    def submit(self, mail: int, bank: tuple[int, ...], sequence: int, tokens: int) -> None:
        """Answer ``mail`` once the GPU has written ``sequence`` into it. ``bank`` holds host pointers."""
        _library().hipengine_host_experts_submit(self._handle, mail, *bank, sequence, tokens)

    def submit_pairs(self, mail: int, bank: tuple[int, ...], expert, start, token, weight, latent: int, sums: int,
                     sequence: int) -> None:
        """Compute pairs grouped by expert into ``sums``, one row each, then set the mail's second word.

        ``start`` has one entry more than ``expert``. The arrays must live until the answer.
        """
        _library().hipengine_host_experts_submit_pairs(
            self._handle, mail, *bank, expert.ctypes.data, start.ctypes.data, token.ctypes.data, weight.ctypes.data,
            latent, sums, sequence, len(expert))

    def compute(self, bank, experts, weights, latent, tokens: int, out: np.ndarray) -> None:
        _library().hipengine_host_experts_compute(
            self._handle, *bank, experts.ctypes.data, weights.ctypes.data, latent.ctypes.data, out.ctypes.data, tokens)

    def stats(self) -> dict[str, float]:
        out = (ctypes.c_double * 4)()
        _library().hipengine_host_experts_stats(self._handle, out)
        return dict(zip(("experts", "busy_us", "requests", "failures"), out, strict=True))

    def close(self) -> None:
        handle, self._handle = self._handle, None
        if handle:
            _library().hipengine_host_experts_destroy(handle)
