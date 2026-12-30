"""Expert projections of 2 to 16 rows that read each expert once, over raw GGUF weights.

Rows arrive and leave as BF16, sorted by expert, as with the routed F16 kernels. Every row gets
the bits that the one-row kernels give it. See ``qwen4_exp_shared_experts.hip``.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

from hipengine.core.build import BuildArtifact, ProfileName, build_hip
from hipengine.core.hip import HIP_SUCCESS, HipError, HipRuntime, get_hip_runtime
from hipengine.kernels.hip_gfx1100.quant.gguf_screened_head import k_wave_flag
from hipengine.kernels.registry import KernelKey, register

_SOURCE = Path(__file__).with_name("qwen4_exp_shared_experts.hip")
SHARED_EXPERTS_VARIANT = "shared_experts_k2048_n512_e256_top8"
SHARED_EXPERTS_ROWS = range(2, 17)
TOP_K = 8


def build_qwen4_exp_shared_experts(
    *,
    cache_root: str | Path | None = None,
    compiler_version: str | None = None,
    profile: ProfileName = "decode",
    dry_run: bool = False,
    load: bool = True,
    require_cached: bool = False,
) -> ctypes.CDLL | BuildArtifact:
    return build_hip(
        sources=[_SOURCE], family="qwen4_exp_shared_experts", profile=profile, cache_root=cache_root,
        compiler_version=compiler_version, output_name="qwen4_exp_shared_experts.so",
        dry_run=dry_run, load=load, require_cached=require_cached, extra_flags=[k_wave_flag()],
    )


def _launch(name: str, pointers: tuple, numbers: tuple, stream: int, library, runtime: HipRuntime | None) -> None:
    if not all(pointers):
        raise ValueError(f"{name} needs non-null pointers")
    fn = getattr(library or build_qwen4_exp_shared_experts(load=True), "hipengine_qwen4_exp_" + name)
    fn.argtypes = [ctypes.c_void_p] * len(pointers) + [ctypes.c_int64] * len(numbers) + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    error = fn(*pointers, *numbers, stream)
    if error != HIP_SUCCESS:
        raise HipError(error, f"{name}: {(runtime or get_hip_runtime()).error_string(error)}")


def shared_experts_map(
    selected_ptr: int, weights_ptr: int, bounds_ptr: int, lanes_ptr: int, ids_ptr: int,
    sorted_weights_ptr: int, experts_ptr: int, count_ptr: int, lanes: int, *,
    stream: int = 0, library: ctypes.CDLL | None = None, runtime: HipRuntime | None = None,
) -> None:
    """Sort up to 128 routed lanes by expert and list the experts in use."""

    if not 1 <= lanes <= SHARED_EXPERTS_ROWS[-1] * TOP_K:
        raise ValueError("the map holds 1 to 128 lanes")
    _launch("shared_experts_map", (selected_ptr, weights_ptr, bounds_ptr, lanes_ptr, ids_ptr,
                                   sorted_weights_ptr, experts_ptr, count_ptr), (lanes,), stream, library, runtime)


def _gate_up(bits: int):
    def gate_up(
        x_ptr: int, bounds_ptr: int, lanes_ptr: int, experts_ptr: int, count_ptr: int,
        gate_ptr: int, up_ptr: int, out_ptr: int, *, groups: int, stream: int = 0,
        library: ctypes.CDLL | None = None, runtime: HipRuntime | None = None,
    ) -> None:
        """out[r] = silu(gate[e] x) * (up[e] x) for the lanes r of every expert e in use.

        ``x`` holds one row per token. Each of ``groups`` workgroups per column takes every
        ``groups``-th expert of the list, so any number computes all of them.
        """

        _launch("shared_gate_up", (x_ptr, bounds_ptr, lanes_ptr, experts_ptr, count_ptr, gate_ptr, up_ptr, out_ptr),
                (bits, groups), stream, library, runtime)

    return gate_up


def _down(bits: int):
    def down(
        x_ptr: int, bounds_ptr: int, experts_ptr: int, count_ptr: int, weights_ptr: int, out_ptr: int, *,
        groups: int, columns: int = 2, stream: int = 0,
        library: ctypes.CDLL | None = None, runtime: HipRuntime | None = None,
    ) -> None:
        """out[r] = down[e] x[r] for the lanes r of every expert e in use, ``columns`` outputs per wave."""

        _launch("shared_down", (x_ptr, bounds_ptr, experts_ptr, count_ptr, weights_ptr, out_ptr),
                (bits, columns, groups), stream, library, runtime)

    return down


qwen4_exp_q4_k_shared_gate_up = _gate_up(4)
qwen4_exp_q5_k_shared_gate_up = _gate_up(5)
qwen4_exp_q5_k_shared_down = _down(5)
qwen4_exp_q6_k_shared_down = _down(6)


def shared_experts_groups(rows: int) -> int:
    """Workgroups per column: more of them make the experts of a wide step wait for each other (gfx1151)."""

    return 16 if rows <= 4 else 24


def register_qwen4_exp_shared_experts_kernels(*, replace: bool = False) -> None:
    for layer, quant, fn in (
        ("moe_group_compact", "generic", shared_experts_map),
        ("moe_linear_pair", "gguf_q4_k", qwen4_exp_q4_k_shared_gate_up),
        ("moe_linear_pair", "gguf_q5_k", qwen4_exp_q5_k_shared_gate_up),
        ("moe_linear", "gguf_q5_k", qwen4_exp_q5_k_shared_down),
        ("moe_linear", "gguf_q6_k", qwen4_exp_q6_k_shared_down),
    ):
        register(KernelKey("hip_gfx1100", layer, quant, SHARED_EXPERTS_VARIANT), fn, replace=replace)


register_qwen4_exp_shared_experts_kernels()

__all__ = [
    "SHARED_EXPERTS_ROWS",
    "SHARED_EXPERTS_VARIANT",
    "build_qwen4_exp_shared_experts",
    "qwen4_exp_q4_k_shared_gate_up",
    "qwen4_exp_q5_k_shared_down",
    "qwen4_exp_q5_k_shared_gate_up",
    "qwen4_exp_q6_k_shared_down",
    "register_qwen4_exp_shared_experts_kernels",
    "shared_experts_groups",
    "shared_experts_map",
]
