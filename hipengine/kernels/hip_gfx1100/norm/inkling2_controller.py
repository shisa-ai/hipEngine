"""Raw-pointer launchers for Inkling 2 loop-controller input, blend and normalization."""

import ctypes
from functools import lru_cache
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.hip import HIP_SUCCESS, HipError, capture_stream
from hipengine.kernels.registry import KernelKey, register


@lru_cache(maxsize=2)
def _build(target_arch):
    return build_hip(sources=[Path(__file__).with_suffix(".hip")], family="inkling2_controller",
                     profile="decode", target_arch=target_arch, output_name="inkling2_controller.so")


@lru_cache(maxsize=2)
def _direct_symbol(blend, target_arch):
    lib = _build(target_arch)
    launch = (lib.hipengine_inkling2_controller_blend_norm_direct if blend
              else lib.hipengine_inkling2_controller_input_direct)
    pointers = 12 if blend else 7
    launch.argtypes = [ctypes.c_void_p] * pointers + [ctypes.c_int] * 3 + [ctypes.c_float, ctypes.c_void_p]
    launch.restype = ctypes.c_int
    return launch


def _triples(values):
    values = [int(value) for value in values]
    return values + [0] * (3 - len(values))


@lru_cache(maxsize=2)
def _project_symbol(target_arch):
    launch = _build(target_arch).hipengine_inkling2_controller_project_direct
    launch.argtypes = [ctypes.c_void_p] * 18 + [ctypes.c_int] * 4 + [ctypes.c_float, ctypes.c_void_p]
    launch.restype = ctypes.c_int
    return launch


def launch_controller_project(inputs, messages, downs, forgets, gains, gate, forget, gain, count, width, rank, eps, *,
                              rows=1, stream=None, target_arch=None):
    """The norms and the down, forget and gain products for up to three controllers, in two launches.

    Several rows share the weight reads, and each has the bits that it has alone.
    `inputs` and `messages` hold the rows of each controller; `downs`, `forgets` and `gains` its weight
    pointers (rank by 2*width, then width by rank, twice). `gate` takes `count * rows * rank` values, `forget`
    and `gain` `count * rows * width` each, a controller's rows at a time, where the separate projections write
    them. The first launch forms every gate value from the rows themselves; the second reads them for
    the forget and gain values. The unfused chain is `input_direct`, the three projections, then
    `blend_norm_direct`, which this launch leaves to its caller.
    """
    inputs, messages, downs, forgets, gains = (list(part) for part in (inputs, messages, downs, forgets, gains))
    if not 0 < count <= 3 or len(inputs) != count or rows < 1:
        raise ValueError("Inkling 2 controller projection takes rows of at most three controllers")
    if any(len(part) != count for part in (messages, downs, forgets, gains)):
        raise ValueError("Inkling 2 controller projection needs one pointer per controller for every argument")
    status = _project_symbol(target_arch)(*_triples(inputs), *_triples(messages), *_triples(downs),
                                          *_triples(forgets), *_triples(gains), gate, forget, gain, rows, count, width,
                                          rank, eps, capture_stream() if stream is None else stream)
    if status != HIP_SUCCESS:
        raise HipError(status, "Inkling 2 controller projection failed")


def launch_controller_input_direct(inputs, messages, out, rows, width, count, eps, *, stream=None,
                                   target_arch=None):
    """launch_controller_input over input and message rows that stay where they are (one pointer each)."""
    status = _direct_symbol(False, target_arch)(*_triples(inputs), *_triples(messages), out, rows, width, count, eps,
                                                capture_stream() if stream is None else stream)
    if status != HIP_SUCCESS:
        raise HipError(status, "Inkling 2 controller input failed")


def launch_controller_blend_norm_direct(inputs, messages, forget, gain, weights, out, rows, width, count, eps, *,
                                        stream=None, target_arch=None):
    """launch_controller_blend_norm over in-place input, message and weight rows."""
    status = _direct_symbol(True, target_arch)(
        *_triples(inputs), *_triples(messages), forget, gain, *_triples(weights), out, rows, width, count, eps,
        capture_stream() if stream is None else stream)
    if status != HIP_SUCCESS:
        raise HipError(status, "Inkling 2 controller blend failed")


@lru_cache(maxsize=2)
def _symbol(blend, target_arch):
    lib = _build(target_arch)
    launch = (lib.hipengine_inkling2_controller_blend_norm if blend
              else lib.hipengine_inkling2_controller_input)
    pointers = 6 if blend else 3
    launch.argtypes = [ctypes.c_void_p] * pointers + [ctypes.c_int] * 3 + [ctypes.c_float, ctypes.c_void_p]
    launch.restype = ctypes.c_int
    return launch


def launch_controller_input(x, message, out, rows, width, count, eps, *, stream=None, target_arch=None):
    status = _symbol(False, target_arch)(x, message, out, rows, width, count, eps,
                                         capture_stream() if stream is None else stream)
    if status != HIP_SUCCESS:
        raise HipError(status, "Inkling 2 controller input failed")


def launch_controller_blend_norm(x, message, forget, gain, weight, out, rows, width, count, eps, *,
                                 stream=None, target_arch=None):
    status = _symbol(True, target_arch)(x, message, forget, gain, weight, out, rows, width, count, eps,
                                        capture_stream() if stream is None else stream)
    if status != HIP_SUCCESS:
        raise HipError(status, "Inkling 2 controller blend failed")


def blend_controller_norm(x, message, forget, gain, weight, *, eps=1e-6):
    """Strict control: the host blend and normalization the reference session evaluates."""
    from hipengine.runtime.inkling2_mini_reference import _blend_controller, _rms

    return _rms(_blend_controller(x, message, forget, gain), eps) * weight


for _backend in ("hip_gfx1100", "hip_gfx1151"):
    register(KernelKey(_backend, "inkling2_controller", "inkling2_mixed", "host_blend_norm"),
             blend_controller_norm)
    register(KernelKey(_backend, "inkling2_controller", "inkling2_mixed", "input"), launch_controller_input)
    register(KernelKey(_backend, "inkling2_controller", "inkling2_mixed", "blend_norm"),
             launch_controller_blend_norm)
    register(KernelKey(_backend, "inkling2_controller", "inkling2_mixed", "input_direct"),
             launch_controller_input_direct)
    register(KernelKey(_backend, "inkling2_controller", "inkling2_mixed", "blend_norm_direct"),
             launch_controller_blend_norm_direct)
    register(KernelKey(_backend, "inkling2_controller", "inkling2_mixed", "project_direct"),
             launch_controller_project)
