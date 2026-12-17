"""Raw-pointer launchers for Inkling 2 attention input preparation."""

import ctypes
from functools import lru_cache
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.hip import HIP_SUCCESS, HipError, capture_stream
from hipengine.kernels.registry import KernelKey, register


@lru_cache(maxsize=2)
def _library(target_arch):
    return build_hip(sources=[Path(__file__).with_suffix(".hip")], family="inkling2_attention_prepare",
                     profile="decode", target_arch=target_arch, output_name="inkling2_attention_prepare.so")


@lru_cache(maxsize=2)
def _build(clip, target_arch):
    lib = _library(target_arch)
    launch = lib.hipengine_inkling2_attention_prepare_clip if clip else lib.hipengine_inkling2_attention_prepare_rms
    launch.argtypes = ([ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_float] * 2 + [ctypes.c_double]
                       + [ctypes.c_int] * 2 + [ctypes.c_void_p]) if clip else (
                           [ctypes.c_void_p] * 2 + [ctypes.c_int] * 3 + [ctypes.c_float, ctypes.c_void_p])
    launch.restype = ctypes.c_int
    return launch


def launch_prepare_clip(x, out, scale, rows, dim, heads, threshold, *, alpha=0.0, floor=1, first=0, logscale=False,
                        stream=None, target_arch=None):
    """out = clip(x * scale, threshold), times 1 + alpha * log(max(1, position / floor)) per row."""
    status = _build(True, target_arch)(x, out, scale, rows, dim, heads, threshold, alpha, floor, first,
                                       1 if logscale else 0,
                                       capture_stream() if stream is None else stream)
    if status != HIP_SUCCESS:
        raise HipError(status, "Inkling 2 attention clip failed")


def launch_prepare_rms(x, out, rows, dim, heads, eps, *, stream=None, target_arch=None):
    """out = x / sqrt(mean(x * x) + eps), per head."""
    status = _build(False, target_arch)(x, out, rows, dim, heads, eps,
                                        capture_stream() if stream is None else stream)
    if status != HIP_SUCCESS:
        raise HipError(status, "Inkling 2 attention normalization failed")


def clip_rows(x, scale, threshold):
    """Strict control: the host clip the reference session evaluates."""
    from hipengine.runtime.inkling2_mini_reference import _clip

    return _clip(x if scale is None else x * scale, threshold)


@lru_cache(maxsize=2)
def _group_symbol(target_arch):
    launch = _library(target_arch).hipengine_inkling2_attention_prepare_group
    # query (x, out, scale, heads, threshold, alpha, floor, first), key (x, out, heads, threshold),
    # value (x, out, heads, eps), relative (x, out, scale, heads, threshold, width), dim, rows, stream
    launch.argtypes = ([ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_double,
                       ctypes.c_int] + [ctypes.c_void_p] * 2 + [ctypes.c_int, ctypes.c_float]
                       + [ctypes.c_void_p] * 2 + [ctypes.c_int, ctypes.c_float] + [ctypes.c_void_p] * 3
                       + [ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                          ctypes.c_void_p])
    launch.restype = ctypes.c_int
    return launch


def launch_prepare_group(query, query_out, query_scale, query_heads, query_threshold, *, alpha, floor, first,
                         key, key_out, key_heads, key_threshold, value, value_out, value_heads, eps,
                         relative, relative_out, relative_scale, relative_heads, relative_threshold,
                         relative_width, dim, rows, logscale, stream=None, target_arch=None):
    """Query clip, key clip, value normalization and relative clip of attention rows in one launch.

    `logscale` applies the position scale to the query and relative clips, as the separate clips do.
    """
    status = _group_symbol(target_arch)(
        query, query_out, query_scale, query_heads, query_threshold, alpha, floor, first,
        key, key_out, key_heads, key_threshold, value, value_out, value_heads, eps,
        relative, relative_out, relative_scale, relative_heads, relative_threshold, relative_width, dim, rows,
        1 if logscale else 0, capture_stream() if stream is None else stream)
    if status != HIP_SUCCESS:
        raise HipError(status, "Inkling 2 attention preparation group failed")


@lru_cache(maxsize=2)
def _decode_symbol(target_arch):
    launch = _library(target_arch).hipengine_inkling2_attention_prepare_decode_kv
    p, i, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    launch.argtypes = ([p] * 3 + [i, f, f, ctypes.c_double, i] + [p] * 4 + [i, f] + [p] * 3
                       + [f, i, i, i] + [p] * 6 + [i, f] + [p] * 5 + [i] + [p] * 3 + [i, i] + [p])
    launch.restype = ctypes.c_int
    return launch


def launch_prepare_decode_kv(keys, values, spans, *, query, query_out, query_scale, heads, threshold,
                             alpha, floor, first, key, value, kv_heads, eps, relative, relative_out,
                             relative_scale, relative_threshold, relative_width, dim, logscale, histories,
                             fixed, deltas, taps, scale, sink=None, stream=None, target_arch=None):
    """Prepare one committed row and write K/V through its live span before decode scoring.

    When the idle key/value head groups exist, `sink` carries (x, weight, out, m, k) for the
    small_rows sink projection so those blocks compute it alongside the preparation work.
    """
    from hipengine.kernels.hip_gfx1100.attention.inkling2_target_attention import _span_pointers

    kh, vh = histories
    kt, vt = fixed
    kd, vd = deltas
    sink_x, sink_w, sink_out, sink_m, sink_k = (0, 0, 0, 0, 0) if sink is None else sink
    status = _decode_symbol(target_arch)(
        query, query_out, query_scale, heads, threshold, alpha, floor, first, key, keys, value, values,
        kv_heads, eps, relative, relative_out, relative_scale, relative_threshold, relative_width, dim,
        int(logscale), kh, vh, kt, vt, kd, vd, taps, scale, *_span_pointers(spans), spans.max_live_count,
        sink_x, sink_w, sink_out, sink_m, sink_k,
        capture_stream() if stream is None else stream)
    if status != HIP_SUCCESS:
        raise HipError(status, 'Inkling 2 decode preparation and KV update failed')


for _backend in ("hip_gfx1100", "hip_gfx1151"):
    register(KernelKey(_backend, 'inkling2_attention_prepare', 'inkling2_mixed', 'decode_kv'), launch_prepare_decode_kv)
    if _backend == 'hip_gfx1151':
        register(KernelKey(_backend, 'inkling2_attention_prepare', 'inkling2_mixed', 'decode_kv_sink'),
                 launch_prepare_decode_kv)
    register(KernelKey(_backend, "inkling2_attention_prepare", "inkling2_mixed", "host_clip"), clip_rows)
    register(KernelKey(_backend, "inkling2_attention_prepare", "inkling2_mixed", "group"), launch_prepare_group)
    register(KernelKey(_backend, "inkling2_attention_prepare", "inkling2_mixed", "clip"), launch_prepare_clip)
    register(KernelKey(_backend, "inkling2_attention_prepare", "inkling2_mixed", "rms"), launch_prepare_rms)
