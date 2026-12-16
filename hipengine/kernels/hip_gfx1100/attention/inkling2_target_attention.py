"""gfx1100 Inkling 2 target attention over explicit FP32 KV spans."""

import ctypes
from functools import lru_cache
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.dtype import DType
from hipengine.core.hip import HIP_SUCCESS, HipError, capture_stream
from hipengine.kernels.registry import KernelKey, register
from hipengine.kvcache.spans import KVLiveSpans


@lru_cache(maxsize=2)
def _library(target_arch):
    return build_hip(sources=[Path(__file__).with_suffix(".hip")], family="inkling2_target_attention",
                     profile="decode", target_arch=target_arch, output_name="inkling2_target_attention.so")


@lru_cache(maxsize=4)
def _build(symbol, target_arch):
    fn = getattr(_library(target_arch), symbol)
    fn.argtypes = [ctypes.c_void_p] * 12 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


@lru_cache(maxsize=2)
def _build_cache_write(target_arch):
    fn = _library(target_arch).hipengine_inkling2_target_cache_write
    fn.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


def _span_pointers(spans: KVLiveSpans):
    t = (spans.base_offsets, spans.live_counts, spans.token_positions, spans.evict_mask, spans.row_positions)
    if spans.storage_dtype != DType.FP32 or spans.spans_mode != "uniform" or any(x is None for x in t):
        raise ValueError("Inkling 2 target attention requires explicit uniform FP32 KV spans")
    dtypes = (DType.INT32, DType.INT32, DType.INT32, DType.BOOL, DType.INT32)
    sizes = (spans.max_live_count, 1, spans.max_live_count, spans.max_live_count, 1)
    if any(x.dtype != dtype or x.numel < n or not x.ptr or x.device.kind != "hip"
           for x, dtype, n in zip(t, dtypes, sizes)):
        raise ValueError("invalid gfx1100 Inkling 2 KV span layout")
    return tuple(x.ptr for x in t)


def _launch_attention(symbol, q, keys, values, bias, sink, out, spans: KVLiveSpans, nq, nk, dim, extent,
                      *, gain=0, stream=None, target_arch=None):
    status = _build(symbol, target_arch)(q, keys, values, bias, sink, out, *_span_pointers(spans), gain, nq, nk,
                                         dim, extent,
                                         capture_stream() if stream is None else stream)
    if status != HIP_SUCCESS:
        raise HipError(status, "Inkling 2 target attention failed")


def launch_target_attention(*args, gain=0, stream=None, target_arch=None):
    _launch_attention("hipengine_inkling2_target_attention", *args, gain=gain, stream=stream, target_arch=target_arch)


def launch_tiled_attention(*args, gain=0, stream=None, target_arch=None):
    _launch_attention("hipengine_inkling2_target_attention_tiled", *args, gain=gain, stream=stream,
                      target_arch=target_arch)


@lru_cache(maxsize=2)
def _split_library(target_arch):
    path = Path(__file__).with_name("inkling2_split_attention.hip")
    return build_hip(sources=[path], family="inkling2_split_attention", profile="decode",
                     target_arch=target_arch, output_name="inkling2_split_attention.so")


@lru_cache(maxsize=2)
def _build_split(target_arch):
    fn = _split_library(target_arch).hipengine_inkling2_split_attention
    fn.argtypes = [ctypes.c_void_p] * 13 + [ctypes.c_int] * 5
    fn.restype = ctypes.c_int
    return fn


def launch_split_attention(q, keys, values, bias, sink, out, spans, nq, nk, dim, extent, scores, live, *, gain=0,
                           target_arch=None):
    if not scores or not 0 < live <= spans.max_live_count:
        raise ValueError("invalid Inkling 2 split attention score scratch or live span count")
    status = _build_split(target_arch)(q, keys, values, bias, sink, out, *_span_pointers(spans),
                            scores, gain, nq, nk, dim, extent, live)
    if status != HIP_SUCCESS:
        raise HipError(status, "Inkling 2 split attention launch failed")


def launch_split_chunked_attention(q, keys, values, bias, sink, out, spans, nq, nk, dim, extent, scores, live,
                                   *, partial, gain=0, target_arch=None):
    if not scores or not partial or not 0 < live <= spans.max_live_count:
        raise ValueError("invalid Inkling 2 chunked attention scratch or live span count")
    status = _build_split_chunked(target_arch)(q, keys, values, bias, sink, out, *_span_pointers(spans),
                                                scores, gain, partial, nq, nk, dim, extent, live)
    if status != HIP_SUCCESS:
        raise HipError(status, "Inkling 2 chunked attention launch failed")


@lru_cache(maxsize=2)
def _build_split_chunked(target_arch):
    fn = _split_library(target_arch).hipengine_inkling2_split_chunked_attention
    fn.argtypes = [ctypes.c_void_p] * 14 + [ctypes.c_int] * 5
    fn.restype = ctypes.c_int
    return fn


def launch_cache_write(key, value, keys, values, spans: KVLiveSpans, width, *, stream=None, target_arch=None):
    status = _build_cache_write(target_arch)(key, value, keys, values, *_span_pointers(spans), spans.max_live_count,
                                             width, capture_stream() if stream is None else stream)
    if status != HIP_SUCCESS:
        raise HipError(status, "Inkling 2 target KV write failed")


@lru_cache(maxsize=8)
def _build_block(target_arch, *, sigmoid=False, table=False):
    lib = _library(target_arch)
    fn = (lib.hipengine_inkling2_target_attention_block_table_sigmoid if table else
          lib.hipengine_inkling2_target_attention_block_sigmoid if sigmoid else
          lib.hipengine_inkling2_target_attention_block)
    fn.argtypes = ([ctypes.c_void_p] * (15 if table else 14) + [ctypes.c_int] * (7 if table else 6)
                   + [ctypes.c_void_p])
    fn.restype = ctypes.c_int
    return fn


def _launch_attention_block(fn, q, k, v, bias, sink, out, spans, nq, nk, dim, extent, block_k, block_v, rows, gain,
                            table=None, rel_width=0, stream=None):
    pointers = (q, k, v, bias, sink, out, *_span_pointers(spans), block_k, block_v, gain)
    shape = (nq, nk, dim, extent, rows, spans.max_live_count)
    resolved = capture_stream() if stream is None else stream
    status = (fn(*pointers, table, *shape, rel_width, resolved) if table is not None
              else fn(*pointers, *shape, resolved))
    if status != HIP_SUCCESS:
        raise HipError(status, "Inkling 2 block attention launch failed")


def launch_attention_block(*args, gain=0, stream=None, target_arch=None):
    _launch_attention_block(_build_block(target_arch), *args, gain, stream=stream)


def launch_attention_block_sigmoid(*args, gain=0, stream=None, target_arch=None):
    _launch_attention_block(_build_block(target_arch, sigmoid=True), *args, gain, stream=stream)


def launch_attention_block_table_sigmoid(q, k, v, rel, sink, out, spans, nq, nk, dim, extent, block_k, block_v, rows,
                                         *, gain, table, rel_width, stream=None, target_arch=None):
    """Block attention whose relative bias is evaluated from score rows and a lag table."""
    _launch_attention_block(_build_block(target_arch, table=True), q, k, v, rel, sink, out, spans, nq, nk, dim,
                            extent, block_k, block_v, rows, gain, table, rel_width, stream=stream)


@lru_cache(maxsize=2)
def _build_block_waves(target_arch):
    fn = _library(target_arch).hipengine_inkling2_target_attention_block_waves
    fn.argtypes = [ctypes.c_void_p] * 15 + [ctypes.c_int] * 8 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


def waves_serve(nq, nk, dim, rel_width):
    """Whether the block kernel of one 32-lane group per (row, KV head) takes this shape."""
    groups = nq // nk if nk > 0 and nq > 0 and nq % nk == 0 else 0
    return dim == 128 and 1 <= groups <= 4 and 0 < rel_width <= 32 and rel_width % 4 == 0


def launch_attention_block_table_waves(q, k, v, rel, sink, out, spans, nq, nk, dim, extent, block_k, block_v, rows,
                                       *, gain, table, rel_width, stream=None, target_arch=None, wmma=False):
    """Block attention with one 32-lane group per (row, KV head), as `launch_attention_block_table_sigmoid`.

    Same inputs and results up to rounding for 128-wide heads with up to four query heads per KV
    head, a relative width that is a multiple of four up to 32, and 16-byte-aligned inputs.
    Other layouts take the tiled kernel.
    """
    if (not waves_serve(nq, nk, dim, rel_width)
            or any(ptr % 16 for ptr in (q, k, v, rel, block_k, block_v, table) if ptr)):
        return launch_attention_block_table_sigmoid(q, k, v, rel, sink, out, spans, nq, nk, dim, extent, block_k,
                                                    block_v, rows, gain=gain, table=table, rel_width=rel_width,
                                                    stream=stream, target_arch=target_arch)
    pointers = (q, k, v, rel, sink, out, *_span_pointers(spans), block_k, block_v, gain)
    shape = (nq, nk, dim, extent, rows, spans.max_live_count)
    status = _build_block_waves(target_arch)(*pointers, table, *shape, rel_width, int(wmma),
                                             capture_stream() if stream is None else stream)
    if status != HIP_SUCCESS:
        raise HipError(status, "Inkling 2 wave block attention failed")


def launch_attention_block_table_wmma(*args, **kwargs):
    """Use shared KV tiles for long D128, relative-width-16 blocks; otherwise retain wave dispatch."""
    return launch_attention_block_table_waves(*args, **kwargs, wmma=True)


# Fixed grid of the decode scores kernel: each of its blocks serves 16 keys per pass, and a session
# of any length replays the same launch.
_DECODE_SCORE_BLOCKS = 64


@lru_cache(maxsize=2)
def _build_decode_scores(target_arch):
    fn = _split_library(target_arch).hipengine_inkling2_decode_table_scores
    fn.argtypes = [ctypes.c_void_p] * 12 + [ctypes.c_int] * 7 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


@lru_cache(maxsize=2)
def _build_decode_values(target_arch):
    fn = _split_library(target_arch).hipengine_inkling2_decode_values
    fn.argtypes = [ctypes.c_void_p] * 11 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


@lru_cache(maxsize=2)
def _flash_library(target_arch):
    path = Path(__file__).with_name('inkling2_flash_decode.hip')
    return build_hip(sources=[path], family='inkling2_flash_decode', profile='decode', target_arch=target_arch,
                     extra_flags=('-DINKLING_GROUP_SHORT',) if target_arch == 'gfx1151' else (),
                     output_name='inkling2_flash_decode.so')


def launch_pack_prefix(k, v, elements, *, scratch, target_arch=None):
    """Pack dense immutable prompt rows on stream zero before graph capture."""
    if not k or not v or not scratch or (k | v | scratch) % 16 or not 0 < elements < 2**31 or elements % 4:
        raise ValueError('Invalid Inkling prefix buffers or length')
    fn = _flash_library(target_arch).hipengine_inkling2_pack_prefix
    fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    status = fn(k, v, scratch, elements // 4, 0)
    if status != HIP_SUCCESS:
        raise HipError(status, 'Inkling prefix packing failed')


@lru_cache(maxsize=2)
def _build_flash(target_arch):
    fn = _flash_library(target_arch).hipengine_inkling2_flash_decode
    fn.argtypes = [ctypes.c_void_p] * 14 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


def launch_decode_table_flash(q, k, v, rel, sink, out, spans, nq, nk, dim, extent, block_k, block_v, rows,
                              *, gain, table, rel_width, partial, prepare_kv=None, stream=None, target_arch=None,
                              packed_rows=0):
    """Fuse lag-table scores and values, emitting 130 FP32 partials per head and 64 slots."""
    if (rows != 1 or dim != 128 or rel_width != 16 or nk <= 0 or nq <= 0 or nq % nk or extent <= 0
            or not all((q, k, v, rel, sink, out, gain, table, partial)) or (q | k) % 16):
        raise ValueError('Invalid Inkling flash decode geometry or buffers')
    pointers = _span_pointers(spans)
    resolved = capture_stream() if stream is None else stream
    if prepare_kv is None:
        launch_cache_write(block_k, block_v, k, v, spans, nk * dim, stream=resolved, target_arch=target_arch)
    else:
        prepare_kv(k, v, spans, stream=resolved)
    status = _build_flash(target_arch)(q, k, v, rel, sink, gain, table, *pointers, out, partial, nq, nk,
                                       spans.max_live_count, extent, rel_width, packed_rows, resolved)
    if status != HIP_SUCCESS:
        raise HipError(status, 'Inkling flash decode failed')


def launch_decode_table_chunked(*args, partial, **kwargs):
    """Use one FP32 vector and two scalars per head and 64 capacity slots, including on graph replay."""
    if not partial:
        raise ValueError('Chunked decode requires value scratch')
    launch_decode_table_attention(*args, partial=partial, **kwargs)


def launch_decode_table_attention(q, k, v, rel, sink, out, spans, nq, nk, dim, extent, block_k, block_v, rows,
                                  *, gain, table, rel_width, scores, gain_out, prepare_kv=None, stream=None,
                                  target_arch=None, partial=0):
    """One-row attention over device-resident inputs with the bias read from a lag table.

    Without partials, bit-exact with ``launch_attention_block_table_sigmoid``: the same score tree and
    table dot, the same slot-order online-softmax chain and gain. The row's K/V is committed
    before attention instead of after; that slot held no live key. ``scores`` takes
    ``heads * capacity`` floats and ``gain_out`` ``heads * dim``.
    """
    if rows != 1:
        raise ValueError("Inkling 2 decode table attention serves exactly one query row")
    if not scores or not gain_out or not table:
        raise ValueError("invalid Inkling 2 decode table attention scratch or lag table")
    resolved = capture_stream() if stream is None else stream
    if prepare_kv is None:
        launch_cache_write(block_k, block_v, k, v, spans, nk * dim, stream=resolved, target_arch=target_arch)
    else:
        prepare_kv(k, v, spans, stream=resolved)
    pointers = _span_pointers(spans)
    capacity = spans.max_live_count
    status = _build_decode_scores(target_arch)(
        q, k, rel, gain, gain_out, scores, *pointers, table, nq, nk, dim, extent, capacity,
        min(_DECODE_SCORE_BLOCKS, (capacity + 3) // 4), rel_width, resolved)
    if status != HIP_SUCCESS:
        raise HipError(status, "Inkling 2 decode table attention scores failed")
    status = _build_decode_values(target_arch)(
        v, scores, sink, out, *pointers, gain_out, partial, nq, nk, dim, capacity, resolved)
    if status != HIP_SUCCESS:
        raise HipError(status, "Inkling 2 decode table attention values failed")


for _backend in ("hip_gfx1100", "hip_gfx1151"):
    register(KernelKey(_backend, "inkling2_target_attention", "inkling2_mixed", "decode_table_sigmoid"),
             launch_decode_table_attention)
    register(KernelKey(_backend, 'inkling2_target_kv_write', 'inkling2_mixed', 'pack_prefix'), launch_pack_prefix)
    register(KernelKey(_backend, 'inkling2_target_attention', 'inkling2_mixed', 'decode_table_flash'),
             launch_decode_table_flash)
    register(KernelKey(_backend, 'inkling2_target_attention', 'inkling2_mixed', 'decode_table_chunked'),
             launch_decode_table_chunked)
    register(KernelKey(_backend, "inkling2_target_attention", "inkling2_mixed", "block"), launch_attention_block)
    register(KernelKey(_backend, "inkling2_target_attention", "inkling2_mixed", "block_sigmoid"),
             launch_attention_block_sigmoid)
    register(KernelKey(_backend, "inkling2_target_attention", "inkling2_mixed", "block_table_sigmoid"),
             launch_attention_block_table_sigmoid)
    register(KernelKey(_backend, 'inkling2_target_attention', 'inkling2_mixed', 'block_table_wmma'),
             launch_attention_block_table_wmma)
    register(KernelKey(_backend, "inkling2_target_attention", "inkling2_mixed", "block_table_waves"),
             launch_attention_block_table_waves)
    register(KernelKey(_backend, "inkling2_target_kv_write", "inkling2_mixed", "default"), launch_cache_write)
    register(KernelKey(_backend, "inkling2_target_attention", "inkling2_mixed", "default"), launch_target_attention)
    register(KernelKey(_backend, "inkling2_target_attention", "inkling2_mixed", "tiled"), launch_tiled_attention)
    register(KernelKey(_backend, "inkling2_target_attention", "inkling2_mixed", "split"), launch_split_attention)
    register(KernelKey(_backend, "inkling2_target_attention", "inkling2_mixed", "split_chunked"),
             launch_split_chunked_attention)
