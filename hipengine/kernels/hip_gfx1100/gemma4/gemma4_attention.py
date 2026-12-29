"""Raw-pointer wrappers for the Gemma 4 attention family on gfx1100.

Gemma 4 attention is *ungated*. Every Qwen3.5 prefill variant reads an attention
gate and multiplies by ``sigmoid(gate)``; Laguna's ungated kernel hard-codes
Laguna's head geometry. Neither can serve Gemma 4, so this family exists.

Two kernels serve the family and :func:`attention_symbol` routes between them:
the original correctness-first block kernel for multi-token blocks, and a
decode kernel for ``tokens == 1`` that reproduces the block kernel's arithmetic
bit-for-bit while batching barrier rounds across keys.

Two Gemma 4 specifics the caller must respect, both documented on the kernel:

* ``scale`` is always ``1.0``, never ``head_dim**-0.5``. Gemma 4 folds the softmax
  scaling into the query norm weight, so pass ``geometry.scale`` rather than
  assuming the usual reciprocal square root.
* ``keep_mask`` is a caller-supplied **keep** mask, not an implied causal test.
  Sliding-window layers need ``key > query - window`` in addition to
  ``key <= query``, and which layers those are is a config decision.

A third path serves the sliding layers on the default route:
:func:`gemma4_attention_prefill_aotriton` runs the vendored AOTriton flash kernel
when the keep-mask the exact kernel would read is *exactly causal* and the head
dim has a vendored image. It is a different association (online softmax over
tiles) and its own numerical contract, so callers opt in explicitly rather than
having it inferred from the geometry.

Importing this module registers ctypes launch wrappers but does not build or load
ROCm until a wrapper is called.
"""

from __future__ import annotations

import ctypes
from collections.abc import Callable
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from hipengine.core.build import BuildArtifact, ProfileName, build_hip, plan_hip_build
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import HIP_SUCCESS, HipRuntime, get_hip_runtime
from hipengine.core.memory import DeviceBuffer, malloc, free
from hipengine.kernels.registry import KernelKey, register

_SOURCE = Path(__file__).with_name("gemma4_attention.hip")
_OUTPUT_NAME = "gemma4_attention.so"

_SYMBOL_PREFILL_BF16 = "hipengine_gemma4_attention_prefill_bf16"
_SYMBOL_PREFILL_F32 = "hipengine_gemma4_attention_prefill_f32"
_SYMBOL_DECODE_BF16 = "hipengine_gemma4_attention_decode_bf16"
_SYMBOL_DECODE_F32 = "hipengine_gemma4_attention_decode_f32"
_SYMBOL_DECODE_VARIANT = "hipengine_gemma4_attention_decode_variant"

# The five buffers and the geometry scalars both prefill and decode share.
_ARGTYPES_COMMON = (
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.c_float,
    ctypes.c_void_p,
    ctypes.c_int64,
)

# Prefill adds the sliding walk's window and this block's start in the mask's
# column frame; decode adds the route's scratch pointer, the route selection,
# the flash key-slice request count, and the flash route's optional live-extent
# slot (a device int32 pair [delta, live]; null keeps the launched scalar
# partitioning byte-for-byte). The tails are independent, so they cannot share
# one base.
_ARGTYPES_PREFILL = _ARGTYPES_COMMON + (ctypes.c_int64, ctypes.c_int64)
_ARGTYPES_DECODE = _ARGTYPES_COMMON + (
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
)

# Decode route request values, mirroring the kernel's own enum. The route names
# the kernel family to run; no count selects it. A route that needs a count
# carries it separately: the flash key-slice request travels in the decode
# ABI's ``flash_slices`` argument.
DECODE_ROUTE_STRICT = 0  # single-kernel oracle
DECODE_ROUTE_SPLIT = 1   # two-pass dimension partition
DECODE_ROUTE_FLASH = 2   # key-sliced flash with its combine pass

_DECODE_SYMBOLS = (_SYMBOL_DECODE_BF16, _SYMBOL_DECODE_F32)
_SYMBOL_SPLIT_WORKSPACE_BYTES = "hipengine_gemma4_decode_split_workspace_bytes"
_SYMBOL_FLASH_WORKSPACE_BYTES = "hipengine_gemma4_decode_flash_workspace_bytes"
_SYMBOL_FLASH_ADMITS = "hipengine_gemma4_decode_flash_admits"
_SYMBOL_FLASH_MIN_SLICES = "hipengine_gemma4_decode_flash_min_slices"
_SYMBOL_DECODE_SELECTION = "hipengine_gemma4_decode_selection"

# Head dims the committed AOTriton runtime carries images for. The vendored tree
# is pruned to BF16 head_dim=256 gfx11xx forward-attention images, which is the
# sliding-layer geometry; the head_dim=512 global layers have no image and stay
# on the exact kernel.
_AOTRITON_PREFILL_HEAD_DIMS = (256,)
_AOTRITON_LIBRARY: ctypes.CDLL | None = None
_AOTRITON_RUNTIME_AVAILABLE: bool | None = None


def aotriton_prefill_head_dims() -> tuple[int, ...]:
    """Head dims the vendored AOTriton flash-attention image set covers."""

    return _AOTRITON_PREFILL_HEAD_DIMS


def aotriton_prefill_available(head_dim: int) -> bool:
    """True when the vendored AOTriton runtime can serve ``head_dim``.

    Availability is a property of the runtime tree, not of the request, so it is
    resolved once and remembered. A missing tree is a missing optional dependency
    for this one path, and the caller's fallback is the exact kernel.
    """

    global _AOTRITON_RUNTIME_AVAILABLE
    if int(head_dim) not in _AOTRITON_PREFILL_HEAD_DIMS:
        return False
    if _AOTRITON_RUNTIME_AVAILABLE is None:
        from hipengine.kernels.hip_gfx1100.attention.aotriton import (
            AotritonNotInstalledError,
            aotriton_runtime_tree,
        )

        try:
            aotriton_runtime_tree()
        except AotritonNotInstalledError:
            _AOTRITON_RUNTIME_AVAILABLE = False
        else:
            _AOTRITON_RUNTIME_AVAILABLE = True
    return _AOTRITON_RUNTIME_AVAILABLE


def aotriton_prefill_library() -> ctypes.CDLL:
    """The loaded AOTriton C shim, built from the vendored tree on first use."""

    global _AOTRITON_LIBRARY
    if _AOTRITON_LIBRARY is None:
        from hipengine.kernels.hip_gfx1100.attention.aotriton_wrap import (
            build_aotriton_wrap,
        )

        _AOTRITON_LIBRARY = build_aotriton_wrap(load=True)
    return _AOTRITON_LIBRARY


def aotriton_prefill_admits(
    *,
    rows: int,
    keys: int,
    head_dim: int,
    sliding_window: int | None,
    mask_is_causal: bool,
    available: Callable[[int], bool] | None = None,
) -> bool:
    """True when the flash path may stand in for the exact kernel here.

    Four separate questions, and the answer is yes only when all four hold:

    * **The mask is causal.** ``mask_is_causal`` is the caller's assertion about
      the mask it built. Without it a window bound or an eviction mask would be
      silently dropped, because the flash kernel reads no mask at all.
    * **There is more than one query row.** A single row is a decode step, which
      the decode kernel already serves; the flash path's per-call scratch and
      persistent atomic counter are not worth paying for one row.
    * **The window is not binding.** A sliding mask is exactly causal while the
      attended range is no wider than the window, so the bound has to be
      vacuous for the whole block -- ``keys <= sliding_window``.
    * **The runtime has an image for this head dim.** The vendored set is BF16
      head_dim 256 only.

    ``available`` overrides the runtime probe, which is what lets the policy be
    exercised without a GPU.
    """

    if not mask_is_causal:
        return False
    if int(rows) <= 1:
        return False
    if int(keys) < int(rows):
        return False
    if sliding_window is not None and int(keys) > int(sliding_window):
        return False
    probe = aotriton_prefill_available if available is None else available
    return bool(probe(int(head_dim)))


# One gfx11 workgroup can allocate 64 KiB of LDS, and the strict family spends it
# on one logit per live key. Named once because three places ask the same
# question of it: the launcher's own validation, the decode path's key bound, and
# the capacity guard.
_LDS_BUDGET_BYTES = 64 * 1024
# The key-class decode kernel's fixed LDS on top of the keys: a 256-lane partial
# per 256-thread group plus one max slot per warp.
_DECODE_LDS_FLOATS = 256 * 2 + 16


class Gemma4AttentionScratch:
    """Split workspace owned by one caller on one runtime/device.

    Streams have separate buffers. Growth doubles capacity and retires the
    superseded buffer behind a stream event: queued kernels keep valid
    pointers until the device passes the event, and the old allocation is
    freed then instead of living until close. Construction is host-only.
    """

    def __init__(self) -> None:
        self._runtime: HipRuntime | None = None
        self._device: int | None = None
        self._current: dict[int, DeviceBuffer] = {}
        self._named: dict[tuple[int, str], DeviceBuffer] = {}
        self._u32: dict[tuple[int, str], tuple[int, int]] = {}
        self._owned: list[DeviceBuffer] = []
        # Superseded buffers waiting for their stream to pass the event that
        # was recorded after their last queued user: (event, stream, buffer).
        self._pending: list[tuple[int, int, DeviceBuffer]] = []
        self._closed = False

    def buffer(self, nbytes: int, *, stream: int, runtime: HipRuntime) -> DeviceBuffer:
        if self._closed:
            raise RuntimeError("attention scratch is closed")
        if nbytes <= 0:
            raise ValueError("attention scratch size must be positive")
        if self._runtime is not None and runtime is not self._runtime:
            raise ValueError("attention scratch cannot change runtime")
        device = runtime.current_device()
        if self._device is not None and device != self._device:
            raise ValueError("attention scratch cannot change device")
        self._reap_pending(runtime)
        previous = self._current.get(stream)
        if previous is not None and previous.nbytes >= nbytes:
            return previous
        capacity = max(nbytes, 2 * previous.nbytes) if previous else nbytes
        buffer = malloc(capacity, runtime=runtime)
        if previous is not None:
            self._retire(previous, stream=stream, runtime=runtime)
        self._runtime, self._device = runtime, device
        self._owned.append(buffer)
        self._current[stream] = buffer
        return buffer

    def _retire(self, buffer: DeviceBuffer, *, stream: int, runtime: HipRuntime) -> None:
        """Park a superseded buffer behind a stream event.

        Its last users are the launches already queued on its stream. An event
        recorded after those completes exactly when they do, so the buffer can
        be freed as soon as the device passes the event instead of living until
        close -- the chain a deep prefill used to hold for its whole run.
        """
        event = runtime.event_create()
        runtime.event_record(event, stream)
        self._owned.remove(buffer)
        self._pending.append((event, stream, buffer))

    def settle(self, runtime: HipRuntime) -> None:
        """Wait for every retired buffer's last user and free it.

        ``buffer`` polls the retirement events on each call, and an event query
        is not permitted while a stream is capturing. A caller about to record a
        graph settles first, so the calls it makes during the recording find
        nothing to poll. A no-op when nothing is retired.
        """
        if not self._pending:
            return
        runtime.device_synchronize()
        self._reap_pending(runtime)

    def _reap_pending(self, runtime: HipRuntime) -> None:
        """Free retired buffers whose streams have passed their event."""
        if not self._pending:
            return
        still: list[tuple[int, int, DeviceBuffer]] = []
        for event, stream, buffer in self._pending:
            if runtime.event_query(event):
                free(buffer, runtime=runtime)
                runtime.event_destroy(event)
            else:
                still.append((event, stream, buffer))
        self._pending = still

    def named_buffer(
        self, name: str, nbytes: int, *, stream: int, runtime: HipRuntime
    ) -> DeviceBuffer:
        """A buffer for one named purpose on one stream, grown in place.

        :meth:`buffer` hands out a single allocation per stream because the split
        path reuses one workspace across a call. The AOTriton path needs several
        live at once -- the log-sum-exp row, both cumulative-sequence tables, and
        the persistent atomic counter -- so those are keyed by purpose instead.
        """

        if self._closed:
            raise RuntimeError("attention scratch is closed")
        if nbytes <= 0:
            raise ValueError("attention scratch size must be positive")
        if self._runtime is not None and runtime is not self._runtime:
            raise ValueError("attention scratch cannot change runtime")
        device = runtime.current_device()
        if self._device is not None and device != self._device:
            raise ValueError("attention scratch cannot change device")
        key = (stream, name)
        self._reap_pending(runtime)
        previous = self._named.get(key)
        if previous is not None and previous.nbytes >= nbytes:
            return previous
        capacity = max(nbytes, 2 * previous.nbytes) if previous else nbytes
        buffer = malloc(capacity, runtime=runtime)
        if previous is not None:
            self._retire(previous, stream=stream, runtime=runtime)
        self._runtime, self._device = runtime, device
        self._owned.append(buffer)
        self._named[key] = buffer
        return buffer

    def upload_u32_pair(
        self, name: str, values: tuple[int, int], *, stream: int, runtime: HipRuntime
    ) -> DeviceBuffer:
        """Two int32 values in a named buffer, re-uploaded only when they change.

        ``copy_host_to_device`` is a synchronous ``hipMemcpy``, and the flash
        path needs the same two cumulative-sequence entries for every layer of a
        block. Re-uploading them per layer would put a device sync inside the
        layer loop, so the buffer remembers the pair it already holds. The
        remembered value is per (stream, name), which is the same key the buffer
        itself uses, so two streams never share an assumption.
        """

        from hipengine.core.memory import copy_host_to_device, host_buffer_ptr

        key = (stream, name)
        buffer = self.named_buffer(name, 2 * 4, stream=stream, runtime=runtime)
        if self._u32.get(key) == values:
            return buffer
        payload = (ctypes.c_int32 * 2)(*values)
        copy_host_to_device(buffer, host_buffer_ptr(payload), 8, runtime=runtime)
        self._u32[key] = values
        return buffer

    def close(self) -> None:
        if self._closed:
            return
        if self._runtime is not None:
            if self._runtime.current_device() != self._device:
                raise ValueError("attention scratch must close on its owning device")
            # One device-wide wait covers every stream these buffers served. The
            # remembered handles are not owned here: a decode-graph session
            # destroys its capture stream before the runner closes, and
            # synchronizing that handle dereferences a destroyed stream.
            self._runtime.device_synchronize()
            while self._pending:
                event, _, buffer = self._pending.pop()
                free(buffer, runtime=self._runtime)
                self._runtime.event_destroy(event)
            while self._owned:
                free(self._owned[-1], runtime=self._runtime)
                self._owned.pop()
        self._current.clear()
        self._named.clear()
        self._u32.clear()
        self._closed = True


#: Key count from which a decode step takes the two-pass dimension partition.
#: The split's fixed cost needs 1024 keys to be paid back (a 512-key context
#: measured 3.0% slower split than unsplit) and above that it is the incumbent
#: route. This is the whole selection policy now: the partition's grid is the
#: head width's, so no count is chosen here.
DECODE_SPLIT_MIN_KEYS = 1024


def decode_split_engages(*, keys: int) -> bool:
    """Whether a decode step at ``keys`` takes the dimension partition.

    One route decision for the launcher and for the decode-graph capture's
    workspace reservation, which must agree on the route a launch will take.
    The partition count is derived at launch from the head width
    (``(head_dim + 31) // 32`` blocks per head), so nothing here sizes it.
    """

    return int(keys) >= DECODE_SPLIT_MIN_KEYS


#: Key count from which a decode step that *prefers* flash takes it. Without
#: the preference the route starts where the dimension partition does (1024
#: keys).
#: The single kernel walks its keys serially per head, so a step's attention
#: time grows with the key count until the key-sliced route takes over;
#: measured on a W7900 (Gemma 4 26B-A4B, 2026-10-12) the two cross near 192
#: keys and flash is ahead from 256. A multiple of the decode-graph key tile,
#: so a capture bucket never straddles it.
FLASH_DECODE_PREFERRED_MIN_KEYS = 256


#: Widest block the flash decode variants serve in one launch: a speculative
#: verify block (a draft budget of up to eight plus its bonus row, with room).
#: Each query row of the block is one grid slab of the same key-sliced kernel
#: over the block's key range, its causal limit carried by its own mask row. It
#: is reachable only through a decode variant's ``prefer_flash`` request, so a
#: prefill block never takes it.
FLASH_MULTI_ROW_MAX_TOKENS = 16


def flash_decode_engages(*, keys: int, prefer_flash: bool) -> bool:
    """Whether an admitted one-token decode asks for the flash route at ``keys``.

    One expression for the launcher and for the decode-graph capture's
    workspace reservation, which must agree on the route a launch will take.
    """

    if decode_split_engages(keys=keys):
        return True
    return bool(prefer_flash) and int(keys) >= FLASH_DECODE_PREFERRED_MIN_KEYS


def flash_decode_short_row(*, keys: int) -> bool:
    """Whether ``keys`` is a row only the flash *preference* moves to flash.

    Below the partition threshold and at or past the preferred entry: the band
    where a plan that selects the flash decode variant changes the route, and
    one that does not keeps the single class kernel.
    """

    return (
        not decode_split_engages(keys=keys)
        and int(keys) >= FLASH_DECODE_PREFERRED_MIN_KEYS
    )


def decode_selection(library: ctypes.CDLL | None = None) -> int:
    """Which decode kernel the launcher last selected.

    0 = block kernel, 1 = key-class single kernel, 2 = key-class two-phase
    split, 3 = flash-decoding. Introspection for confirming that the intended
    path ran: the four are numerically close by design, so a timing or a parity
    test cannot tell them apart, and a caller who needs to know which one a
    real request took needs this rather than an inference.
    """

    library = library or build_gemma4_attention(load=True)
    fn = signed_kernel_fn(library, _SYMBOL_DECODE_SELECTION, (), ctypes.c_int)
    return int(fn())


# Live-extent slots registered by a whole-step graph capture, keyed by
# (head_dim, num_kv_heads); None outside a capture. The decode graph session
# owns registration and clears it when the capture ends.
_capture_live_slots: dict | None = None


def flash_slices(keys: int) -> int:
    """KV slices the flash-decoding route asks for.

    Single source of truth: the host wrapper trusts this count through the
    flash route's key-slice argument and lays its partials out from it, so a
    mismatch would be memory corruption rather than a slow path -- the unit
    battery pins the values. One slice per ~32 keys keeps the block count at the
    occupancy target (256 blocks at the 1024 entry threshold) while the cap
    bounds the per-block LDS logits at context maximum.

    This is the *default* policy, sized for the sliding packing. The global
    packing's per-block LDS is four times larger at the same key count, so the
    cap is a tighter limit there and this count alone would be rejected. The
    count a request actually carries is :func:`flash_request_slices`, which
    raises this value to whatever the shape needs; this function stays a pure
    function of the key count so the unit battery can pin it.
    """

    if keys <= 0:
        raise ValueError("keys must be positive")
    per_slice = 32
    return min(64, max(4, -(-int(keys) // per_slice)))


#: Long-row slicing for the ``gemma4_flash_long`` decode variant: one slice per
#: this many keys, up to ``FLASH_LONG_ROW_MAX_SLICES``. The default policy caps
#: a row at 64 slices (128 once the global packing's LDS fit raises it), which
#: leaves a 64K-key global step 256 blocks of ~512 keys each; on a W7900
#: (Gemma 4 26B-A4B, production, 2026-10-15) the whole decode step measured
#: 23.9 -> 20.4 ms at 65536 keys, 18.6 -> 16.8 at 32768 and 30.7 -> 27.7 at
#: 131072 with this rule, and it equals the default count up to 8192 keys, where
#: more slices measured slower (13.9 -> 16+ ms at 8192 for 32-key slices).
FLASH_LONG_ROW_KEYS_PER_SLICE = 128
FLASH_LONG_ROW_MAX_SLICES = 1024


def flash_long_row_slices(keys: int) -> int:
    """Slice count the long-row flash variant asks for: never fewer than default."""

    return max(
        flash_slices(keys),
        min(FLASH_LONG_ROW_MAX_SLICES, -(-int(keys) // FLASH_LONG_ROW_KEYS_PER_SLICE)),
    )


def flash_min_slices(
    *, keys: int, num_heads: int, num_kv_heads: int, head_dim: int,
    library: ctypes.CDLL | None = None,
) -> int:
    """Smallest slice count whose per-block LDS logits fit the budget.

    Asked of the kernel's own export rather than re-derived, so the fallback
    decision and the launch test cannot drift. ``0`` means no slice count
    serves this shape, which is the signal to take a different route.
    """

    library = library or build_gemma4_attention(load=True)
    fn = signed_kernel_fn(
        library,
        _SYMBOL_FLASH_MIN_SLICES,
        (ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64),
        ctypes.c_int64,
    )
    return int(fn(int(num_heads), int(num_kv_heads), int(head_dim), int(keys)))


def flash_serves(
    *,
    tokens: int,
    keys: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    slices: int,
    library: ctypes.CDLL | None = None,
) -> bool:
    """Whether the flash launch accepts this shape at this slice count.

    The same admission the launcher applies, exported by the kernel so a caller
    choosing between routes does not have to guess whether the request will be
    rejected.
    """

    library = library or build_gemma4_attention(load=True)
    fn = signed_kernel_fn(
        library,
        _SYMBOL_FLASH_ADMITS,
        (ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
         ctypes.c_int64, ctypes.c_int),
        ctypes.c_int,
    )
    return bool(
        fn(int(tokens), int(num_heads), int(num_kv_heads), int(head_dim),
           int(keys), int(slices))
    )


def flash_request_slices(
    *,
    keys: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    library: ctypes.CDLL | None = None,
    long_rows: bool = False,
) -> int:
    """Slice count a flash request for this shape carries, or ``0`` if none can.

    The single definition of the count. It is what the launcher passes as the
    flash route's key-slice count, what the workspace is sized from, and what
    the decode-graph capture reserves before it starts recording -- three
    callers that must agree, because the partial layout is derived from this
    number and a disagreement is memory corruption rather than a slow path.

    ``flash_slices`` is the occupancy-target count and ``flash_min_slices`` is
    the smallest count whose per-block LDS fits; the request is the larger, so
    the route keeps the block count the policy was tuned for wherever that
    fits and is still servable where it does not. For the sliding packing the
    two never disagree, so this is the previous count exactly; for the global
    packing it is what keeps a long row on the flash route instead of falling
    back. ``long_rows`` takes :func:`flash_long_row_slices` as the policy count
    instead, which is what the ``gemma4_flash_long`` variant requests.
    """

    library = library or build_gemma4_attention(load=True)
    fitted = flash_min_slices(
        keys=keys, num_heads=num_heads, num_kv_heads=num_kv_heads,
        head_dim=head_dim, library=library,
    )
    if not fitted:
        return 0
    policy = flash_long_row_slices(keys) if long_rows else flash_slices(keys)
    return max(fitted, policy)


def flash_admits(
    *, tokens: int, head_dim: int, num_heads: int, num_kv_heads: int,
    max_tokens: int = 1,
) -> bool:
    """Capability admission for the flash decode route.

    The kernel is instantiated for exactly the two packings the model has:
    head_dim 256 with GQA ratio 2 (sliding layers, one 256-lane warp tree
    over the row, two query heads sharing K and V) and head_dim 512 with
    GQA ratio 8 (global layers, two 256-dim halves folded into the same
    tree). Anything else -- another head_dim, another ratio, a multi-token
    block -- keeps the incumbent split/class chain, which is the strict
    fallback flash rejects into as well; the C-side dispatcher re-checks the
    same two shapes and returns the capability miss on anything else. No
    identity, path, or measured-performance terms: if the kernels can
    execute the shape, it is admitted.
    """

    if not 1 <= int(tokens) <= max(1, int(max_tokens)):
        return False
    if num_heads <= 0 or num_kv_heads <= 0 or num_heads % num_kv_heads != 0:
        return False
    ratio = num_heads // num_kv_heads
    return (head_dim, ratio) in ((256, 2), (512, 8))


def flash_workspace_bytes(
    tokens: int,
    num_heads: int,
    head_dim: int,
    slices: int,
    *,
    library: ctypes.CDLL | None = None,
) -> int:
    """Bytes of scratch the flash partials need, from the kernel's definition."""

    library = library or build_gemma4_attention(load=True)
    fn = signed_kernel_fn(
        library,
        _SYMBOL_FLASH_WORKSPACE_BYTES,
        (ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int),
        ctypes.c_size_t,
    )
    return int(fn(int(tokens), int(num_heads), int(head_dim), int(slices)))


def split_workspace_bytes(
    tokens: int, num_heads: int, keys: int, *,
    library: ctypes.CDLL | None = None,
) -> int:
    """Bytes of scratch the dimension partition needs, from the kernel's own definition."""

    library = library or build_gemma4_attention(load=True)
    fn = signed_kernel_fn(
        library,
        _SYMBOL_SPLIT_WORKSPACE_BYTES,
        (ctypes.c_int64, ctypes.c_int64, ctypes.c_int64),
        ctypes.c_size_t,
    )
    return int(fn(int(tokens), int(num_heads), int(keys)))


def plan_gemma4_attention_build(
    *,
    cache_root: str | Path | None = None,
    compiler_version: str | None = None,
    profile: ProfileName = "decode",
) -> BuildArtifact:
    return plan_hip_build(
        sources=[_SOURCE],
        family="gemma4_attention",
        profile=profile,
        cache_root=cache_root,
        compiler_version=compiler_version,
        output_name=_OUTPUT_NAME,
    )


def build_gemma4_attention(
    *,
    cache_root: str | Path | None = None,
    compiler_version: str | None = None,
    profile: ProfileName = "decode",
    dry_run: bool = False,
    load: bool = True,
    require_cached: bool = False,
) -> ctypes.CDLL | BuildArtifact:
    return build_hip(
        sources=[_SOURCE],
        family="gemma4_attention",
        profile=profile,
        cache_root=cache_root,
        compiler_version=compiler_version,
        output_name=_OUTPUT_NAME,
        dry_run=dry_run,
        load=load,
        require_cached=require_cached,
    )


def gemma4_attention_decode_variant(library: ctypes.CDLL | None = None) -> str:
    """Which decode kernel the launcher last selected.

    ``"class"`` is the single key-class kernel, ``"split"`` separates its
    weights and dimension-partitioned value passes, ``"flash"`` is the
    KV-sliced flash route with its combine, and ``"block"`` is the original
    block kernel. ``"global_class"`` keeps the
    strict class arithmetic with owned global logits when a resident row would
    exceed LDS capacity. Introspection only; selection is not a quality gate.
    """

    library = library or build_gemma4_attention(load=True)
    fn = signed_kernel_fn(library, _SYMBOL_DECODE_VARIANT, [], ctypes.c_int)
    return {0: "block", 1: "class", 2: "split", 3: "flash", 4: "global_class"}[int(fn())]


def _resident_attention_shared_bytes(*, head_dim: int, keys: int) -> int:
    threads = min(256, 1 << (int(head_dim) - 1).bit_length())
    return max(
        (int(head_dim) + int(keys) + threads) * 4,
        (int(keys) + _DECODE_LDS_FLOATS) * 4,
    )


def gemma4_attention_resident_overflows(*, head_dim: int, keys: int) -> bool:
    """True when a resident logit row no longer fits the 64 KiB LDS budget.

    This is the launcher's own ``global_logits`` condition: at a 256/512 head
    width the class kernel then moves its logits to request-owned global scratch
    rather than refusing, keeping the same reduction order and mask semantics.
    At ``head_dim`` 512 it is the 15,616 / 15,617 key boundary -- 15,616 keys
    still fit at 65,536 bytes, 15,617 need 65,540. Exposed so a caller that
    wants to route that exact shape elsewhere can ask the question without
    re-deriving the formula; it is a capability fact, not a quality gate.
    """

    if head_dim <= 0 or keys <= 0:
        raise ValueError("head_dim and keys must be positive")
    return _resident_attention_shared_bytes(head_dim=head_dim, keys=keys) > _LDS_BUDGET_BYTES


def gemma4_attention_shared_bytes(*, head_dim: int, keys: int) -> int:
    """LDS requirement of the selected strict attention implementation.

    The 256/512-dimension class kernel moves logits to request-owned global
    scratch when the resident row would exceed 64 KiB. Its reduction order and
    mask semantics are unchanged; other head geometries retain the LDS bound.
    """

    if head_dim <= 0 or keys <= 0:
        raise ValueError("head_dim and keys must be positive")
    required = _resident_attention_shared_bytes(head_dim=head_dim, keys=keys)
    if required > _LDS_BUDGET_BYTES and head_dim in (256, 512):
        return _DECODE_LDS_FLOATS * 4
    if required > _LDS_BUDGET_BYTES:
        raise NotImplementedError(
            f"Gemma 4 gfx1100 attention requires {required} bytes of shared memory "
            f"for head_dim={head_dim}, keys={keys}; this kernel supports at most "
            f"{_LDS_BUDGET_BYTES} bytes and needs tiled attention for this context"
        )
    return required


def gemma4_decode_max_keys() -> int:
    """The largest key count the strict decode kernel can hold in LDS.

    The key-class kernel stores one logit per live key plus a 256-lane partial
    per 256-thread group plus one max slot per warp, so its requirement is
    ``keys + 528`` floats. That term does not mention ``head_dim``, which is why
    a single number bounds every geometry the decode path serves rather than one
    number per head width.
    """

    return _LDS_BUDGET_BYTES // 4 - _DECODE_LDS_FLOATS


def gemma4_attention_serves_keys(
    *,
    head_dim: int,
    num_heads: int,
    num_kv_heads: int,
    keys: int,
    requested_variant: str | Sequence[str] | None = None,
) -> str | None:
    """Whether some path serves this layer at ``keys`` keys; the reason if not.

    ``None`` means served. The strict kernel is the family's unconditional entry
    point, so it is tried first. Where its LDS budget cannot hold ``keys`` logits,
    a *selected* tiled variant can still serve the layer: both WMMA flash
    prefills stage a fixed K/V tile and walk the keys in online-softmax batches,
    so their shared memory is the same at 1,024 keys as at 262,144 and only the
    head geometry decides whether they apply.

    This is a capability question about the kernels, answered without a device
    and without weights, so a caller can refuse a context before paying for a
    load. It is deliberately not a performance question: a variant being
    unmeasured, or being a changed-arithmetic production candidate, has nothing
    to do with whether it runs.
    """

    try:
        gemma4_attention_shared_bytes(head_dim=head_dim, keys=keys)
        return None
    except NotImplementedError as strict_miss:
        strict_reason = str(strict_miss)
    refusals = [strict_reason]
    for request in _requested_variants(requested_variant):
        if request == PREFILL_ATTENTION_STAGED:
            from .gemma4_attention_staged import staged_plan

            try:
                staged_plan(tokens=1, keys=keys, num_heads=num_heads,
                            num_kv_heads=num_kv_heads, head_dim=head_dim)
                return None
            except (ValueError, NotImplementedError) as miss:
                refusals.append(f"{request}: {miss}")
            continue
        if request == PREFILL_ATTENTION_WMMA_FLASH:
            from .gemma4_attention_prefill_wmma import (
                gemma4_attention_prefill_wmma_supported,
            )

            if gemma4_attention_prefill_wmma_supported(
                num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim
            ):
                return None
            refusals.append(f"{request} does not implement this head geometry")
            continue
        if request == PREFILL_ATTENTION_WMMA_FLASH_FULL:
            from .gemma4_attention_prefill_wmma_full import (
                gemma4_attention_prefill_wmma_full_supported,
            )

            if gemma4_attention_prefill_wmma_full_supported(
                num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim
            ):
                return None
            refusals.append(f"{request} does not implement this head geometry")
            continue
        refusals.append(f"unknown variant {request!r}")
    return "; ".join(refusals)


# The measured crossover between the strict decode kernel and the WMMA decode
# shape for a one-token block. Below it the strict kernel wins; above it the
# WMMA shape wins, by a margin that grows super-linearly.
#
# One layer, tokens=1, identical buffers and arguments in both arms, alternating
# repetitions, median of 9, gfx1151 (benchmarks/results/
# 2026-10-02-gemma4-gfx1151-long-context-ladder.json):
#
#   keys    strict    wmma-decode   wmma/strict
#    512    0.12 ms      0.27 ms       2.35x
#   1024    0.21 ms      0.47 ms       2.21x
#   2048    0.37 ms      0.50 ms       1.33x
#   4096    0.87 ms      0.55 ms       0.64x
#   8192    3.35 ms      0.64 ms       0.19x
#
# The rule this replaces kept the strict kernel up to ``gemma4_decode_max_keys``
# on the reasoning that the WMMA kernels tile 16 query rows wide, so one row
# wastes fifteen sixteenths of every op. That reasoning was stale twice over. A
# one-token block selects the 2-row, 8-GQA-head decode shape, so one of *two*
# rows is wasted rather than fifteen of sixteen; and the strict decode kernel's
# own grid is ``tokens * num_heads`` = 16 blocks, the same low-parallelism
# limitation the key split exists to work around, which is why its cost turns
# super-linear (0.87 ms at 4096 keys, 3.35 at 8192) while the WMMA shape stays
# nearly flat.
#
# The old bound also promised more than the launcher delivers. At head_dim 512
# the strict path cannot launch above 15616 keys -- its shared-memory validation
# takes the max of the block and decode requirements -- so a context in
# [15617, 15856] was admitted by the selection, prefilled successfully, and then
# raised on its first decode. The measured crossover is below both bounds, so
# this rule cannot reach that window.
_STRICT_DECODE_WINS_UNTIL_KEYS = 4096

# With decode-exact verification, reassociated short prefill lost two tool
# answers to truncation. Keep strict below the first clear whole-model WMMA
# win on gfx1151 (256 keys). Recheck with scripts/model_evals.py compare.
_WMMA_PREFILL_MIN_KEYS = 256


def _strict_decode_preferred(keys: int | None) -> bool:
    """Whether a one-token block should take the strict decode kernel.

    A routing decision, and a measured one -- see
    :data:`_STRICT_DECODE_WINS_UNTIL_KEYS` for the numbers and for why the rule
    it replaces was wrong twice over. An unknown key count keeps the incumbent
    routing rather than guessing: the strict kernel is the exact-tiling path,
    and a caller that did not say how many keys it has is not evidence that it
    has many.
    """

    if keys is None:
        return True
    return int(keys) <= min(_STRICT_DECODE_WINS_UNTIL_KEYS, gemma4_decode_max_keys())


def _check_prefill_shape(tokens: int, num_heads: int, num_kv_heads: int, head_dim: int) -> None:
    for name, value in (
        ("tokens", tokens),
        ("num_heads", num_heads),
        ("num_kv_heads", num_kv_heads),
        ("head_dim", head_dim),
    ):
        if int(value) <= 0:
            raise ValueError(f"{name} must be positive")
    if num_heads % num_kv_heads:
        raise ValueError(
            f"num_heads ({num_heads}) must be a multiple of num_kv_heads ({num_kv_heads})"
        )


def _check_launch(runtime: HipRuntime, err: int) -> None:
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


def attention_symbol(dtype: str, *, tokens: int, head_dim: int) -> str:
    """Select the attention entry point for one launch.

    A decode step (``tokens == 1``) runs the batched-barrier decode kernel,
    which matches the block kernel's outputs bit-for-bit at about half its
    barrier cost. Multi-token blocks keep the original block kernel.
    ``head_dim`` only has to be positive (shape validation happens in the
    launcher).
    """

    if dtype not in ("bf16", "f32"):
        raise ValueError(f"unsupported attention dtype: {dtype!r}")
    if tokens == 1:
        return _SYMBOL_DECODE_BF16 if dtype == "bf16" else _SYMBOL_DECODE_F32
    return _SYMBOL_PREFILL_BF16 if dtype == "bf16" else _SYMBOL_PREFILL_F32


def _launch_prefill(
    symbol: str,
    query_ptr: int,
    key_ptr: int,
    value_ptr: int,
    keep_mask_ptr: int,
    out_ptr: int,
    *,
    tokens: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
    keys: int | None,
    stream: int,
    library: ctypes.CDLL | None,
    runtime: HipRuntime | None,
    scratch: Gemma4AttentionScratch | None = None,
    window: int = 0,
    row_offset: int = 0,
    prefer_flash: bool = False,
    long_rows: bool = False,
) -> None:
    _check_prefill_shape(tokens, num_heads, num_kv_heads, head_dim)
    key_count = tokens if keys is None else int(keys)
    if key_count <= 0:
        raise ValueError("keys must be positive")
    gemma4_attention_shared_bytes(head_dim=head_dim, keys=key_count)
    global_logits = _resident_attention_shared_bytes(
        head_dim=head_dim, keys=key_count,
    ) > _LDS_BUDGET_BYTES
    # A decode variant's multi-row request (a verify block) is served by one
    # flash launch over the whole block, so it neither batches the rows below
    # nor takes the legacy prefill entry, which has no workspace argument.
    multi_row_flash = (
        prefer_flash
        and tokens > 1
        and flash_admits(
            tokens=tokens, head_dim=head_dim, num_heads=num_heads,
            num_kv_heads=num_kv_heads, max_tokens=FLASH_MULTI_ROW_MAX_TOKENS,
        )
        and flash_decode_engages(keys=key_count, prefer_flash=True)
    )
    if multi_row_flash:
        symbol = (
            _SYMBOL_DECODE_BF16
            if symbol in (_SYMBOL_PREFILL_BF16, _SYMBOL_DECODE_BF16)
            else _SYMBOL_DECODE_F32
        )
    if global_logits and not multi_row_flash:
        # Bound resident global scratch as well as LDS: allocating a full
        # 128-query block independently in every model layer exhausts VRAM.
        # Query rows are independent, so batches of four preserve all arithmetic
        # and reuse the same stream-owned arena across the block.
        if tokens > 4:
            owner = scratch if scratch is not None else Gemma4AttentionScratch()
            item_bytes = 2 if symbol in (_SYMBOL_PREFILL_BF16, _SYMBOL_DECODE_BF16) else 4
            try:
                for begin in range(0, tokens, 4):
                    offset = begin * num_heads * head_dim * item_bytes
                    _launch_prefill(
                        symbol, query_ptr + offset, key_ptr, value_ptr,
                        keep_mask_ptr + begin * key_count, out_ptr + offset,
                        tokens=min(4, tokens - begin), num_heads=num_heads,
                        num_kv_heads=num_kv_heads, head_dim=head_dim, scale=scale,
                        keys=key_count, stream=stream, library=library,
                        runtime=runtime, scratch=owner,
                    )
            finally:
                if scratch is None:
                    owner.close()
            return
        # The decode ABI carries owned scratch and also admits multi-row class
        # launches. The legacy prefill ABI has no workspace argument.
        symbol = (
            _SYMBOL_DECODE_BF16
            if symbol in (_SYMBOL_PREFILL_BF16, _SYMBOL_DECODE_BF16)
            else _SYMBOL_DECODE_F32
        )
    library = library or build_gemma4_attention(load=True)
    runtime = runtime or get_hip_runtime()
    if symbol in _DECODE_SYMBOLS:
        # Dimension partition: phase 1 is this same kernel stopping after pass 2
        # and writing its weights, phase 2 accumulates the weighted V sum over
        # its share of the output dimensions, and the two are disjoint. Selected
        # by context length, because the kernel's parallelism is structurally
        # low (grid = tokens * num_heads is 16 blocks on a 96-CU GPU).
        # Flash-decoding (D2) replaces it for either geometry when admitted: the
        # request names the flash route and carries its key-slice count, and the
        # workspace is sized for whichever route is larger so a host-side
        # rejection can fall through to the incumbent chain without
        # reallocating.
        #
        # ``prefer_flash`` is what lets a long *global* row make the request.
        # That row used to keep the strict route because the resident-logit
        # bound is what makes the class kernel the only route above it -- but
        # the bound describes the class kernel's owned logits, and the flash
        # kernel does not use them: it walks a key slice through the same warp
        # tree with its own partials. The preference is not implied by the
        # geometry, because the strict and batch-invariant profiles must keep
        # the exact staged chain; a production plan selects the flash variant
        # explicitly. A rejection still falls back to the class kernel on the
        # same workspace, which the caller sized as max(split, flash).
        admitted = flash_admits(
            tokens=tokens,
            head_dim=head_dim,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            max_tokens=FLASH_MULTI_ROW_MAX_TOKENS if prefer_flash else 1,
        )
        flash = (
            admitted
            and flash_decode_engages(keys=key_count, prefer_flash=prefer_flash)
            and (prefer_flash or not global_logits)
        )
        # The request carries the count the shape actually needs, not the
        # occupancy-target policy value: the global packing's per-block LDS is
        # four times the sliding packing's at the same key count, so the policy
        # cap would be rejected there and the row would leave the route. One
        # expression for the request and the workspace, so the two cannot
        # disagree.
        request_slices = (
            flash_request_slices(
                keys=key_count,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                library=library,
                long_rows=long_rows,
            )
            if flash
            else 0
        )
        flash = flash and request_slices > 0
        # The route is named, not encoded in a count: the single-kernel oracle
        # keeps the resident bound's owned-scratch class kernel, the dimension
        # partition is entered at the split threshold, and flash is the explicit
        # key-slice request with its count alongside it.
        route = (
            DECODE_ROUTE_FLASH
            if flash
            else DECODE_ROUTE_STRICT
            if global_logits or not decode_split_engages(keys=key_count)
            else DECODE_ROUTE_SPLIT
        )
        # A whole-step graph capture cannot bake the live key count into the
        # flash partitioning (it changes every position within a bucket), so
        # the session registers a per-geometry device slot holding
        # [delta, live] and stages it per replay. Inside a capture the slot is
        # passed instead, and each block re-derives the partitioning on the
        # device exactly as this launch would with the live count; outside a
        # capture the slot stays null and the arithmetic is byte-for-byte the
        # scalar path's.
        live_extent = None
        if flash and _capture_live_slots is not None:
            live_extent = _capture_live_slots.get((head_dim, num_kv_heads))
        workspace = 0
        needs_workspace = route != DECODE_ROUTE_STRICT or global_logits
        temporary = Gemma4AttentionScratch() if needs_workspace and scratch is None else None
        owner = scratch if scratch is not None else temporary
        try:
            if needs_workspace:
                need = split_workspace_bytes(
                    tokens, num_heads, key_count, library=library
                )
                if flash:
                    need = max(
                        need,
                        flash_workspace_bytes(
                            tokens, num_heads, head_dim, request_slices,
                            library=library,
                        ),
                    )
                workspace = owner.buffer(
                    need,
                    stream=stream, runtime=runtime,
                ).ptr
            fn = signed_kernel_fn(library, symbol, _ARGTYPES_DECODE, ctypes.c_int)
            err = fn(
                query_ptr,
                key_ptr,
                value_ptr,
                keep_mask_ptr,
                out_ptr,
                tokens,
                num_heads,
                num_kv_heads,
                head_dim,
                ctypes.c_float(scale),
                stream,
                key_count,
                ctypes.c_void_p(workspace),
                ctypes.c_int(route),
                ctypes.c_int(request_slices if flash else 0),
                ctypes.c_void_p(live_extent),
            )
            _check_launch(runtime, err)
        finally:
            # Convenience callers without reusable ownership release only after
            # the stream is quiescent, including a partial launch failure.
            if temporary is not None:
                temporary.close()
        return
    fn = signed_kernel_fn(library, symbol, _ARGTYPES_PREFILL, ctypes.c_int)
    err = fn(
        query_ptr,
        key_ptr,
        value_ptr,
        keep_mask_ptr,
        out_ptr,
        tokens,
        num_heads,
        num_kv_heads,
        head_dim,
        ctypes.c_float(scale),
        stream,
        key_count,
        window,
        row_offset,
    )
    _check_launch(runtime, err)


def gemma4_attention_prefill_bf16(
    query_ptr: int,
    key_ptr: int,
    value_ptr: int,
    keep_mask_ptr: int,
    out_ptr: int,
    *,
    tokens: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
    keys: int | None = None,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
    scratch: Gemma4AttentionScratch | None = None,
    window: int = 0,
    row_offset: int = 0,
) -> None:
    """Masked, ungated prefill attention over ``tokens`` queries.

    ``query`` is ``(tokens, num_heads, head_dim)`` BF16, ``key`` and ``value`` are
    ``(keys, num_kv_heads, head_dim)`` BF16, ``keep_mask`` is a
    ``(tokens, keys)`` uint8 keep-mask, and ``out`` is
    ``(tokens, num_heads, head_dim)`` BF16. Pass ``scale=1.0`` for Gemma 4.

    ``keys`` defaults to ``tokens``, which is the dense prefill case where the
    block being attended is the block of queries. Passing a larger ``keys`` with
    ``key``/``value`` pointing at a KV cache gives the decode step: one query row
    attending over the live context. At ``tokens == 1`` this routes to the
    decode kernel (:func:`attention_symbol`); its output is bit-identical to the
    block kernel's.

    ``window`` and ``row_offset`` let a row skip its leading masked columns.
    ``row_offset`` is the block's start in the mask's column frame, so row
    ``t``'s own position is ``row_offset + t``; with ``window > 0`` the walk
    starts at column ``max(0, row_offset + t - window + 1)``. That is only
    sound when the mask is zero below that column, which a sliding causal mask
    guarantees and an arbitrary caller-supplied mask does not -- so ``window``
    defaults to 0, meaning no promise and a walk from column 0.
    """

    _launch_prefill(
        attention_symbol("bf16", tokens=tokens, head_dim=head_dim),
        query_ptr,
        key_ptr,
        value_ptr,
        keep_mask_ptr,
        out_ptr,
        tokens=tokens,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        scale=scale,
        keys=keys,
        stream=stream,
        library=library,
        runtime=runtime,
        scratch=scratch,
        window=window,
        row_offset=row_offset,
    )


def gemma4_attention_prefill_f32(
    query_ptr: int,
    key_ptr: int,
    value_ptr: int,
    keep_mask_ptr: int,
    out_ptr: int,
    *,
    tokens: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
    keys: int | None = None,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
    scratch: Gemma4AttentionScratch | None = None,
    window: int = 0,
    row_offset: int = 0,
) -> None:
    """F32 entry point, for validating against the f32 CPU reference.

    The reference works in f32, so comparing through a BF16 round trip would
    measure the rounding rather than the kernel. Routed like the BF16 wrapper:
    ``tokens == 1`` selects the decode kernel. ``window``/``row_offset`` carry
    the same meaning as in :func:`gemma4_attention_prefill_bf16`.
    """

    _launch_prefill(
        attention_symbol("f32", tokens=tokens, head_dim=head_dim),
        query_ptr,
        key_ptr,
        value_ptr,
        keep_mask_ptr,
        out_ptr,
        tokens=tokens,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        scale=scale,
        keys=keys,
        stream=stream,
        library=library,
        runtime=runtime,
        scratch=scratch,
        window=window,
        row_offset=row_offset,
    )


def _decode_flash_bf16(
    query_ptr: int,
    key_ptr: int,
    value_ptr: int,
    keep_mask_ptr: int,
    out_ptr: int,
    *,
    tokens: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
    keys: int | None = None,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
    scratch: Gemma4AttentionScratch | None = None,
    window: int = 0,
    row_offset: int = 0,
    long_rows: bool = False,
) -> None:
    """Shared body of the two flash decode variants; ``long_rows`` picks the slicing."""

    key_count = tokens if keys is None else int(keys)
    library = library or build_gemma4_attention(load=True)
    slices = flash_request_slices(
        keys=key_count,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        library=library,
        long_rows=long_rows,
    )
    if not slices or not flash_serves(
        tokens=tokens,
        keys=key_count,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        slices=slices,
        library=library,
    ):
        if not gemma4_attention_resident_overflows(head_dim=head_dim, keys=key_count):
            # A short row the flash kernel cannot serve keeps the native
            # launch; the staged singleton below is the long global row's
            # chain and was verified only there.
            return gemma4_attention_prefill_bf16(
                query_ptr, key_ptr, value_ptr, keep_mask_ptr, out_ptr,
                tokens=tokens, num_heads=num_heads, num_kv_heads=num_kv_heads,
                head_dim=head_dim, scale=scale, keys=keys, stream=stream,
                library=library, runtime=runtime, scratch=scratch,
                window=window, row_offset=row_offset,
            )
        # Deferred: gemma4_attention_staged imports this module's scratch type,
        # so a module-level import here would be circular.
        from .gemma4_attention_staged import gemma4_attention_staged_bf16

        return gemma4_attention_staged_bf16(
            query_ptr,
            key_ptr,
            value_ptr,
            keep_mask_ptr,
            out_ptr,
            tokens=tokens,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            scale=scale,
            keys=keys,
            stream=stream,
            library=library,
            runtime=runtime,
            scratch=scratch,
            window=window,
            row_offset=row_offset,
        )

    # Reaches the private launcher rather than the public wrapper: the wrapper's
    # keyword set is the layer's shared call-site contract, which two tests pin
    # against the other attention launchers, and a decode-only route preference
    # is not part of it. Same symbol choice the wrapper makes for a bf16 launch.
    _launch_prefill(
        attention_symbol("bf16", tokens=tokens, head_dim=head_dim),
        query_ptr,
        key_ptr,
        value_ptr,
        keep_mask_ptr,
        out_ptr,
        tokens=tokens,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        scale=scale,
        keys=keys,
        stream=stream,
        library=library,
        runtime=runtime,
        scratch=scratch,
        window=window,
        row_offset=row_offset,
        prefer_flash=True,
        long_rows=long_rows,
    )


def gemma4_attention_decode_flash_bf16(
    query_ptr: int,
    key_ptr: int,
    value_ptr: int,
    keep_mask_ptr: int,
    out_ptr: int,
    *,
    tokens: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
    keys: int | None = None,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
    scratch: Gemma4AttentionScratch | None = None,
    window: int = 0,
    row_offset: int = 0,
) -> None:
    """Decode attention that asks for key-sliced flash on a long global row.

    Registered as the ``gemma4_flash`` decode-attention variant and identical to
    :func:`gemma4_attention_prefill_bf16` except that it reaches the launcher
    with the ``prefer_flash`` request. That request is what makes a global row
    past the resident-logit bound ask for the key-sliced route instead of the
    owned-scratch class kernel, and it is the only way that route is reachable:
    the request is what a profile selects, not something the geometry implies.
    A row short enough to keep its logits resident stays on the class kernel
    under every profile.

    A preference, not a promise. The flash route's per-block LDS logits are four
    times larger for the global packing than for the sliding one, so the default
    slice policy's cap is a tighter limit here: the request count is refitted
    from the kernel's own export, and if even that cannot serve the shape the
    call falls back to the staged singleton -- the chain this route replaced --
    rather than to the owned-scratch class kernel, which is slower than both at
    long context. Either way the fallback keeps working arithmetic and only the
    route changes.
    """
    _decode_flash_bf16(
        query_ptr, key_ptr, value_ptr, keep_mask_ptr, out_ptr,
        tokens=tokens, num_heads=num_heads, num_kv_heads=num_kv_heads,
        head_dim=head_dim, scale=scale, keys=keys, stream=stream, library=library,
        runtime=runtime, scratch=scratch, window=window, row_offset=row_offset,
        long_rows=False,
    )


def gemma4_attention_decode_flash_long_bf16(
    query_ptr: int,
    key_ptr: int,
    value_ptr: int,
    keep_mask_ptr: int,
    out_ptr: int,
    *,
    tokens: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
    keys: int | None = None,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
    scratch: Gemma4AttentionScratch | None = None,
    window: int = 0,
    row_offset: int = 0,
) -> None:
    """The ``gemma4_flash`` route with the long-row slice count.

    Same kernels and admission as :func:`gemma4_attention_decode_flash_bf16`;
    the request carries :func:`flash_long_row_slices` instead of the default
    policy count, so a row past 8192 keys is cut into more, shorter slices. The
    arithmetic differs from ``gemma4_flash`` only in where the slice boundaries
    fall, which the combine pass's max-rescale makes exact in reals.
    """
    _decode_flash_bf16(
        query_ptr, key_ptr, value_ptr, keep_mask_ptr, out_ptr,
        tokens=tokens, num_heads=num_heads, num_kv_heads=num_kv_heads,
        head_dim=head_dim, scale=scale, keys=keys, stream=stream, library=library,
        runtime=runtime, scratch=scratch, window=window, row_offset=row_offset,
        long_rows=True,
    )


def gemma4_attention_prefill_aotriton(
    query_ptr: int,
    key_ptr: int,
    value_ptr: int,
    out_ptr: int,
    *,
    tokens: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
    keys: int | None = None,
    window_left: int | None = None,
    window_right: int | None = None,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
    scratch: Gemma4AttentionScratch | None = None,
) -> None:
    """Causal prefill attention through the vendored AOTriton flash kernel.

    The same tensors as :func:`gemma4_attention_prefill_bf16` except that there
    is no ``keep_mask``: this path takes only the causal geometry. **The caller
    is asserting that the mask the exact kernel would read is exactly
    ``key <= query``.** A sliding-window mask is causal only while the window is
    at least as wide as the attended range, which is why the layer computes that
    condition rather than inferring it here.

    The arithmetic is not the exact kernel's: AOTriton runs the standard flash
    online softmax over key tiles, so the row maximum, the denominator and the
    value accumulation are associated differently. It is a numerically
    equivalent formulation, not a bit-identical one, and it carries its own
    execution-profile gate.

    ``query`` is ``(tokens, num_heads, head_dim)`` BF16, ``key``/``value`` are
    ``(keys, num_kv_heads, head_dim)`` BF16, and ``out`` is
    ``(tokens, num_heads, head_dim)`` BF16. ``scale`` is Gemma 4's
    ``geometry.scale`` (1.0).
    """

    from hipengine.core.dtype import DType
    from hipengine.kernels.hip_gfx1100.attention.aotriton_wrap import (
        aotriton_attn_fwd_v3_compact_varlen,
        tensor1,
        tensor2,
        tensor4,
    )

    _check_prefill_shape(tokens, num_heads, num_kv_heads, head_dim)
    if int(head_dim) not in _AOTRITON_PREFILL_HEAD_DIMS:
        raise ValueError(
            f"AOTriton prefill has no vendored image for head_dim {head_dim}; "
            f"available: {list(_AOTRITON_PREFILL_HEAD_DIMS)}"
        )
    if tokens <= 1:
        raise ValueError("AOTriton prefill requires more than one query row")
    key_count = tokens if keys is None else int(keys)
    if key_count <= 0:
        raise ValueError("keys must be positive")
    if key_count < tokens:
        raise ValueError("keys must cover the query rows")
    runtime = runtime or get_hip_runtime()
    library = library or aotriton_prefill_library()

    temporary = Gemma4AttentionScratch() if scratch is None else None
    owner = scratch if scratch is not None else temporary
    try:
        lse = owner.named_buffer(
            "aotriton_lse", num_heads * tokens * 4, stream=stream, runtime=runtime
        )
        atomic = owner.named_buffer(
            "aotriton_atomic", 4, stream=stream, runtime=runtime
        )
        cu_q = owner.upload_u32_pair(
            "aotriton_cu_q", (0, tokens), stream=stream, runtime=runtime
        )
        cu_k = owner.upload_u32_pair(
            "aotriton_cu_k", (0, key_count), stream=stream, runtime=runtime
        )

        # Q and out are both ``(tokens, heads, head_dim)`` contiguous, and K/V are
        # ``(keys, kv_heads, head_dim)`` contiguous. AOTriton wants rank-4 views,
        # so the leading batch axis is a size-1 axis over the same bytes.
        q_tensor = tensor4(
            query_ptr,
            (1, num_heads, tokens, head_dim),
            (num_heads * head_dim * tokens, head_dim, num_heads * head_dim, 1),
            DType.BF16,
        )
        kv_strides = (
            num_kv_heads * head_dim * key_count,
            head_dim,
            num_kv_heads * head_dim,
            1,
        )
        k_tensor = tensor4(
            key_ptr, (1, num_kv_heads, key_count, head_dim), kv_strides, DType.BF16
        )
        v_tensor = tensor4(
            value_ptr, (1, num_kv_heads, key_count, head_dim), kv_strides, DType.BF16
        )
        out_tensor = tensor4(
            out_ptr,
            (1, num_heads, tokens, head_dim),
            (num_heads * head_dim * tokens, head_dim, num_heads * head_dim, 1),
            DType.BF16,
        )
        lse_tensor = tensor2(lse.ptr, (num_heads, tokens), (tokens, 1), DType.FP32)
        cu_q_tensor = tensor1(cu_q.ptr, (2,), (1,), DType.INT32)
        cu_k_tensor = tensor1(cu_k.ptr, (2,), (1,), DType.INT32)

        # V3 is the wrapper that carries bottom-right-aligned causal semantics,
        # which is what a query block that is a suffix of the attended range
        # needs. The persistent atomic counter is zeroed by the shim before the
        # launch.
        # Window bounds are forwarded only when the caller supplies them. With
        # neither set nothing extra is passed and the wrapper's own defaults
        # apply, so the production path is unchanged by this signature.
        window_kwargs: dict[str, int] = {}
        if window_left is not None:
            window_kwargs["window_left"] = window_left
        if window_right is not None:
            window_kwargs["window_right"] = window_right

        aotriton_attn_fwd_v3_compact_varlen(
            q_tensor,
            k_tensor,
            v_tensor,
            cu_q_tensor,
            cu_k_tensor,
            lse_tensor,
            out_tensor,
            persistent_atomic_counter_ptr=atomic.ptr,
            max_seqlen_q=tokens,
            max_seqlen_k=key_count,
            sm_scale=float(scale),
            is_causal=True,
            **window_kwargs,
            stream=stream,
            library=library,
            runtime=runtime,
        )
    finally:
        if temporary is not None:
            temporary.close()


def register_gemma4_attention_kernels(*, replace: bool = False) -> None:
    """Register the Gemma 4 prefill attention family against the four-axis registry.

    ``gemma4_plain`` is the correctness-first block kernel, which accepts any
    shape; ``gemma4_tiled`` is the head_dim 512 flash path. The two are
    disjoint by shape, so registration order never decides between them -- the
    layer routes by capability and falls back to ``gemma4_plain`` for anything
    the tiled kernel cannot execute.
    """

    from hipengine.kernels.hip_gfx1100.gemma4.gemma4_attention_tiled import (
        gemma4_attention_prefill_tiled,
    )

    for quant in PREFILL_ATTENTION_QUANTS:
        register(
            KernelKey("hip_gfx1100", "prefill_attention", quant, PREFILL_ATTENTION_PLAIN),
            gemma4_attention_prefill_bf16,
            replace=replace,
        )
        register(
            KernelKey("hip_gfx1100", "prefill_attention", quant, "gemma4_tiled"),
            gemma4_attention_prefill_tiled,
            replace=replace,
        )


# --- prefill-attention variant selection -----------------------------------
#
# The strict kernel is the family's only unconditional entry point. Two WMMA
# flash prefills exist (``gemma4_wmma_flash`` for the sliding geometry and
# ``gemma4_wmma_flash_full`` for the full one) and an execution profile may
# select either. Selection is a capability match against what each variant
# declares it implements -- never a model name, artifact path, hash, or an
# enumerated list of known-good inputs -- and a miss falls back to the strict
# kernel with a reason rather than raising, because a profile is a performance
# decision and not a licence to fail a request.

PREFILL_ATTENTION_PLAIN = "gemma4_plain"
PREFILL_ATTENTION_STAGED = "gemma4_staged"
PREFILL_ATTENTION_WMMA_FLASH = "gemma4_wmma_flash"
PREFILL_ATTENTION_WMMA_FLASH_FULL = "gemma4_wmma_flash_full"
PREFILL_ATTENTION_QUANTS = ("gguf_q4_k_m", "gguf_q4_k_xl", "gguf_q8_0", "gguf")

# --- the one-token global decode scope --------------------------------------
#
# A second, narrower registration of the same two launchers, under its own layer
# key, so a production profile can prefer the staged singleton for the long
# global decode step while leaving the prefill-attention scope untouched. It is
# resolved through the registry like any other kernel: the layer asks for the
# key and runs whatever is registered there, so a test (or a future candidate)
# can replace the callable and have the layer run it.
#
# The quant axis is structural, not the artifact's weight quant: the decode
# kernels are quant-independent BF16 attention, exactly as the INT8 attention
# consumer is keyed by ``int8_per_token_head``. One key names the scope for every
# artifact the backend serves, rather than enumerating weight quants.
DECODE_ATTENTION_LAYER = "decode_attention"
DECODE_ATTENTION_QUANT = "gemma4_decode_attention"
DECODE_ATTENTION_PLAIN = PREFILL_ATTENTION_PLAIN
DECODE_ATTENTION_STAGED = PREFILL_ATTENTION_STAGED
# A third registration under the same key: the key-sliced flash route, which a
# production plan prefers for the long one-token global decode step. It is a
# distinct variant rather than the staged candidate's behaviour because the two
# differ in arithmetic (flash reassociates across key slices; staged is
# bit-exact with the native class kernel) and strict/batch-invariant must keep
# the exact one.
DECODE_ATTENTION_FLASH = "gemma4_flash"
# The same route with the long-row slice count (``flash_long_row_slices``): a
# separate variant because the slice boundaries change the arithmetic, so a plan
# opts into it by name.
DECODE_ATTENTION_FLASH_LONG = "gemma4_flash_long"

# --- the multi-row sliding prefill scope -------------------------------------
#
# A third registration of the same two launchers, under its own layer key, so a
# production profile can prefer the staged multi-row candidate for a sliding
# prefill block the tiled and AOTriton routes refuse. That block is exactly what
# the layer's native/exact attention call site serves, so the preference is
# consumed only there and never touches the tiled, AOTriton, or
# profile-selected prefill variants -- the existing ``prefill_attention`` scope
# runs before the route split and would bypass it, which is why this is a
# separate key rather than a reuse of that one.
#
# The quant axis is structural, not the artifact's weight quant, exactly as the
# decode scope's is: the kernels are quant-independent BF16 attention. One key
# names the scope for every artifact the backend serves.
EXACT_PREFILL_ATTENTION_LAYER = "exact_prefill_attention"
EXACT_PREFILL_ATTENTION_QUANT = "gemma4_exact_prefill_attention"
EXACT_PREFILL_ATTENTION_PLAIN = PREFILL_ATTENTION_PLAIN
EXACT_PREFILL_ATTENTION_STAGED = PREFILL_ATTENTION_STAGED


def _requested_variants(requested: str | Sequence[str] | None) -> tuple[str, ...]:
    """Normalise a profile request into an ordered tuple of variant names."""

    if requested is None:
        return ()
    if isinstance(requested, str):
        return (requested,) if requested else ()
    return tuple(str(name) for name in requested if name)


@dataclass(frozen=True, slots=True)
class PrefillAttentionSelection:
    """One resolved prefill-attention launcher plus why it was chosen."""

    variant: str
    launcher: Callable[..., int]
    requested_variant: str | Sequence[str] | None
    reason: str

    @property
    def is_strict(self) -> bool:
        return self.variant in (PREFILL_ATTENTION_PLAIN, PREFILL_ATTENTION_STAGED)

    def describe(self) -> str:
        """One line naming the variant and the reason, for diagnostics."""

        requested = _requested_variants(self.requested_variant)
        return (
            f"prefill_attention={self.variant} "
            f"requested={','.join(requested) or PREFILL_ATTENTION_PLAIN} "
            f"({self.reason})"
        )


def _select_prefill_attention(
    *,
    requested_variant: str | Sequence[str] | None = None,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    tokens: int | None = None,
    keys: int | None = None,
) -> PrefillAttentionSelection:
    """Resolve a prefill-attention variant for one head geometry.

    ``requested_variant`` is what an execution profile selected -- one variant
    name or an ordered tuple of them, or ``None`` for the strict kernel. Each
    candidate is admitted only where it declares the geometry implemented; the
    first that matches wins. Every other input keeps the strict kernel, which
    covers every geometry the family serves.

    ``tokens`` is the query-block width of the call being served, and a block of
    one is a decode step. The strict path has a dedicated decode kernel for that
    case (see :func:`gemma4_attention_prefill_bf16`), and which of the two a
    one-token block takes is a **measured** routing decision: the strict kernel
    is faster below :data:`_STRICT_DECODE_WINS_UNTIL_KEYS` and the WMMA decode
    shape is faster above it, by a margin that grows super-linearly. ``None``
    means the caller is asking about the geometry alone and accepts the
    multi-row answer.
    """

    requests = _requested_variants(requested_variant)
    if not requests or requests == (PREFILL_ATTENTION_PLAIN,):
        return PrefillAttentionSelection(
            variant=PREFILL_ATTENTION_PLAIN,
            launcher=gemma4_attention_prefill_bf16,
            requested_variant=requested_variant,
            reason="strict",
        )
    # The measured decode crossover applies to every request set: the strict
    # decode kernel is faster than the staged singleton below
    # `_STRICT_DECODE_WINS_UNTIL_KEYS` even when staged is requested (A/B at
    # 512 keys, 2026-10-07: strict decode 34.64 vs singleton 32.33 tok/s,
    # identical token IDs, promoted-build prefill on both arms). Above the
    # crossover the singleton wins, so a staged entry in the request set
    # serves one-token blocks there.
    if (tokens is not None and tokens <= 1 and _strict_decode_preferred(keys)):
        return PrefillAttentionSelection(
            variant=PREFILL_ATTENTION_PLAIN,
            launcher=gemma4_attention_prefill_bf16,
            requested_variant=requested_variant,
            reason=(
                f"decode: a {tokens}-token block routes to the decode kernel, "
                f"which is the faster path at {keys} keys"
                if keys is not None
                else f"decode: a {tokens}-token block routes to the decode kernel"
            ),
        )
    # Only the combined production request has a short-context fallback.
    # An explicit WMMA candidate stays measurable. Use the live key count,
    # not the query width: a short tail can attend to thousands of keys.
    if (tokens is not None and tokens > 1 and keys is not None
            and keys < _WMMA_PREFILL_MIN_KEYS
            and PREFILL_ATTENTION_STAGED in requests
            and (PREFILL_ATTENTION_WMMA_FLASH in requests
                 or PREFILL_ATTENTION_WMMA_FLASH_FULL in requests)):
        return PrefillAttentionSelection(
            variant=PREFILL_ATTENTION_PLAIN,
            launcher=gemma4_attention_prefill_bf16,
            requested_variant=requested_variant,
            reason=f"short prefill: strict attention at {keys} keys",
        )
    # A one-token block is a decode step. The 2026-10-07 promotion pairs the
    # WMMA prefill candidates with the strict-parity staged singleton for
    # decode: when the request set offers staged alongside the WMMA entries,
    # a decode step skips the WMMA decode shapes and resolves to staged, which
    # is bit-exact to the strict family and the measured decode path. An
    # explicit WMMA-only request still takes the WMMA decode shape -- the
    # request is the product surface, and it runs or names its miss.
    ordered = requests
    if (tokens is not None and tokens <= 1
            and PREFILL_ATTENTION_STAGED in requests):
        ordered = tuple(
            v for v in requests
            if v not in (PREFILL_ATTENTION_WMMA_FLASH, PREFILL_ATTENTION_WMMA_FLASH_FULL)
        )
    refusals: list[str] = []
    for request in ordered:
        if request == PREFILL_ATTENTION_PLAIN:
            return PrefillAttentionSelection(
                variant=PREFILL_ATTENTION_PLAIN,
                launcher=gemma4_attention_prefill_bf16,
                requested_variant=requested_variant,
                reason="strict",
            )
        if request == PREFILL_ATTENTION_STAGED:
            from .gemma4_attention_staged import gemma4_attention_staged_bf16, staged_plan

            try:
                staged_plan(tokens=1 if tokens is None else tokens,
                            keys=1 if keys is None else keys,
                            num_heads=num_heads, num_kv_heads=num_kv_heads,
                            head_dim=head_dim)
            except (ValueError, NotImplementedError) as miss:
                refusals.append(f"{PREFILL_ATTENTION_STAGED}: {miss}")
                continue
            return PrefillAttentionSelection(
                variant=PREFILL_ATTENTION_STAGED,
                launcher=gemma4_attention_staged_bf16,
                requested_variant=requested_variant,
                reason="strict staged capability match",
            )
        if request == PREFILL_ATTENTION_WMMA_FLASH:
            # Imported here so the candidate's module -- and the build of its
            # .so -- is only reached once something actually asks for it.
            from .gemma4_attention_prefill_wmma import (
                gemma4_attention_prefill_wmma_bf16,
                gemma4_attention_prefill_wmma_supported,
            )

            if gemma4_attention_prefill_wmma_supported(
                num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim
            ):
                return PrefillAttentionSelection(
                    variant=PREFILL_ATTENTION_WMMA_FLASH,
                    launcher=gemma4_attention_prefill_wmma_bf16,
                    requested_variant=requested_variant,
                    reason="capability match",
                )
            refusals.append(
                f"{PREFILL_ATTENTION_WMMA_FLASH} implements head_dim "
                f"{HEAD_DIM_WMMA} with GQA ratio {GQA_RATIO_WMMA}, got head_dim "
                f"{head_dim} with {num_heads}q/{num_kv_heads}kv"
            )
            continue
        if request == PREFILL_ATTENTION_WMMA_FLASH_FULL:
            from .gemma4_attention_prefill_wmma_full import (
                gemma4_attention_prefill_wmma_full_bf16,
                gemma4_attention_prefill_wmma_full_supported,
            )

            if gemma4_attention_prefill_wmma_full_supported(
                num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim
            ):
                return PrefillAttentionSelection(
                    variant=PREFILL_ATTENTION_WMMA_FLASH_FULL,
                    launcher=gemma4_attention_prefill_wmma_full_bf16,
                    requested_variant=requested_variant,
                    reason="capability match",
                )
            refusals.append(
                f"{PREFILL_ATTENTION_WMMA_FLASH_FULL} implements head_dim "
                f"{HEAD_DIM_WMMA_FULL} with GQA ratio {GQA_RATIO_WMMA_FULL}, got "
                f"head_dim {head_dim} with {num_heads}q/{num_kv_heads}kv"
            )
            continue
        refusals.append(f"unknown variant {request!r}")
    return PrefillAttentionSelection(
        variant=PREFILL_ATTENTION_PLAIN,
        launcher=gemma4_attention_prefill_bf16,
        requested_variant=requested_variant,
        reason="capability miss: " + "; ".join(refusals),
    )


# Each candidate's declared geometry, mirrored so the refusals above can name it
# without importing the candidate's module.
HEAD_DIM_WMMA = 256
GQA_RATIO_WMMA = 2
HEAD_DIM_WMMA_FULL = 512
GQA_RATIO_WMMA_FULL = 8

# One line per distinct (variant, head_dim), on stderr, when asked. The profile
# resolves to a *request*; only the layer knows the geometry, so this is the
# only place that can report what actually ran. A path that silently falls back
# while passing its own targeted test is a defect, and this is what makes the
# fallback visible.
PREFILL_ATTENTION_LOG_ENV = "HIPENGINE_GEMMA4_PREFILL_ATTENTION_LOG"
_logged_selections: set[tuple[str, int]] = set()


def select_prefill_attention(
    *,
    requested_variant: str | Sequence[str] | None = None,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    tokens: int | None = None,
    keys: int | None = None,
) -> PrefillAttentionSelection:
    """Resolve a prefill-attention variant for one head geometry, and report it.

    The selection itself is :func:`_select_prefill_attention`; this wrapper adds
    the one-shot diagnostic the log env var turns on. ``tokens`` and ``keys`` are
    passed through: see that function for why a one-token block keeps the strict
    kernel while the decode kernel can hold the keys, and takes a candidate when
    it cannot.
    """

    selection = _select_prefill_attention(
        requested_variant=requested_variant,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        tokens=tokens,
        keys=keys,
    )
    if os.environ.get(PREFILL_ATTENTION_LOG_ENV, "").strip():
        marker = (selection.variant, int(head_dim))
        if marker not in _logged_selections:
            _logged_selections.add(marker)
            print(
                f"[gemma4-attention] {selection.describe()} "
                f"{num_heads}q/{num_kv_heads}kv head_dim={head_dim}",
                file=sys.stderr,
                flush=True,
            )
    return selection
