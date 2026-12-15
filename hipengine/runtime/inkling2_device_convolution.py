"""Per-sequence device ownership for Inkling 2 short convolutions."""

from contextlib import ExitStack
from math import sqrt
from threading import Lock

import numpy as np

from hipengine.core.hip import HipMemcpyKind, capture_stream
from hipengine.core.memory import free, malloc
from hipengine.loading.inkling2_activation_transfer import Inkling2ActivationTransfer


class Inkling2DeviceConvolutionTaps:
    """Read-only device taps for sessions borrowing the same model weights."""

    def __init__(self, runtime):
        self.rt = runtime
        self._owner = ExitStack()
        self._pointers = {}
        self._lock = Lock()
        self._closed = False

    def pointer(self, visit, name, taps):
        key = visit, name
        with self._lock:
            if self._closed:
                raise RuntimeError("Inkling 2 convolution taps are closed")
            if key not in self._pointers:
                host = np.ascontiguousarray(taps, dtype=np.float32)
                buf = malloc(host.nbytes, runtime=self.rt)
                try:
                    self.rt.memcpy(buf.ptr, host.ctypes.data, host.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
                except BaseException:
                    free(buf, runtime=self.rt)
                    raise
                self._owner.callback(free, buf, runtime=self.rt)
                self._pointers[key] = buf.ptr
            return self._pointers[key]

    def close(self):
        with self._lock:
            self._closed = True
            self._pointers.clear()
            self._owner.close()


class Inkling2DeviceConvolution:
    def __init__(self, *, runtime, launch, channels, width, launch_block=None, launch_dynamic=None,
                 launch_residual=None, launch_commit=None, tap_cache=None):
        if channels <= 0 or width <= 0:
            raise ValueError("Inkling 2 convolution geometry must be positive")
        self.rt, self.launch, self.launch_block = runtime, launch, launch_block
        self.launch_dynamic = launch_dynamic
        self.launch_commit = launch_commit
        # Convolves one row and adds the residual that follows it, into an output of its own.
        self.launch_residual = launch_residual
        self.channels, self.width = channels, width
        self.histories = {}
        self._block_scratch = None
        self._conv_scratch = None
        self.closed = False
        with ExitStack() as owner:
            if tap_cache is None:
                tap_cache = Inkling2DeviceConvolutionTaps(runtime)
                owner.callback(tap_cache.close)
            self._tap_cache = tap_cache
            self.transfer = Inkling2ActivationTransfer(runtime)
            owner.callback(self.transfer.close)

            def allocate(size):
                buf = malloc(size, runtime=runtime)
                owner.callback(free, buf, runtime=runtime)
                return buf.ptr

            self.staging = np.empty(2 * channels * (1 + width), dtype=np.float32)
            self.input = allocate(self.staging.nbytes)
            self.out = allocate(2 * channels * 4)
            self.owner = owner.pop_all()

    def _history(self, visit, name, shape, taps):
        if self.closed:
            raise RuntimeError("Inkling 2 convolution state is closed")
        if len(shape) != 1 or not 0 < shape[0] <= self.channels or taps.shape != (shape[0], self.width):
            raise ValueError("Inkling 2 convolution input and taps do not match session geometry")
        channels, = shape
        key = visit, name
        if key not in self.histories:
            buf = malloc(channels * self.width * 4, runtime=self.rt)
            self.owner.callback(free, buf, runtime=self.rt)
            self.rt.memset(buf.ptr, 0, buf.nbytes)
            self.histories[key] = buf
        history = self.histories[key]
        if history.nbytes != channels * self.width * 4:
            raise ValueError("Inkling 2 convolution history geometry changed")
        return history

    def decode_kv_inputs(self, visit, kt, vt, *, dynamic):
        """Borrow this visit's live histories and immutable taps for one committed row."""
        histories = tuple(self._history(visit, name, (len(taps),), taps).ptr
                          for name, taps in (('k', kt), ('v', vt)))
        fixed = self._static_tap_ptr(visit, 'k', kt), self._static_tap_ptr(visit, 'v', vt)
        return dict(histories=histories, fixed=fixed, taps=self.width, scale=self._scale(dynamic))

    def static_inputs(self, visit, name, taps):
        """Borrow state for a committed projection with a static convolution epilogue."""
        history = self._history(visit, name, (len(taps),), taps)
        return history.ptr, self._static_tap_ptr(visit, name, taps), self.width, self._scale(False)

    def _snapshot(self, history, position, undo):
        if undo is not None:
            undo.device(position, self.rt, history.ptr, history.nbytes)

    def _pack(self, x, taps, offset=0):
        channels = x.size
        end = offset + channels * (1 + self.width)
        self.staging[offset:offset + channels] = x
        self.staging[offset + channels:end].reshape(channels, self.width)[...] = taps
        return end

    def _scale(self, dynamic):
        return 1 / sqrt((2 if dynamic else 1) * self.width + 1)

    def step(self, visit, name, x, taps, *, dynamic=False, position=0, undo=None):
        history = self._history(visit, name, x.shape, taps)
        self._snapshot(history, position, undo)
        out = np.empty(x.size, dtype=np.float32)
        used = self._pack(x, taps)
        with self.transfer.exchange(self.input, self.out, self.staging[:used], out, pinned=True):
            self.launch(history.ptr, self.input, self.input + out.nbytes, self.out,
                        x.size, self.width, self._scale(dynamic))
        return out

    def step_kv(self, visit, k, v, kt, vt, *, dynamic=False, position=0, undo=None):
        if k.ndim == 2:
            if k.shape != v.shape or not len(k):
                raise ValueError("Inkling 2 K/V convolution block shapes differ or are empty")
            if self.launch_block is not None and (undo is None or len(k) > 1):
                return self._step_kv_block(visit, k, v, kt, vt, dynamic, position=position, undo=undo)
            pair = [self.step_kv(visit, kr, vr, kt[i] if dynamic else kt, vt[i] if dynamic else vt,
                                 dynamic=dynamic, position=position + i, undo=undo)
                    for i, (kr, vr) in enumerate(zip(k, v, strict=True))]
            return tuple(np.stack(rows) for rows in zip(*pair, strict=True))
        kh = self._history(visit, "k", k.shape, kt)
        vh = self._history(visit, "v", v.shape, vt)
        self._snapshot(kh, position, undo)
        self._snapshot(vh, position, undo)
        end_k = self._pack(k, kt)
        end_v = self._pack(v, vt, end_k)
        out = np.empty(k.size + v.size, dtype=np.float32)
        kbytes = k.size * out.itemsize
        vptr = self.input + end_k * out.itemsize
        scale = self._scale(dynamic)
        with self.transfer.exchange(self.input, self.out, self.staging[:end_v], out, pinned=True):
            self.launch(kh.ptr, self.input, self.input + kbytes, self.out, k.size, self.width, scale)
            self.launch(vh.ptr, vptr, vptr + v.size * out.itemsize, self.out + kbytes, v.size, self.width, scale)
        return out[:k.size], out[k.size:]

    def _step_kv_block(self, visit, k, v, kt, vt, dynamic, *, position=0, undo=None):
        rows, channels = k.shape
        tap_shape = ((rows,) if dynamic else ()) + (channels, self.width)
        if kt.shape != tap_shape or vt.shape != tap_shape:
            raise ValueError("Inkling 2 K/V convolution block taps do not match its geometry")
        kh = self._history(visit, "k", (channels,), kt[0] if dynamic else kt)
        vh = self._history(visit, "v", (channels,), vt[0] if dynamic else vt)
        active = np.concatenate((k.ravel(), kt.ravel(), v.ravel(), vt.ravel()), dtype=np.float32)
        if undo is not None:
            saved = [(h.ptr, undo.snapshot(self.rt, h.ptr, h.nbytes)) for h in (kh, vh)]
            # The packed input owns its data even after the caller reuses the source rows.
            keys, key_taps, values, value_taps = np.split(active, (k.size, k.size + kt.size, k.size + kt.size + v.size))

            def restore(keep):
                for ptr, snapshot in saved:
                    self.rt.memcpy(ptr, snapshot.ptr, snapshot.nbytes, HipMemcpyKind.DEVICE_TO_DEVICE)
                if keep:
                    taps = [a.reshape(tap_shape) for a in (key_taps, value_taps)]
                    self._step_kv_block(visit, keys.reshape(rows, channels)[:keep], values.reshape(rows, channels)[:keep],
                                        *(a[:keep] if dynamic else a for a in taps), dynamic)

            undo.block(position, rows, restore)
        result = np.empty((2, rows, channels), dtype=np.float32)
        need = active.nbytes + result.nbytes
        scratch = self._reserve_block_scratch(need)
        inp, out = scratch.ptr, scratch.ptr + active.nbytes
        row_bytes = rows * channels * active.itemsize
        vptr = inp + row_bytes + kt.size * active.itemsize
        scale = self._scale(dynamic)
        with self.transfer.exchange(inp, out, active, result, pinned=True):
            self.launch_block(kh.ptr, inp, inp + row_bytes, out, channels, self.width, scale, rows,
                              dynamic_taps=dynamic)
            self.launch_block(vh.ptr, vptr, vptr + row_bytes, out + row_bytes, channels, self.width, scale, rows,
                              dynamic_taps=dynamic)
        return result[0], result[1]

    def _conv_output(self, nbytes):
        """Device output of a block convolution that is applied in place."""
        scratch = self._conv_scratch
        if scratch is None or scratch.nbytes < nbytes:
            self._close_conv_scratch()
            self._conv_scratch = scratch = malloc(1 << (nbytes - 1).bit_length(), runtime=self.rt)
        return scratch

    def _copy_back(self, dst, src, nbytes):
        self.rt.memcpy_async(dst, src, nbytes, HipMemcpyKind.DEVICE_TO_DEVICE, capture_stream())

    def _reserve_block_scratch(self, nbytes):
        scratch = self._block_scratch
        if scratch is None or scratch.nbytes < nbytes:
            self._close_block_scratch()
            self._block_scratch = scratch = malloc(1 << (nbytes - 1).bit_length(), runtime=self.rt)
        return scratch

    def step_static_block(self, visit, name, x, taps, *, position=0, undo=None):
        """Exchange an activation block once and convolve it in place."""
        if x.ndim != 2 or not all(x.shape):
            raise ValueError("Inkling 2 static convolution block expects nonempty rows")
        self._history(visit, name, x.shape[1:], taps)
        active = np.ascontiguousarray(x, dtype=np.float32)
        result = np.empty_like(active)
        scratch = self._reserve_block_scratch(active.nbytes)
        with self.transfer.exchange(scratch.ptr, scratch.ptr, active, result, pinned=True):
            self.apply_static(visit, name, taps, scratch.ptr, active.shape, position=position, undo=undo)
        return result

    def _close_conv_scratch(self):
        if self._conv_scratch is not None:
            free(self._conv_scratch, runtime=self.rt)
            self._conv_scratch = None

    def _close_block_scratch(self):
        if self._block_scratch is not None:
            free(self._block_scratch, runtime=self.rt)
            self._block_scratch = None

    def _static_tap_ptr(self, visit, name, taps):
        return self._tap_cache.pointer(visit, name, taps)

    def _save_block(self, undo, position, history, ptr, rows, channels):
        # Both static and dynamic histories store raw inputs, not convolution outputs.
        saved = undo.snapshot(self.rt, history.ptr, history.nbytes)
        inputs = undo.snapshot(self.rt, ptr, rows * channels * 4)

        def restore(keep):
            self.rt.memcpy(history.ptr, saved.ptr, saved.nbytes, HipMemcpyKind.DEVICE_TO_DEVICE)
            if keep:
                self.launch_commit(history.ptr, inputs.ptr, channels, self.width, keep)

        undo.block(position, rows, restore)

    def apply_dynamic(self, visit, name, taps, heads, projected, dynamic, *, position=0, undo=None):
        """Convolve a resident projection in place using compact per-head tap deltas."""
        ptr, shape = projected
        delta_ptr, delta_shape = dynamic
        if (len(shape) not in (1, 2) or not all(shape) or heads <= 0 or shape[-1] % heads
                or delta_shape != (*shape[:-1], heads * self.width)):
            raise ValueError("Inkling 2 projected dynamic convolution shapes do not match")
        if self.launch_dynamic is None:
            raise RuntimeError("Inkling 2 projected dynamic convolution kernel is unavailable")
        channels = shape[-1]
        history = self._history(visit, name, (channels,), taps)
        rows = 1 if len(shape) == 1 else shape[0]
        if undo is not None:
            if rows == 1:
                self._snapshot(history, position, undo)
            else:
                self._save_block(undo, position, history, ptr, rows, channels)
        # Rows read the rows before them, so a block convolves into its own buffer and is copied back.
        out = self._conv_output(rows * channels * 4) if rows > 1 else None
        self.launch_dynamic(history.ptr, ptr, self._static_tap_ptr(visit, name, taps), delta_ptr,
                            heads, channels // heads, self.width, rows, self._scale(True),
                            out=None if out is None else out.ptr)
        if out is not None:
            self._copy_back(ptr, out.ptr, rows * channels * 4)

    def apply_static_residual(self, visit, name, taps, ptr, shape, *, residual, out, position=0, undo=None):
        """Convolve one device row and add `residual` after it, into `out`, in one launch.

        The bits of `apply_static` over `ptr` followed by the residual add. The row at `ptr` is
        left as it was; the history is what the convolution alone leaves.
        """
        rows = 1 if len(shape) == 1 else (shape[0] if len(shape) == 2 else 0)
        if rows != 1 or not all(shape):
            raise ValueError("Inkling 2 short convolution with its residual takes one nonempty row")
        if self.launch_residual is None:
            raise RuntimeError("Inkling 2 short convolution with its residual kernel is unavailable")
        channels = shape[-1]
        history = self._history(visit, name, (channels,), taps)
        self._snapshot(history, position, undo)
        self.launch_residual(history.ptr, ptr, self._static_tap_ptr(visit, name, taps), residual, out,
                             channels, self.width, self._scale(False))

    def apply_static(self, visit, name, taps, ptr, shape, *, position=0, undo=None):
        """Convolve a device buffer in place using immutable taps for this visit."""
        if len(shape) not in (1, 2) or not all(shape):
            raise ValueError("Inkling 2 static convolution expects a vector or row matrix")
        channels = shape[-1]
        history = self._history(visit, name, (channels,), taps)
        tap_ptr = self._static_tap_ptr(visit, name, taps)
        scale = self._scale(False)
        rows = 1 if len(shape) == 1 else shape[0]
        if rows > 1 and self.launch_block is not None and (undo is None or self.launch_commit is not None):
            if undo is not None:
                self._save_block(undo, position, history, ptr, rows, channels)
            out = self._conv_output(rows * channels * 4)
            self.launch_block(history.ptr, ptr, tap_ptr, out.ptr, channels, self.width, scale, rows)
            self._copy_back(ptr, out.ptr, rows * channels * 4)
            return
        for i in range(rows):
            self._snapshot(history, position + i, undo)
            row = ptr + i * channels * 4
            self.launch(history.ptr, row, tap_ptr, row, channels, self.width, scale)

    def close(self):
        self.closed = True
        try:
            self._close_block_scratch()
        finally:
            self._close_conv_scratch()

            self.owner.close()
            self.histories.clear()
