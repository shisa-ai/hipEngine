"""Resident packed projections for the Inkling DSpark GGUF drafter."""

import numpy as np

from hipengine.core.hip import HipMemcpyKind
from hipengine.core.memory import free, malloc
from hipengine.kernels.backends import hip_target_arch_for_backend, load_backend_kernel_package
from hipengine.kernels.hip_gfx1100.quant.gguf_k_gemv import build_gguf_k_gemv
from hipengine.kernels.registry import resolve
from hipengine.loading.inkling2_device_dense import Inkling2DeviceDense
from hipengine.quant.gguf import GGMLQuantizationType as Q


class Inkling2DSparkDeviceProjections(Inkling2DeviceDense):
    """Own packed Q8_0 draft matrices and the recurrent projection scratch."""

    def __init__(self, weights, *, runtime, blas, backend):
        super().__init__(weights, runtime=runtime, blas=blas)
        load_backend_kernel_package(backend)
        self._arch = hip_target_arch_for_backend(backend)
        self._q8 = resolve(backend=backend, layer="linear", quant="gguf_q8_0", variant="gemv_f32_f32_out")
        self._q8_single = resolve(backend=backend, layer="linear", quant="gguf_q8_0",
                                  variant="pack8_gemv_f32_f32_out", missing="none")
        self._q8_multi = resolve(backend=backend, layer="linear", quant="gguf_q8_0",
                                 variant="coltile8_rowbatch4_wave_scale_pipelined_dpp_f32_f32_out", missing="none")
        self._library = None
        self._mix = resolve(backend=backend, layer='inkling2_residual', quant='inkling2_mixed',
                            variant='draft_mix_4x2304', missing='none')
        self._mix_weights = None

    def tap_projector(self, fuse):
        """Bind the four-row kernel only when both target and draft geometry match."""
        cfg = self._weights.config
        if self._mix is None or fuse.shape != (4, 4) or cfg['hidden_size'] != 2304:
            return None
        fuse = np.ascontiguousarray(fuse, dtype=np.float32)
        width = cfg['num_key_value_heads'] * cfg['head_dim']
        names = [f'layers.{i}.self_attn.{kind}_proj_ctx.weight' for i in range(3) for kind in ('k', 'v')]

        def project(taps, hidden):
            last = np.ascontiguousarray(hidden, dtype=np.float32)
            if last.shape != (2304,):
                raise ValueError('Invalid DSpark final target row')
            with self._lock:
                if self._closed:
                    raise RuntimeError('DSpark projection owner is closed')
                if self._mix_weights is None:
                    read = self._weights.dense
                    gains = [read(f'layers.{i}.dflare_norm.weight') for i in range(3)]
                    gains.append(read('markov_head.dflare_norm.weight'))
                    data = np.concatenate([fuse.ravel(), np.stack(gains).ravel()]).astype(np.float32)
                    buf = malloc(data.nbytes, runtime=self._runtime)
                    try:
                        self._runtime.memcpy(buf.ptr, data.ctypes.data, data.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
                    except BaseException:
                        free(buf, runtime=self._runtime)
                        raise
                    self._mix_weights = buf
                matrices = [self._matrix(name, None) for name in names]
                src = self._scratch('_input', last.nbytes).ptr
                out = np.empty(2304 + 6 * width, np.float32)
                # [three normalized inputs | recurrent row | interleaved K/V pairs]
                base = self._scratch('_output', 3 * last.nbytes + out.nbytes).ptr
                dst = base + 3 * last.nbytes
                weights = self._mix_weights.ptr
                with self._transfer.exchange(src, dst, last, out, pinned=True):
                    self._mix(taps, src, weights, weights + fuse.nbytes, base, cfg['rms_norm_eps'],
                              target_arch=self._arch)
                    for j, matrix in enumerate(matrices):
                        self._launch_projection(base + (j // 2) * last.nbytes, dst + last.nbytes + j * width * 4,
                                                1, 1, matrix, None)
                return out[:2304], out[2304:].reshape(3, 2, width)

        return project

    def close(self):
        with self._lock:
            if self._mix_weights is not None:
                free(self._mix_weights, runtime=self._runtime)
                self._mix_weights = None
            super().close()

    def _matrix(self, name, limit, *, preserve_bf16=False):
        tensor = self._weights.names[name]
        if len(tensor.shape) != 2 or (limit is not None and not 0 < limit <= tensor.shape[0]):
            raise ValueError(f"invalid Inkling DSpark matrix or row limit for {name}")
        if tensor.ggml_type != Q.Q8_0:
            return super()._matrix(name, limit, preserve_bf16=preserve_bf16)
        key = name, limit, False
        if key not in self._matrices:
            # Fault the file-backed weights in before submitting the device copy.
            data = np.array(self._weights.raw(name)[:limit], copy=True, order="C")
            buf = malloc(data.nbytes, runtime=self._runtime)
            try:
                self._runtime.memcpy(buf.ptr, data.ctypes.data, data.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
            except BaseException:
                free(buf, runtime=self._runtime)
                raise
            self._matrices[key] = buf, (len(data), tensor.shape[1]), Q.Q8_0
        return self._matrices[key]

    def _launch_projection(self, src, dst, rows, ndim, matrix, native_bf16):
        weight, (m, n), packed = matrix
        if packed == Q.Q8_0:
            if self._library is None:
                self._library = build_gguf_k_gemv(target_arch=self._arch)
            tiled = self._q8_single if rows == 1 else self._q8_multi
            launch = tiled if m % 8 == 0 and tiled is not None else self._q8
            launch(src, weight.ptr, dst, rows, n, m, library=self._library, runtime=self._runtime)
        else:
            super()._launch_projection(src, dst, rows, ndim, matrix, native_bf16)
