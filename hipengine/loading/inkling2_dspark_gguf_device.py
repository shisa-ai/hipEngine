"""Resident packed projections for the Inkling DSpark GGUF drafter."""

from contextlib import nullcontext
from functools import partial

import numpy as np

from hipengine.core.hip import HipMemcpyKind
from hipengine.core.memory import free, malloc
from hipengine.kernels.backends import hip_target_arch_for_backend, load_backend_kernel_package
from hipengine.kernels.hip_gfx1100.attention import inkling2_draft  # noqa: F401
from hipengine.kernels.hip_gfx1100.norm import inkling2_residual  # noqa: F401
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
        self._vectors = {}
        self._latent = resolve(backend=backend, layer='inkling2_draft', quant='inkling2_mixed',
                               variant='latent', missing='none')
        self._update = resolve(backend=backend, layer='inkling2_draft', quant='inkling2_mixed',
                               variant='update', missing='none')
        self._body_ops = {}
        for layer, variants in (('inkling2_residual', ('row_add', 'row_norm_mul')),
                                ('inkling2_draft', ('ring128', 'rotate128', 'silu'))):
            for variant in variants:
                op = resolve(backend=backend, layer=layer, quant='inkling2_mixed', variant=variant, missing='none')
                if op is not None:
                    self._body_ops[variant] = partial(op, target_arch=self._arch)

    def _vector(self, name):
        if name not in self._vectors:
            data = np.ascontiguousarray(self._weights.dense(name), dtype=np.float32)
            buf = malloc(data.nbytes, runtime=self._runtime)
            try:
                self._runtime.memcpy(buf.ptr, data.ctypes.data, data.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
            except BaseException:
                free(buf, runtime=self._runtime)
                raise
            self._vectors[name] = buf
        return self._vectors[name].ptr

    def transformer(self):
        cfg = self._weights.config
        if cfg['head_dim'] != 128 or len(self._body_ops) != 5:
            return None
        return self._transform

    def single_proposal(self, select):
        if self._latent is None or self.transformer() is None:
            return None
        return partial(self._transform, select=select)

    def proposal_chain(self, select, cap):
        if self._update is None or self.single_proposal(select) is None:
            return None
        return partial(self._transform, select=select, cap=cap)

    def _correct(self, joint, latent, corrected, width, rank, *, advance=False):
        # A single proposal never reads the updated state. Only the last third
        # of the joint projection contributes to the vocabulary scores.
        name = 'markov_head.rnn_proj.weight'
        weight, (outputs, inputs), packed = self._matrix(name, None)
        if advance or packed == Q.Q8_0:
            self._launch_projection(joint, latent, 1, 1, (weight, (outputs, inputs), packed), None)
            if advance:
                self._update(joint, latent, self._vector('markov_head.rnn_proj.bias'), rank, target_arch=self._arch)
            latent += 2 * rank * 4
        else:
            self._blas.sgemv_rowmajor_nt(joint, weight.ptr + 2 * rank * inputs * 4, latent,
                                        in_features=inputs, out_features=rank)
        bias = self._vector('markov_head.rnn_proj.bias') + 2 * rank * 4
        self._latent(latent, bias, rank, target_arch=self._arch)
        matrix = self._matrix('markov_head.hidden_out.weight', None)
        self._launch_projection(latent, corrected, 1, 1, matrix, None)
        add = self._body_ops['row_add']
        add(corrected, self._vector('markov_head.hidden_out.bias'), corrected, 1, width)
        add(joint + 2 * rank * 4, corrected, corrected, 1, width)

    def _chain(self, select, cap, joint, normalized, latent, corrected, count, width, rank):
        ids = []
        for i in range(count):
            if i:
                token = self._weights.dense('markov_head.markov_w1.weight', ids[-1])
                self._transfer.enqueue_upload(joint + rank * 4, token)
            self._runtime.memcpy_async(joint + 2 * rank * 4, normalized + i * width * 4, width * 4,
                                       HipMemcpyKind.DEVICE_TO_DEVICE, 0)
            self._correct(joint, latent, corrected, width, rank, advance=i + 1 < count)
            raw = select(corrected, width)
            ids.append(raw if isinstance(raw, int) else int(np.argmax(cap * np.tanh(raw / cap))))
        return tuple(ids)

    def _transform(self, cache, position, hidden, cos, sin, *, select=None, anchor=None, context=None, cap=None):
        """Keep anchor and noise rows resident until the final normalized proposal rows."""
        cfg = self._weights.config
        rows, width = hidden.shape
        nq, nk = cfg['num_attention_heads'], cfg['num_key_value_heads']
        if (width != cfg['hidden_size'] or not 2 <= rows <= cfg['block_size'] or cache.shape != (nk, 128)
                or cos.shape != (rows, 128) or sin.shape != cos.shape):
            raise ValueError('Invalid Inkling draft transformer geometry')
        inner = self._weights.names['layers.0.mlp.gate_proj.weight'].shape[0]
        eps = cfg['rms_norm_eps']
        norm, add, rotate, attention, silu = (self._body_ops[k] for k in
                                             ('row_norm_mul', 'row_add', 'rotate128', 'ring128', 'silu'))
        parts = [hidden.ravel(), cos.ravel(), sin.ravel()]
        rank = cfg['markov_rank']
        if select is not None:
            if (rows != 2 and cap is None) or context.shape != (width,):
                raise ValueError('Invalid resident draft head context or proposal count')
            token = self._weights.dense('markov_head.markov_w1.weight', anchor)
            parts.extend((np.zeros(rank, 'f'), token, np.empty(width, 'f'), context))
        data = np.concatenate(parts).astype(np.float32, copy=False)

        def project(name, src, dst):
            self._launch_projection(src, dst, rows, 2, self._matrix(name + '.weight', None), None)

        with self._lock:
            if self._closed:
                raise RuntimeError('DSpark projection owner is closed')
            h = self._scratch('_input', data.nbytes).ptr
            tables = h + rows * width * 4
            # Attention and MLP use disjoint lifetimes after projecting attention output into x.
            stride = max(rows * max(width, nq * 128, inner), 3 * rank) * 4
            base = self._scratch('_output', 5 * stride).ptr
            x, q, k, v, out = (base + i * stride for i in range(5))
            gate, up = q, k
            if select is None:
                result = np.empty((rows - 1, width), np.float32)
                exchange = self._transfer.exchange(h, x, data, result, pinned=True)
                normalized = x
            else:
                joint = tables + 2 * rows * 128 * 4
                normalized = joint + 2 * rank * 4 if cap is None else k
                self._transfer.enqueue_upload(h, data)
                exchange = nullcontext()
            with exchange:
                for i in range(cfg['num_hidden_layers']):
                    prefix = f'layers.{i}.'
                    a = prefix + 'self_attn.'
                    start = max(0, position - cfg['sliding_window_size'] + 1) if i in cfg['local_layer_ids'] else 0
                    kp, vp, length = cache.resident_prefix(i, start, position)
                    norm(h, self._vector(prefix + 'input_layernorm.weight'), x, rows, width, eps)
                    for name, dst in zip('qkv', (q, k, v)):
                        project(a + name + '_proj', x, dst)
                    rotate(q, self._vector(a + 'q_norm.weight'), tables, rows, nq, eps)
                    rotate(k, self._vector(a + 'k_norm.weight'), tables, rows, nk, eps)
                    attention(q, k, v, kp, vp, out, rows, start, position, length, nq, nk)
                    project(a + 'o_proj', out, x)
                    add(h, x, h, rows, width)
                    norm(h, self._vector(prefix + 'post_attention_layernorm.weight'), x, rows, width, eps)
                    project(prefix + 'mlp.gate_proj', x, gate)
                    project(prefix + 'mlp.up_proj', x, up)
                    silu(gate, up, rows * inner)
                    project(prefix + 'mlp.down_proj', gate, x)
                    add(h, x, h, rows, width)
                norm(h + width * 4, self._vector('norm.weight'), normalized, rows - 1, width, eps)
                if cap is not None:
                    return self._chain(select, cap, joint, normalized, x, q, rows - 1, width, rank)
                if select is not None:
                    self._correct(joint, x, q, width, rank)
                    return select(q, width)
            return result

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
            for name in tuple(self._vectors):
                free(self._vectors.pop(name), runtime=self._runtime)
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
