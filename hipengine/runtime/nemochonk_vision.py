"""Torch-free Pixtral vision tower and patch-merge projector for NemoChonk.

The tower is the checkpoint's Mistral Pixtral encoder: a 14x14 patch
convolution, 30 pre-norm transformer blocks with 2D RoPE and RMSNorm, then a
2x2 spatial merge, pre-projector RMSNorm, patch-merge linear and two-layer
GELU language adapter. The matrix units multiply activations and weights, both
rounded to FP16, and add up in FP32. With the kernels of the Hy4.1 tower both are
packed in contiguous runs, the weights once for all images. Rows of 2,048 FP32
values lie 8 KB apart, and kernels that read many of them at once are several times
slower. rocBLAS SGEMM takes the shapes that the matrix units cannot. The non-linear
glue uses raw-pointer gfx11 kernels.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack
from types import SimpleNamespace
from typing import Any

import numpy as np

from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import (
    DeviceBuffer,
    copy_device_to_host,
    copy_host_array_to_device,
    free,
    host_array_ptr,
    malloc,
)
from hipengine.core.rocblas import Rocblas
from hipengine.generation.deadline import raise_if_generation_deadline_expired
from hipengine.generation.nemochonk_multimodal import (
    NemochonkImage,
    nemochonk_patch_columns,
)
from hipengine.kernels.hip_gfx1100.convert.cast import bf16_to_f32, build_cast
from hipengine.kernels.hip_gfx1100.linear.dense_f16_gemm import (
    DENSE_F16_GEMM_K_MULTIPLE,
    build_dense_f16_gemm,
    dense_f16_gemm_f32_bf16w_f32_out,
    dense_f16_gemm_f32_f32w_f32_out,
)
from hipengine.kernels.hip_gfx1151.vision.hy4_vision import (
    VARIANT as _FUSED_ATTENTION,
    attention_scratch_bytes,
    attention_supports,
    register_hy4_vision_kernels,
)
from hipengine.kernels.hip_gfx1100.vision.pixtral_vision import (
    pixtral_vision_elementwise,
    pixtral_vision_merge,
    pixtral_vision_norm,
    pixtral_vision_rope2d,
    pixtral_vision_softmax,
    pixtral_vision_transpose,
    register_pixtral_vision_kernels,
)
from hipengine.kernels.registry import resolve
from hipengine.loading.nemochonk import (
    bf16_bits_to_float32,
    expected_nemochonk_vision_tensors,
    plan_nemochonk_vision_tensors,
    read_nemochonk_vision_tensor,
)
from hipengine.models.nemochonk import NemochonkSpec, NemochonkVisionConfig

_VISION_NORM_EPS = 1e-5
_ATTENTION_QUERY_BLOCK = 256
_FFN_ROWS = 2048
# The gated values are divided by this for their product, which rounds them to
# FP16: a photo of a bicycle reached 69,172 in the last layer, above its 65,504.
_GATED_SCALE = 64.0


class NemochonkVisionRunner:
    """Resident Pixtral vision weights with request-local scratch.

    ``weights`` are FP32 arrays, or uint16 ones with the bits of BF16 values.
    """

    def __init__(
        self,
        weight_index: Any | None = None,
        spec: NemochonkSpec | None = None,
        *,
        backend: str,
        config: NemochonkVisionConfig | None = None,
        weights: Mapping[str, np.ndarray] | None = None,
        text_hidden_size: int | None = None,
    ) -> None:
        if not str(backend).startswith("hip_"):
            raise ValueError("NemoChonk vision requires a HIP backend")
        if config is None:
            if spec is None or spec.vision is None:
                raise ValueError("NemoChonk vision requires a vision config")
            config = spec.vision
        if weights is None and (weight_index is None or spec is None):
            raise ValueError("NemoChonk vision needs a WeightIndex and spec, or explicit weights")
        if text_hidden_size is None:
            if spec is not None:
                text_hidden_size = int(spec.hidden_size)
            elif weights is not None and "vision_language_adapter.w_out.weight" in weights:
                text_hidden_size = int(np.asarray(weights["vision_language_adapter.w_out.weight"]).shape[0])
            else:
                raise ValueError("text_hidden_size is required with explicit vision weights")
        register_pixtral_vision_kernels()
        register_hy4_vision_kernels()
        # Without it, a head's scores for a block of queries are stored between two products.
        self._attention = resolve(
            backend=str(backend), layer="vision_attention", quant="fp16", variant=_FUSED_ATTENTION, missing="none",
        ) if attention_supports(int(config.head_dim)) else None
        # The products of packed operands, or None where the backend has none.
        kernels = {name: resolve(
            backend=str(backend), layer=f"vision_{name}", quant="fp16", variant=_FUSED_ATTENTION, missing="none",
        ) for name in ("pack", "product", "gated")}
        self._products = SimpleNamespace(**kernels) if self._attention is not None and all(kernels.values()) else None
        self._packed: set[str] = set()  # The matrices stored as FP16 operands of ``_products``.
        self.config = config
        self.backend = str(backend)
        self.text_hidden_size = int(text_hidden_size)
        self._weights: dict[str, DeviceBuffer] = {}
        self._widths: dict[str, int] = {}  # Of the BF16 matrices.
        self._owned: list[DeviceBuffer] = []
        self.blas: Rocblas | None = None
        self.closed = False
        try:
            self._load_weights(weight_index, spec, weights)
            self.blas = Rocblas.load()
        except BaseException:
            self.close()
            raise

    def _load_weights(
        self,
        weight_index: Any | None,
        spec: NemochonkSpec | None,
        weights: Mapping[str, np.ndarray] | None,
    ) -> None:
        expected = expected_nemochonk_vision_tensors(self.config)
        expected["vision_language_adapter.w_in.weight"] = (
            self.text_hidden_size,
            self.config.hidden_size,
        )
        expected["vision_language_adapter.w_out.weight"] = (
            self.text_hidden_size,
            self.text_hidden_size,
        )
        self._cast = build_cast(load=True)
        self._gemm = build_dense_f16_gemm(load=True)
        matrices = [shape for shape in expected.values() if len(shape) == 2]
        if any(size % 16 for shape in matrices for size in shape):
            self._products = None
        if weights is not None:
            for canonical, shape in expected.items():
                if canonical not in weights:
                    raise ValueError(f"missing Pixtral vision weight {canonical!r}")
                array = np.asarray(weights[canonical])
                if tuple(array.shape) != tuple(shape):
                    raise ValueError(
                        f"Pixtral vision weight {canonical!r} has shape {array.shape}, expected {shape}"
                    )
                self._upload(canonical, array)
            return
        assert weight_index is not None and spec is not None
        plan = plan_nemochonk_vision_tensors(weight_index, spec)
        for canonical in expected:
            array = read_nemochonk_vision_tensor(plan[canonical])
            self._upload(canonical, array)
            del array

    def _upload(self, name: str, array: np.ndarray) -> None:
        if array.dtype == np.uint16 and array.ndim > 1:
            value = np.ascontiguousarray(array)
            self._widths[name] = value[0].size
        elif array.dtype == np.uint16:
            value = np.ascontiguousarray(bf16_bits_to_float32(np.asarray(array)))
        else:
            value = np.ascontiguousarray(array, dtype=np.float32)
        if self._products is not None and value.ndim == 2:
            self._upload_packed(name, value)
            return
        buffer = malloc(value.nbytes)
        self._owned.append(buffer)
        copy_host_array_to_device(buffer, value, value.nbytes)
        self._weights[name] = buffer

    def _upload_packed(self, name: str, value: np.ndarray) -> None:
        buffer = malloc(value.size * 2)
        self._owned.append(buffer)
        with ExitStack() as room:
            def place(nbytes: int) -> DeviceBuffer:
                room.callback(free, scratch := malloc(nbytes))
                return scratch

            plain = place(value.size * 4)
            stored = plain if value.dtype == np.float32 else place(value.nbytes)
            copy_host_array_to_device(stored, value, value.nbytes)
            if stored is not plain:
                bf16_to_f32(stored.ptr, plain.ptr, value.size, library=self._cast)
            self._products.pack(plain.ptr, buffer.ptr, *value.shape)
            get_hip_runtime().device_synchronize()
        self._weights[name] = buffer
        self._widths.pop(name, None)
        self._packed.add(name)

    def _ptr(self, name: str) -> int:
        return self._weights[name].ptr

    def _expand(self, name: str, scratch: int) -> int:
        """The FP32 matrix ``name``, in ``scratch`` if it is stored as BF16."""
        if name not in self._widths:
            return self._ptr(name)
        bf16_to_f32(self._ptr(name), scratch, self._weights[name].nbytes // 2, library=self._cast)
        return scratch

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self.blas is not None:
            self.blas.close()
            self.blas = None
        for buffer in reversed(self._owned):
            free(buffer)
        self._owned.clear()
        self._weights.clear()

    def encode(self, image: NemochonkImage, *, request: Any | None = None) -> np.ndarray:
        """Encode one preprocessed image into projected [soft_tokens, text_hidden] rows."""

        if self.closed:
            raise RuntimeError("NemoChonk vision runner is closed")
        cfg = self.config
        pixels = np.ascontiguousarray(image.pixels_chw, dtype=np.float32)
        expected_shape = (int(cfg.num_channels), int(image.target_size[0]), int(image.target_size[1]))
        if pixels.shape != expected_shape or not np.isfinite(pixels).all():
            raise ValueError(
                f"invalid Pixtral image tensor: expected {expected_shape}, got {pixels.shape}"
            )
        gh, gw = map(int, image.patch_grid)
        if gh <= 0 or gw <= 0 or gh % cfg.spatial_merge_size or gw % cfg.spatial_merge_size:
            raise ValueError("Pixtral patch grid must be positive and divide by spatial_merge_size")
        h, inter, heads, dim = (
            int(cfg.hidden_size),
            int(cfg.intermediate_size),
            int(cfg.num_attention_heads),
            int(cfg.head_dim),
        )
        merge = int(cfg.spatial_merge_size)
        n = gh * gw
        m = (gh // merge) * (gw // merge)
        if m != image.num_soft_tokens:
            raise ValueError("Pixtral image token geometry does not match the image grid")
        if request is not None:
            raise_if_generation_deadline_expired(request)

        patch_cols = nemochonk_patch_columns(pixels, int(cfg.patch_size))
        if patch_cols.shape[0] != n:
            raise ValueError("Pixtral patch extraction produced an unexpected patch count")
        pos_h = np.repeat(np.arange(gh, dtype=np.int32), gw)
        pos_w = np.tile(np.arange(gw, dtype=np.int32), gh)

        runtime = get_hip_runtime()
        buffers: list[DeviceBuffer] = []

        def alloc(shape: tuple[int, ...], dtype: Any = np.float32, value: Any = None) -> int:
            array = None if value is None else np.ascontiguousarray(value, dtype=dtype)
            nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
            buffer = malloc(nbytes)
            buffers.append(buffer)
            if array is not None:
                copy_host_array_to_device(buffer, array, array.nbytes)
            return buffer.ptr

        def release(ptr: int) -> None:
            for index, buffer in enumerate(buffers):
                if buffer.ptr == ptr:
                    buffers.pop(index)
                    free(buffer)
                    return

        def norm(x: int, name: str, y: int, rows: int = n, width: int = h) -> None:
            pixtral_vision_norm(x, self._ptr(name), y, rows, width, _VISION_NORM_EPS)

        def element(x: int, b: int, y: int, size: int, op: int, lo: float = 0.0) -> None:
            pixtral_vision_elementwise(x, b, y, size, op, lo)

        def linear(
            x: int,
            name: str,
            y: int,
            *,
            rows: int = n,
            width: int = h,
            out: int = h,
        ) -> None:
            if name in self._packed:
                self._products.pack(x, operand, rows, width, runtime=runtime)
                self._products.product(operand, self._ptr(name), y, rows, width, out, runtime=runtime)
            elif name in self._widths and width % DENSE_F16_GEMM_K_MULTIPLE == 0:
                dense_f16_gemm_f32_bf16w_f32_out(
                    x, self._ptr(name), y, rows, width, out, library=self._gemm, runtime=runtime
                )
            else:
                product(x, self._expand(name, expanded), y, rows=rows, width=width, out=out)

        def product(x: int, weight: int, y: int, *, rows: int, width: int, out: int) -> None:
            if width % DENSE_F16_GEMM_K_MULTIPLE == 0:
                dense_f16_gemm_f32_f32w_f32_out(x, weight, y, rows, width, out, library=self._gemm, runtime=runtime)
                return
            assert self.blas is not None
            self.blas.sgemm_rowmajor_nt(x, weight, y, rows=rows, in_features=width, out_features=out)

        try:
            patches = alloc(patch_cols.shape, value=patch_cols)
            xy_h = alloc(pos_h.shape, dtype=np.int32, value=pos_h)
            xy_w = alloc(pos_w.shape, dtype=np.int32, value=pos_w)
            x = alloc((n, h))
            # The largest BF16 matrix that a non-packed path expands to FP32,
            # including the patch convolution whose width is not a GEMM multiple.
            expanded = alloc((max((
                self._weights[name].nbytes // 2 for name in self._widths
            ), default=1),))
            operand = 0
            # Patch convolution (14x14 stride 14) as one matmul.
            linear(
                patches,
                "vision_encoder.patch_conv.weight",
                x,
                rows=n,
                width=patch_cols.shape[1],
                out=h,
            )
            # The patch matrix is only read by the convolution; its buffer is the
            # largest single scratch allocation before the transformer blocks.
            runtime.stream_synchronize(0)
            release(patches)
            normed = alloc((n, h))
            work = alloc((n, h)) if self._products is None else 0
            qh = alloc((n, h))
            kh = alloc((n, h))
            vh = alloc((n, h))
            ffn_rows = min(n, _FFN_ROWS)
            # A layer's feed-forward and its fused attention take turns. On the packed
            # path the operand of the matrix units and the attention scratch share one
            # buffer: attention does not use the operand, and the feed-forward is
            # chunked so its packed output fits beside a chunk operand.
            fused = 0 if self._attention is None else attention_scratch_bytes(n, heads, dim)
            if self._products is None:
                gated = 2 * ffn_rows * inter * 4
                gate = alloc((-(-max(gated, fused) // 4),))
                up = gate + ffn_rows * inter * 4
            else:
                chunk_operand = ((ffn_rows * h * 2 + 31) // 32) * 32
                shared = max(fused, n * h * 2, m * self.text_hidden_size * 2,
                             chunk_operand + ffn_rows * inter * 2)
                gate = alloc((-(-shared // 4),))
                operand = gate
                up = 0
            qblock = min(n, _ATTENTION_QUERY_BLOCK)
            scores = alloc((qblock, n)) if self._attention is None else 0

            norm(x, "vision_encoder.ln_pre.weight", normed)
            x, normed = normed, x

            scale = float(dim) ** -0.5
            for layer in range(int(cfg.num_hidden_layers)):
                runtime.stream_synchronize(0)  # Keeps the queue short, so that a cancelled encode ends here.
                if request is not None:
                    raise_if_generation_deadline_expired(request)
                prefix = f"vision_encoder.transformer.layers.{layer}"
                norm(x, f"{prefix}.attention_norm.weight", normed)
                if self._products is not None:
                    pack, product_of, gated_of = self._products.pack, self._products.product, self._products.gated
                    pack(normed, operand, n, h, runtime=runtime)
                    for projection, y in (("wq", qh), ("wk", kh), ("wv", vh)):
                        product_of(operand, self._ptr(f"{prefix}.attention.{projection}.weight"), y, n, h, h, runtime=runtime)
                        if projection != "wv":
                            pixtral_vision_rope2d(y, xy_h, xy_w, y, n, heads, dim, float(cfg.rope_theta))
                    self._attention(qh, kh, vh, normed, gate, n, heads, dim, runtime=runtime)
                    pack(normed, operand, n, h, runtime=runtime)
                    product_of(operand, self._ptr(f"{prefix}.attention.wo.weight"), x, n, h, h, add=True, runtime=runtime)
                    norm(x, f"{prefix}.ffn_norm.weight", normed)
                    w1, w2, w3 = (self._ptr(f"{prefix}.feed_forward.w{i}.weight") for i in (1, 2, 3))
                    chunk_gate = ((ffn_rows * h * 2 + 31) // 32) * 32
                    for start in range(0, n, ffn_rows):
                        rows = min(ffn_rows, n - start)
                        at = start * h * 4
                        pack(normed + at, operand, rows, h, runtime=runtime)
                        gated_of(operand, w1, w3, gate + chunk_gate, rows, h, inter,
                                 scale=1 / _GATED_SCALE, runtime=runtime)
                        product_of(gate + chunk_gate, w2, x + at, rows, inter, h,
                                   scale=_GATED_SCALE, add=True, runtime=runtime)
                    continue
                for projection, y in (("wq", qh), ("wk", kh), ("wv", vh)):
                    linear(normed, f"{prefix}.attention.{projection}.weight", y)
                    if projection != "wv":
                        pixtral_vision_rope2d(y, xy_h, xy_w, y, n, heads, dim, float(cfg.rope_theta))
                if self._attention is not None:
                    self._attention(qh, kh, vh, work, gate, n, heads, dim, runtime=runtime)
                else:
                    element(qh, 0, qh, n * h, 4, scale)
                    # Each of the three by head: the one done last is the room for the next.
                    pixtral_vision_transpose(qh, work, n, heads, dim, 0)
                    pixtral_vision_transpose(kh, qh, n, heads, dim, 0)
                    pixtral_vision_transpose(vh, kh, n, heads, dim, 0)
                    q_heads, k_heads, v_heads, attn_hm = work, qh, kh, normed
                    assert self.blas is not None
                    for head in range(heads):
                        k_head = k_heads + head * n * dim * 4
                        v_head = v_heads + head * n * dim * 4
                        for q_start in range(0, n, qblock):
                            q_rows = min(qblock, n - q_start)
                            q_chunk = q_heads + (head * n + q_start) * dim * 4
                            product(q_chunk, k_head, scores, rows=q_rows, width=dim, out=n)
                            pixtral_vision_softmax(scores, q_rows, n)
                            out_chunk = attn_hm + (head * n + q_start) * dim * 4
                            self.blas.sgemm_rowmajor_nn(
                                scores,
                                v_head,
                                out_chunk,
                                rows=q_rows,
                                in_features=n,
                                out_features=dim,
                            )
                    pixtral_vision_transpose(attn_hm, work, n, heads, dim, 1)
                linear(work, f"{prefix}.attention.wo.weight", normed)
                element(x, normed, x, n * h, 0)
                norm(x, f"{prefix}.ffn_norm.weight", normed)
                for start in range(0, n, ffn_rows):
                    rows = min(ffn_rows, n - start)
                    at = start * h * 4
                    linear(normed + at, f"{prefix}.feed_forward.w1.weight", gate, rows=rows, width=h, out=inter)
                    linear(normed + at, f"{prefix}.feed_forward.w3.weight", up, rows=rows, width=h, out=inter)
                    element(gate, 0, gate, rows * inter, 1)  # silu
                    element(gate, up, gate, rows * inter, 2)  # silu(gate) * up
                    element(gate, 0, gate, rows * inter, 4, 1 / _GATED_SCALE)
                    linear(gate, f"{prefix}.feed_forward.w2.weight", work + at, rows=rows, width=inter, out=h)
                    element(work + at, 0, work + at, rows * h, 4, _GATED_SCALE)
                element(x, work, x, n * h, 0)

            norm(x, "pre_mm_projector_norm.weight", normed)
            merged, merged_proj = qh, kh  # (m, h * merge * merge) is (n, h).
            pixtral_vision_merge(normed, merged, gh, gw, h, merge)
            # The residual and normed buffers are dead now; the adapter uses them.
            adapter_in = x if n * h >= m * self.text_hidden_size else alloc((m, self.text_hidden_size))
            output = normed if n * h >= m * self.text_hidden_size else alloc((m, self.text_hidden_size))
            linear(
                merged,
                "patch_merger.merging_layer.weight",
                merged_proj,
                rows=m,
                width=h * merge * merge,
                out=h,
            )
            linear(
                merged_proj,
                "vision_language_adapter.w_in.weight",
                adapter_in,
                rows=m,
                width=h,
                out=self.text_hidden_size,
            )
            gelu_op = 3 if cfg.projector_gelu_tanh_approximate else 5
            element(adapter_in, 0, adapter_in, m * self.text_hidden_size, gelu_op)
            linear(
                adapter_in,
                "vision_language_adapter.w_out.weight",
                output,
                rows=m,
                width=self.text_hidden_size,
                out=self.text_hidden_size,
            )
            result = np.empty((m, self.text_hidden_size), dtype=np.float32)
            copy_device_to_host(
                host_array_ptr(result),
                DeviceBuffer(output, result.nbytes),
                result.nbytes,
            )
            if not np.isfinite(result).all():
                raise FloatingPointError("NemoChonk vision encoder produced non-finite features")
            return result
        finally:
            for buffer in reversed(buffers):
                free(buffer)


__all__ = ["NemochonkVisionRunner"]
