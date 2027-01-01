"""Qwen3-VL-compatible image/video encoder for Qwen4Exp."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import math
import weakref

import numpy as np

from hipengine.core.hip import HipMemcpyKind
from hipengine.core.memory import (
    DeviceBuffer,
    copy_device_to_host,
    copy_host_array_to_device,
    free,
    host_array_ptr,
    malloc,
)
from hipengine.kernels.hip_gfx1100.vision.qwen4_exp_vision import (
    qwen4_exp_vision_add_bias_residual_f32,
    qwen4_exp_vision_bias_gelu_tanh_f32,
    qwen4_exp_vision_layernorm_f32,
    qwen4_exp_vision_pack_bf16,
    qwen4_exp_vision_position_bias_f32,
    qwen4_exp_vision_rotate_f32,
)
from hipengine.kernels.hip_gfx1151.vision.hy4_vision import VARIANT as PACKED_VARIANT
from hipengine.kernels.registry import resolve
from hipengine.loading.qwen4_exp_vision_materialize import (
    QWEN4_EXP_VISION_MAX_PATCH_TOKENS,
    Qwen4ExpVisionResidentWeights,
    qwen4_exp_vision_scratch_sizes,
)


@dataclass(frozen=True)
class Qwen4ExpVisionFeatures:
    embeddings: np.ndarray
    grid_thw: tuple[int, int, int]
    modality: str


def qwen4_exp_vision_size(height: int, width: int, *, max_patch_tokens: int) -> tuple[int, int]:
    """The size in pixels in which the tower reads a picture, as Qwen's image processor chooses it.

    Sides are multiples of 32 and the shape stays. A picture of less than 256 x 256 pixels is enlarged to that many.
    One with more than ``max_patch_tokens`` patches shrinks to them, where Qwen's own limit is 65,536.
    """

    unit, least, most = 32, 64, max_patch_tokens // 4  # Patches of 16 pixels, of which 2 x 2 become a token.
    rows, columns = max(1, round(height / unit)), max(1, round(width / unit))
    if rows * columns < least:
        grow = (least * unit * unit / (height * width)) ** 0.5
        rows, columns = math.ceil(height * grow / unit), math.ceil(width * grow / unit)
    if rows * columns > most:
        shrink = (height * width / (most * unit * unit)) ** 0.5
        rows = min(most, max(1, int(height / shrink / unit)))
        columns = max(1, min(most // rows, int(width / shrink / unit)))
        rows = min(rows, most // columns)
    return rows * unit, columns * unit


class Qwen4ExpEncoding:
    """A picture on its way through the tower."""

    def __init__(self, key: object, steps: Iterator[int]) -> None:
        self.key, self._steps = key, steps
        self.features: Qwen4ExpVisionFeatures | None = None

    def step(self) -> int:
        """Go through one more layer. Returns how many are left, 0 when ``features`` has the result."""

        if self.features is None:
            try:
                return next(self._steps)
            except StopIteration as done:
                self.features = done.value
        return 0

    def finish(self) -> Qwen4ExpVisionFeatures:
        while self.step():
            pass
        return self.features


class Qwen4ExpVisionRunner:
    """Encode merge-compatible RGB grids and temporal frame pairs.

    Images use the official duplicated temporal patch. Videos consume adjacent
    frame pairs and duplicate an odd final frame. Attention remains isolated per
    temporal pair, matching Qwen3-VL's frame-wise cumulative sequence lengths.
    """

    _HIDDEN = 1_152
    _INTERMEDIATE = 4_304
    _MERGE = 2

    def __init__(
        self,
        resident: Qwen4ExpVisionResidentWeights,
        *,
        patch_weight0: np.ndarray,
        patch_weight1: np.ndarray,
        patch_bias: np.ndarray,
        position_embedding: np.ndarray,
        max_patch_tokens: int = QWEN4_EXP_VISION_MAX_PATCH_TOKENS,
    ) -> None:
        self.resident = resident
        self.config = resident.plan.config
        self.runtime = resident.runtime
        self.closed = False
        self._pack, self._product, self._attention = (
            resolve(backend=str(resident.weight("merge.fc1.weight").backend), layer=f"vision_{part}", quant="fp16", variant=PACKED_VARIANT)
            for part in ("pack", "product", "attention"))
        self.max_patch_tokens = int(max_patch_tokens)
        if self.max_patch_tokens <= 0 or self.max_patch_tokens % 4:
            raise ValueError("Qwen4Exp max_patch_tokens must be a positive multiple of four")
        self.patch_weight0 = np.ascontiguousarray(patch_weight0, dtype=np.float32)
        self.patch_weight1 = np.ascontiguousarray(patch_weight1, dtype=np.float32)
        self.patch_bias = np.ascontiguousarray(patch_bias, dtype=np.float32)
        self.position_embedding = np.ascontiguousarray(
            position_embedding, dtype=np.float32
        )
        expected_patch = (self._HIDDEN, 3, 16, 16)
        if (
            self.patch_weight0.shape != expected_patch
            or self.patch_weight1.shape != expected_patch
            or self.patch_bias.shape != (self._HIDDEN,)
            or self.position_embedding.shape != (2_304, self._HIDDEN)
        ):
            raise ValueError("invalid Qwen4Exp vision patch/position tensors")
        self._patch_weight_sum = self.patch_weight0 + self.patch_weight1

        sizes = qwen4_exp_vision_scratch_sizes(self.max_patch_tokens, output_size=self.config.output_size)
        self._under_way: weakref.ref[Qwen4ExpEncoding] | None = None
        self._buffers = {
            name: malloc(size, runtime=self.runtime) for name, size in sizes.items()
        }
        # Pack the patch projection once, and keep the position table and bias on the device.
        matrix = self._buffers["matrix"]
        for host, name in ((self._patch_weight_sum, "patch_weight_sum"),
                           (self.patch_weight0, "patch_weight0"),
                           (self.patch_weight1, "patch_weight1")):
            copy_host_array_to_device(matrix, host, host.nbytes, runtime=self.runtime)
            self._pack(matrix.ptr, self._buffers[name].ptr, self._HIDDEN, 3 * 16 * 16, runtime=self.runtime)
        copy_host_array_to_device(self._buffers["position"], self.position_embedding,
                                  self.position_embedding.nbytes, runtime=self.runtime)
        copy_host_array_to_device(self._buffers["patch_bias"], self.patch_bias,
                                  self.patch_bias.nbytes, runtime=self.runtime)

    def fitted(self, frame: object) -> np.ndarray:
        """The frame in the nearest size that the tower takes, as the model's own preprocessing does.

        Sides are multiples of 32 pixels. Of a picture with more patches than ``max_patch_tokens``, both sides shrink.
        """

        values = np.asarray(frame)
        if values.ndim != 3 or values.shape[-1] != 3 or min(values.shape[:2]) < 1:
            return values  # ``_normalize_frame`` says what is wrong with it.
        height, width = qwen4_exp_vision_size(*values.shape[:2], max_patch_tokens=self.max_patch_tokens)
        if (height, width) == values.shape[:2]:
            return values
        from PIL import Image

        if values.dtype == np.uint8:
            return np.asarray(Image.fromarray(values).resize((width, height), Image.BICUBIC), dtype=np.uint8)
        planes = [Image.fromarray(values[..., c].astype(np.float32)).resize((width, height), Image.BICUBIC)
                  for c in range(3)]
        return np.stack([np.asarray(plane, dtype=np.float32) for plane in planes], axis=-1)

    def _w(self, name: str):
        return self.resident.weight(name)

    def _multiply(self, name: str, x: int, y: int, rows: int, width: int, out: int) -> None:
        """``y[rows, out] = x[rows, width] @ weight.T`` in FP32, from operands in half precision.

        The weight is packed for each picture, in one place for all, and no second copy of the tower is kept.
        """

        weight, operand = (self._buffers[part].ptr for part in ("matrix", "operand"))
        qwen4_exp_vision_pack_bf16(self._p(name), weight, out, width, runtime=self.runtime)
        self._pack(x, operand, rows, width, runtime=self.runtime)
        self._product(operand, weight, y, rows, width, out, runtime=self.runtime)

    def _p(self, name: str) -> int:
        return self._w(name).allocation("raw").tensor.ptr

    @staticmethod
    def _normalize_frame(frame: object) -> np.ndarray:
        values = np.asarray(frame)
        if values.ndim != 3 or values.shape[-1] != 3:
            raise ValueError("Qwen4Exp vision expects RGB arrays shaped [height,width,3]")
        if values.dtype == np.uint8:
            result = values.astype(np.float32) / np.float32(127.5) - np.float32(1.0)
        else:
            result = values.astype(np.float32)
            if not np.isfinite(result).all():
                raise ValueError("Qwen4Exp vision input must be finite")
            if result.size and result.min() >= 0.0 and result.max() <= 1.0:
                result = result * np.float32(2.0) - np.float32(1.0)
        return np.ascontiguousarray(result)

    @staticmethod
    def _block_major_indices(grid_h: int, grid_w: int) -> np.ndarray:
        """The patches in the order of the tower: block by block of 2 x 2, which become a token."""

        index = np.arange(grid_h * grid_w, dtype=np.int64).reshape(grid_h // 2, 2, grid_w // 2, 2)
        return index.transpose(0, 2, 1, 3).reshape(-1)

    def _position_rows(
        self, grid_h: int, grid_w: int, order: np.ndarray
    ) -> np.ndarray:
        side = 48

        def places(count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            source = (np.arange(count) * (side - 1) / max(count - 1, 1)).astype(np.float32)
            low = np.floor(source).astype(np.int64)
            return low, np.minimum(low + 1, side - 1), (source - low).astype(np.float32)[:, None]

        one = np.float32(1.0)
        (h0, h1, wh), (w0, w1, ww) = places(grid_h), places(grid_w)
        rows, columns = order // grid_w, order % grid_w
        ww, wh = ww[columns], wh[rows]

        def across(row: np.ndarray) -> np.ndarray:
            left, right = (self.position_embedding[row * side + column[columns]] for column in (w0, w1))
            return left * (one - ww) + right * ww

        return np.ascontiguousarray(across(h0[rows]) * (one - wh) + across(h1[rows]) * wh)

    def preprocess_temporal_pair(
        self, first: object, second: object | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
        frame0 = self._normalize_frame(first)
        frame1 = frame0 if second is None else self._normalize_frame(second)
        if frame0.shape != frame1.shape:
            raise ValueError("Qwen4Exp temporal frame pairs must share one RGB shape")
        height, width, _ = frame0.shape
        if height <= 0 or width <= 0 or height % 32 or width % 32:
            raise ValueError(
                "Qwen4Exp image height and width must be positive multiples of 32"
            )
        grid_h, grid_w = height // 16, width // 16
        patch_tokens = grid_h * grid_w
        if patch_tokens > self.max_patch_tokens:
            raise ValueError(
                f"Qwen4Exp vision grid has {patch_tokens} patches; maximum is "
                f"{self.max_patch_tokens}"
            )
        order = self._block_major_indices(grid_h, grid_w)

        def embed(frame: np.ndarray, weight: np.ndarray) -> np.ndarray:
            patches = frame.reshape(grid_h, 16, grid_w, 16, 3).transpose(0, 2, 4, 1, 3).reshape(patch_tokens, -1)
            return patches[order] @ weight.reshape(self._HIDDEN, -1).T

        # A picture stands for both of the frames that the tower takes together.
        embedded = (embed(frame0, self._patch_weight_sum) if second is None
                    else embed(frame0, self.patch_weight0) + embed(frame1, self.patch_weight1)) + self.patch_bias
        embedded += self._position_rows(grid_h, grid_w, order)
        positions_h, positions_w = ((order // grid_w).astype(np.int32), (order % grid_w).astype(np.int32))
        return (
            np.ascontiguousarray(embedded),
            positions_h,
            positions_w,
            (grid_h, grid_w),
        )

    def begin(self, pixels: object, *, video: bool = False, key: object = None) -> Qwen4ExpEncoding:
        """Encode an image, or the frames of a video, layer by layer: other work may run between them.

        There is one set of buffers. What is on its way for somebody else goes on to its end first, and whoever asks for
        the same ``key`` meanwhile shares it.
        """

        current = None if self._under_way is None else self._under_way()
        if current is not None and current.features is None:
            if key is not None and current.key == key:
                return current
            current.finish()
        encoding = Qwen4ExpEncoding(key, self._video_steps(pixels) if video else self._pair_steps(pixels, None, "image"))
        self._under_way = weakref.ref(encoding)
        return encoding

    def _prepare_patches_gpu(self, first: object, second: object | None):
        """Patch-embed on the device, returning positions and grid; leaves ``initial`` filled."""
        first = self._normalize_frame(first)
        if second is not None:
            second = self._normalize_frame(second)
        height, width, _ = first.shape
        if second is not None and second.shape != first.shape:
            raise ValueError("Qwen4Exp temporal frame pairs must share one RGB shape")
        if height <= 0 or width <= 0 or height % 32 or width % 32:
            raise ValueError("Qwen4Exp image height and width must be positive multiples of 32")
        grid_h, grid_w = height // 16, width // 16
        patch_tokens = grid_h * grid_w
        if patch_tokens > self.max_patch_tokens:
            raise ValueError(
                f"Qwen4Exp vision grid has {patch_tokens} patches; maximum is "
                f"{self.max_patch_tokens}"
            )
        order = self._block_major_indices(grid_h, grid_w)

        def patches(frame: np.ndarray) -> np.ndarray:
            p = frame.reshape(grid_h, 16, grid_w, 16, 3).transpose(0, 2, 4, 1, 3).reshape(patch_tokens, -1)
            return np.ascontiguousarray(p[order])

        norm = self._buffers["norm"]
        operand = self._buffers["operand"]
        initial = self._buffers["initial"]
        p0 = patches(first)
        copy_host_array_to_device(norm, p0, p0.nbytes, runtime=self.runtime)
        self._pack(norm.ptr, operand.ptr, patch_tokens, 3 * 16 * 16, runtime=self.runtime)
        if second is None:
            self._product(operand.ptr, self._buffers["patch_weight_sum"].ptr, initial.ptr,
                          patch_tokens, 3 * 16 * 16, self._HIDDEN, runtime=self.runtime)
        else:
            self._product(operand.ptr, self._buffers["patch_weight0"].ptr, initial.ptr,
                          patch_tokens, 3 * 16 * 16, self._HIDDEN, runtime=self.runtime)
            p1 = patches(second)
            copy_host_array_to_device(norm, p1, p1.nbytes, runtime=self.runtime)
            self._pack(norm.ptr, operand.ptr, patch_tokens, 3 * 16 * 16, runtime=self.runtime)
            self._product(operand.ptr, self._buffers["patch_weight1"].ptr, initial.ptr,
                          patch_tokens, 3 * 16 * 16, self._HIDDEN, add=True, runtime=self.runtime)
        qwen4_exp_vision_position_bias_f32(
            self._buffers["position"].ptr, self._buffers["patch_bias"].ptr, initial.ptr,
            grid_h, grid_w, self._HIDDEN, runtime=self.runtime,
        )
        positions_h, positions_w = ((order // grid_w).astype(np.int32), (order % grid_w).astype(np.int32))
        copy_host_array_to_device(self._buffers["pos_h"], positions_h, positions_h.nbytes, runtime=self.runtime)
        copy_host_array_to_device(self._buffers["pos_w"], positions_w, positions_w.nbytes, runtime=self.runtime)
        return patch_tokens, (grid_h, grid_w)

    def _pair_steps(self, first: object, second: object | None, modality: str, *, pause: bool = True) -> Iterator[int]:
        """Yields the number of layers that are left after each, with the device at rest. Returns the features."""

        if self.closed:
            raise RuntimeError("Qwen4Exp vision runner is closed")
        rows, (grid_h, grid_w) = self._prepare_patches_gpu(
            self.fitted(first), None if second is None else self.fitted(second)
        )
        merged_rows = rows // 4
        current = self._buffers["initial"]
        norm = self._buffers["norm"]
        qkv = self._buffers["qkv"]
        attention = self._buffers["attention"]
        projected = self._buffers["projected"]
        ff1 = self._buffers["ff1"]
        gelu = self._buffers["gelu"]
        ff2 = self._buffers["ff2"]
        begin_encoding = getattr(self.resident, "begin_encoding", None)
        activate_layer = getattr(self.resident, "activate_layer", None)
        after_layer = getattr(self.resident, "after_layer", None)
        finish_encoding = getattr(self.resident, "finish_encoding", None)
        streaming = callable(begin_encoding) and callable(activate_layer) and callable(after_layer)
        if streaming:
            begin_encoding()
        try:
            for layer in range(27):
                if streaming:
                    activate_layer(layer)
                prefix = f"layers.{layer}."
                qwen4_exp_vision_layernorm_f32(
                    current.ptr, self._p(prefix + "ln1.weight"),
                    self._p(prefix + "ln1.bias"), norm.ptr, rows, self._HIDDEN,
                    self.config.norm_epsilon, runtime=self.runtime,
                )
                self._multiply(
                    prefix + "attn_qkv.weight", norm.ptr, qkv.ptr,
                    rows, self._HIDDEN, 3 * self._HIDDEN,
                )
                query = self._buffers["turned"].ptr
                key, value = (query + part * rows * self._HIDDEN * 4 for part in (1, 2))
                qwen4_exp_vision_rotate_f32(
                    qkv.ptr, self._p(prefix + "attn_qkv.bias"), self._buffers["pos_h"].ptr,
                    self._buffers["pos_w"].ptr, query, key, value, rows, runtime=self.runtime,
                )
                self._attention(
                    query, key, value, attention.ptr, self._buffers["packed_heads"].ptr, rows, self.config.heads,
                    self.config.head_dim, runtime=self.runtime,
                )
                self._multiply(
                    prefix + "attn_out.weight", attention.ptr,
                    projected.ptr, rows, self._HIDDEN, self._HIDDEN,
                )
                qwen4_exp_vision_add_bias_residual_f32(
                    projected.ptr, self._p(prefix + "attn_out.bias"), current.ptr,
                    projected.ptr, rows, self._HIDDEN, runtime=self.runtime,
                )
                qwen4_exp_vision_layernorm_f32(
                    projected.ptr, self._p(prefix + "ln2.weight"),
                    self._p(prefix + "ln2.bias"), norm.ptr, rows, self._HIDDEN,
                    self.config.norm_epsilon, runtime=self.runtime,
                )
                self._multiply(
                    prefix + "ffn_up.weight", norm.ptr, ff1.ptr,
                    rows, self._HIDDEN, self._INTERMEDIATE,
                )
                qwen4_exp_vision_bias_gelu_tanh_f32(
                    ff1.ptr, self._p(prefix + "ffn_up.bias"), gelu.ptr,
                    rows, self._INTERMEDIATE, runtime=self.runtime,
                )
                self._multiply(
                    prefix + "ffn_down.weight", gelu.ptr, ff2.ptr,
                    rows, self._INTERMEDIATE, self._HIDDEN,
                )
                qwen4_exp_vision_add_bias_residual_f32(
                    ff2.ptr, self._p(prefix + "ffn_down.bias"), projected.ptr,
                    current.ptr, rows, self._HIDDEN, runtime=self.runtime,
                )
                if streaming:
                    after_layer(layer)
                if pause and layer < 26:
                    self.runtime.device_synchronize()
                    yield 26 - layer
        finally:
            if streaming and callable(finish_encoding):
                finish_encoding()
        qwen4_exp_vision_layernorm_f32(
            current.ptr, self._p("post_norm.weight"), self._p("post_norm.bias"),
            norm.ptr, rows, self._HIDDEN, self.config.norm_epsilon,
            runtime=self.runtime,
        )
        merge_bytes = rows * self._HIDDEN * np.dtype(np.float32).itemsize
        self.runtime.memcpy(
            self._buffers["merge_input"].ptr, norm.ptr, merge_bytes,
            HipMemcpyKind.DEVICE_TO_DEVICE,
        )
        self._multiply(
            "merge.fc1.weight", self._buffers["merge_input"].ptr, self._buffers["merge_hidden"].ptr, merged_rows,
            4 * self._HIDDEN, 4 * self._HIDDEN,
        )
        qwen4_exp_vision_bias_gelu_tanh_f32(
            self._buffers["merge_hidden"].ptr, self._p("merge.fc1.bias"),
            self._buffers["merge_input"].ptr, merged_rows, 4 * self._HIDDEN,
            runtime=self.runtime,
        )
        self._multiply(
            "merge.fc2.weight", self._buffers["merge_input"].ptr, self._buffers["merge_output"].ptr, merged_rows,
            4 * self._HIDDEN, self.config.output_size,
        )
        qwen4_exp_vision_add_bias_residual_f32(
            self._buffers["merge_output"].ptr, self._p("merge.fc2.bias"), 0,
            self._buffers["merge_output"].ptr, merged_rows, self.config.output_size,
            runtime=self.runtime,
        )
        self.runtime.device_synchronize()
        output = np.empty((merged_rows, self.config.output_size), dtype=np.float32)
        copy_device_to_host(
            host_array_ptr(output), self._buffers["merge_output"], output.nbytes,
            runtime=self.runtime,
        )
        return Qwen4ExpVisionFeatures(
            np.ascontiguousarray(output), (1, grid_h, grid_w), modality
        )

    def _encode(self, pixels: object, *, video: bool = False) -> Qwen4ExpVisionFeatures:
        current = None if self._under_way is None else self._under_way()
        if current is not None and current.features is None:
            current.finish()
        self._under_way = None
        steps = self._video_steps(pixels, pause=False) if video else self._pair_steps(pixels, None, "image", pause=False)
        return Qwen4ExpEncoding(None, steps).finish()

    def encode_image(self, image: object) -> Qwen4ExpVisionFeatures:
        return self._encode(image)

    def encode(self, image: object) -> np.ndarray:
        """Backward-compatible image-only array result."""
        return self.encode_image(image).embeddings

    def encode_video(self, frames: object) -> Qwen4ExpVisionFeatures:
        return self._encode(frames, video=True)

    def _video_steps(self, frames: object, *, pause: bool = True) -> Iterator[int]:
        values = np.asarray(frames)
        if values.ndim != 4 or values.shape[-1] != 3 or values.shape[0] <= 0:
            raise ValueError("Qwen4Exp video expects [frames,height,width,3]")
        outputs: list[np.ndarray] = []
        grid_h = grid_w = 0
        for start in range(0, values.shape[0], 2):
            second = values[min(start + 1, values.shape[0] - 1)]
            later = 26 * ((values.shape[0] - start - 1) // 2)
            steps = self._pair_steps(values[start], second, "video", pause=pause)
            while True:
                try:
                    left = next(steps)
                except StopIteration as done:
                    encoded = done.value
                    break
                if pause:
                    yield left + later
            outputs.append(encoded.embeddings)
            _, grid_h, grid_w = encoded.grid_thw
        return Qwen4ExpVisionFeatures(
            np.ascontiguousarray(np.concatenate(outputs, axis=0)),
            (len(outputs), grid_h, grid_w),
            "video",
        )

    def close(self) -> None:
        if self.closed:
            return
        for buffer in reversed(tuple(self._buffers.values())):
            free(buffer, runtime=self.runtime)
        self._buffers.clear()
        self.closed = True


__all__ = ["Qwen4ExpVisionFeatures", "Qwen4ExpVisionRunner"]
