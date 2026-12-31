"""GPU DFlash2 drafter forward (D2b).

Runs the 5-layer DFlash2 drafter forward on the GPU using the native kernels
(grouped dynamic conv, head-norm+rotary, sliding-window attention) and the
reused DFlash drafter primitives (dense, rmsnorm, add+rmsnorm, silu_mul,
qkv projection).  The projected context (fc + hidden_norm over the tap concat)
and each layer's rotated context K / context V are appended per accepted row
so the forward cost per cycle is bounded by the block, not the context.

This is the exact-math native path for D2b; it is cross-validated against the
D1 NumPy drafter (`DFlash2NumpyDrafter`) in the D2b RED test and the cycle
driver.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from types import MappingProxyType

import numpy as np

from hipengine.core.hip import HipMemcpyKind, HipRuntime, get_hip_runtime
from hipengine.core.memory import (
    copy_device_to_host,
    copy_host_array_to_device,
    enqueue_host_array_to_device,
    free,
    host_array_ptr,
    malloc,
    DeviceBuffer,
)
from hipengine.kernels.hip_gfx1100.speculative.dflash2 import (
    build_dflash2,
    dflash2_grouped_conv,
    dflash2_selector,
    dflash2_sliding_attention_f32_bf16,
    dflash2_top16_rows,
    dflash2_window_attention,
    dflash2_window_attention_parts_nbytes,
    dflash2_window_attention_supported,
)
from hipengine.kernels.hip_gfx1100.speculative.dflash_drafter import (
    build_dflash_drafter,
    dflash_add_bf16,
    dflash_add_rmsnorm_bf16,
    dflash_dense_bf16_to_bf16,
    dflash_dense_bf16_to_bf16_wmma,
    dflash_dense_bf16_to_f32,
    dflash_dense_bf16_to_f32_wmma,
    dflash_head_rmsnorm_rotary_f32,
    dflash_key_rmsnorm_rotary_f32,
    dflash_rmsnorm_bf16,
    dflash_silu_mul_bf16,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_t16_selected_gemv import (
    gguf_q4_k_t16_dense_dual_rowtile_silu_bf16_bf16_out,
    gguf_q4_k_t16_dense_rowtile_col4_bf16_bf16_out,
)
from hipengine.loading.dflash import DFlashDraftConfig
from hipengine.quant.gguf_q4_k import quantize_gguf_q4_k, repack_gguf_q4_k_tile16
from hipengine.quant.gguf_t16 import repack_gguf_q8_0_tile16

# Re-exported helpers used by tests / the cycle driver.
__all__ = ["DFlash2NativeDrafter"]


# From this many keys on, attention that reads a key once for the whole block is faster.
WINDOW_ATTENTION_ROWS = 256


def q4_mlp_supported(rows: int, hidden: int, intermediate: int) -> bool:
    """Whether the Q4T16 row-tiled FFN kernels take this block geometry."""
    return 2 <= rows <= 8 and not any(
        size <= 0 or size % 256 for size in (hidden, intermediate))


def _to_bf16_bits(x: np.ndarray) -> np.ndarray:
    x32 = np.ascontiguousarray(x, dtype=np.float32)
    bits = x32.view(np.uint32)
    lsb = (bits >> 16) & 1
    return ((bits + 0x7FFF + lsb) >> 16).astype(np.uint16)


def _from_bf16_bits(x_u16: np.ndarray) -> np.ndarray:
    return (x_u16.astype(np.uint32) << 16).view(np.float32)


def _dflash2_rope_tables(max_positions: int, rope_theta: float, head_dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Block-repeat Qwen3 rotary tables: (max_positions, head_dim) f32 cos/sin."""
    pos = np.arange(max_positions, dtype=np.float32)
    dims = np.arange(0, head_dim, 2, dtype=np.float32)
    inv_freq = np.float32(1.0) / (np.float32(rope_theta) ** (dims / np.float32(head_dim)))
    freqs = pos[:, None] * inv_freq[None, :]
    emb = np.concatenate((freqs, freqs), axis=-1)
    return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)


def _quantize_q8_0_raw(arr: np.ndarray) -> np.ndarray:
    """Quantize a dense ``[out, in]`` weight to raw GGUF Q8_0.
    Per-32-block symmetric int8 with an
    fp16 scale (amax/127); ~0.6% relative error, acceptable for a drafter whose
    proposals are gated by the exact target verify."""
    w = np.ascontiguousarray(arr, dtype=np.float32)
    out_f, in_f = w.shape
    if in_f % 32 or out_f % 16:
        raise ValueError(f"Q8_0 drafter weight needs in%32==0 and out%16==0, got {w.shape}")
    blocks = w.reshape(out_f, in_f // 32, 32)
    amax = np.abs(blocks).max(axis=2, keepdims=True)
    scale = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float16)
    sf = scale.astype(np.float32)
    inv = np.where(sf > 0, 1.0 / np.where(sf > 0, sf, 1.0), 0.0)
    q = np.clip(np.round(blocks * inv), -127, 127).astype(np.int8)
    raw = np.empty((out_f, in_f // 32, 34), dtype=np.uint8)
    raw[..., 0:2] = scale.view(np.uint8).reshape(out_f, in_f // 32, 2)
    raw[..., 2:34] = q.view(np.uint8)
    return raw.reshape(out_f, in_f // 32 * 34)


def _quantize_q4_k_tiles(arr: np.ndarray) -> np.ndarray:
    return repack_gguf_q4_k_tile16(quantize_gguf_q4_k(arr)[None]).tiles


def _quantize_q8_0_tiles(arr: np.ndarray) -> np.ndarray:
    tiles = repack_gguf_q8_0_tile16(_quantize_q8_0_raw(arr))
    return np.ascontiguousarray(tiles.tiles)


# Up to so many rows, products with the Q8_0 copies in launches of eight rows are faster than one with the tiles for
# many rows. A whole pass on a Radeon 8060S: 3.8 ms instead of 4.6 for two blocks, 5.9 instead of 6.7 for four, and no
# difference for eight.
NARROW_ROWS = 32


class DFlash2NativeDrafter:
    """Device-resident DFlash2 drafter forward + selector for one request.

    ``for_another_request`` gives the drafter of another one. They share the weights and
    the scratch, so they draft one after another, and each has its own context.
    """

    # DFlash2 attends bidirectionally within the block; DSpine overrides to True
    # for its block-causal attention.
    _attention_is_causal = False
    # Set where this class projects the target taps. DSpine and EAGLE-4 do that themselves.
    config = None
    # Scratch for attention over many keys. A drafter without it keeps the kernel for few.
    attn_parts = None
    # Host-upload and context-append chunk. Sliding-window drafters compact
    # their resident context in disjoint spans of this size; the logical
    # context (ctx_len) remains absolute.
    _APPEND_CHUNK = 1024
    # Rows of concatenated target taps projected per device launch.
    _TAP_CHUNK = 256
    _ctx_k_proj = None
    _tap_concat = None
    _tap_fc = None
    # The drafter that holds the weights, unless this one does. That one counts the others.
    _lender = None
    _narrow: Mapping[str, int] = MappingProxyType({})  # Q8_0 copies for products of few rows,
    _narrow_products: Mapping[str, Callable[..., None]] = MappingProxyType({})  # and these products.
    _lent = 0
    _retired = False

    @staticmethod
    def kv_capacity(context: int, window: int, chunk: int, block: int) -> int:
        """Physical context rows for a sliding-window drafter.

        A ring needs two disjoint spans of ``window + chunk`` rows for an
        in-place device memcpy compaction plus ``max(chunk, block)`` headroom.
        Non-sliding drafters keep the full context.
        """
        context = int(context)
        if window <= 0:
            return context
        return min(context, 2 * (int(window) + int(chunk)) + max(int(chunk), int(block)))

    @classmethod
    def _context_chunk_size(cls, context: int, block: int) -> int:
        context = int(context)
        block = int(block)
        return min(
            context,
            max(block, min(cls._APPEND_CHUNK, max(1, context // 4))),
        )

    def __init__(
        self,
        config: DFlashDraftConfig,
        weights: dict[str, np.ndarray],
        *,
        runtime: HipRuntime | None = None,
        max_context_len: int = 4096,
        threads: int = 128,
        quantize_weights: bool = True,
        own_context: bool = True,
        several_blocks: bool = False,
        narrow: Mapping[str, Callable[..., None]] | None = None,
    ) -> None:
        """Without ``own_context`` it cannot draft itself, only lend its weights.

        With ``several_blocks`` the weights take forms whose kernels run any number of rows, which
        ``DFlash2BlockBatch`` needs. Loom's kernels have a fixed block.
        ``narrow`` has products of one to eight BF16 rows with a raw Q8_0 matrix, ``bf16_f32`` and ``bf16_bf16``.
        With them the attention, the convolutions and the context have Q8_0 copies for a single block.
        """

        if not config.is_dflash2:
            raise ValueError(f"config is not a DFlash2 drafter: {config.architecture!r}")
        self.config = config
        self.runtime = runtime or get_hip_runtime()
        self._narrow_products = narrow or {}
        self.threads = threads
        self.hidden_size = int(config.hidden_size)
        self.num_layers = int(config.num_hidden_layers)
        self.intermediate_size = int(config.intermediate_size)
        self.head_dim = int(config.head_dim)
        self.num_q_heads = int(config.num_attention_heads)
        self.num_kv_heads = int(config.num_key_value_heads)
        self.q_features = self.num_q_heads * self.head_dim
        self.kv_features = self.num_kv_heads * self.head_dim
        self.group_size = int(config.conv_group_size)
        self.conv_proj_features = 2 * 2 * (self.hidden_size // self.group_size)  # 1280
        self.block_size = int(config.block_size)
        self.selector_rank = int(config.selector_rank)
        self.selector_top_k = int(config.selector_top_k)
        self.sliding_window = int(config.sliding_windows[0]) if config.sliding_windows else 0
        self.rope_theta = float(config.rope_theta)
        self.eps = float(config.rms_norm_eps)
        self.max_context_len = int(max_context_len)
        if self.max_context_len < 1:
            raise ValueError("DFlash2 drafter max_context_len must be positive")
        self._context_chunk = self._context_chunk_size(self.max_context_len, self.block_size)
        self._kv_capacity = self.kv_capacity(
            self.max_context_len, self.sliding_window, self._context_chunk, self.block_size,
        )
        self._kv_start = 0
        self.vocab_size = int(config.vocab_size)
        self._lib2 = build_dflash2(load=True)
        self._lib1 = build_dflash_drafter(load=True)

        # Host staging buffer for H2D uploads.  On this ROCm/driver combo,
        # hipMemcpy H2D from a host buffer that was allocated *after* a
        # device hipMalloc can segfault / corrupt the source.  Allocating the
        # staging buffer before any device allocation and memcpy'ing through
        # it sidesteps that quirk deterministically.
        max_wbytes = max((int(np.ascontiguousarray(a).nbytes) for a in weights.values()), default=0)
        staging_bytes = int(np.ceil(max(max_wbytes, 16 * 1024 * 1024) / 4)) * 4
        self._staging_np = np.empty(staging_bytes // 4, dtype=np.float32)
        self._staging_nbytes = staging_bytes

        self._bufs: list = []
        try:
            self._allocate(weights, quantize_weights=quantize_weights, own_context=own_context,
                           several_blocks=several_blocks)
        except BaseException:
            self._release()  # Nobody else could: a caller that makes room and tries again gets a new drafter.
            raise

    def _allocate(self, weights: dict[str, np.ndarray], *, quantize_weights: bool, own_context: bool,
                  several_blocks: bool) -> None:
        """Put the weights and everything a draft writes on the device."""

        config = self.config

        def _buf(nbytes: int):
            b = malloc(nbytes, runtime=self.runtime)
            self._bufs.append(b)
            return b

        _wdev: dict[str, int] = {}

        def _upload(name: str, arr: np.ndarray):
            b = _buf(arr.nbytes)
            self._staged_h2d(b.ptr, arr)
            _wdev[name] = b.ptr
            return b

        from hipengine.kernels.hip_gfx1100.quant import loom_draft

        self._raw_q8: dict[str, int] = {}
        self._loom_draft = (
            loom_draft.prepare(self.runtime)
            if quantize_weights and not several_blocks and 1 <= self.block_size <= 8 else None
        )
        if self._loom_draft:
            self._epoch = _upload('__epoch', np.array([self.block_size, 1, self.block_size], np.int32))

        # The forward is bandwidth-bound, so gate/up/down are Q4_K where the
        # exact row-tiled kernels take the block, else Q8_0 like o_proj; v + conv
        # projections stay BF16 (Q8 is slower at small out_features).
        # quantize_weights=False keeps every weight BF16, as a numerical reference.
        self._q8_tiles: dict[str, int] = {}
        self._q4_mlp: dict[int, tuple[int, int, int]] = {}
        quantized: set[str] = set()
        if quantize_weights and not self._loom_draft and q4_mlp_supported(
            self.block_size, self.hidden_size, int(config.intermediate_size)
        ):
            for layer in range(self.num_layers):
                names = [f"layers.{layer}.mlp.{part}_proj.weight" for part in ("gate", "up", "down")]
                if all(name in weights for name in names):
                    self._q4_mlp[layer] = tuple(
                        _upload(name, _quantize_q4_k_tiles(weights[name])).ptr for name in names)
                    quantized.update(names)
        if quantize_weights:
            for layer in range(self.num_layers):
                for suffix in ("mlp.gate_proj.weight", "mlp.up_proj.weight",
                               "mlp.down_proj.weight", "self_attn.o_proj.weight"):
                    name = f"layers.{layer}.{suffix}"
                    if name not in weights or name in quantized:
                        continue
                    n, k = weights[name].shape
                    raw = self._loom_draft and loom_draft.supports(self.block_size, k, n)
                    quantize = _quantize_q8_0_raw if raw else _quantize_q8_0_tiles
                    storage = self._raw_q8 if raw else self._q8_tiles
                    storage[name] = _upload(name, quantize(weights[name])).ptr
                    quantized.add(name)
        self._narrow = {}
        if self._narrow_products and quantize_weights and not self._loom_draft:
            parts = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                     "attention_conv.kernel_projection", "mlp_conv.kernel_projection")
            for name in ("fc.weight", *(f"layers.{layer}.{part}.weight" for layer in range(self.num_layers) for part in parts)):
                if name in weights and weights[name].shape[1] % 256 == 0 and weights[name].shape[0] % 16 == 0:
                    self._narrow[name] = _upload(f"{name}.q8_0", _quantize_q8_0_raw(weights[name])).ptr
        # Everything else runs as BF16.
        self.wdev: dict[str, int] = {
            name: _upload(name, _to_bf16_bits(arr)).ptr
            for name, arr in weights.items() if name not in quantized
        }
        # Precomputed rotary tables (position * rotary_dim layout).
        self._rope_max = self.max_context_len + self.block_size + 2
        self.cos_table, self.sin_table = self._upload_rope(self._rope_max)

        # Scratch buffers (block_size rows unless noted).
        hbytes = self.block_size * self.hidden_size * 2
        self.block_hidden_a = _buf(hbytes)  # layer input
        self.block_hidden_b = _buf(hbytes)  # layer output
        self.block_norm = _buf(hbytes)  # rmsnorm output
        self.conv_proj = _buf(self.block_size * self.conv_proj_features * 2)
        self.conv_out = _buf(hbytes)  # conv finish / mlp down output
        self.mlp_finish = _buf(hbytes)  # mlp conv finish output (no in-place alias)
        self.attn_out = _buf(hbytes)  # attention (attn scores) output
        self.o_proj_out = _buf(hbytes)  # o_proj output (separate from attn input)
        mlp_inter_bytes = self.block_size * int(config.intermediate_size) * 2
        self.mlp_gate = _buf(mlp_inter_bytes)  # gate projection (bs, intermediate) bf16
        self.mlp_up = _buf(mlp_inter_bytes)  # up projection (bs, intermediate) bf16
        self.q_out = _buf(self.block_size * self.q_features * 4)
        self.q_rot = _buf(self.block_size * self.q_features * 4)  # rotary output (no in-place pair race)
        self.k_out = _buf(self.block_size * self.kv_features * 4)
        self.attn_rows = (
            self.sliding_window if self.sliding_window > 0 else self.max_context_len
        ) + self.block_size
        self.qpos = _buf(self.block_size * 4)
        self.kpos = _buf(self.attn_rows * 4)
        self.attn_parts = _buf(dflash2_window_attention_parts_nbytes(
            self.attn_rows, self.num_q_heads, self.num_kv_heads)) if (
            dflash2_window_attention_supported(self.block_size, self.num_q_heads, self.num_kv_heads, self.head_dim)
        ) else None
        self.draft_hidden = _buf((self.block_size - 1) * self.hidden_size * 2)
        self.logits = _buf(self.block_size * self.vocab_size * 4)
        self.topk_ids = _buf(self.block_size * self.selector_top_k * 4)
        self.topk_vals = _buf(self.block_size * self.selector_top_k * 4)
        self.selector_h = _buf(self.block_size * self.selector_rank * 4)
        self.selector_path = _buf(self.block_size * 4)
        self.selector_scores = _buf(self.block_size * self.selector_top_k * 4)
        self.anchor_buf = _buf(4)

        self.projected_ctx = _buf(self._context_chunk * self.hidden_size * 2)
        self.ctx_kpos = _buf(self._context_chunk * 4)
        if own_context:
            self._open_context()

    def _open_context(self) -> None:
        """Allocate the per-layer K/V of the target's tokens, as far as attention looks back.

        Sliding-window drafters keep only the resident window; positions stay absolute.
        """
        # The rows after the context take the drafted block's K/V, so attention
        # reads one contiguous span. The next append overwrites them.
        self.ctx_k, self.ctx_v = [], []
        self.reset_context()
        rows = self._kv_capacity + self.block_size
        for buffers, width in ((self.ctx_k, 4), (self.ctx_v, 2)):
            for _ in range(self.num_layers):
                buffers.append(malloc(rows * self.kv_features * width, runtime=self.runtime))
                self._bufs.append(buffers[-1])

    def for_another_request(self) -> "DFlash2NativeDrafter":
        """A drafter with an empty context of its own that uses this one's weights and scratch."""
        lender = self._lender or self
        if lender._retired:
            raise RuntimeError("the drafter that holds the weights is closed")
        lender._ensure_append_scratch()
        other = copy.copy(lender)
        other._bufs, other._lender, other._lent = [], lender, 0
        lender._lent += 1
        try:
            other._open_context()
        except BaseException:
            other.close()
            raise
        return other

    def _ensure_append_scratch(self) -> None:
        """Allocate what appending target rows needs. Only a drafter that holds weights does it."""
        sizes = {"_ctx_k_proj": self._context_chunk * self.kv_features * 4}
        if width := getattr(self.config, "target_hidden_concat_size", None):
            sizes["_tap_concat"] = self._tap_rows * int(width) * 2
            sizes["_tap_fc"] = self._tap_rows * self.hidden_size * 2
        for name, nbytes in sizes.items():
            # Each by itself: if one does not fit, the next try goes on from there.
            if getattr(self, name) is None:
                buffer = malloc(nbytes, runtime=self.runtime)
                self._bufs.append(buffer)
                setattr(self, name, buffer)

    @property
    def _tap_rows(self) -> int:
        return min(self._TAP_CHUNK, self._context_chunk)

    def _upload_rope(self, positions: int) -> list[int]:
        """The addresses of new tables. Older ones stay until the drafter closes: another request may read them."""
        buffers = []
        try:
            for table in _dflash2_rope_tables(positions, self.rope_theta, self.head_dim):
                buffers.append(malloc(table.nbytes, runtime=self.runtime))
                self._staged_h2d(buffers[-1].ptr, table)
        except BaseException:
            for buffer in buffers:
                free(buffer, runtime=self.runtime)
            raise
        self._bufs += buffers
        return [buffer.ptr for buffer in buffers]

    def grow_context(self, max_context_len: int) -> bool:
        """Extend the position range in place when the window's K/V geometry allows it.

        A sliding-window drafter keeps the same resident K/V for any longer
        context; only its rotary tables cover absolute positions.
        """
        context = int(max_context_len)
        if context <= self.max_context_len:
            return True
        chunk = self._context_chunk_size(context, self.block_size)
        capacity = self.kv_capacity(context, self.sliding_window, chunk, self.block_size)
        if (self.sliding_window <= 0 or chunk != self._context_chunk
                or capacity != self._kv_capacity):
            return False
        lender, positions = self._lender or self, context + self.block_size + 2
        if positions > lender._rope_max:
            # At least twice as long, so all the older tables together are no larger than the new ones.
            positions = max(positions, 2 * lender._rope_max)
            lender.cos_table, lender.sin_table = lender._upload_rope(positions)
            lender._rope_max = positions
        self._rope_max, self.cos_table, self.sin_table = lender._rope_max, lender.cos_table, lender.sin_table
        self.max_context_len = context
        return True

    def close(self) -> None:
        """Release the context, and the weights once no other request drafts with them."""
        again, self._retired, lender = self._retired, True, self._lender
        if not self._lent:
            self._release()
        if lender is not None and not again:
            lender._lent -= 1
            if lender._retired and not lender._lent:
                lender._release()

    def _release(self) -> None:
        if self._lender is None and getattr(self, '_loom_draft', None):
            self._loom_draft[1].close()
            self._loom_draft = None
        for buf in self._bufs:
            free(buf, runtime=self.runtime)
        self._bufs.clear()

    def __enter__(self) -> "DFlash2NativeDrafter":
        return self

    def __exit__(self, *exc) -> None:  # noqa: D105
        self.close()

    # -- helpers -----------------------------------------------------------

    def _w(self, name: str) -> int:
        try:
            return self.wdev[name]
        except KeyError as exc:
            raise KeyError(f"missing DFlash2 drafter device weight {name!r}") from exc

    def product(self, x_ptr: int, name: str, out_ptr: int, rows: int, in_features: int, out_features: int, *,
                f32: bool = False) -> None:
        """``rows`` BF16 rows times the matrix ``name``, to BF16 or FP32. Few rows take its Q8_0 copy, if it has one.

        The time of few rows is that of reading the weights, and many rows share one reading.
        """

        owner = self._lender or self
        narrow = owner._narrow.get(name) if rows <= NARROW_ROWS else None
        if narrow is not None:
            launch = owner._narrow_products["bf16_f32" if f32 else "bf16_bf16"]
            for first in range(0, rows, 8):
                launch(x_ptr + first * in_features * 2, narrow, out_ptr + first * out_features * (4 if f32 else 2),
                       min(8, rows - first), in_features, out_features, runtime=self.runtime)
            return
        dense = dflash_dense_bf16_to_f32_wmma if f32 else dflash_dense_bf16_to_bf16_wmma
        dense(x_ptr, self._w(name), out_ptr, rows, in_features, out_features, library=self._lib1, runtime=self.runtime)

    def _dense_proj(self, x_ptr: int, name: str, out_ptr: int, rows: int,
                    in_features: int, out_features: int) -> None:
        """BF16 dense projection, Q8_0-accelerated when ``name`` is quantized.

        Raw Q8 projections use a prepared Loom module and a fixed block epoch.
        Weights quantized to Q8_0 T16 tiles (``self._q8_tiles``) run the row-tiled
        Q8 WMMA prefill, which reuses each weight tile across the block's rows and
        reads ~half the bytes of BF16. Unquantized weights fall back to the BF16
        WMMA dense kernel. The draft only proposes; the exact target verify keeps
        committed IDs == true AR regardless of drafter precision.
        """
        if rows <= NARROW_ROWS and name in getattr(self, "_narrow", ()):
            self.product(x_ptr, name, out_ptr, rows, in_features, out_features)
            return
        if name in getattr(self, '_raw_q8', ()):
            if rows != self.block_size:
                raise ValueError('raw Q8 draft requires the complete block')
            op, library = self._loom_draft
            op(x_ptr, self._raw_q8[name], out_ptr, rows, in_features, out_features,
               library=library, epoch=self._epoch.ptr)
            return
        tiles = getattr(self, "_q8_tiles", None)
        if tiles and name in tiles:
            from hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_t16_prefill import (
                gguf_q8_0_t16_wmma_prefill_auto_2wave_bf16_bf16_out,
            )
            gguf_q8_0_t16_wmma_prefill_auto_2wave_bf16_bf16_out(
                x_ptr, tiles[name], out_ptr, rows, in_features, out_features,
                runtime=self.runtime,
            )
            return
        dflash_dense_bf16_to_bf16(
            x_ptr, self._w(name), out_ptr, rows, in_features, out_features,
            library=self._lib1, runtime=self.runtime,
        )

    def upload_weight(self, name: str, arr: np.ndarray) -> int:
        """Upload a BF16 weight (e.g. the target ``output_head``) through the
        persistent host staging buffer and return its device pointer.

        IMPORTANT: on this ROCm/driver combo, a host->device memcpy of a
        freshly ``hipMalloc``'d buffer corrupts the first bytes.  Always route
        H2D uploads through ``_staged_h2d``/this method, never raw
        ``copy_host_to_device`` after a fresh malloc.  Re-uploading an existing
        name frees and re-allocates the device buffer."""
        old = self.wdev.pop(name, None)
        if old is not None:
            for buf in list(self._bufs):
                if buf.ptr == old:
                    free(buf, runtime=self.runtime)
                    self._bufs.remove(buf)
                    break
        arr_bf16 = _to_bf16_bits(np.ascontiguousarray(arr, dtype=np.float32))
        b = malloc(arr_bf16.nbytes, runtime=self.runtime)
        self._staged_h2d(b.ptr, arr_bf16)
        self._bufs.append(b)
        self.wdev[name] = b.ptr
        return b.ptr

    def _h2d(self, buf, arr: np.ndarray) -> None:
        self._staged_h2d(buf.ptr, arr)

    def _enqueue(self, buf, arr: np.ndarray) -> None:
        """Upload the few values a pass needs without draining the pass before it."""
        enqueue_host_array_to_device(buf, np.ascontiguousarray(arr), runtime=self.runtime)

    def _staged_h2d(self, dst_ptr: int, arr: np.ndarray) -> None:
        """Upload ``arr`` to ``dst_ptr`` through the persistent host staging
        buffer (avoids the post-hipMalloc H2D segfault quirk).  Arrays larger
        than the staging buffer are uploaded in contiguous chunks.

        The copy source is a byte view of ``_staging_np``, so the array that
        owns those bytes stays alive until the synchronous copy returns. The
        destination is a non-owning ``DeviceBuffer`` view of exactly the bytes
        this call writes, which is what the helper bounds-checks the count
        against; ``dst_ptr`` arrives as a bare address, so this method cannot
        verify the caller's allocation size beyond that.
        """
        arr_c = np.ascontiguousarray(arr)
        nbytes = arr_c.nbytes
        source = arr_c.reshape(-1).view(np.uint8)
        staging = self._staging_np.view(np.uint8)
        if nbytes <= self._staging_nbytes:
            staging_view = staging[:nbytes]
            staging_view[:] = source
            copy_host_array_to_device(
                DeviceBuffer(dst_ptr, nbytes), staging_view, nbytes, runtime=self.runtime
            )
            return
        chunk = self._staging_nbytes
        for offset in range(0, nbytes, chunk):
            size = min(chunk, nbytes - offset)
            staging_view = staging[:size]
            staging_view[:] = source[offset : offset + size]
            copy_host_array_to_device(
                DeviceBuffer(dst_ptr + offset, size), staging_view, size,
                runtime=self.runtime,
            )

    def _d2h(self, buf, shape: tuple[int, ...], dtype) -> np.ndarray:
        arr = np.empty(shape, dtype=dtype)
        if isinstance(buf, int):
            self.runtime.memcpy(host_array_ptr(arr), buf, arr.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
        else:
            copy_device_to_host(host_array_ptr(arr), buf, arr.nbytes, runtime=self.runtime)
        return arr

    def _d2d(self, dst, src, nbytes: int) -> None:
        self.runtime.memcpy_async(dst, src, nbytes, HipMemcpyKind.DEVICE_TO_DEVICE, 0)

    def _dense_bf16(self, x_ptr: int, name: str, out_ptr: int, rows: int, out_features: int) -> None:
        if rows <= 8 and name in getattr(self._lender or self, "_narrow", ()):
            self.product(x_ptr, name, out_ptr, rows, self.hidden_size, out_features)
            return
        dflash_dense_bf16_to_bf16(
            x_ptr, self._w(name), out_ptr, rows, self.hidden_size, out_features,
            library=self._lib1, runtime=self.runtime,
        )

    def _conv(self, hidden_ptr: int, proj_ptr: int, base_ptr: int, out_ptr: int, rows: int, side_offset: int) -> None:
        dflash2_grouped_conv(
            hidden_ptr, proj_ptr, base_ptr, out_ptr,
            rows, self.hidden_size, self.group_size,
            dyn_offset=side_offset, dyn_stride=self.conv_proj_features,
            library=self._lib2, runtime=self.runtime,
        )

    # -- projected-context cache -------------------------------------------

    def _reserve(self, rows: int) -> int:
        """Return the physical append offset; compact evicted rows first."""
        held = self.ctx_len - self._kv_start
        if held + rows <= self._kv_capacity:
            return held
        if self.sliding_window <= 0:
            raise ValueError("projected-context append exceeds native drafter capacity")
        keep = min(held, self.sliding_window + self._context_chunk)
        if held < 2 * keep or keep + rows > self._kv_capacity:
            raise ValueError("DFlash2 draft KV compaction would overlap live rows")
        k_row = self.kv_features * 4
        v_row = self.kv_features * 2
        src = (held - keep) * k_row
        vsrc = (held - keep) * v_row
        for layer in range(self.num_layers):
            k = self.ctx_k[layer]
            v = self.ctx_v[layer]
            self.runtime.memcpy(k.ptr, k.ptr + src, keep * k_row, HipMemcpyKind.DEVICE_TO_DEVICE)
            self.runtime.memcpy(v.ptr, v.ptr + vsrc, keep * v_row, HipMemcpyKind.DEVICE_TO_DEVICE)
        self._kv_start = self.ctx_len - keep
        return keep

    def reset_context(self) -> None:
        """Clear the logical context and any compacted physical start."""
        self.ctx_len = 0
        self._kv_start = 0

    def window_rows(self, end: int) -> list[tuple[int, int]]:
        """Address and size of the rows that attention can still reach at ``end``, in each K and V array.

        A context that stands there has them behind older ones. One that was reset gets them where ``stand_at``
        expects them.
        """
        rows = min(end, self.sliding_window) if self.sliding_window > 0 else end
        first = self.ctx_len - self._kv_start - rows if self.ctx_len == end else 0
        return [(buffer.ptr + first * width * self.kv_features, rows * width * self.kv_features)
                for k, v in zip(self.ctx_k, self.ctx_v, strict=True) for buffer, width in ((k, 4), (v, 2))]

    def stand_at(self, position: int) -> None:
        """The rows of ``window_rows(position)`` have been put in place: they are the whole context now."""
        if position > self.max_context_len:
            raise ValueError("DFlash2 draft window does not fit its context")
        self.ctx_len = position
        self._kv_start = max(0, position - self.sliding_window) if self.sliding_window > 0 else 0

    def can_resume(self, length: int) -> bool:
        length = int(length)
        return 0 <= length <= self.ctx_len and (
            not length or not self._kv_start
            or length >= self._kv_start + self.sliding_window
        )

    def skip_to(self, position: int) -> None:
        """Advance the absolute context without writing resident K/V rows.

        Long-prompt prefill chunks before the sliding window are discarded;
        the next append starts contiguously at ``position`` and attention keeps
        absolute positions through ``_kv_start``.
        """
        position = int(position)
        if position < self.ctx_len:
            raise ValueError("DFlash2 draft context must advance forward")
        if position > self.max_context_len:
            raise ValueError("DFlash2 draft context overflow")
        self.ctx_len = position
        self._kv_start = position

    def truncate(self, length: int) -> None:
        length = int(length)
        if not 0 <= length <= self.ctx_len:
            raise ValueError("DFlash2 draft truncate must move backward")
        if not self.can_resume(length):
            raise ValueError("DFlash2 draft prefix needs evicted KV rows")
        if not length:
            self._kv_start = 0
        self.ctx_len = length

    def _write_ctx_kv(
        self, proj_src_ptr: int, positions_i32: np.ndarray, rows: int, physical_base: int,
    ) -> None:
        """Project+rotate+store one bounded chunk of context K/V at ``physical_base``."""
        self._enqueue(self.ctx_kpos, positions_i32[:rows])
        kpos_ptr = self.ctx_kpos.ptr
        # WMMA dense amortizes the weight read over the appended rows, and both
        # outputs land in place: no per-layer scratch allocation or copy.
        self._ensure_append_scratch()
        for layer in range(self.num_layers):
            prefix = f"layers.{layer}.self_attn"
            self.product(proj_src_ptr, f"{prefix}.k_proj.weight", self._ctx_k_proj.ptr,
                         rows, self.hidden_size, self.kv_features, f32=True)
            self.product(proj_src_ptr, f"{prefix}.v_proj.weight",
                         self.ctx_v[layer].ptr + physical_base * self.kv_features * 2,
                         rows, self.hidden_size, self.kv_features)
            dflash_key_rmsnorm_rotary_f32(
                self._ctx_k_proj.ptr, self._w(f"{prefix}.k_norm.weight"),
                self.cos_table, self.sin_table, kpos_ptr,
                self.ctx_k[layer].ptr + physical_base * self.kv_features * 4,
                rows, self.num_kv_heads, self.head_dim, self.head_dim,
                self._rope_max, eps=self.eps, library=self._lib1, runtime=self.runtime,
            )

    def _append_ctx_kv(self, proj_src_ptr: int, positions_i32: np.ndarray, rows: int) -> None:
        """Project+rotate+store per-layer context K/V for projected rows.

        Rows are appended in bounded chunks so sliding-window drafters can
        compact between chunks while keeping absolute positions and ctx_len.
        """
        rows = int(rows)
        if rows < 0:
            raise ValueError("projected-context rows must be non-negative")
        if rows == 0:
            return
        if self.ctx_len + rows > self.max_context_len:
            raise ValueError("projected-context append exceeds native drafter capacity")
        positions_i32 = np.asarray(positions_i32, dtype=np.int32)
        if positions_i32.ndim != 1 or positions_i32.shape[0] < rows:
            raise ValueError("positions must cover every projected row")
        chunk = self._context_chunk
        for offset in range(0, rows, chunk):
            take = min(chunk, rows - offset)
            base = self._reserve(take)
            self._write_ctx_kv(
                int(proj_src_ptr) + offset * self.hidden_size * 2,
                positions_i32[offset:offset + take], take, base,
            )
            self.ctx_len += take

    def reset_projected_context(self, projected_bf16: np.ndarray) -> None:
        """Seed the projected-context cache with the full prompt (bf16 rows) and
        precompute the per-layer context K/V for those rows."""
        rows = int(projected_bf16.shape[0])
        if rows > self.max_context_len:
            raise ValueError("prompt projected rows exceed native drafter context capacity")
        self.reset_context()
        positions_i32 = np.arange(rows, dtype=np.int32)
        chunk = self._context_chunk
        for offset in range(0, rows, chunk):
            take = min(chunk, rows - offset)
            self._h2d(self.projected_ctx, np.ascontiguousarray(projected_bf16[offset:offset + take]))
            self._append_ctx_kv(
                self.projected_ctx.ptr, positions_i32[offset:offset + take], take,
            )

    def append_projected_rows(self, projected_bf16: np.ndarray, positions: np.ndarray) -> None:
        """Append accepted rows' projected hidden and per-layer rotated K/V."""
        rows = int(projected_bf16.shape[0])
        if rows == 0:
            return
        if self.ctx_len + rows > self.max_context_len:
            raise ValueError("projected-context append exceeds native drafter capacity")
        positions_i32 = np.asarray(positions, dtype=np.int32)
        if positions_i32.ndim != 1 or positions_i32.shape[0] < rows:
            raise ValueError("positions must cover every projected row")
        chunk = self._context_chunk
        for offset in range(0, rows, chunk):
            take = min(chunk, rows - offset)
            self._h2d(self.projected_ctx, np.ascontiguousarray(projected_bf16[offset:offset + take]))
            self._append_ctx_kv(
                self.projected_ctx.ptr, positions_i32[offset:offset + take], take,
            )

    def append_projected_rows_device(
        self, proj_src_ptr: int, positions: np.ndarray, rows: int,
    ) -> None:
        """Append projected rows already staged in a device buffer."""
        rows = int(rows)
        if rows < 0:
            raise ValueError("projected-context rows must be non-negative")
        if rows == 0:
            return
        if self.ctx_len + rows > self.max_context_len:
            raise ValueError("projected-context append exceeds native drafter capacity")
        positions_i32 = np.asarray(positions, dtype=np.int32)
        if positions_i32.ndim != 1 or positions_i32.shape[0] < rows:
            raise ValueError("positions must cover every projected row")
        self._append_ctx_kv(int(proj_src_ptr), positions_i32, rows)

    def append_target_taps_device(
        self, tap_ptrs, rows: int, positions: np.ndarray, *, tap_dtype: str,
    ) -> None:
        """Project target tap rows on device and append their context K/V.

        ``tap_ptrs`` holds one ``(rows, hidden)`` device pointer per target tap
        layer, in ``target_layer_ids`` order. ``tap_dtype`` is ``"fp32"`` for
        verifier taps and ``"bf16"`` for prefill taps.
        """
        from hipengine.kernels.hip_gfx1100.convert.cast import bf16_copy_strided_rows
        from hipengine.kernels.hip_gfx1100.speculative.dspine import dspine_concat_taps

        if tap_dtype not in ("fp32", "bf16"):
            raise ValueError("tap_dtype must be 'fp32' or 'bf16'")
        taps = [int(ptr) for ptr in tap_ptrs]
        hidden = self.hidden_size
        width = len(taps) * hidden
        if width != int(self.config.target_hidden_concat_size):
            raise ValueError("target tap count does not match the drafter's fc input")
        chunk = self._tap_rows
        self._ensure_append_scratch()
        row_bytes = hidden * (4 if tap_dtype == "fp32" else 2)
        for offset in range(0, int(rows), chunk):
            take = min(chunk, int(rows) - offset)
            sources = [ptr + offset * row_bytes for ptr in taps]
            if tap_dtype == "fp32":
                dspine_concat_taps(sources, self._tap_concat.ptr, take, hidden,
                                   runtime=self.runtime)
            else:
                for index, source in enumerate(sources):
                    bf16_copy_strided_rows(source, self._tap_concat.ptr, take, hidden,
                                           width, index * hidden, runtime=self.runtime)
            self.product(self._tap_concat.ptr, "fc.weight", self._tap_fc.ptr, take, width, hidden)
            dflash_rmsnorm_bf16(
                self._tap_fc.ptr, self._w("hidden_norm.weight"), self.projected_ctx.ptr,
                take, hidden, eps=self.eps, library=self._lib1, runtime=self.runtime)
            self._append_ctx_kv(self.projected_ctx.ptr, positions[offset:offset + take], take)

    # -- attention ---------------------------------------------------------

    def _upload_positions(self, positions: np.ndarray) -> None:
        """Publish the block's and its attention window's positions for every layer."""
        ctx = self.ctx_len
        block = positions[ctx : ctx + self.block_size].astype(np.int32)
        self._enqueue(self.qpos, block)
        first = max(0, ctx - self.sliding_window)
        self._enqueue(self.kpos, np.concatenate([np.arange(first, ctx, dtype=np.int32), block]))

    def _run_attention(self, hidden_ptr: int, layer: int) -> None:
        """q/k/v projections + head norms + rotary + sliding attention + o_proj
        into ``self.attn_out`` at the drafter's trained block geometry."""
        bs = self.block_size
        ctx = self.ctx_len
        q_proj, k_proj, v_proj = (f"layers.{layer}.self_attn.{part}_proj.weight" for part in "qkv")
        q_norm = self._w(f"layers.{layer}.self_attn.q_norm.weight")
        k_norm = self._w(f"layers.{layer}.self_attn.k_norm.weight")
        window = self.sliding_window
        ctx_start = max(0, ctx - window)
        physical_start = ctx_start - self._kv_start
        if physical_start < 0:
            raise ValueError("DFlash2 draft attention window is outside resident KV rows")
        ctx_rows = ctx - ctx_start
        keys = self.ctx_k[layer].ptr + physical_start * self.kv_features * 4
        values = self.ctx_v[layer].ptr + physical_start * self.kv_features * 2
        # Q/K/V via the WMMA-tiled dense kernels (weight read amortized over the
        # 16-row tile) instead of the naive one-block-per-output scalar mixed
        # GEMV, which re-read each weight row per draft row (~18x the bandwidth
        # floor at 5.4 ms/call). The draft only proposes; the exact target verify
        # keeps DFlash2 IDs == true AR. Q/K stay F32, V stays BF16 as before.
        self.product(hidden_ptr, q_proj, self.q_out.ptr, bs, self.hidden_size, self.q_features, f32=True)
        self.product(hidden_ptr, k_proj, self.k_out.ptr, bs, self.hidden_size, self.kv_features, f32=True)
        self.product(hidden_ptr, v_proj, values + ctx_rows * self.kv_features * 2, bs, self.hidden_size, self.kv_features)
        # Rotate q (block rows) and k (block rows) in one call.  query_out must
        # NOT alias query (the rotary reads paired dims in-place -> race).
        dflash_head_rmsnorm_rotary_f32(
            self.q_out.ptr, self.k_out.ptr, q_norm, k_norm,
            self.cos_table, self.sin_table, self.qpos.ptr, self.qpos.ptr,
            self.q_rot.ptr, keys + ctx_rows * self.kv_features * 4,
            1, bs, bs, self.num_q_heads, self.num_kv_heads,
            self.head_dim, self.head_dim, self._rope_max,
            eps=self.eps, library=self._lib1, runtime=self.runtime,
        )
        if self.attn_parts is not None and ctx_rows + bs >= WINDOW_ATTENTION_ROWS:
            dflash2_window_attention(
                self.q_rot.ptr, keys, values, self.qpos.ptr, self.kpos.ptr, self.attn_out.ptr,
                self.attn_parts.ptr, ctx_rows + bs, self.num_q_heads, self.num_kv_heads,
                sliding_window=window, is_causal=self._attention_is_causal,
                library=self._lib2, runtime=self.runtime,
            )
        else:
            dflash2_sliding_attention_f32_bf16(
                self.q_rot.ptr, keys, values, self.qpos.ptr, self.kpos.ptr, self.attn_out.ptr,
                1, bs, ctx_rows + bs, self.num_q_heads, self.num_kv_heads, self.head_dim,
                sliding_window=window, is_causal=self._attention_is_causal,
                library=self._lib2, runtime=self.runtime,
            )
        # o_proj maps attention output (q_features) -> hidden; in-place would
        # alias the WMMA input, so write to the dedicated o_proj_out buffer.
        self._dense_proj(
            self.attn_out.ptr, f"layers.{layer}.self_attn.o_proj.weight", self.o_proj_out.ptr,
            bs, self.q_features, self.hidden_size,
        )

    # -- forward -----------------------------------------------------------

    def _forward_layer(self, layer: int, *, debug_callback=None) -> None:
        """Run one fixed-geometry drafter layer; ``block_hidden_a`` holds the
        layer output on return (and becomes the next layer's input)."""
        bs = self.block_size
        half_offset = 2 * (self.hidden_size // self.group_size)  # 640
        in_layernorm = self._w(f"layers.{layer}.input_layernorm.weight")
        post_attn = self._w(f"layers.{layer}.post_attention_layernorm.weight")
        conv_base = self._w(f"layers.{layer}.attention_conv.base_kernel")
        conv_kp = f"layers.{layer}.attention_conv.kernel_projection.weight"
        mlp_base = self._w(f"layers.{layer}.mlp_conv.base_kernel")
        mlp_kp = f"layers.{layer}.mlp_conv.kernel_projection.weight"
        gate_proj = f"layers.{layer}.mlp.gate_proj.weight"
        up_proj = f"layers.{layer}.mlp.up_proj.weight"
        down_proj = f"layers.{layer}.mlp.down_proj.weight"

        # input_layernorm
        dflash_rmsnorm_bf16(self.block_hidden_a.ptr, in_layernorm, self.block_norm.ptr, bs, self.hidden_size,
                            eps=self.eps, library=self._lib1, runtime=self.runtime)
        # attention conv prepare (input side)
        self._dense_bf16(self.block_norm.ptr, conv_kp, self.conv_proj.ptr, bs, self.conv_proj_features)
        self._conv(self.block_norm.ptr, self.conv_proj.ptr, conv_base, self.conv_out.ptr, bs, 0)
        # attention
        self._run_attention(self.conv_out.ptr, layer)
        # attention conv finish (output side) reads o_proj_out.
        self._conv(self.o_proj_out.ptr, self.conv_proj.ptr, conv_base + 2 * self.hidden_size * 2, self.conv_out.ptr, bs, half_offset)
        # residual: layer_out = layer_input + attn_finish (B); mlp_norm = rmsnorm(layer_out)
        dflash_add_bf16(self.conv_out.ptr, self.block_hidden_a.ptr, self.block_hidden_b.ptr,
                        bs * self.hidden_size, library=self._lib1, runtime=self.runtime)
        dflash_rmsnorm_bf16(self.block_hidden_b.ptr, post_attn, self.block_norm.ptr, bs, self.hidden_size,
                            eps=self.eps, library=self._lib1, runtime=self.runtime)
        # MLP conv prepare (input side)
        self._dense_bf16(self.block_norm.ptr, mlp_kp, self.conv_proj.ptr, bs, self.conv_proj_features)
        self._conv(self.block_norm.ptr, self.conv_proj.ptr, mlp_base, self.conv_out.ptr, bs, 0)
        # MLP: gate/up -> silu_mul -> down
        q4 = self._q4_mlp.get(layer)
        if q4:
            gguf_q4_k_t16_dense_dual_rowtile_silu_bf16_bf16_out(
                self.conv_out.ptr, q4[0], q4[1], self.mlp_gate.ptr,
                bs, self.hidden_size, self.intermediate_size, runtime=self.runtime)
            gguf_q4_k_t16_dense_rowtile_col4_bf16_bf16_out(
                self.mlp_gate.ptr, q4[2], self.conv_out.ptr,
                bs, self.intermediate_size, self.hidden_size, runtime=self.runtime)
        else:
            self._dense_proj(self.conv_out.ptr, gate_proj, self.mlp_gate.ptr,
                             bs, self.hidden_size, self.intermediate_size)
            self._dense_proj(self.conv_out.ptr, up_proj, self.mlp_up.ptr,
                             bs, self.hidden_size, self.intermediate_size)
            dflash_silu_mul_bf16(self.mlp_gate.ptr, self.mlp_up.ptr, self.mlp_gate.ptr,
                                 bs * self.intermediate_size, library=self._lib1, runtime=self.runtime)
            self._dense_proj(self.mlp_gate.ptr, down_proj, self.conv_out.ptr,
                             bs, self.intermediate_size, self.hidden_size)
        # MLP conv finish (output side) — write to mlp_finish (not in-place).
        self._conv(self.conv_out.ptr, self.conv_proj.ptr, mlp_base + 2 * self.hidden_size * 2, self.mlp_finish.ptr, bs, half_offset)
        # residual: layer_out (B) + mlp_finish -> next input (A)
        dflash_add_bf16(self.mlp_finish.ptr, self.block_hidden_b.ptr, self.block_hidden_a.ptr,
                        bs * self.hidden_size, library=self._lib1, runtime=self.runtime)
        if debug_callback is not None:
            debug_callback(layer, self.block_hidden_a.ptr)

    def forward(
        self,
        noise_bf16: np.ndarray,
        positions: np.ndarray,
        *,
        debug_callback=None,
    ) -> int:
        """Run the 5-layer drafter at its trained block geometry.

        Returns the device pointer to ``(block_size - 1, hidden)`` final-normed
        draft rows; row zero is the anchor and is not returned.
        """
        self._h2d(self.block_hidden_a, noise_bf16)
        return self.forward_device(positions, debug_callback=debug_callback)

    def forward_device(self, positions: np.ndarray, *, debug_callback=None) -> int:
        """Run after the target embedding lookup filled block_hidden_a on device."""
        self._upload_positions(positions)
        for layer in range(self.num_layers):
            self._forward_layer(layer, debug_callback=debug_callback)
        norm = self._w("norm.weight")
        dflash_rmsnorm_bf16(
            self.block_hidden_a.ptr + self.hidden_size * 2,
            norm,
            self.draft_hidden.ptr,
            self.block_size - 1,
            self.hidden_size,
            eps=self.eps,
            library=self._lib1,
            runtime=self.runtime,
        )
        return self.draft_hidden.ptr

    # -- selector ----------------------------------------------------------

    def select(
        self,
        draft_hidden_ptr: int,
        output_head_bf16_ptr: int | None,
        logits_f32_ptr: int | None,
        anchor_ids: np.ndarray,
        *,
        scored: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run the top-16 selector over all trained draft rows.

        ``scored`` says that the logits cover only that many first tokens of the vocabulary.

        ``output_head_bf16_ptr`` is used to compute draft logits when
        ``logits_f32_ptr`` is None. Returns ``(path, scores)``.
        """
        rows = self.block_size - 1
        if logits_f32_ptr is None:
            if output_head_bf16_ptr is None:
                raise ValueError("select requires an output head or precomputed logits")
            dflash_dense_bf16_to_f32(
                draft_hidden_ptr, output_head_bf16_ptr, self.logits.ptr,
                rows, self.hidden_size, self.vocab_size,
                library=self._lib1, runtime=self.runtime,
            )
            logits_ptr = self.logits.ptr
        else:
            logits_ptr = logits_f32_ptr
        dflash2_top16_rows(
            logits_ptr, self.topk_ids.ptr, self.topk_vals.ptr,
            rows, scored or self.vocab_size, self.selector_top_k,
            library=self._lib2, runtime=self.runtime,
        )
        anchor_ids_arr = np.asarray(anchor_ids)
        if anchor_ids_arr.ndim == 0:
            anchor = np.asarray([int(anchor_ids_arr)], dtype=np.int32)
        else:
            anchor = np.asarray(anchor_ids_arr.ravel()[0], dtype=np.int32).reshape(1)
        self._enqueue(self.anchor_buf, anchor)
        dflash2_selector(
            draft_hidden_ptr, self._w("candidate_selector.hidden_projection.weight"),
            self.topk_ids.ptr, self.topk_vals.ptr, self.anchor_buf.ptr,
            self._w("candidate_selector.predecessor_codebook"),
            self._w("candidate_selector.successor_codebook"),
            self.selector_h.ptr, self.selector_path.ptr, self.selector_scores.ptr,
            rows, self.hidden_size, self.selector_rank, self.selector_top_k,
            self.vocab_size,
            library=self._lib2, runtime=self.runtime,
        )
        self.runtime.device_synchronize()
        path = self._d2h(self.selector_path, (rows,), np.int32)
        scores = self._d2h(self.selector_scores, (rows, self.selector_top_k), np.float32)
        return path, scores

    def last_candidates(self) -> np.ndarray:
        """Top-K candidates from the most recent fixed-geometry select call."""
        rows = self.block_size - 1
        return self._d2h(self.topk_ids, (rows, self.selector_top_k), np.int32)

    def last_logits_argmax(self) -> np.ndarray:
        """Argmax of the raw draft logits (unary, output head applied to the
        draft hidden) from the most recent ``select`` call — a diagnostic for
        whether the bilinear selector ranking beats the plain unary argmax."""
        rows = self.block_size - 1
        lg = self._d2h(self.logits, (rows, self.vocab_size), np.float32)
        return lg.argmax(axis=1).astype(np.int32)
