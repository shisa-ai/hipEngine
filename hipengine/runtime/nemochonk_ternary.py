"""Device weights of a ternary NemoChonk GGUF for ``NemochonkDeviceRunner``.

Attention, dense, shared and expert matrices stay in their packed GGUF formats.
So does the Q6_K embedding. The Q6_K head is uploaded twice: packed for a few
rows of logits, and as BF16 for the greedy screen and larger batches. Weights the
release stores as BF16 values are uploaded as BF16. A draft head keeps its MXFP4
experts; its matrices are BF16 for prompts and 4-bit for drafting.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from hipengine.core.hip import HipMemcpyKind
from hipengine.kernels.hip_gfx1100.quant.gguf_q6_k_embedding import (
    build_gguf_q6_k_embedding, gguf_q6_k_embedding_i32_ids_bf16_out)
from hipengine.kernels.hip_gfx1100.quant.gguf_q6_k_t16_gemv import (
    build_gguf_q6_k_t16_gemv, gguf_q6_k_t16_gemv_decode_bf16_f32_out, gguf_q6_k_t16_gemv_rowtile_bf16_f32_out)
from hipengine.kernels.hip_gfx1151 import ternary_g128
from hipengine.kernels.hip_gfx1151.nemochonk import NemochonkGlue
from hipengine.kernels.hip_gfx1151.nemochonk_expand import nemochonk_bf16_tile_product_packed
from hipengine.kernels.hip_gfx1151.nemochonk_lowp import build_nemochonk_lowp, nemochonk_pack_g32
from hipengine.loading.nemochonk import float32_to_bf16_bits
from hipengine.loading.nemochonk_gguf import EXPERT_STACKS, NemochonkGGUFWeights
from hipengine.quant.gguf import dequantize_gguf_data
from hipengine.quant.gguf_t16 import GGUF_Q6_K_T16_BLOCK_BYTES, GGUF_T16_COLS, repack_gguf_q6_k_tile16
from hipengine.quant.mxfp import split_gguf_mxfp4
from hipengine.runtime.nemochonk_device import (
    NemochonkDeviceError, NemochonkDeviceRunner, NemochonkDeviceWeights, _lowp_trunk_bits, _pread_into,
    _resident_state_bytes, _snapshot_rows)
from hipengine.runtime.nemochonk_residency import KV_PAGE_SIZE, pool_page_count

# Largest prompt batch; longer prompts run in several.
_MAX_BATCH = 4096
# Up to this many tokens, routed experts run one product per route instead of being sorted by expert.
_ROUTED_TOKENS = 32
# Dense products unpack their weights to BF16 from this many rows on gfx1151; int8 panels are faster below.
_BF16_ROWS = 1024
_DENSE_ROWS = 8  # up to here a product that unpacks each weight once beats the matrix unit
_TILE_ROWS = 128
_UPLOAD_BYTES = 64 << 20
# PromptReuse samples free memory before rollback buffers are allocated.
# Its limit must come from the same budget as the cache and those buffers.
TERNARY_PREFIX_BYTES = 1 << 30


def ternary_serving_limits(spec, *, weight_bytes: int, device_bytes: int, host_bytes: int | None,
                           capacity: int | None, pool_bytes: int, prefix_contexts: int) -> tuple[int, int]:
    """Fit the shared pool on unified memory before uploading any weights.

    Both runners allocate a page for every target page. Unlike the MXFP4
    path, these weights cannot spill to a separate host memory pool.
    Allow 4.5 GiB for the bounded prefill, draft and repack buffers (3.7 GiB
    on Flash at 4096 rows), 1 GiB for saved prompts and 5 GiB for the system.
    """
    free = device_bytes if host_bytes is None else min(device_bytes, host_bytes)
    budget = free - weight_bytes - (9 << 29) - TERNARY_PREFIX_BYTES - (5 << 30)
    target, draft, recurrent, snapshot = _resident_state_bytes(spec)
    limit = spec.max_position_embeddings
    minimum = min(limit, 8192)

    def fits(slots: int, context: int) -> bool:
        pages = -(-context // KV_PAGE_SIZE)
        pool = pool_page_count(pages, max(slots, prefix_contexts) * pages, pool_bytes, target)
        tables = (4 * pages + 8) * (2 if draft else 1)
        snapshots = _snapshot_rows(slots, NemochonkDeviceRunner.MAX_LOGIT_ROWS) * snapshot
        return pool * (target + draft) + slots * (recurrent + tables) + snapshots <= budget

    # Only unpinned slots can give way. Search page boundaries: the cost
    # flattens at the pool cap, then grows again for a single long request.
    for slots in (range(8, 0, -1) if capacity is None else (capacity,)):
        if not fits(slots, minimum):
            continue
        lo, hi = -(-minimum // KV_PAGE_SIZE), -(-limit // KV_PAGE_SIZE)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if fits(slots, mid * KV_PAGE_SIZE):
                lo = mid
            else:
                hi = mid - 1
        return slots, min(limit, lo * KV_PAGE_SIZE)
    raise MemoryError(
        f"NemoChonk Flash cannot fit {minimum} tokens with {free / 2**30:.1f} GiB free and "
        f"{weight_bytes / 2**30:.1f} GiB of weights. Free memory or set --max-context-tokens "
        "and --max-active-requests explicitly to size the cache yourself."
    )


@dataclass(frozen=True)
class _Matrix:
    kind: int
    signs: int
    block: int


@dataclass(frozen=True)
class _Tier:
    kind: int
    weight: int
    scale: int
    id_map: int


@dataclass(frozen=True)
class _Experts:
    signs: int
    block: int
    tiers: tuple[_Tier, ...]


class NemochonkTernaryDeviceWeights(NemochonkDeviceWeights):
    """Uploads ``NemochonkGGUFWeights`` and runs its packed products."""

    def __init__(self, host: NemochonkGGUFWeights, *, target_arch: str = "gfx1151", runtime=None, allocator=None,
                 progress: bool = False, use_lowp_trunk: bool = False) -> None:
        self.host = host
        self._matrices: dict[int, _Matrix] = {}
        self._experts: dict[int, dict[str, _Experts]] = {}
        self._signs: dict[int, int] = {}
        self._shapes: dict[int, tuple[int, int]] = {}
        self._reserved = 0
        super().__init__(host.spec, host, target_arch=target_arch, runtime=runtime, allocator=allocator,
                         progress=progress, use_lowp_trunk=use_lowp_trunk)

    # -- loading -----------------------------------------------------------
    def _load(self) -> None:
        started = time.perf_counter()
        spec, names = self.spec, self.host.names
        self.library = ternary_g128.build_ternary_g128()
        self._q6_k_t16 = build_gguf_q6_k_t16_gemv()
        self._q6_k_embedding = build_gguf_q6_k_embedding()
        self._staging = self.runtime.host_malloc(_UPLOAD_BYTES)
        self._files: dict[object, int] = {}
        try:
            for width, signs in self.host.rotations.signs.items():
                self._signs[width] = self._put(f"signs.{width}", np.asarray(signs, np.int8))
            embed, head = (self.host.names[name] for name in ("model.embed_tokens.weight", "lm_head.weight"))
            if self._is_q6_k(embed):
                self._put_raw("embed.q6_k", embed)
            else:
                self._put_rounded("embed", embed)
            if self._is_q6_k(head) and self.host.tensors[head][1].shape[0] % GGUF_T16_COLS == 0:
                self._put_q6_k_t16("lm_head", head)
                self.packed_head = True
            else:
                self._put_rounded("lm_head", head)
            self._put_f32("final_norm", "model.norm.weight")
            self._put_f32("final_read", "model.wide_residual_readout.read_logit")
            for block in spec.blocks:
                self._load_block(block, names)
            if spec.mtp is not None:
                self._load_mtp()
        finally:
            self.runtime.host_free(self._staging)
            for fd in self._files.values():
                os.close(fd)
            self._files.clear()
        self.load_seconds = time.perf_counter() - started

    def reserve(self, max_tokens: int) -> int:
        spec, tokens = self.spec, min(max_tokens, _MAX_BATCH)
        if tokens > self._reserved:
            for key in ("ternary.staged", "ternary.hidden", "ternary.groups", "ternary.inputs", "ternary.weights"):
                if key in self.ptrs:
                    self.allocator.free(self.ptrs.pop(key))
            inputs = max((shape[1] for shape in self._shapes.values()), default=512)
            pairs = tokens * spec.num_experts_per_tok
            # A final tile of seven reads eight staged rows, even after earlier full tiles.
            staged_rows = -(-tokens // _DENSE_ROWS) * _DENSE_ROWS
            self._staged = self._alloc("ternary.staged", max(
                staged_rows * ternary_g128.staged_bytes(max(inputs, spec.expert_latent_dim)),
                pairs * ternary_g128.staged_bytes(spec.expert_hidden_dim)))
            self._hidden = self._alloc(
                "ternary.hidden", _ROUTED_TOKENS * spec.num_experts_per_tok * spec.expert_hidden_dim * 4)
            self._groups = self._alloc("ternary.groups", _ROUTED_TOKENS * spec.num_experts_per_tok * 4 * 4)
            if tokens >= _BF16_ROWS:
                self._inputs = self._alloc("ternary.inputs", -(-tokens // 128) * 128 * inputs * 2)
                self._weights = self._alloc("ternary.weights", max(n * k for n, k in self._shapes.values()) * 2)
            self._reserved = tokens
        return tokens

    def _load_block(self, block, names) -> None:
        spec, b, model = self.spec, block.index, f"model.layers.{block.index}"
        attn, mlp = f"{model}.self_attn", f"{model}.mlp"

        def wide(short: str, owner: str) -> None:
            for leaf, key in (("read_logit", "read"), ("write_logit", "write"), ("retention_logit", "ret")):
                self._put_f32(f"b{b}.{short}_{key}", f"{model}.{owner}.{leaf}")

        self._put_f32(f"b{b}.input_norm", f"{model}.input_layernorm.weight")
        wide("attn", "attention_wide_residual")
        if block.is_gdp:
            self._put_packed(f"b{b}.gdp_in_proj", [f"{attn}.{part}.weight" for part in ("wq", "wk", "wv", "wo_gate")])
            self._put_packed(f"b{b}.gdp_o_proj", [f"{attn}.o_proj.weight"])
            self._put_bf16(f"b{b}.gdp_conv_w", *(f"{attn}.{part}_conv1d.weight" for part in "qkv"))
            self._put_bf16(f"b{b}.gdp_decay_beta", f"{attn}.w_decay.weight", f"{attn}.w_beta.weight")
            for key, leaf in (("gdp_o_norm", "o_norm.weight"), ("gdp_a_log", "A_log"), ("gdp_dt_bias", "dt_bias")):
                self._put_f32(f"b{b}.{key}", f"{attn}.{leaf}")
        else:
            self._put_packed(f"b{b}.qkv", [f"{attn}.{part}.weight" for part in ("wq", "wk", "wv")])
            self._put_packed(f"b{b}.attn_o_proj", [f"{attn}.o_proj.weight"])
        if block.has_indexer:
            idx = f"{attn}.indexer"
            for key, leaf in (("q_norm_w", "q_input_norm.weight"), ("q_norm_b", "q_input_norm.bias"),
                              ("k_norm_w", "k_norm.weight"), ("k_norm_b", "k_norm.bias")):
                self._put_f32(f"b{b}.idx_{key}", f"{idx}.{leaf}")
            self._put_bf16(f"b{b}.idx_wq_b", f"{idx}.wq_b.weight")
            self._put_bf16(f"b{b}.idx_wk_weights", f"{idx}.wk.weight", f"{idx}.weights_proj.weight")
        if not block.has_ffn:
            return
        self._put_f32(f"b{b}.post_norm", f"{model}.post_attention_layernorm.weight")
        wide("ffn", "ffn_wide_residual")
        if not block.is_moe:
            self._put_packed(f"b{b}.ffn_w1", [f"{mlp}.w1.weight"])
            self._put_packed(f"b{b}.ffn_w2", [f"{mlp}.w2.weight"])
            return
        self._put_f32(f"b{b}.shortcut_norm", f"{mlp}.shortcut_norm.weight")
        self._put_f32(f"b{b}.shortcut_read", f"{mlp}.shortcut_wide_residual.read_logit")
        self._put_f32(f"b{b}.router_bias", f"{mlp}.router_biases")
        self._put_f32(f"b{b}.routed_norm", f"{mlp}.routed_expert_norm.weight")
        self._put_bf16(f"b{b}.gate_w", f"{mlp}.gate.weight")
        for key, leaf in (("routed_down", "routed_expert_down_proj"), ("routed_up", "routed_expert_up_proj"),
                          ("shared_w1", "shared_experts.w1"), ("shared_w2", "shared_experts.w2")):
            self._put_packed(f"b{b}.{key}", [f"{mlp}.{leaf}.weight"])
        self._experts[b] = {projection: self._put_experts(b, projection) for projection in EXPERT_STACKS}

    def _load_mtp(self) -> None:
        mtp, layer = self.spec.mtp, "mtp.layers.0"
        attn, idx, mlp = f"{layer}.self_attn", f"{layer}.self_attn.indexer", f"{layer}.mlp"
        for key, name in (("norm_e", "mtp.norm_e.weight"), ("norm_h", "mtp.norm_h.weight"), ("norm", "mtp.norm.weight"),
                          ("attn_norm", f"{layer}.input_layernorm.weight"),
                          ("ffn_norm", f"{layer}.post_attention_layernorm.weight"),
                          ("idx_q_norm_w", f"{idx}.q_input_norm.weight"), ("idx_q_norm_b", f"{idx}.q_input_norm.bias"),
                          ("idx_k_norm_w", f"{idx}.k_norm.weight"), ("idx_k_norm_b", f"{idx}.k_norm.bias"),
                          ("router_bias", f"{mlp}.router_biases"), ("routed_norm", f"{mlp}.routed_expert_norm.weight"),
                          *([("shortcut_norm", f"{mlp}.shortcut_norm.weight")] if mtp.shortcut_moe else [])):
            self._put_f32(f"mtp.{key}", name)
        for key, *names in (("linear", "mtp.linear"), ("qkv", f"{attn}.wq", f"{attn}.wk", f"{attn}.wv"),
                            ("o_proj", f"{attn}.o_proj"), ("idx_wq_b", f"{idx}.wq_b"),
                            ("idx_wk_weights", f"{idx}.wk", f"{idx}.weights_proj"), ("gate_w", f"{mlp}.gate"),
                            ("routed_down", f"{mlp}.routed_expert_down_proj"),
                            ("routed_up", f"{mlp}.routed_expert_up_proj"),
                            ("shared_w1", f"{mlp}.shared_experts.w1"), ("shared_w2", f"{mlp}.shared_experts.w2")):
            self._put_draft_matrix(f"mtp.{key}", [self.host.names[f"{name}.weight"] for name in names])
        glue = NemochonkGlue(self.target_arch, runtime=self.runtime)
        for projection in EXPERT_STACKS:
            self._put_mxfp4(glue, f"mtp.expert_{projection}", self.host.names[f"{mlp}.experts.{projection}.weight"])

    def _put_draft_matrix(self, key: str, names: list[str]) -> None:
        """BF16 matrices stacked by row, with a low-bit copy for a few rows at a time."""
        shapes = [self.host.tensors[name][1].shape for name in names]
        rows, width = sum(shape[0] for shape in shapes), shapes[0][1]
        ptr, done = self._alloc(key, rows * width * 2), 0
        for name in names:
            done += self._copy(name, ptr + done)
        bits = _lowp_trunk_bits(key)
        if not self.use_lowp_trunk or bits is None or rows % 32 or width % 128 or min(rows, width) < 128:
            return
        codes = self._alloc(f"{key}.lowp_codes", rows * width * bits // 8)
        scales = self._alloc(f"{key}.lowp_scales", rows * (width // 32) * 2)
        nemochonk_pack_g32(ptr, codes, codes + rows * width // 2 if bits > 4 else 0, scales, rows, width, bits=bits,
                           runtime=self.runtime, library=build_nemochonk_lowp(self.target_arch))
        self.runtime.stream_synchronize(0)
        self._lowp_by_bf16_ptr[ptr] = (bits, codes, scales)

    def _put_mxfp4(self, glue: NemochonkGlue, key: str, name: str) -> None:
        raw, (count, rows, width) = self.host.storage(name), self.host.tensors[name][1].shape
        weights = self._alloc(key, count * rows * width // 2)
        scales = self._alloc(f"{key}_scale", count * rows * width // 32)
        with ThreadPoolExecutor(min(16, os.cpu_count() or 1)) as pool:
            for expert, parts in enumerate(pool.map(lambda e: split_gguf_mxfp4(raw[e]), range(count))):
                for ptr, part in zip((weights, scales), parts, strict=True):
                    self.runtime.memcpy(ptr + expert * part.nbytes, part.ctypes.data, part.nbytes,
                                        HipMemcpyKind.HOST_TO_DEVICE)
        self._repack_expert_bank(glue, key, count, rows, width // 2)

    def _lm_head_chunks(self, step: int):
        name = self.host.names["lm_head.weight"]
        raw, info = self.host.storage(name), self.host.tensors[name][1]
        if name in self.host.rotations.blocks:
            raise NemochonkDeviceError(f"rotated {name} is not supported")

        def decode(at: int) -> tuple[int, np.ndarray]:
            values = dequantize_gguf_data(np.asarray(raw[at:at + step]), info.ggml_type)
            return at, np.ascontiguousarray(float32_to_bf16_bits(np.asarray(values, np.float32)))

        with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
            yield from pool.map(decode, range(0, info.shape[0], step))

    def _put(self, key: str, values: np.ndarray) -> int:
        values = np.ascontiguousarray(values)
        ptr = self._alloc(key, values.nbytes)
        self.runtime.memcpy(ptr, values.ctypes.data, values.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
        return ptr

    def _put_f32(self, key: str, name: str) -> int:
        values = np.asarray(self.host[name], np.float32)
        if key.endswith("router_bias"):
            self.host_f32[key] = values.copy()
        return self._put(key, values.reshape(-1))

    def _put_bf16(self, key: str, *names: str) -> int:
        """Upload matrices stacked by row, which must hold BF16 values."""
        values = np.concatenate([self.host[name] for name in names])
        if (np.ascontiguousarray(values, "<f4").view("<u4") & 0xFFFF).any():
            raise NemochonkDeviceError(f"{names[0]} does not hold BF16 values")
        return self._put(key, float32_to_bf16_bits(values))

    def _is_q6_k(self, name: str) -> bool:
        return self.host.tensors[name][1].ggml_type_name == "Q6_K" and name not in self.host.rotations.blocks

    def _put_raw(self, key: str, name: str) -> int:
        ptr = self._alloc(key, self.host.tensors[name][1].nbytes)
        self._copy(name, ptr)
        return ptr

    def _put_rounded(self, key: str, name: str) -> int:
        raw, info = self.host.storage(name), self.host.tensors[name][1]
        if name in self.host.rotations.blocks:
            raise NemochonkDeviceError(f"rotated {name} is not supported")
        rows, width = info.shape
        ptr, step = self._alloc(key, rows * width * 2), 2048

        def decode(at: int) -> tuple[int, np.ndarray]:
            values = dequantize_gguf_data(np.asarray(raw[at:at + step]), info.ggml_type)
            return at, np.ascontiguousarray(float32_to_bf16_bits(np.asarray(values, np.float32)))

        with ThreadPoolExecutor(min(16, os.cpu_count() or 1)) as pool:
            for at, bits in pool.map(decode, range(0, rows, step)):
                self.runtime.memcpy(ptr + at * width * 2, bits.ctypes.data, bits.nbytes,
                                    HipMemcpyKind.HOST_TO_DEVICE)
        return ptr

    def _put_q6_k_t16(self, key: str, name: str) -> int:
        raw, info = self.host.storage(name), self.host.tensors[name][1]
        rows, step = info.shape[0], 2048
        stride = info.shape[1] // 256 * GGUF_Q6_K_T16_BLOCK_BYTES // GGUF_T16_COLS
        ptr = self._alloc(key, rows * stride)

        def pack(at: int) -> tuple[int, np.ndarray]:
            return at, np.ascontiguousarray(repack_gguf_q6_k_tile16(np.asarray(raw[at:at + step])[None]).tiles)

        with ThreadPoolExecutor(min(16, os.cpu_count() or 1)) as pool:
            for at, tiles in pool.map(pack, range(0, rows, step)):
                self.runtime.memcpy(ptr + at * stride, tiles.ctypes.data, tiles.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
        return ptr

    def _copy(self, name: str, dst: int) -> int:
        path, info = self.host.tensors[name]
        fd = self._files.get(path)
        if fd is None:
            fd = self._files[path] = os.open(path, os.O_RDONLY)
        for done in range(0, info.nbytes, _UPLOAD_BYTES):
            count = min(_UPLOAD_BYTES, info.nbytes - done)
            _pread_into(fd, self._staging, count, info.data_offset + done)
            self.runtime.memcpy(dst + done, self._staging, count, HipMemcpyKind.HOST_TO_DEVICE)
        # The device copy is the only one needed; two would not fit in memory.
        os.posix_fadvise(fd, info.data_offset, info.nbytes, os.POSIX_FADV_DONTNEED)
        return info.nbytes

    def _rotation(self, names: list[str], width: int) -> tuple[int, int]:
        blocks = {self.host.rotations.blocks.get(name, 0) for name in names}
        if len(blocks) != 1:
            raise NemochonkDeviceError(f"{names[0]} and its neighbours are rotated differently")
        block = blocks.pop()
        return (self._signs[width], block) if block else (0, 512)

    def _put_packed(self, key: str, runtime_names: list[str]) -> int:
        names = [self.host.names[name] for name in runtime_names]
        infos = [self.host.tensors[name][1] for name in names]
        kinds = {info.ggml_type for info in infos}
        if len(kinds) != 1 or not kinds <= ternary_g128.FORMATS:
            raise NemochonkDeviceError(f"no packed product for {names[0]} ({infos[0].ggml_type_name})")
        ptr = self._alloc(key, sum(info.nbytes for info in infos))
        done = 0
        for name in names:
            done += self._copy(name, ptr + done)
        self._shapes[ptr] = (sum(info.shape[0] for info in infos), infos[0].shape[-1])
        self._matrices[ptr] = _Matrix(kinds.pop(), *self._rotation(names, infos[0].shape[-1]))
        return ptr

    def _put_experts(self, b: int, projection: str) -> _Experts:
        in_high, rows = self.host.expert_tiers(b, projection)
        tiers, names = [], []
        for high in (False, True):
            member = in_high == high
            if not member.any():
                continue
            weight, scale = self.host.expert_stack(b, projection, high)
            info = self.host.tensors[weight][1]
            if info.ggml_type not in ternary_g128.FORMATS:
                raise NemochonkDeviceError(f"no packed product for {weight} ({info.ggml_type_name})")
            key = f"b{b}.{projection}.{'hi' if high else 'lo'}"
            ptr = self._alloc(key, info.nbytes)
            self._copy(weight, ptr)
            tiers.append(_Tier(info.ggml_type, ptr, self._put(f"{key}.scale", self.host.storage(scale)),
                               self._put(f"{key}.map", np.where(member, rows, -1).astype(np.int32))))
            names.append(weight)
        return _Experts(*self._rotation(names, self.host.expert_shape(projection)[1]), tuple(tiers))

    # -- products ----------------------------------------------------------
    def packed_product(self, x, weight, out, rows, in_features, out_features, *, exact_arithmetic=False) -> bool:
        matrix = self._matrices.get(weight)
        if matrix is None:
            return False
        options = dict(library=self.library, runtime=self.runtime)
        if rows > self._reserved:
            raise NemochonkDeviceError(f"{rows} rows exceed the reserved {self._reserved}")
        if not exact_arithmetic and rows >= _BF16_ROWS and out_features % 128 == 0:
            ternary_g128.ternary_rotate_panel(x, matrix.signs, self._inputs, rows, in_features, matrix.block, **options)
            ternary_g128.ternary_expand_panel(matrix.kind, weight, self._weights, out_features, in_features, **options)
            nemochonk_bf16_tile_product_packed(self._inputs, self._weights, out, rows, in_features, out_features,
                                               rows_tile=128, runtime=self.runtime)
            return True
        ternary_g128.ternary_stage(x, matrix.signs, self._staged, rows, in_features, matrix.block, bf16=True, **options)
        if rows > _DENSE_ROWS and not exact_arithmetic:
            ternary_g128.ternary_dense_panel(matrix.kind, self._staged, weight, out, rows, out_features, in_features,
                                             bf16_out=True, **options)
            return True
        # The panel sums in a different order. Keep each verification row on the same
        # reduction as decode without splitting the attention or expert batches.
        stride = ternary_g128.staged_bytes(in_features)
        for start in range(0, rows, _DENSE_ROWS):
            count = min(_DENSE_ROWS, rows - start)
            src, dst = self._staged + start * stride, out + start * out_features * 2
            if count == 1:
                ternary_g128.ternary_product(matrix.kind, src, weight, dst, out_features, in_features,
                                             bf16_out=True, **options)
            else:
                ternary_g128.ternary_dense_rows(matrix.kind, src, weight, dst, count, out_features, in_features,
                                                bf16_out=True, **options)
        return True

    def packed_logits(self, x, weight, out, rows) -> bool:
        if not self.packed_head or weight != self.ptrs["lm_head"]:
            return False
        hidden, vocab = self.spec.hidden_size, self.spec.vocab_size
        for row in range(0, rows, 8):
            count = min(8, rows - row)
            # Both give the same bits; the second reads the weights once for all its rows.
            product = gguf_q6_k_t16_gemv_decode_bf16_f32_out if count == 1 else gguf_q6_k_t16_gemv_rowtile_bf16_f32_out
            product(x + row * hidden * 2, weight, out + row * vocab * 4, count, hidden, vocab,
                    library=self._q6_k_t16, runtime=self.runtime)
        return True

    def embed_tokens(self, glue, ids, out, tokens) -> None:
        packed = self.ptrs.get("embed.q6_k")
        if packed is None:
            return super().embed_tokens(glue, ids, out, tokens)
        gguf_q6_k_embedding_i32_ids_bf16_out(ids, packed, out, tokens, self.spec.hidden_size, self.spec.vocab_size,
                                     library=self._q6_k_embedding, runtime=self.runtime)

    def packed_experts(self, block, ws, tokens, glue) -> bool:
        experts, spec = self._experts[block], self.spec
        routes, latent, inner = spec.num_experts_per_tok, spec.expert_latent_dim, spec.expert_hidden_dim
        up, down, pairs, clamp = experts["w1"], experts["w2"], tokens * routes, spec.activation_clamp_scale
        options = dict(library=self.library, runtime=self.runtime)
        ternary_g128.ternary_stage(ws["routed_in"], up.signs, self._staged, tokens, latent, up.block, bf16=True,
                                   **options)
        if tokens <= _ROUTED_TOKENS:
            routed = dict(ids=ws["router_ids"], jobs=pairs, **options)
            if tokens > 1:  # Neighbouring tokens of one text repeat a third of their experts and more.
                ternary_g128.ternary_share_jobs(ws["router_ids"], self._groups, pairs, **options)
                routed.update(groups=self._groups, jobs_per_row=routes)
            for tier in up.tiers:
                ternary_g128.ternary_product(tier.kind, self._staged, tier.weight, self._hidden, inner, latent,
                                             row_scale=tier.scale, id_map=tier.id_map, jobs_per_x=routes, clamp=clamp,
                                             **routed)
            ternary_g128.ternary_stage(self._hidden, down.signs, self._staged, pairs, inner, down.block, **options)
            for tier in down.tiers:
                ternary_g128.ternary_product(tier.kind, self._staged, tier.weight, ws["pair_accum"], latent, inner,
                                             row_scale=tier.scale, id_map=tier.id_map,
                                             job_weight=ws["router_weights"], **routed)
            return True
        tiles = tuple(ws[f"chunk_{name}"] for name in ("expert", "start", "rows", "count"))
        glue.sort_pairs_by_expert(ws["router_ids"], ws["router_weights"], pairs, spec.num_experts, routes,
                                  ws["expert_offsets"], ws["sorted_tokens"], ws["sorted_weights"], ws["sorted_orig"],
                                  *tiles, _TILE_ROWS)
        grouped = dict(tiles=tiles, max_tiles=spec.num_experts + pairs // _TILE_ROWS, **options)
        for tier in up.tiers:
            ternary_g128.ternary_routed_panel(tier.kind, self._staged, tier.weight, ws["pair_hidden"], inner, latent,
                                              row_scale=tier.scale, id_map=tier.id_map, x_row=ws["sorted_tokens"],
                                              bf16_out=True, clamp=clamp, **grouped)
        ternary_g128.ternary_stage(ws["pair_hidden"], down.signs, self._staged, pairs, inner, down.block, bf16=True,
                                   **options)
        for tier in down.tiers:
            ternary_g128.ternary_routed_panel(tier.kind, self._staged, tier.weight, ws["pair_accum"], latent, inner,
                                              row_scale=tier.scale, id_map=tier.id_map, out_row=ws["sorted_orig"],
                                              row_weight=ws["sorted_weights"], **grouped)
        return True


__all__ = ["NemochonkTernaryDeviceWeights", "TERNARY_PREFIX_BYTES", "ternary_serving_limits"]
