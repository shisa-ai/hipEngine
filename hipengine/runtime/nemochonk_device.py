"""Device-resident NemoChonk / Mistral Large 5 text runtime.

All trunk weights and routed-expert MXFP4 banks stay on the device. Activations
are BF16 at the same boundaries as the NumPy reference. Projections use dense
BF16 GEMV/WMMA kernels; exact verification batches use the row-tile GEMV
reduction order so speculative decoding matches single-token decode bitwise.
Routed experts run through the MXFP4 GEMV/multirow glue kernels.
"""

from __future__ import annotations

import ctypes
import mmap
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from hipengine.core.hip import HipMemcpyKind, get_hip_runtime
from hipengine.kernels.hip_gfx1100.linear.dense_gemv import (
    dense_gemv_bf16_f32_out,
    dense_gemv_bf16_f32_out_rowtile4,
    dense_gemv_bf16_f32_out_rowtile4_full,
    dense_gemv_out_bf16,
    dense_gemv_rowtile4_full_out_bf16,
    dense_gemv_rowtile_out_bf16,
    dense_prefill_bf16_wmma_out_bf16,
    dense_prefill_bf16_wmma_out_bf16_m64,
)
from hipengine.kernels.hip_gfx1151.nemochonk import NemochonkGlue, build_nemochonk_glue
from hipengine.loading.nemochonk import (
    NemochonkWeightError,
    bf16_bits_to_float32,
    float32_to_bf16_bits,
    plan_nemochonk_mtp_tensor_sources,
    plan_nemochonk_tensor_sources,
)
from hipengine.loading.safetensors import (
    TensorInfo,
    WeightIndex,
    _parse_safetensors_header_and_data_start,
)
from hipengine.models.nemochonk import (
    NemochonkCapabilityMiss,
    NemochonkSpec,
    map_nemochonk_weight_name,
)


class NemochonkDeviceError(RuntimeError):
    pass


class DeviceAllocator:
    """Track HIP allocations and release them together."""

    def __init__(self, runtime=None) -> None:
        self.runtime = runtime or get_hip_runtime()
        self._allocations: list[tuple[int, int]] = []

    def alloc(self, nbytes: int, *, zero: bool = False) -> int:
        if nbytes <= 0:
            return 0
        try:
            ptr = self.runtime.malloc(int(nbytes))
        except Exception as exc:  # pragma: no cover - driver error path
            raise NemochonkDeviceError(
                f"hipMalloc({nbytes} bytes) failed after {self.total_bytes} bytes allocated: {exc}"
            ) from exc
        self._allocations.append((ptr, int(nbytes)))
        if zero:
            self.runtime.memset(ptr, 0, int(nbytes))
        return ptr

    @property
    def total_bytes(self) -> int:
        return sum(size for _, size in self._allocations)

    def free_all(self) -> None:
        for ptr, _ in reversed(self._allocations):
            try:
                self.runtime.free(ptr)
            except Exception:
                pass
        self._allocations.clear()


@dataclass
class _ShardMapping:
    fd: int
    mapping: mmap.mmap
    header: dict[str, Any]
    data_start: int
    address: int


class _ShardReader:
    """Read tensor payloads straight out of mmap'd safetensors shards."""

    def __init__(self) -> None:
        self._shards: dict[Path, _ShardMapping] = {}

    def _shard(self, path: Path) -> _ShardMapping:
        cached = self._shards.get(path)
        if cached is not None:
            return cached
        header, data_start = _parse_safetensors_header_and_data_start(path)
        fd = os.open(path, os.O_RDONLY)
        mapping = mmap.mmap(fd, 0, access=mmap.ACCESS_COPY)
        address = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
        entry = _ShardMapping(fd=fd, mapping=mapping, header=header, data_start=data_start, address=address)
        self._shards[path] = entry
        return entry

    def _locate(self, info: TensorInfo) -> tuple[_ShardMapping, int, int]:
        shard = self._shard(info.shard_path)
        meta = shard.header.get(info.name)
        if meta is None:
            raise NemochonkDeviceError(f"tensor {info.name!r} missing from {info.shard_path}")
        offsets = meta.get("data_offsets")
        if not isinstance(offsets, list) or len(offsets) != 2:
            raise NemochonkDeviceError(f"tensor {info.name!r} has invalid data_offsets")
        begin = shard.data_start + int(offsets[0])
        end = shard.data_start + int(offsets[1])
        if end < begin:
            raise NemochonkDeviceError(f"tensor {info.name!r} has negative byte range")
        return shard, begin, end - begin

    def copy_to_device(self, info: TensorInfo, dst_ptr: int, dst_offset: int, runtime) -> int:
        shard, begin, nbytes = self._locate(info)
        runtime.memcpy(
            dst_ptr + int(dst_offset),
            shard.address + begin,
            nbytes,
            HipMemcpyKind.HOST_TO_DEVICE,
        )
        return nbytes

    def read_bytes(self, info: TensorInfo) -> bytes:
        shard, begin, nbytes = self._locate(info)
        return ctypes.string_at(shard.address + begin, nbytes)

    def close(self) -> None:
        for shard in self._shards.values():
            try:
                shard.mapping.close()
            finally:
                os.close(shard.fd)
        self._shards.clear()


def _tensor_shape(info: TensorInfo) -> tuple[int, ...]:
    return tuple(int(dim) for dim in info.shape)


class NemochonkDeviceWeights:
    """Uploaded trunk weights, packed projection matrices, and MXFP4 banks."""

    def __init__(
        self,
        spec: NemochonkSpec,
        index: WeightIndex,
        *,
        target_arch: str = "gfx1151",
        runtime=None,
        allocator: DeviceAllocator | None = None,
        progress: bool = False,
    ) -> None:
        self.spec = spec
        self.index = index
        self.target_arch = target_arch
        self.runtime = runtime or get_hip_runtime()
        self.allocator = allocator or DeviceAllocator(self.runtime)
        self.ptrs: dict[str, int] = {}
        self.sizes: dict[str, int] = {}
        self.host_f32: dict[str, np.ndarray] = {}
        self._reader = _ShardReader()
        self._progress = progress
        self.load_seconds = 0.0
        self._load()

    def ptr(self, key: str) -> int:
        try:
            return self.ptrs[key]
        except KeyError as exc:
            raise KeyError(f"NemoChonk device weight {key!r} is not loaded") from exc

    def _alloc(self, key: str, nbytes: int, *, zero: bool = False) -> int:
        ptr = self.allocator.alloc(nbytes, zero=zero)
        self.ptrs[key] = ptr
        self.sizes[key] = int(nbytes)
        return ptr

    def _load(self) -> None:
        started = time.perf_counter()
        spec = self.spec
        index = self.index
        sources = plan_nemochonk_tensor_sources(index, spec)
        info: dict[str, TensorInfo] = {}
        for source in sources:
            if ".mlp.experts." in source.runtime_name:
                continue
            info[source.runtime_name] = source.info
        mtp_sources = plan_nemochonk_mtp_tensor_sources(index, spec)
        for source in mtp_sources:
            if ".mlp.experts." in source.runtime_name:
                continue
            info[source.runtime_name] = source.info

        # Small F32 tensors.
        def upload_f32(canonical: str, key: str | None = None) -> None:
            source = info[canonical]
            raw = self._reader.read_bytes(source)
            if source.dtype == "BF16":
                values = bf16_bits_to_float32(np.frombuffer(raw, dtype=np.uint16))
            elif source.dtype == "F32":
                values = np.frombuffer(raw, dtype=np.float32).copy()
            elif source.dtype == "F16":
                values = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
            else:
                raise NemochonkDeviceError(f"unsupported dtype {source.dtype} for {canonical}")
            values = np.ascontiguousarray(values, dtype=np.float32)
            if "router_bias" in canonical:
                self.host_f32[key or canonical] = values.copy()
            ptr = self._alloc(key or canonical, values.nbytes)
            self.runtime.memcpy(
                ptr,
                values.ctypes.data,
                values.nbytes,
                HipMemcpyKind.HOST_TO_DEVICE,
            )

        # Direct BF16 tensors.
        def upload_bf16(canonical: str, key: str | None = None) -> int:
            source = info[canonical]
            nbytes = int(np.prod(_tensor_shape(source))) * 2
            if source.dtype != "BF16":
                raise NemochonkDeviceError(
                    f"{canonical} expected BF16, checkpoint has {source.dtype}"
                )
            ptr = self._alloc(key or canonical, nbytes)
            self._reader.copy_to_device(source, ptr, 0, self.runtime)
            return ptr

        # Packed BF16 matrices built by copying rows from multiple sources.
        def upload_packed(
            key: str,
            sources: Sequence[tuple[TensorInfo, int]],
            cols: int,
            rows: int,
        ) -> int:
            ptr = self._alloc(key, rows * cols * 2)
            for source, row_offset in sources:
                shape = _tensor_shape(source)
                if len(shape) != 2 or shape[1] != cols:
                    raise NemochonkDeviceError(
                        f"packed source {source.name} has shape {shape}, expected (*, {cols})"
                    )
                if source.dtype != "BF16":
                    raise NemochonkDeviceError(
                        f"packed source {source.name} expected BF16, got {source.dtype}"
                    )
                self._reader.copy_to_device(
                    source, ptr, row_offset * cols * 2, self.runtime
                )
            return ptr

        upload_bf16("model.embed_tokens.weight", "embed")
        upload_bf16("lm_head.weight", "lm_head")
        upload_f32("model.norm.weight", "final_norm")
        upload_f32("model.wide_residual_readout.read_logit", "final_read")

        # Raw expert tensor map.
        expert_entries: dict[int, dict[str, dict[int, dict[str, TensorInfo]]]] = {}
        for raw_name, tensor_info in index.tensors.items():
            if not raw_name.startswith("layers."):
                continue
            parts = raw_name.split(".")
            if len(parts) < 6 or parts[2] != "experts" or not parts[3].isdigit():
                continue
            sublayer = int(parts[1])
            if sublayer >= len(spec.sublayer_blocks):
                continue
            block = spec.sublayer_blocks[sublayer]
            expert = int(parts[3])
            rest = ".".join(parts[4:])
            if rest not in ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale"):
                continue
            projection, part = rest.split(".", 1)
            expert_entries.setdefault(block, {}).setdefault(projection, {}).setdefault(
                expert, {}
            )[part] = tensor_info

        streams = spec.num_residual_streams
        for block in spec.blocks:
            b = block.index
            prefix = f"model.layers.{b}"
            upload_f32(f"{prefix}.input_layernorm.weight", f"b{b}.input_norm")
            for leaf, short in (
                ("read_logit", "attn_read"),
                ("write_logit", "attn_write"),
                ("retention_logit", "attn_ret"),
            ):
                upload_f32(f"{prefix}.attention_wide_residual.{leaf}", f"b{b}.{short}")
            if block.is_gdp:
                attn = f"{prefix}.self_attn"
                q_dim = spec.gdp_q_dim
                k_dim = spec.gdp_k_dim
                v_dim = spec.gdp_v_dim
                out_dim = spec.gdp_output_dim
                rows = q_dim + k_dim + v_dim + out_dim
                upload_packed(
                    f"b{b}.gdp_in_proj",
                    [
                        (info[f"{attn}.wq.weight"], 0),
                        (info[f"{attn}.wk.weight"], q_dim),
                        (info[f"{attn}.wv.weight"], q_dim + k_dim),
                        (info[f"{attn}.wo_gate.weight"], q_dim + k_dim + v_dim),
                    ],
                    spec.hidden_size,
                    rows,
                )
                upload_packed(
                    f"b{b}.gdp_conv_w",
                    [
                        (info[f"{attn}.q_conv1d.weight"], 0),
                        (info[f"{attn}.k_conv1d.weight"], q_dim),
                        (info[f"{attn}.v_conv1d.weight"], q_dim + k_dim),
                    ],
                    spec.gdp_conv_kernel,
                    spec.gdp_conv_dim,
                )
                upload_packed(
                    f"b{b}.gdp_decay_beta",
                    [
                        (info[f"{attn}.w_decay.weight"], 0),
                        (info[f"{attn}.w_beta.weight"], spec.gdp_v_heads),
                    ],
                    spec.hidden_size,
                    spec.gdp_v_heads + spec.gdp_v_heads * spec.gdp_num_householder,
                )
                upload_bf16(f"{attn}.o_proj.weight", f"b{b}.gdp_o_proj")
                upload_f32(f"{attn}.o_norm.weight", f"b{b}.gdp_o_norm")
                upload_f32(f"{attn}.A_log", f"b{b}.gdp_a_log")
                upload_f32(f"{attn}.dt_bias", f"b{b}.gdp_dt_bias")
            else:
                attn = f"{prefix}.self_attn"
                q_width = spec.q_width
                kv_width = spec.kv_width
                upload_packed(
                    f"b{b}.qkv",
                    [
                        (info[f"{attn}.wq.weight"], 0),
                        (info[f"{attn}.wk.weight"], q_width),
                        (info[f"{attn}.wv.weight"], q_width + kv_width),
                    ],
                    spec.hidden_size,
                    q_width + 2 * kv_width,
                )
                upload_bf16(f"{attn}.o_proj.weight", f"b{b}.attn_o_proj")
                if block.has_indexer:
                    indexer = f"{attn}.indexer"
                    upload_f32(f"{indexer}.q_input_norm.weight", f"b{b}.idx_q_norm_w")
                    upload_f32(f"{indexer}.q_input_norm.bias", f"b{b}.idx_q_norm_b")
                    upload_bf16(f"{indexer}.wq_b.weight", f"b{b}.idx_wq_b")
                    upload_packed(
                        f"b{b}.idx_wk_weights",
                        [
                            (info[f"{indexer}.wk.weight"], 0),
                            (info[f"{indexer}.weights_proj.weight"], spec.index_head_dim),
                        ],
                        spec.hidden_size,
                        spec.index_head_dim + spec.index_n_heads,
                    )
                    upload_f32(f"{indexer}.k_norm.weight", f"b{b}.idx_k_norm_w")
                    upload_f32(f"{indexer}.k_norm.bias", f"b{b}.idx_k_norm_b")
            if block.has_ffn:
                upload_f32(f"{prefix}.post_attention_layernorm.weight", f"b{b}.post_norm")
                for leaf, short in (
                    ("read_logit", "ffn_read"),
                    ("write_logit", "ffn_write"),
                    ("retention_logit", "ffn_ret"),
                ):
                    upload_f32(f"{prefix}.ffn_wide_residual.{leaf}", f"b{b}.{short}")
                if block.ffn == "dense":
                    upload_bf16(f"{prefix}.mlp.w1.weight", f"b{b}.ffn_w1")
                    upload_bf16(f"{prefix}.mlp.w2.weight", f"b{b}.ffn_w2")
                else:
                    mlp = f"{prefix}.mlp"
                    upload_f32(f"{mlp}.shortcut_norm.weight", f"b{b}.shortcut_norm")
                    upload_f32(
                        f"{mlp}.shortcut_wide_residual.read_logit", f"b{b}.shortcut_read"
                    )
                    upload_bf16(f"{mlp}.gate.weight", f"b{b}.gate_w")
                    upload_f32(f"{mlp}.router_biases", f"b{b}.router_bias")
                    upload_bf16(
                        f"{mlp}.routed_expert_down_proj.weight", f"b{b}.routed_down"
                    )
                    upload_f32(f"{mlp}.routed_expert_norm.weight", f"b{b}.routed_norm")
                    upload_bf16(f"{mlp}.routed_expert_up_proj.weight", f"b{b}.routed_up")
                    upload_bf16(f"{mlp}.shared_experts.w1.weight", f"b{b}.shared_w1")
                    upload_bf16(f"{mlp}.shared_experts.w2.weight", f"b{b}.shared_w2")
                    self._upload_expert_banks(f"b{b}", expert_entries.get(b, {}), f"block {b}")
        if spec.mtp is not None:
            mtp = spec.mtp
            if mtp.n_layers != 1:
                raise NemochonkDeviceError(
                    f"MTP n_layers={mtp.n_layers} is not implemented"
                )
            mtp_expert_entries: dict[str, dict[int, dict[str, TensorInfo]]] = {}
            for raw_name, tensor_info in index.tensors.items():
                if not raw_name.startswith("mtp_layers."):
                    continue
                parts = raw_name.split(".")
                if len(parts) < 6 or parts[2] != "experts" or not parts[3].isdigit():
                    continue
                rest = ".".join(parts[4:])
                if rest not in ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale"):
                    continue
                projection, part = rest.split(".", 1)
                mtp_expert_entries.setdefault(projection, {}).setdefault(
                    int(parts[3]), {}
                )[part] = tensor_info
            upload_bf16("mtp.linear.weight", "mtp.linear")
            upload_f32("mtp.norm_e.weight", "mtp.norm_e")
            upload_f32("mtp.norm_h.weight", "mtp.norm_h")
            upload_f32("mtp.norm.weight", "mtp.norm")
            mp = "mtp.layers.0"
            upload_f32(f"{mp}.input_layernorm.weight", "mtp.attn_norm")
            upload_f32(f"{mp}.post_attention_layernorm.weight", "mtp.ffn_norm")
            attn = f"{mp}.self_attn"
            upload_packed(
                "mtp.qkv",
                [
                    (info[f"{attn}.wq.weight"], 0),
                    (info[f"{attn}.wk.weight"], spec.q_width),
                    (info[f"{attn}.wv.weight"], spec.q_width + spec.kv_width),
                ],
                spec.hidden_size,
                spec.q_width + 2 * spec.kv_width,
            )
            upload_bf16(f"{attn}.o_proj.weight", "mtp.o_proj")
            indexer = f"{attn}.indexer"
            upload_f32(f"{indexer}.q_input_norm.weight", "mtp.idx_q_norm_w")
            upload_f32(f"{indexer}.q_input_norm.bias", "mtp.idx_q_norm_b")
            upload_bf16(f"{indexer}.wq_b.weight", "mtp.idx_wq_b")
            upload_packed(
                "mtp.idx_wk_weights",
                [
                    (info[f"{indexer}.wk.weight"], 0),
                    (info[f"{indexer}.weights_proj.weight"], mtp.dsa_head_dim),
                ],
                spec.hidden_size,
                mtp.dsa_head_dim + mtp.dsa_n_heads,
            )
            upload_f32(f"{indexer}.k_norm.weight", "mtp.idx_k_norm_w")
            upload_f32(f"{indexer}.k_norm.bias", "mtp.idx_k_norm_b")
            mlp = f"{mp}.mlp"
            if mtp.is_moe:
                upload_f32(f"{mlp}.shortcut_norm.weight", "mtp.shortcut_norm")
                upload_bf16(f"{mlp}.gate.weight", "mtp.gate_w")
                upload_f32(f"{mlp}.router_biases", "mtp.router_bias")
                upload_bf16(f"{mlp}.routed_expert_down_proj.weight", "mtp.routed_down")
                upload_f32(f"{mlp}.routed_expert_norm.weight", "mtp.routed_norm")
                upload_bf16(f"{mlp}.routed_expert_up_proj.weight", "mtp.routed_up")
                upload_bf16(f"{mlp}.shared_experts.w1.weight", "mtp.shared_w1")
                upload_bf16(f"{mlp}.shared_experts.w2.weight", "mtp.shared_w2")
                self._upload_expert_banks("mtp", mtp_expert_entries, "MTP")
            else:
                upload_bf16(f"{mlp}.w1.weight", "mtp.ffn_w1")
                upload_bf16(f"{mlp}.w2.weight", "mtp.ffn_w2")
        self._reader.close()
        self.load_seconds = time.perf_counter() - started

    def _upload_expert_banks(
        self,
        key_prefix: str,
        entries: dict[str, dict[int, dict[str, TensorInfo]]],
        label: str,
    ) -> None:
        spec = self.spec
        count = spec.num_experts
        for projection, rows, cols in (
            ("w1", spec.expert_hidden_dim, spec.expert_latent_dim // 2),
            ("w2", spec.expert_latent_dim, spec.expert_hidden_dim // 2),
        ):
            per_expert = entries.get(projection)
            if per_expert is None or len(per_expert) != count:
                raise NemochonkDeviceError(
                    f"{label} {projection}: expected {count} experts, "
                    f"found {0 if per_expert is None else len(per_expert)}"
                )
            weight_bytes = rows * cols
            scale_cols = cols // 16
            scale_bytes = rows * scale_cols
            weight_ptr = self._alloc(
                f"{key_prefix}.expert_{projection}", count * weight_bytes
            )
            scale_ptr = self._alloc(
                f"{key_prefix}.expert_{projection}_scale", count * scale_bytes
            )
            for expert in range(count):
                parts = per_expert.get(expert)
                if parts is None or "weight" not in parts or "weight_scale" not in parts:
                    raise NemochonkDeviceError(
                        f"{label} {projection} expert {expert} is incomplete"
                    )
                weight_info = parts["weight"]
                scale_info = parts["weight_scale"]
                if _tensor_shape(weight_info) != (rows, cols):
                    raise NemochonkDeviceError(
                        f"{label} {projection} expert {expert} weight shape "
                        f"{_tensor_shape(weight_info)} != {(rows, cols)}"
                    )
                if _tensor_shape(scale_info) != (rows, scale_cols):
                    raise NemochonkDeviceError(
                        f"{label} {projection} expert {expert} scale shape "
                        f"{_tensor_shape(scale_info)} != {(rows, scale_cols)}"
                    )
                self._reader.copy_to_device(
                    weight_info, weight_ptr, expert * weight_bytes, self.runtime
                )
                self._reader.copy_to_device(
                    scale_info, scale_ptr, expert * scale_bytes, self.runtime
                )

    def free(self) -> None:
        self._reader.close()
        self.allocator.free_all()
        self.ptrs.clear()


def _validate_token_ids(token_ids: Sequence[int], vocab_size: int) -> np.ndarray:
    """Validate token ids against the model vocabulary before embedding."""
    ids = np.asarray(token_ids, dtype=np.int64)
    if ids.size:
        low = int(ids.min())
        high = int(ids.max())
        if low < 0 or high >= vocab_size:
            raise ValueError(
                f"token ids must be in [0, {vocab_size}), got range [{low}, {high}]"
            )
    return ids.astype(np.int32)


class NemochonkDeviceRunner:
    """Single-sequence device runner for the NemoChonk text model."""

    MAX_PREFILL_TOKENS = 512
    SCORE_BUFFER_BYTES = 64 * 1024 * 1024
    GROUPED_MAX_TOKENS = 64

    def __init__(
        self,
        spec: NemochonkSpec,
        weights: NemochonkDeviceWeights,
        *,
        context_length: int | None = None,
        glue: NemochonkGlue | None = None,
    ) -> None:
        self.spec = spec
        self.weights = weights
        self.runtime = weights.runtime
        if spec.index_topk > 2048:
            raise NemochonkCapabilityMiss(
                f"index_topk={spec.index_topk} exceeds the 2048-key attention tile"
            )
        if spec.gdp_qk_head_dim > 128 or spec.gdp_v_head_dim > 64:
            raise NemochonkCapabilityMiss(
                "GDP head geometry exceeds the device kernel limits (qk<=128, v<=64)"
            )
        if spec.head_dim > 256:
            raise NemochonkCapabilityMiss("sparse MQA head_dim exceeds 256")
        if spec.num_key_value_heads != 1:
            raise NemochonkCapabilityMiss("NemoChonk sparse MQA requires n_kv_heads == 1")
        self.context_length = int(
            context_length
            if context_length is not None
            else min(spec.max_position_embeddings, 8192)
        )
        if self.context_length <= 0:
            raise ValueError("context_length must be positive")
        if self.context_length > spec.max_position_embeddings:
            raise ValueError(
                f"context_length {self.context_length} exceeds checkpoint limit "
                f"{spec.max_position_embeddings}"
            )
        self.glue = glue or NemochonkGlue(weights.target_arch, runtime=self.runtime)
        self.max_tokens = min(self.MAX_PREFILL_TOKENS, self.context_length)
        self.allocator = DeviceAllocator(self.runtime)
        self.position = 0
        self._exact_arithmetic = False
        self._allocate_workspace()
        self._allocate_state()

    # -- allocation --------------------------------------------------------
    def _alloc_bf16(self, name: str, count: int) -> int:
        ptr = self.allocator.alloc(max(1, int(count)) * 2)
        self.ws[name] = ptr
        return ptr

    def _alloc_f32(self, name: str, count: int) -> int:
        ptr = self.allocator.alloc(max(1, int(count)) * 4)
        self.ws[name] = ptr
        return ptr

    def _alloc_i32(self, name: str, count: int) -> int:
        ptr = self.allocator.alloc(max(1, int(count)) * 4)
        self.ws[name] = ptr
        return ptr

    def _allocate_workspace(self) -> None:
        spec = self.spec
        self.ws: dict[str, int] = {}
        t = self.max_tokens
        hidden = spec.hidden_size
        streams = spec.num_residual_streams
        q_width = spec.q_width
        kv_width = spec.kv_width
        gdp_out = spec.gdp_output_dim
        gdp_conv = spec.gdp_conv_dim
        gdp_in = gdp_conv + gdp_out
        latent = spec.expert_latent_dim
        expert_hidden = spec.expert_hidden_dim
        max_ffn = max(
            spec.intermediate_size, spec.expert_hidden_dim * spec.num_shared_experts
        )
        idx_width = spec.index_n_heads * spec.index_head_dim
        idx_wk = spec.index_head_dim + spec.index_n_heads
        decay_beta = spec.gdp_v_heads + spec.gdp_v_heads * spec.gdp_num_householder

        self._alloc_i32("ids", t)
        self._alloc_bf16("embed", t * hidden)
        self._alloc_bf16("streams_a", t * hidden * streams)
        self._alloc_bf16("streams_b", t * hidden * streams)
        self._alloc_bf16("normed", t * hidden)
        self._alloc_bf16("shortcut_normed", t * hidden)
        self._alloc_bf16("ffn_input", t * hidden)
        self._alloc_bf16("update", t * hidden)
        self._alloc_bf16("ffn_update", t * hidden)
        self._alloc_bf16("routed_update", t * hidden)
        self._alloc_bf16("final_hidden", t * hidden)
        self._alloc_bf16("gdp_in", t * gdp_in)
        self._alloc_bf16("gdp_conv", t * gdp_conv)
        self._alloc_bf16("gdp_gate", t * gdp_out)
        self._alloc_bf16("gdp_core", t * gdp_out)
        self._alloc_bf16("gdp_gated", t * gdp_out)
        self._alloc_bf16("decay_beta", t * decay_beta)
        self._alloc_bf16("qkv", t * (q_width + 2 * kv_width))
        self._alloc_bf16("q", t * q_width)
        self._alloc_bf16("k", t * kv_width)
        self._alloc_bf16("v", t * kv_width)
        self._alloc_bf16("attn_out", t * q_width)
        self._alloc_bf16("ffn_hidden", t * max_ffn)
        self._alloc_bf16("routed_in", t * latent)
        self._alloc_bf16("routed_latent", t * latent)
        self._alloc_bf16("routed_latent_norm", t * latent)
        self._alloc_bf16("expert_hidden", expert_hidden)
        self._alloc_f32("expert_accum", latent)
        max_pairs = t * spec.num_experts_per_tok
        self._alloc_bf16("pair_inputs", max_pairs * latent)
        self._alloc_f32("pair_accum", max_pairs * latent)
        self._alloc_bf16("pair_hidden", 8 * expert_hidden)
        self._alloc_f32("pair_weights", max_pairs)
        self._alloc_i32("pair_tokens", max_pairs)
        self._alloc_i32("slot_pair", max_pairs)
        self._alloc_f32("router_logits", t * spec.num_experts)
        grouped_t = self.GROUPED_MAX_TOKENS
        self._alloc_i32("router_ids", grouped_t * spec.num_experts_per_tok)
        self._alloc_f32("router_weights", grouped_t * spec.num_experts_per_tok)
        self._alloc_bf16(
            "grouped_hidden",
            grouped_t * spec.num_experts_per_tok * expert_hidden,
        )
        self._alloc_f32(
            "grouped_accum", grouped_t * spec.num_experts_per_tok * latent
        )
        self._alloc_bf16("idx_q_input", t * hidden)
        self._alloc_bf16("idx_q", t * idx_width)
        self._alloc_bf16("idx_wk_weights", t * idx_wk)
        self._alloc_bf16("idx_k_raw", t * spec.index_head_dim)
        self._alloc_bf16("idx_k", t * spec.index_head_dim)
        self._alloc_bf16("idx_weights", t * spec.index_n_heads)
        self._alloc_i32("indices", t * spec.index_topk)
        self._alloc_f32("logits", 8 * spec.vocab_size)
        max_score_rows = max(
            1,
            min(t, self.SCORE_BUFFER_BYTES // max(1, 4 * self.context_length)),
        )
        self.sparse_score_rows = max_score_rows
        self._alloc_f32("scores", max_score_rows * self.context_length)

        self._ids_host = np.zeros(t, dtype=np.int32)
        self._indices_host = np.zeros((t, spec.index_topk), dtype=np.int32)
        self._logits_host = np.zeros((spec.vocab_size,), dtype=np.float32)
        self._logits_multi_host = np.zeros((8, spec.vocab_size), dtype=np.float32)
        self._router_host = np.zeros((t, spec.num_experts), dtype=np.float32)
        self._pair_tokens_host = np.zeros((max_pairs,), dtype=np.int32)
        self._slot_pair_host = np.zeros((max_pairs,), dtype=np.int32)
        self._pair_weights_host = np.zeros((max_pairs,), dtype=np.float32)
        self._scores_host = np.zeros(
            (max_score_rows, self.context_length), dtype=np.float32
        )

    def _allocate_state(self) -> None:
        spec = self.spec
        self.state: dict[str, Any] = {"gdp": {}, "mqa": {}}
        self.max_snapshot_tokens = 8
        for block in spec.blocks:
            if block.is_gdp:
                conv_bytes = (spec.gdp_conv_kernel - 1) * spec.gdp_conv_dim * 2
                state_bytes = (
                    spec.gdp_v_heads
                    * spec.gdp_v_head_dim
                    * spec.gdp_qk_head_dim
                    * 4
                )
                conv_history = self.allocator.alloc(conv_bytes, zero=True)
                gdp_state = self.allocator.alloc(state_bytes, zero=True)
                conv_snap = self.allocator.alloc(
                    self.max_snapshot_tokens * conv_bytes, zero=True
                )
                state_snap = self.allocator.alloc(
                    self.max_snapshot_tokens * state_bytes, zero=True
                )
                self.state["gdp"][block.index] = (
                    conv_history,
                    gdp_state,
                    conv_snap,
                    state_snap,
                )
            else:
                k_cache = self.allocator.alloc(
                    self.context_length * spec.kv_width * 2, zero=True
                )
                v_cache = self.allocator.alloc(
                    self.context_length * spec.kv_width * 2, zero=True
                )
                idx_cache = (
                    self.allocator.alloc(
                        self.context_length * spec.index_head_dim * 2, zero=True
                    )
                    if block.has_indexer
                    else 0
                )
                self.state["mqa"][block.index] = (k_cache, v_cache, idx_cache)

    # -- lifecycle ---------------------------------------------------------
    def reset(self) -> None:
        self.position = 0
        for conv_history, gdp_state, _conv_snap, _state_snap in self.state["gdp"].values():
            self.runtime.memset(
                conv_history, 0, (self.spec.gdp_conv_kernel - 1) * self.spec.gdp_conv_dim * 2
            )
            self.runtime.memset(
                gdp_state,
                0,
                self.spec.gdp_v_heads
                * self.spec.gdp_v_head_dim
                * self.spec.gdp_qk_head_dim
                * 4,
            )
        for k_cache, v_cache, idx_cache in self.state["mqa"].values():
            self.runtime.memset(k_cache, 0, self.context_length * self.spec.kv_width * 2)
            self.runtime.memset(v_cache, 0, self.context_length * self.spec.kv_width * 2)
            if idx_cache:
                self.runtime.memset(
                    idx_cache, 0, self.context_length * self.spec.index_head_dim * 2
                )

    def restore_gdp_snapshot(self, accepted_tokens: int) -> None:
        """Restore GDP conv/recurrence state to after ``accepted_tokens`` rows."""

        spec = self.spec
        accepted = int(accepted_tokens)
        conv_bytes = (spec.gdp_conv_kernel - 1) * spec.gdp_conv_dim * 2
        state_bytes = (
            spec.gdp_v_heads
            * spec.gdp_v_head_dim
            * spec.gdp_qk_head_dim
            * 4
        )
        for conv_history, gdp_state, conv_snap, state_snap in self.state["gdp"].values():
            if accepted <= 0:
                self.runtime.memset(conv_history, 0, conv_bytes)
                self.runtime.memset(gdp_state, 0, state_bytes)
                continue
            if accepted > self.max_snapshot_tokens:
                raise ValueError(
                    f"accepted_tokens {accepted} exceeds snapshot capacity "
                    f"{self.max_snapshot_tokens}"
                )
            index = accepted - 1
            self.runtime.memcpy(
                conv_history,
                conv_snap + index * conv_bytes,
                conv_bytes,
                HipMemcpyKind.DEVICE_TO_DEVICE,
            )
            self.runtime.memcpy(
                gdp_state,
                state_snap + index * state_bytes,
                state_bytes,
                HipMemcpyKind.DEVICE_TO_DEVICE,
            )

    def close(self) -> None:
        self.allocator.free_all()

    # -- helpers -----------------------------------------------------------
    def _memcpy_h2d(self, dst: int, array: np.ndarray) -> None:
        array = np.ascontiguousarray(array)
        self.runtime.memcpy(dst, array.ctypes.data, array.nbytes, HipMemcpyKind.HOST_TO_DEVICE)

    def _memcpy_d2h(self, array: np.ndarray, src: int) -> None:
        array = np.ascontiguousarray(array)
        self.runtime.memcpy(array.ctypes.data, src, array.nbytes, HipMemcpyKind.DEVICE_TO_HOST)

    def _gemm_bf16_rowtile(self, x: int, weight: int, out: int, rows: int,
                           in_features: int, out_features: int) -> None:
        for offset in range(0, rows, 4):
            part = min(4, rows - offset)
            xo = x + offset * in_features * 2
            oo = out + offset * out_features * 2
            if part == 1:
                dense_gemv_out_bf16(
                    xo, weight, oo, 1, in_features, out_features, runtime=self.runtime
                )
            elif part == 4 and in_features % 8 == 0:
                dense_gemv_rowtile4_full_out_bf16(
                    xo, weight, oo, in_features, out_features, runtime=self.runtime
                )
            else:
                dense_gemv_rowtile_out_bf16(
                    xo, weight, oo, part, in_features, out_features, runtime=self.runtime
                )

    def _gemm_bf16(self, x: int, weight: int, out: int, rows: int, in_features: int, out_features: int) -> None:
        if rows == 1:
            dense_gemv_out_bf16(
                x, weight, out, 1, in_features, out_features, runtime=self.runtime
            )
            return
        if self._exact_arithmetic or rows <= 24:
            # Verification batches and short prompts must reproduce the
            # single-token decode kernels' reduction order so greedy
            # speculative decoding agrees token-for-token with autoregressive
            # decoding. The row-tile kernel reads each weight once for four
            # rows, so this path is also the fastest through 24 rows.
            self._gemm_bf16_rowtile(x, weight, out, rows, in_features, out_features)
            return
        if in_features % 32 == 0:
            if out_features >= 256:
                dense_prefill_bf16_wmma_out_bf16(
                    x, weight, out, rows, in_features, out_features, runtime=self.runtime
                )
            else:
                dense_prefill_bf16_wmma_out_bf16_m64(
                    x, weight, out, rows, in_features, out_features, runtime=self.runtime
                )
            return
        self._gemm_bf16_rowtile(x, weight, out, rows, in_features, out_features)

    def _gemm_f32(self, x: int, weight: int, out: int, rows: int, in_features: int, out_features: int) -> None:
        if rows == 1:
            dense_gemv_bf16_f32_out(
                x, weight, out, 1, in_features, out_features, runtime=self.runtime
            )
            return
        if self._exact_arithmetic:
            for offset in range(0, rows, 4):
                part = min(4, rows - offset)
                xo = x + offset * in_features * 2
                oo = out + offset * out_features * 4
                if part == 1:
                    dense_gemv_bf16_f32_out(
                        xo, weight, oo, 1, in_features, out_features, runtime=self.runtime
                    )
                elif part == 4 and in_features % 8 == 0:
                    dense_gemv_bf16_f32_out_rowtile4_full(
                        xo, weight, oo, in_features, out_features, runtime=self.runtime
                    )
                else:
                    dense_gemv_bf16_f32_out_rowtile4(
                        xo, weight, oo, part, in_features, out_features, runtime=self.runtime
                    )
            return
        chunk = 8
        for offset in range(0, rows, chunk):
            part = min(chunk, rows - offset)
            self.glue.gemv_bf16_f32_multirow(
                x + offset * in_features * 2,
                weight,
                out + offset * out_features * 4,
                part,
                in_features,
                out_features,
            )

    def _copy_rows(self, src: int, src_stride: int, dst: int, dst_stride: int, tokens: int,
                   width: int, src_offset: int = 0) -> None:
        self.glue.copy_rows(src, src_stride, dst, dst_stride, tokens, width, src_offset)

    # -- sparse attention selection ---------------------------------------
    def _prepare_indexer_k(
        self,
        block: int,
        normed_ptr: int,
        start_pos: int,
        tokens: int,
    ) -> None:
        spec = self.spec
        w = self.weights
        b = block
        idx_wk_width = spec.index_head_dim + spec.index_n_heads
        self._gemm_bf16(
            normed_ptr,
            w.ptr(f"b{b}.idx_wk_weights"),
            self.ws["idx_wk_weights"],
            tokens,
            spec.hidden_size,
            idx_wk_width,
        )
        self._copy_rows(
            self.ws["idx_wk_weights"],
            idx_wk_width,
            self.ws["idx_k_raw"],
            spec.index_head_dim,
            tokens,
            spec.index_head_dim,
            0,
        )
        self.glue.layer_norm(
            self.ws["idx_k_raw"],
            w.ptr(f"b{b}.idx_k_norm_w"),
            w.ptr(f"b{b}.idx_k_norm_b"),
            self.ws["idx_k"],
            tokens,
            spec.index_head_dim,
            spec.indexer_norm_eps,
        )
        idx_k_cache = self.state["mqa"][b][2]
        self.glue.indexer_k_append(
            self.ws["idx_k"], idx_k_cache, start_pos, tokens, spec.index_head_dim
        )

    def _select_indices(
        self,
        block: int,
        normed_ptr: int,
        start_pos: int,
        tokens: int,
    ) -> int:
        spec = self.spec
        block_spec = spec.blocks[block]
        indices_ptr = self.ws["indices"]
        if not block_spec.has_indexer:
            if start_pos + tokens <= spec.index_topk:
                for t in range(tokens):
                    pos = start_pos + t
                    row = self._indices_host[t]
                    row[: pos + 1] = np.arange(pos + 1, dtype=np.int32)
                    row[pos + 1 :] = -1
                self._memcpy_h2d(indices_ptr, self._indices_host[:tokens])
                return indices_ptr
            raise NemochonkCapabilityMiss(
                "sparse MQA block without its own indexer cannot serve context > topk"
            )
        w = self.weights
        b = block_spec.index
        idx_wq_b = w.ptr(f"b{b}.idx_wq_b")
        idx_k_cache = self.state["mqa"][b][2]
        idx_width = spec.index_n_heads * spec.index_head_dim
        idx_wk_width = spec.index_head_dim + spec.index_n_heads
        weights_scale = float(
            (spec.index_head_dim ** -0.5) * (spec.index_n_heads ** -0.5)
        )
        self._copy_rows(
            self.ws["idx_wk_weights"], idx_wk_width, self.ws["idx_weights"],
            spec.index_n_heads, tokens, spec.index_n_heads, spec.index_head_dim,
        )
        chunk = self.sparse_score_rows
        for offset in range(0, tokens, chunk):
            rows = min(chunk, tokens - offset)
            row_start = start_pos + offset
            normed_chunk = normed_ptr + offset * spec.hidden_size * 2
            self.glue.layer_norm(
                normed_chunk,
                w.ptr(f"b{b}.idx_q_norm_w"),
                w.ptr(f"b{b}.idx_q_norm_b"),
                self.ws["idx_q_input"],
                rows,
                spec.hidden_size,
                spec.indexer_norm_eps,
            )
            self._gemm_bf16(
                self.ws["idx_q_input"], idx_wq_b, self.ws["idx_q"], rows,
                spec.hidden_size, idx_width,
            )
            self.glue.indexer_score(
                self.ws["idx_q"],
                idx_k_cache,
                self.ws["idx_weights"] + offset * spec.index_n_heads * 2,
                self.ws["scores"],
                rows,
                row_start,
                spec.index_n_heads,
                spec.index_head_dim,
                self.context_length,
                weights_scale,
            )
            scores = self._scores_host[:rows]
            self._memcpy_d2h(scores, self.ws["scores"])
            for local in range(rows):
                t = offset + local
                pos = start_pos + t
                row = self._indices_host[t]
                if pos + 1 <= spec.index_topk:
                    row[: pos + 1] = np.arange(pos + 1, dtype=np.int32)
                    row[pos + 1 :] = -1
                else:
                    score_row = scores[local, : pos + 1]
                    selected = np.argsort(-score_row, kind="stable")[: spec.index_topk]
                    selected.sort()
                    row[:] = -1
                    row[: spec.index_topk] = selected.astype(np.int32)
        self._memcpy_h2d(indices_ptr, self._indices_host[:tokens])
        return indices_ptr

    # -- forward -----------------------------------------------------------
    def forward(
        self,
        token_ids: Sequence[int],
        *,
        start_pos: int | None = None,
        update_position: bool = True,
        all_logits: bool = False,
        return_hidden: bool = False,
        compute_logits: bool = True,
        save_snapshots: bool = False,
        exact_arithmetic: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray] | None:
        spec = self.spec
        previous_exact = self._exact_arithmetic
        self._exact_arithmetic = bool(exact_arithmetic)
        try:
            return self._forward_impl(
                token_ids,
                start_pos=start_pos,
                update_position=update_position,
                all_logits=all_logits,
                return_hidden=return_hidden,
                compute_logits=compute_logits,
                save_snapshots=save_snapshots,
            )
        finally:
            self._exact_arithmetic = previous_exact

    def _forward_impl(
        self,
        token_ids: Sequence[int],
        *,
        start_pos: int | None = None,
        update_position: bool = True,
        all_logits: bool = False,
        return_hidden: bool = False,
        compute_logits: bool = True,
        save_snapshots: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray] | None:
        spec = self.spec
        w = self.weights
        tokens = len(token_ids)
        if tokens <= 0:
            raise ValueError("forward needs at least one token")
        if tokens > self.max_tokens:
            raise ValueError(
                f"forward accepts at most {self.max_tokens} tokens per call, got {tokens}"
            )
        if start_pos is None:
            start_pos = self.position
        start_pos = int(start_pos)
        if start_pos < 0 or start_pos + tokens > self.context_length:
            raise ValueError(
                f"positions {start_pos}..{start_pos + tokens - 1} exceed context "
                f"{self.context_length}"
            )
        if save_snapshots and tokens > self.max_snapshot_tokens:
            raise ValueError(
                f"save_snapshots supports at most {self.max_snapshot_tokens} tokens"
            )
        ids = _validate_token_ids(token_ids, spec.vocab_size)
        self._ids_host[:tokens] = ids
        self._memcpy_h2d(self.ws["ids"], self._ids_host[:tokens])
        self.glue.embed(
            w.ptr("embed"), self.ws["ids"], self.ws["embed"], tokens, spec.hidden_size
        )
        self.glue.repeat_streams(
            self.ws["embed"],
            self.ws["streams_a"],
            tokens,
            spec.hidden_size,
            spec.num_residual_streams,
        )
        streams = self.ws["streams_a"]
        next_streams = self.ws["streams_b"]
        hidden = spec.hidden_size
        streams_count = spec.num_residual_streams

        for block in spec.blocks:
            b = block.index
            self.glue.wide_read(
                streams,
                w.ptr(f"b{b}.attn_read"),
                w.ptr(f"b{b}.input_norm"),
                self.ws["normed"],
                tokens,
                hidden,
                streams_count,
                spec.rms_norm_eps,
            )
            if block.is_moe:
                # shortcut_moe_pos1 reads the block-input residual streams before
                # the mixer writes its update.
                self.glue.wide_read(
                    streams,
                    w.ptr(f"b{b}.shortcut_read"),
                    w.ptr(f"b{b}.shortcut_norm"),
                    self.ws["shortcut_normed"],
                    tokens,
                    hidden,
                    streams_count,
                    spec.rms_norm_eps,
                )
            if block.is_gdp:
                in_rows = spec.gdp_conv_dim + spec.gdp_output_dim
                self._gemm_bf16(
                    self.ws["normed"], w.ptr(f"b{b}.gdp_in_proj"), self.ws["gdp_in"],
                    tokens, hidden, in_rows,
                )
                conv_history, gdp_state, conv_snap, state_snap = self.state["gdp"][b]
                conv_snap_bytes = (spec.gdp_conv_kernel - 1) * spec.gdp_conv_dim * 2
                state_snap_bytes = (
                    spec.gdp_v_heads
                    * spec.gdp_v_head_dim
                    * spec.gdp_qk_head_dim
                    * 4
                )
                self.glue.gdp_conv(
                    self.ws["gdp_in"],
                    w.ptr(f"b{b}.gdp_conv_w"),
                    conv_history,
                    self.ws["gdp_conv"],
                    tokens,
                    spec.gdp_conv_dim,
                    spec.gdp_conv_kernel,
                    in_rows,
                    conv_snap if save_snapshots else 0,
                    tokens if save_snapshots else 0,
                )
                self._copy_rows(
                    self.ws["gdp_in"], in_rows, self.ws["gdp_gate"],
                    spec.gdp_output_dim, tokens, spec.gdp_output_dim,
                    spec.gdp_conv_dim,
                )
                decay_beta_rows = (
                    spec.gdp_v_heads + spec.gdp_v_heads * spec.gdp_num_householder
                )
                self._gemm_bf16(
                    self.ws["normed"], w.ptr(f"b{b}.gdp_decay_beta"),
                    self.ws["decay_beta"], tokens, hidden, decay_beta_rows,
                )
                self.glue.gdp_recurrence(
                    self.ws["gdp_conv"],
                    self.ws["decay_beta"],
                    self.ws["decay_beta"] + spec.gdp_v_heads * 2,
                    w.ptr(f"b{b}.gdp_a_log"),
                    w.ptr(f"b{b}.gdp_dt_bias"),
                    gdp_state,
                    self.ws["gdp_core"],
                    tokens,
                    spec.gdp_v_heads,
                    spec.gdp_qk_head_dim,
                    spec.gdp_v_head_dim,
                    spec.gdp_num_householder,
                    decay_beta_rows,
                    decay_beta_rows,
                    state_snap if save_snapshots else 0,
                    tokens if save_snapshots else 0,
                )
                self.glue.group_rms_norm_gated(
                    self.ws["gdp_core"],
                    self.ws["gdp_gate"],
                    w.ptr(f"b{b}.gdp_o_norm"),
                    self.ws["gdp_gated"],
                    tokens,
                    spec.gdp_v_heads,
                    spec.gdp_v_head_dim,
                    spec.rms_norm_eps,
                )
                self._gemm_bf16(
                    self.ws["gdp_gated"], w.ptr(f"b{b}.gdp_o_proj"),
                    self.ws["update"], tokens, spec.gdp_output_dim, hidden,
                )
                self.glue.wide_write(
                    streams,
                    self.ws["update"],
                    0,
                    w.ptr(f"b{b}.attn_write"),
                    w.ptr(f"b{b}.attn_ret"),
                    spec.wide_residual_max_forget,
                    next_streams,
                    tokens,
                    hidden,
                    streams_count,
                    0,
                )
            else:
                q_width = spec.q_width
                kv_width = spec.kv_width
                qkv_rows = q_width + 2 * kv_width
                self._gemm_bf16(
                    self.ws["normed"], w.ptr(f"b{b}.qkv"), self.ws["qkv"],
                    tokens, hidden, qkv_rows,
                )
                self._copy_rows(
                    self.ws["qkv"], qkv_rows, self.ws["q"], q_width,
                    tokens, q_width, 0,
                )
                self._copy_rows(
                    self.ws["qkv"], qkv_rows, self.ws["k"], kv_width,
                    tokens, kv_width, q_width,
                )
                self._copy_rows(
                    self.ws["qkv"], qkv_rows, self.ws["v"], kv_width,
                    tokens, kv_width, q_width + kv_width,
                )
                k_cache, v_cache, _ = self.state["mqa"][b]
                self.glue.mqa_kv_append(
                    self.ws["k"], self.ws["v"], k_cache, v_cache,
                    start_pos, tokens, kv_width,
                )
                if block.has_indexer:
                    self._prepare_indexer_k(b, self.ws["normed"], start_pos, tokens)
                scale = float(spec.head_dim ** -0.5)
                if start_pos + tokens <= min(spec.index_topk, 2048):
                    self.glue.mqa_dense_attention(
                        self.ws["q"], k_cache, v_cache, self.ws["attn_out"],
                        tokens, start_pos, spec.num_attention_heads, spec.head_dim,
                        scale,
                    )
                else:
                    indices = self._select_indices(b, self.ws["normed"], start_pos, tokens)
                    self.glue.mqa_sparse_attention(
                        self.ws["q"], k_cache, v_cache, indices, self.ws["attn_out"],
                        tokens, spec.num_attention_heads, spec.head_dim,
                        spec.index_topk, scale,
                    )
                self._gemm_bf16(
                    self.ws["attn_out"], w.ptr(f"b{b}.attn_o_proj"),
                    self.ws["update"], tokens, q_width, hidden,
                )
                self.glue.wide_write(
                    streams,
                    self.ws["update"],
                    0,
                    w.ptr(f"b{b}.attn_write"),
                    w.ptr(f"b{b}.attn_ret"),
                    spec.wide_residual_max_forget,
                    next_streams,
                    tokens,
                    hidden,
                    streams_count,
                    0,
                )
            streams, next_streams = next_streams, streams
            if not block.has_ffn:
                continue
            self.glue.wide_read(
                streams,
                w.ptr(f"b{b}.ffn_read"),
                w.ptr(f"b{b}.post_norm"),
                self.ws["ffn_input"],
                tokens,
                hidden,
                streams_count,
                spec.rms_norm_eps,
            )
            if block.ffn == "dense":
                inter = spec.intermediate_size
                self._gemm_bf16(
                    self.ws["ffn_input"], w.ptr(f"b{b}.ffn_w1"), self.ws["ffn_hidden"],
                    tokens, hidden, inter,
                )
                self.glue.clamped_relu2(
                    self.ws["ffn_hidden"], self.ws["ffn_hidden"],
                    tokens * inter, spec.activation_clamp_scale,
                )
                self._gemm_bf16(
                    self.ws["ffn_hidden"], w.ptr(f"b{b}.ffn_w2"), self.ws["ffn_update"],
                    tokens, inter, hidden,
                )
                self.glue.wide_write(
                    streams,
                    self.ws["ffn_update"],
                    0,
                    w.ptr(f"b{b}.ffn_write"),
                    w.ptr(f"b{b}.ffn_ret"),
                    spec.wide_residual_max_forget,
                    next_streams,
                    tokens,
                    hidden,
                    streams_count,
                    0,
                )
            else:
                latent = spec.expert_latent_dim
                self._gemm_bf16(
                    self.ws["shortcut_normed"], w.ptr(f"b{b}.routed_down"),
                    self.ws["routed_in"], tokens, hidden, latent,
                )
                self._gemm_f32(
                    self.ws["shortcut_normed"], w.ptr(f"b{b}.gate_w"),
                    self.ws["router_logits"], tokens, hidden, spec.num_experts,
                )
                top_k = spec.num_experts_per_tok
                expert_hidden = spec.expert_hidden_dim
                w1_bytes = expert_hidden * (latent // 2)
                w1_scale_bytes = expert_hidden * (latent // 32)
                w2_bytes = latent * (expert_hidden // 2)
                w2_scale_bytes = latent * (expert_hidden // 32)
                bank_w1 = w.ptr(f"b{b}.expert_w1")
                bank_s1 = w.ptr(f"b{b}.expert_w1_scale")
                bank_w2 = w.ptr(f"b{b}.expert_w2")
                bank_s2 = w.ptr(f"b{b}.expert_w2_scale")
                if tokens <= self.GROUPED_MAX_TOKENS:
                    bias_ptr = (
                        w.ptr(f"b{b}.router_bias")
                        if spec.use_load_balancing_bias
                        else 0
                    )
                    self.glue.router_topk(
                        self.ws["router_logits"],
                        bias_ptr,
                        self.ws["router_ids"],
                        self.ws["router_weights"],
                        tokens,
                        spec.num_experts,
                        top_k,
                        1 if spec.scoring_func == "softmax" else 0,
                        1 if spec.use_load_balancing_bias else 0,
                        1 if spec.router_bias_space == "logit" else 0,
                        spec.routed_scale,
                    )
                    self.glue.mxfp4_grouped_relu2(
                        self.ws["routed_in"],
                        bank_w1,
                        bank_s1,
                        self.ws["router_ids"],
                        self.ws["grouped_hidden"],
                        tokens,
                        top_k,
                        latent,
                        expert_hidden,
                        spec.activation_clamp_scale,
                    )
                    self.glue.mxfp4_grouped_accum(
                        self.ws["grouped_hidden"],
                        bank_w2,
                        bank_s2,
                        self.ws["router_ids"],
                        self.ws["router_weights"],
                        self.ws["grouped_accum"],
                        tokens,
                        top_k,
                        expert_hidden,
                        latent,
                    )
                    self.glue.grouped_reduce(
                        self.ws["grouped_accum"],
                        self.ws["routed_latent"],
                        tokens,
                        top_k,
                        latent,
                    )
                else:
                    router_logits = self._router_host[:tokens]
                    self._memcpy_d2h(router_logits, self.ws["router_logits"])
                    bias = w.host_f32[f"b{b}.router_bias"]
                    if spec.scoring_func == "softmax":
                        shifted = router_logits - np.max(router_logits, axis=-1, keepdims=True)
                        exp = np.exp(shifted)
                        scores = exp / np.sum(exp, axis=-1, keepdims=True)
                    else:
                        scores = 1.0 / (1.0 + np.exp(-router_logits))
                    if spec.use_load_balancing_bias:
                        keys = (
                            router_logits + bias[None, :]
                            if spec.router_bias_space == "logit"
                            else scores + bias[None, :]
                        )
                    else:
                        keys = scores
                    order = np.argsort(-keys, axis=-1, kind="stable")[:, :top_k]
                    selected_scores = np.take_along_axis(scores, order, axis=-1)
                    selected_scores = selected_scores / np.sum(
                        selected_scores, axis=-1, keepdims=True
                    )
                    selected_scores = selected_scores * np.float32(spec.routed_scale)
                    pairs = tokens * top_k
                    flat_experts = order.reshape(-1)
                    flat_scores = selected_scores.reshape(-1)
                    pair_order = np.argsort(flat_experts, kind="stable")
                    sorted_experts = flat_experts[pair_order]
                    pair_tokens = (pair_order // top_k).astype(np.int32)
                    pair_weights = flat_scores[pair_order].astype(np.float32)
                    slot_pair = np.empty((pairs,), dtype=np.int32)
                    slot_pair[pair_order] = np.arange(pairs, dtype=np.int32)
                    self._pair_tokens_host[:pairs] = pair_tokens
                    self._slot_pair_host[:pairs] = slot_pair
                    self._pair_weights_host[:pairs] = pair_weights
                    self._memcpy_h2d(self.ws["pair_tokens"], self._pair_tokens_host[:pairs])
                    self._memcpy_h2d(self.ws["slot_pair"], self._slot_pair_host[:pairs])
                    self._memcpy_h2d(self.ws["pair_weights"], self._pair_weights_host[:pairs])
                    self.glue.gather_rows_bf16(
                        self.ws["routed_in"],
                        self.ws["pair_tokens"],
                        self.ws["pair_inputs"],
                        pairs,
                        latent,
                    )
                    start = 0
                    while start < pairs:
                        expert = int(sorted_experts[start])
                        end = start + 1
                        while end < pairs and int(sorted_experts[end]) == expert:
                            end += 1
                        chunk_start = start
                        while chunk_start < end:
                            rows = min(8, end - chunk_start)
                            self.glue.mxfp4_gemm_relu2_multirow(
                                self.ws["pair_inputs"] + chunk_start * latent * 2,
                                bank_w1 + expert * w1_bytes,
                                bank_s1 + expert * w1_scale_bytes,
                                self.ws["pair_hidden"],
                                rows,
                                latent,
                                expert_hidden,
                                spec.activation_clamp_scale,
                            )
                            self.glue.mxfp4_gemm_accum_multirow(
                                self.ws["pair_hidden"],
                                bank_w2 + expert * w2_bytes,
                                bank_s2 + expert * w2_scale_bytes,
                                self.ws["pair_accum"] + chunk_start * latent * 4,
                                self.ws["pair_weights"] + chunk_start * 4,
                                rows,
                                expert_hidden,
                                latent,
                            )
                            chunk_start += rows
                        start = end
                    self.glue.pair_reduce_f32_to_bf16(
                        self.ws["pair_accum"],
                        self.ws["slot_pair"],
                        self.ws["routed_latent"],
                        tokens,
                        top_k,
                        latent,
                    )
                self.glue.rms_norm(
                    self.ws["routed_latent"],
                    w.ptr(f"b{b}.routed_norm"),
                    self.ws["routed_latent_norm"],
                    tokens,
                    latent,
                    spec.rms_norm_eps,
                )
                self._gemm_bf16(
                    self.ws["routed_latent_norm"], w.ptr(f"b{b}.routed_up"),
                    self.ws["routed_update"], tokens, latent, hidden,
                )
                shared_inter = spec.expert_hidden_dim * spec.num_shared_experts
                self._gemm_bf16(
                    self.ws["ffn_input"], w.ptr(f"b{b}.shared_w1"),
                    self.ws["ffn_hidden"], tokens, hidden, shared_inter,
                )
                self.glue.clamped_relu2(
                    self.ws["ffn_hidden"], self.ws["ffn_hidden"],
                    tokens * shared_inter, spec.activation_clamp_scale,
                )
                self._gemm_bf16(
                    self.ws["ffn_hidden"], w.ptr(f"b{b}.shared_w2"),
                    self.ws["ffn_update"], tokens, shared_inter, hidden,
                )
                self.glue.wide_write(
                    streams,
                    self.ws["routed_update"],
                    self.ws["ffn_update"],
                    w.ptr(f"b{b}.ffn_write"),
                    w.ptr(f"b{b}.ffn_ret"),
                    spec.wide_residual_max_forget,
                    next_streams,
                    tokens,
                    hidden,
                    streams_count,
                    1,
                )
            streams, next_streams = next_streams, streams

        self.glue.wide_read(
            streams,
            w.ptr("final_read"),
            w.ptr("final_norm"),
            self.ws["final_hidden"],
            tokens,
            hidden,
            streams_count,
            spec.rms_norm_eps,
        )
        if update_position:
            self.position = start_pos + tokens
        if not compute_logits:
            if return_hidden:
                hidden_out = np.empty((tokens, hidden), dtype=np.uint16)
                self._memcpy_d2h(hidden_out, self.ws["final_hidden"])
                hidden_f32 = bf16_bits_to_float32(hidden_out.reshape(-1)).reshape(tokens, hidden)
                return hidden_f32
            return None
        lm_head = w.ptr("lm_head")
        if all_logits:
            output = np.empty((tokens, spec.vocab_size), dtype=np.float32)
            chunk = 8
            for offset in range(0, tokens, chunk):
                rows = min(chunk, tokens - offset)
                self._gemm_f32(
                    self.ws["final_hidden"] + offset * hidden * 2,
                    lm_head,
                    self.ws["logits"],
                    rows,
                    hidden,
                    spec.vocab_size,
                )
                host_rows = self._logits_multi_host[:rows]
                self._memcpy_d2h(host_rows, self.ws["logits"])
                output[offset : offset + rows] = host_rows
            logits = output
        else:
            self._gemm_f32(
                self.ws["final_hidden"] + (tokens - 1) * hidden * 2,
                lm_head,
                self.ws["logits"],
                1,
                hidden,
                spec.vocab_size,
            )
            self._memcpy_d2h(self._logits_host, self.ws["logits"])
            logits = self._logits_host[None, :].copy()
        if return_hidden:
            hidden_out = np.empty((tokens, hidden), dtype=np.uint16)
            self._memcpy_d2h(hidden_out, self.ws["final_hidden"])
            hidden_f32 = bf16_bits_to_float32(hidden_out.reshape(-1)).reshape(tokens, hidden)
            return logits, hidden_f32
        return logits



class NemochonkMTPDeviceRunner:
    """Single-layer sequential MTP drafter with its own MQA/indexer cache."""

    MAX_PREFILL_TOKENS = 512
    SCORE_BUFFER_BYTES = 64 * 1024 * 1024
    GROUPED_MAX_TOKENS = 64

    def __init__(
        self,
        spec: NemochonkSpec,
        weights: NemochonkDeviceWeights,
        *,
        context_length: int | None = None,
        glue: NemochonkGlue | None = None,
    ) -> None:
        self.spec = spec
        self.weights = weights
        self.runtime = weights.runtime
        if spec.mtp is None:
            raise NemochonkDeviceError("checkpoint declares no MTP head")
        if spec.mtp.n_layers != 1:
            raise NemochonkCapabilityMiss(
                f"MTP n_layers={spec.mtp.n_layers} is not implemented"
            )
        if spec.mtp.dsa_topk > 2048:
            raise NemochonkCapabilityMiss("MTP index_topk exceeds the 2048-key tile")
        self.context_length = int(
            context_length
            if context_length is not None
            else min(spec.max_position_embeddings, 8192)
        )
        self.max_tokens = min(self.MAX_PREFILL_TOKENS, self.context_length)
        self.glue = glue or NemochonkGlue(weights.target_arch, runtime=self.runtime)
        self.allocator = DeviceAllocator(self.runtime)
        self.position = 0
        self.ws: dict[str, int] = {}
        self._allocate_workspace()
        self._allocate_state()

    def _alloc_bf16(self, name: str, count: int) -> int:
        ptr = self.allocator.alloc(max(1, int(count)) * 2)
        self.ws[name] = ptr
        return ptr

    def _alloc_f32(self, name: str, count: int) -> int:
        ptr = self.allocator.alloc(max(1, int(count)) * 4)
        self.ws[name] = ptr
        return ptr

    def _alloc_i32(self, name: str, count: int) -> int:
        ptr = self.allocator.alloc(max(1, int(count)) * 4)
        self.ws[name] = ptr
        return ptr

    def _allocate_workspace(self) -> None:
        spec = self.spec
        mtp = spec.mtp
        assert mtp is not None
        t = self.max_tokens
        hidden = spec.hidden_size
        q_width = spec.q_width
        kv_width = spec.kv_width
        latent = spec.expert_latent_dim
        expert_hidden = spec.expert_hidden_dim
        max_ffn = max(
            spec.intermediate_size, spec.expert_hidden_dim * spec.num_shared_experts
        )
        idx_width = mtp.dsa_n_heads * mtp.dsa_head_dim
        idx_wk = mtp.dsa_head_dim + mtp.dsa_n_heads
        self._alloc_i32("ids", t)
        self._alloc_bf16("embed", t * hidden)
        self._alloc_bf16("norm_e", t * hidden)
        self._alloc_bf16("norm_h", t * hidden)
        self._alloc_bf16("target_hidden", t * hidden)
        self._alloc_bf16("concat", t * 2 * hidden)
        self._alloc_bf16("x", t * hidden)
        self._alloc_bf16("normed", t * hidden)
        self._alloc_bf16("qkv", t * (q_width + 2 * kv_width))
        self._alloc_bf16("q", t * q_width)
        self._alloc_bf16("k", t * kv_width)
        self._alloc_bf16("v", t * kv_width)
        self._alloc_bf16("attn_out", t * q_width)
        self._alloc_bf16("attn_update", t * hidden)
        self._alloc_bf16("residual", t * hidden)
        self._alloc_bf16("normed_ffn", t * hidden)
        self._alloc_bf16("shortcut_normed", t * hidden)
        self._alloc_bf16("routed_in", t * latent)
        self._alloc_f32("router_logits", t * spec.num_experts)
        grouped_t = self.GROUPED_MAX_TOKENS
        self._alloc_i32("router_ids", grouped_t * spec.num_experts_per_tok)
        self._alloc_f32("router_weights", grouped_t * spec.num_experts_per_tok)
        self._alloc_bf16(
            "grouped_hidden",
            grouped_t * spec.num_experts_per_tok * expert_hidden,
        )
        self._alloc_f32(
            "grouped_accum", grouped_t * spec.num_experts_per_tok * latent
        )
        self._alloc_bf16("ffn_hidden", t * max_ffn)
        self._alloc_bf16("routed_latent", t * latent)
        self._alloc_bf16("routed_latent_norm", t * latent)
        self._alloc_bf16("routed_update", t * hidden)
        self._alloc_bf16("shared_update", t * hidden)
        self._alloc_bf16("ffn_out", t * hidden)
        self._alloc_bf16("final_hidden", t * hidden)
        self._alloc_bf16("expert_hidden", expert_hidden)
        self._alloc_f32("expert_accum", latent)
        max_pairs = t * spec.num_experts_per_tok
        self._alloc_bf16("pair_inputs", max_pairs * latent)
        self._alloc_f32("pair_accum", max_pairs * latent)
        self._alloc_bf16("pair_hidden", 8 * expert_hidden)
        self._alloc_f32("pair_weights", max_pairs)
        self._alloc_i32("pair_tokens", max_pairs)
        self._alloc_i32("slot_pair", max_pairs)
        self._alloc_bf16("idx_q_input", t * hidden)
        self._alloc_bf16("idx_q", t * idx_width)
        self._alloc_bf16("idx_wk_weights", t * idx_wk)
        self._alloc_bf16("idx_k_raw", t * mtp.dsa_head_dim)
        self._alloc_bf16("idx_k", t * mtp.dsa_head_dim)
        self._alloc_bf16("idx_weights", t * mtp.dsa_n_heads)
        self._alloc_i32("indices", t * mtp.dsa_topk)
        self._alloc_f32("logits", 8 * spec.vocab_size)
        max_score_rows = max(
            1,
            min(t, self.SCORE_BUFFER_BYTES // max(1, 4 * self.context_length)),
        )
        self.sparse_score_rows = max_score_rows
        self._alloc_f32("scores", max_score_rows * self.context_length)
        self._ids_host = np.zeros(t, dtype=np.int32)
        self._indices_host = np.zeros((t, mtp.dsa_topk), dtype=np.int32)
        self._logits_host = np.zeros((spec.vocab_size,), dtype=np.float32)
        self._logits_multi_host = np.zeros((8, spec.vocab_size), dtype=np.float32)
        self._router_host = np.zeros((t, spec.num_experts), dtype=np.float32)
        self._pair_tokens_host = np.zeros((max_pairs,), dtype=np.int32)
        self._slot_pair_host = np.zeros((max_pairs,), dtype=np.int32)
        self._pair_weights_host = np.zeros((max_pairs,), dtype=np.float32)
        self._scores_host = np.zeros(
            (max_score_rows, self.context_length), dtype=np.float32
        )

    def _allocate_state(self) -> None:
        spec = self.spec
        mtp = spec.mtp
        assert mtp is not None
        self.k_cache = self.allocator.alloc(
            self.context_length * spec.kv_width * 2, zero=True
        )
        self.v_cache = self.allocator.alloc(
            self.context_length * spec.kv_width * 2, zero=True
        )
        self.idx_k_cache = self.allocator.alloc(
            self.context_length * mtp.dsa_head_dim * 2, zero=True
        )

    def reset(self) -> None:
        self.position = 0
        self.runtime.memset(
            self.k_cache, 0, self.context_length * self.spec.kv_width * 2
        )
        self.runtime.memset(
            self.v_cache, 0, self.context_length * self.spec.kv_width * 2
        )
        self.runtime.memset(
            self.idx_k_cache,
            0,
            self.context_length * self.spec.mtp.dsa_head_dim * 2,
        )

    def trim(self, position: int) -> None:
        self.position = max(0, min(int(position), self.context_length))

    def close(self) -> None:
        self.allocator.free_all()

    def _memcpy_h2d(self, dst: int, array: np.ndarray) -> None:
        array = np.ascontiguousarray(array)
        self.runtime.memcpy(dst, array.ctypes.data, array.nbytes, HipMemcpyKind.HOST_TO_DEVICE)

    def _memcpy_d2h(self, array: np.ndarray, src: int) -> None:
        array = np.ascontiguousarray(array)
        self.runtime.memcpy(array.ctypes.data, src, array.nbytes, HipMemcpyKind.DEVICE_TO_HOST)

    def _gemm_bf16_rowtile(self, x: int, weight: int, out: int, rows: int,
                           in_features: int, out_features: int) -> None:
        for offset in range(0, rows, 4):
            part = min(4, rows - offset)
            xo = x + offset * in_features * 2
            oo = out + offset * out_features * 2
            if part == 1:
                dense_gemv_out_bf16(
                    xo, weight, oo, 1, in_features, out_features, runtime=self.runtime
                )
            elif part == 4 and in_features % 8 == 0:
                dense_gemv_rowtile4_full_out_bf16(
                    xo, weight, oo, in_features, out_features, runtime=self.runtime
                )
            else:
                dense_gemv_rowtile_out_bf16(
                    xo, weight, oo, part, in_features, out_features, runtime=self.runtime
                )

    def _gemm_bf16(self, x: int, weight: int, out: int, rows: int, in_features: int, out_features: int) -> None:
        if rows == 1:
            dense_gemv_out_bf16(
                x, weight, out, 1, in_features, out_features, runtime=self.runtime
            )
            return
        if rows <= 24:
            self._gemm_bf16_rowtile(x, weight, out, rows, in_features, out_features)
            return
        if in_features % 32 == 0:
            if out_features >= 256:
                dense_prefill_bf16_wmma_out_bf16(
                    x, weight, out, rows, in_features, out_features, runtime=self.runtime
                )
            else:
                dense_prefill_bf16_wmma_out_bf16_m64(
                    x, weight, out, rows, in_features, out_features, runtime=self.runtime
                )
            return
        self._gemm_bf16_rowtile(x, weight, out, rows, in_features, out_features)

    def _gemm_f32(self, x: int, weight: int, out: int, rows: int, in_features: int, out_features: int) -> None:
        if rows == 1:
            dense_gemv_bf16_f32_out(
                x, weight, out, 1, in_features, out_features, runtime=self.runtime
            )
            return
        for offset in range(0, rows, 8):
            part = min(8, rows - offset)
            self.glue.gemv_bf16_f32_multirow(
                x + offset * in_features * 2,
                weight,
                out + offset * out_features * 4,
                part,
                in_features,
                out_features,
            )

    def _copy_rows(self, src: int, src_stride: int, dst: int, dst_stride: int, tokens: int,
                   width: int, src_offset: int = 0) -> None:
        self.glue.copy_rows(src, src_stride, dst, dst_stride, tokens, width, src_offset)

    def _prepare_indexer_k(self, normed_ptr: int, start_pos: int, tokens: int) -> None:
        spec = self.spec
        mtp = spec.mtp
        assert mtp is not None
        w = self.weights
        idx_wk_width = mtp.dsa_head_dim + mtp.dsa_n_heads
        self._gemm_bf16(
            normed_ptr,
            w.ptr("mtp.idx_wk_weights"),
            self.ws["idx_wk_weights"],
            tokens,
            spec.hidden_size,
            idx_wk_width,
        )
        self._copy_rows(
            self.ws["idx_wk_weights"],
            idx_wk_width,
            self.ws["idx_k_raw"],
            mtp.dsa_head_dim,
            tokens,
            mtp.dsa_head_dim,
            0,
        )
        self.glue.layer_norm(
            self.ws["idx_k_raw"],
            w.ptr("mtp.idx_k_norm_w"),
            w.ptr("mtp.idx_k_norm_b"),
            self.ws["idx_k"],
            tokens,
            mtp.dsa_head_dim,
            mtp.dsa_norm_eps,
        )
        self.glue.indexer_k_append(
            self.ws["idx_k"], self.idx_k_cache, start_pos, tokens, mtp.dsa_head_dim
        )

    def _select_indices(self, normed_ptr: int, start_pos: int, tokens: int) -> int:
        spec = self.spec
        mtp = spec.mtp
        assert mtp is not None
        w = self.weights
        indices_ptr = self.ws["indices"]
        idx_width = mtp.dsa_n_heads * mtp.dsa_head_dim
        idx_wk_width = mtp.dsa_head_dim + mtp.dsa_n_heads
        weights_scale = float(
            (mtp.dsa_head_dim ** -0.5) * (mtp.dsa_n_heads ** -0.5)
        )
        self._copy_rows(
            self.ws["idx_wk_weights"], idx_wk_width, self.ws["idx_weights"],
            mtp.dsa_n_heads, tokens, mtp.dsa_n_heads, mtp.dsa_head_dim,
        )
        chunk = self.sparse_score_rows
        for offset in range(0, tokens, chunk):
            rows = min(chunk, tokens - offset)
            row_start = start_pos + offset
            normed_chunk = normed_ptr + offset * spec.hidden_size * 2
            self.glue.layer_norm(
                normed_chunk,
                w.ptr("mtp.idx_q_norm_w"),
                w.ptr("mtp.idx_q_norm_b"),
                self.ws["idx_q_input"],
                rows,
                spec.hidden_size,
                mtp.dsa_norm_eps,
            )
            self._gemm_bf16(
                self.ws["idx_q_input"], w.ptr("mtp.idx_wq_b"), self.ws["idx_q"], rows,
                spec.hidden_size, idx_width,
            )
            self.glue.indexer_score(
                self.ws["idx_q"],
                self.idx_k_cache,
                self.ws["idx_weights"] + offset * mtp.dsa_n_heads * 2,
                self.ws["scores"],
                rows,
                row_start,
                mtp.dsa_n_heads,
                mtp.dsa_head_dim,
                self.context_length,
                weights_scale,
            )
            scores = self._scores_host[:rows]
            self._memcpy_d2h(scores, self.ws["scores"])
            for local in range(rows):
                t = offset + local
                pos = start_pos + t
                row = self._indices_host[t]
                if pos + 1 <= mtp.dsa_topk:
                    row[: pos + 1] = np.arange(pos + 1, dtype=np.int32)
                    row[pos + 1 :] = -1
                else:
                    score_row = scores[local, : pos + 1]
                    selected = np.argsort(-score_row, kind="stable")[: mtp.dsa_topk]
                    selected.sort()
                    row[:] = -1
                    row[: mtp.dsa_topk] = selected.astype(np.int32)
        self._memcpy_h2d(indices_ptr, self._indices_host[:tokens])
        return indices_ptr

    def forward(
        self,
        token_ids: Sequence[int],
        target_hidden: np.ndarray,
        *,
        start_pos: int | None = None,
        update_position: bool = True,
        all_logits: bool = False,
        compute_logits: bool = True,
        return_hidden: bool = False,
    ) -> Any:
        spec = self.spec
        mtp = spec.mtp
        assert mtp is not None
        w = self.weights
        tokens = len(token_ids)
        if tokens <= 0:
            raise ValueError("MTP forward needs at least one token")
        if tokens > self.max_tokens:
            raise ValueError(
                f"MTP forward accepts at most {self.max_tokens} tokens per call"
            )
        hidden = np.asarray(target_hidden, dtype=np.float32)
        if hidden.shape != (tokens, spec.hidden_size):
            raise ValueError(
                f"target_hidden must have shape {(tokens, spec.hidden_size)}, got {hidden.shape}"
            )
        if start_pos is None:
            start_pos = self.position
        start_pos = int(start_pos)
        if start_pos < 0 or start_pos + tokens > self.context_length:
            raise ValueError(
                f"MTP positions {start_pos}..{start_pos + tokens - 1} exceed context "
                f"{self.context_length}"
            )
        ids = _validate_token_ids(token_ids, spec.vocab_size)
        self._ids_host[:tokens] = ids
        self._memcpy_h2d(self.ws["ids"], self._ids_host[:tokens])
        hidden_bits = float32_to_bf16_bits(hidden.reshape(-1))
        self._memcpy_h2d(self.ws["target_hidden"], hidden_bits)
        self.glue.embed(
            w.ptr("embed"), self.ws["ids"], self.ws["embed"], tokens, spec.hidden_size
        )
        if mtp.norm_strategy == "megatron":
            self.glue.rms_norm(
                self.ws["embed"], w.ptr("mtp.norm_e"), self.ws["norm_e"],
                tokens, spec.hidden_size, spec.rms_norm_eps,
            )
            self.glue.rms_norm(
                self.ws["target_hidden"], w.ptr("mtp.norm_h"), self.ws["norm_h"],
                tokens, spec.hidden_size, spec.rms_norm_eps,
            )
        else:
            self._copy_rows(
                self.ws["embed"], spec.hidden_size, self.ws["norm_e"],
                spec.hidden_size, tokens, spec.hidden_size,
            )
            self._copy_rows(
                self.ws["target_hidden"], spec.hidden_size, self.ws["norm_h"],
                spec.hidden_size, tokens, spec.hidden_size,
            )
        self.glue.concat_two(
            self.ws["norm_e"], self.ws["norm_h"], self.ws["concat"],
            tokens, spec.hidden_size,
        )
        self._gemm_bf16(
            self.ws["concat"], w.ptr("mtp.linear"), self.ws["x"], tokens,
            2 * spec.hidden_size, spec.hidden_size,
        )
        self.glue.rms_norm(
            self.ws["x"], w.ptr("mtp.attn_norm"), self.ws["normed"], tokens,
            spec.hidden_size, spec.rms_norm_eps,
        )
        q_width = spec.q_width
        kv_width = spec.kv_width
        qkv_rows = q_width + 2 * kv_width
        self._gemm_bf16(
            self.ws["normed"], w.ptr("mtp.qkv"), self.ws["qkv"], tokens,
            spec.hidden_size, qkv_rows,
        )
        self._copy_rows(self.ws["qkv"], qkv_rows, self.ws["q"], q_width, tokens, q_width, 0)
        self._copy_rows(
            self.ws["qkv"], qkv_rows, self.ws["k"], kv_width, tokens, kv_width, q_width
        )
        self._copy_rows(
            self.ws["qkv"], qkv_rows, self.ws["v"], kv_width, tokens, kv_width,
            q_width + kv_width,
        )
        self.glue.mqa_kv_append(
            self.ws["k"], self.ws["v"], self.k_cache, self.v_cache,
            start_pos, tokens, kv_width,
        )
        self._prepare_indexer_k(self.ws["normed"], start_pos, tokens)
        scale = float(spec.head_dim ** -0.5)
        if start_pos + tokens <= min(mtp.dsa_topk, 2048):
            self.glue.mqa_dense_attention(
                self.ws["q"], self.k_cache, self.v_cache, self.ws["attn_out"],
                tokens, start_pos, spec.num_attention_heads, spec.head_dim, scale,
            )
        else:
            indices = self._select_indices(self.ws["normed"], start_pos, tokens)
            self.glue.mqa_sparse_attention(
                self.ws["q"], self.k_cache, self.v_cache, indices,
                self.ws["attn_out"], tokens, spec.num_attention_heads,
                spec.head_dim, mtp.dsa_topk, scale,
            )
        self._gemm_bf16(
            self.ws["attn_out"], w.ptr("mtp.o_proj"), self.ws["attn_update"], tokens,
            q_width, spec.hidden_size,
        )
        self.glue.add_bf16(
            self.ws["x"], self.ws["attn_update"], self.ws["residual"],
            tokens * spec.hidden_size,
        )
        self.glue.rms_norm(
            self.ws["residual"], w.ptr("mtp.ffn_norm"), self.ws["normed_ffn"],
            tokens, spec.hidden_size, spec.rms_norm_eps,
        )
        if mtp.is_moe:
            if mtp.shortcut_moe:
                self.glue.rms_norm(
                    self.ws["x"], w.ptr("mtp.shortcut_norm"),
                    self.ws["shortcut_normed"], tokens, spec.hidden_size,
                    spec.rms_norm_eps,
                )
            else:
                self._copy_rows(
                    self.ws["normed_ffn"], spec.hidden_size, self.ws["shortcut_normed"],
                    spec.hidden_size, tokens, spec.hidden_size,
                )
            latent = spec.expert_latent_dim
            self._gemm_bf16(
                self.ws["shortcut_normed"], w.ptr("mtp.routed_down"),
                self.ws["routed_in"], tokens, spec.hidden_size, latent,
            )
            self._gemm_f32(
                self.ws["shortcut_normed"], w.ptr("mtp.gate_w"),
                self.ws["router_logits"], tokens, spec.hidden_size, spec.num_experts,
            )
            top_k = spec.num_experts_per_tok
            expert_hidden = spec.expert_hidden_dim
            w1_bytes = expert_hidden * (latent // 2)
            w1_scale_bytes = expert_hidden * (latent // 32)
            w2_bytes = latent * (expert_hidden // 2)
            w2_scale_bytes = latent * (expert_hidden // 32)
            bank_w1 = w.ptr("mtp.expert_w1")
            bank_s1 = w.ptr("mtp.expert_w1_scale")
            bank_w2 = w.ptr("mtp.expert_w2")
            bank_s2 = w.ptr("mtp.expert_w2_scale")
            if tokens <= self.GROUPED_MAX_TOKENS:
                bias_ptr = (
                    w.ptr("mtp.router_bias")
                    if spec.use_load_balancing_bias
                    else 0
                )
                self.glue.router_topk(
                    self.ws["router_logits"],
                    bias_ptr,
                    self.ws["router_ids"],
                    self.ws["router_weights"],
                    tokens,
                    spec.num_experts,
                    top_k,
                    1 if spec.scoring_func == "softmax" else 0,
                    1 if spec.use_load_balancing_bias else 0,
                    1 if spec.router_bias_space == "logit" else 0,
                    spec.routed_scale,
                )
                self.glue.mxfp4_grouped_relu2(
                    self.ws["routed_in"],
                    bank_w1,
                    bank_s1,
                    self.ws["router_ids"],
                    self.ws["grouped_hidden"],
                    tokens,
                    top_k,
                    latent,
                    expert_hidden,
                    spec.activation_clamp_scale,
                )
                self.glue.mxfp4_grouped_accum(
                    self.ws["grouped_hidden"],
                    bank_w2,
                    bank_s2,
                    self.ws["router_ids"],
                    self.ws["router_weights"],
                    self.ws["grouped_accum"],
                    tokens,
                    top_k,
                    expert_hidden,
                    latent,
                )
                self.glue.grouped_reduce(
                    self.ws["grouped_accum"],
                    self.ws["routed_latent"],
                    tokens,
                    top_k,
                    latent,
                )
            else:
                router_logits = self._router_host[:tokens]
                self._memcpy_d2h(router_logits, self.ws["router_logits"])
                bias = w.host_f32["mtp.router_bias"]
                if spec.scoring_func == "softmax":
                    shifted = router_logits - np.max(router_logits, axis=-1, keepdims=True)
                    exp = np.exp(shifted)
                    scores = exp / np.sum(exp, axis=-1, keepdims=True)
                else:
                    scores = 1.0 / (1.0 + np.exp(-router_logits))
                if spec.use_load_balancing_bias:
                    keys = (
                        router_logits + bias[None, :]
                        if spec.router_bias_space == "logit"
                        else scores + bias[None, :]
                    )
                else:
                    keys = scores
                order = np.argsort(-keys, axis=-1, kind="stable")[:, :top_k]
                selected_scores = np.take_along_axis(scores, order, axis=-1)
                selected_scores = selected_scores / np.sum(
                    selected_scores, axis=-1, keepdims=True
                )
                selected_scores = selected_scores * np.float32(spec.routed_scale)
                pairs = tokens * top_k
                flat_experts = order.reshape(-1)
                flat_scores = selected_scores.reshape(-1)
                pair_order = np.argsort(flat_experts, kind="stable")
                sorted_experts = flat_experts[pair_order]
                pair_tokens = (pair_order // top_k).astype(np.int32)
                pair_weights = flat_scores[pair_order].astype(np.float32)
                slot_pair = np.empty((pairs,), dtype=np.int32)
                slot_pair[pair_order] = np.arange(pairs, dtype=np.int32)
                self._pair_tokens_host[:pairs] = pair_tokens
                self._slot_pair_host[:pairs] = slot_pair
                self._pair_weights_host[:pairs] = pair_weights
                self._memcpy_h2d(self.ws["pair_tokens"], self._pair_tokens_host[:pairs])
                self._memcpy_h2d(self.ws["slot_pair"], self._slot_pair_host[:pairs])
                self._memcpy_h2d(self.ws["pair_weights"], self._pair_weights_host[:pairs])
                self.glue.gather_rows_bf16(
                    self.ws["routed_in"],
                    self.ws["pair_tokens"],
                    self.ws["pair_inputs"],
                    pairs,
                    latent,
                )
                start = 0
                while start < pairs:
                    expert = int(sorted_experts[start])
                    end = start + 1
                    while end < pairs and int(sorted_experts[end]) == expert:
                        end += 1
                    chunk_start = start
                    while chunk_start < end:
                        rows = min(8, end - chunk_start)
                        self.glue.mxfp4_gemm_relu2_multirow(
                            self.ws["pair_inputs"] + chunk_start * latent * 2,
                            bank_w1 + expert * w1_bytes,
                            bank_s1 + expert * w1_scale_bytes,
                            self.ws["pair_hidden"],
                            rows,
                            latent,
                            expert_hidden,
                            spec.activation_clamp_scale,
                        )
                        self.glue.mxfp4_gemm_accum_multirow(
                            self.ws["pair_hidden"],
                            bank_w2 + expert * w2_bytes,
                            bank_s2 + expert * w2_scale_bytes,
                            self.ws["pair_accum"] + chunk_start * latent * 4,
                            self.ws["pair_weights"] + chunk_start * 4,
                            rows,
                            expert_hidden,
                            latent,
                        )
                        chunk_start += rows
                    start = end
                self.glue.pair_reduce_f32_to_bf16(
                    self.ws["pair_accum"],
                    self.ws["slot_pair"],
                    self.ws["routed_latent"],
                    tokens,
                    top_k,
                    latent,
                )
            self.glue.rms_norm(
                self.ws["routed_latent"], w.ptr("mtp.routed_norm"),
                self.ws["routed_latent_norm"], tokens, latent, spec.rms_norm_eps,
            )
            self._gemm_bf16(
                self.ws["routed_latent_norm"], w.ptr("mtp.routed_up"),
                self.ws["routed_update"], tokens, latent, spec.hidden_size,
            )
            shared_inter = spec.expert_hidden_dim * spec.num_shared_experts
            self._gemm_bf16(
                self.ws["normed_ffn"], w.ptr("mtp.shared_w1"),
                self.ws["ffn_hidden"], tokens, spec.hidden_size, shared_inter,
            )
            self.glue.clamped_relu2(
                self.ws["ffn_hidden"], self.ws["ffn_hidden"],
                tokens * shared_inter, spec.activation_clamp_scale,
            )
            self._gemm_bf16(
                self.ws["ffn_hidden"], w.ptr("mtp.shared_w2"),
                self.ws["shared_update"], tokens, shared_inter, spec.hidden_size,
            )
            self.glue.add_bf16(
                self.ws["routed_update"], self.ws["shared_update"],
                self.ws["ffn_out"], tokens * spec.hidden_size,
            )
        else:
            inter = spec.intermediate_size
            self._gemm_bf16(
                self.ws["normed_ffn"], w.ptr("mtp.ffn_w1"), self.ws["ffn_hidden"],
                tokens, spec.hidden_size, inter,
            )
            self.glue.clamped_relu2(
                self.ws["ffn_hidden"], self.ws["ffn_hidden"],
                tokens * inter, spec.activation_clamp_scale,
            )
            self._gemm_bf16(
                self.ws["ffn_hidden"], w.ptr("mtp.ffn_w2"), self.ws["ffn_out"],
                tokens, inter, spec.hidden_size,
            )
        self.glue.add_bf16(
            self.ws["ffn_out"], self.ws["residual"], self.ws["residual"],
            tokens * spec.hidden_size,
        )
        self.glue.rms_norm(
            self.ws["residual"], w.ptr("mtp.norm"), self.ws["final_hidden"],
            tokens, spec.hidden_size, spec.rms_norm_eps,
        )
        if update_position:
            self.position = start_pos + tokens
        hidden_out = None
        if return_hidden:
            hidden_bits = np.empty((tokens, spec.hidden_size), dtype=np.uint16)
            self._memcpy_d2h(hidden_bits, self.ws["final_hidden"])
            hidden_out = bf16_bits_to_float32(hidden_bits.reshape(-1)).reshape(
                tokens, spec.hidden_size
            )
        if not compute_logits:
            return hidden_out if return_hidden else None
        lm_head = w.ptr("lm_head")
        if all_logits:
            output = np.empty((tokens, spec.vocab_size), dtype=np.float32)
            for offset in range(0, tokens, 8):
                rows = min(8, tokens - offset)
                self.glue.gemv_bf16_f32_multirow(
                    self.ws["final_hidden"] + offset * spec.hidden_size * 2,
                    lm_head,
                    self.ws["logits"],
                    rows,
                    spec.hidden_size,
                    spec.vocab_size,
                )
                host_rows = self._logits_multi_host[:rows]
                self._memcpy_d2h(host_rows, self.ws["logits"])
                output[offset : offset + rows] = host_rows
            logits = output
        else:
            self._gemm_f32(
                self.ws["final_hidden"] + (tokens - 1) * spec.hidden_size * 2,
                lm_head,
                self.ws["logits"],
                1,
                spec.hidden_size,
                spec.vocab_size,
            )
            self._memcpy_d2h(self._logits_host, self.ws["logits"])
            logits = self._logits_host[None, :].copy()
        if return_hidden:
            return logits, hidden_out
        return logits


__all__ = [
    "DeviceAllocator",
    "NemochonkDeviceError",
    "NemochonkDeviceRunner",
    "NemochonkDeviceWeights",
    "NemochonkMTPDeviceRunner",
]
