"""Hy4 Flash tensor execution: raw resident linears and small host operands."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from typing import Callable, NamedTuple

import numpy as np

from hipengine.core.hip import HipError, get_hip_runtime
from hipengine.core.memory import DeviceMemoryArena
from hipengine.core.runtime import MemcpyKind
from hipengine.kernels.backends import hip_target_arch_environment, hip_target_arch_for_backend, load_backend_kernel_package
from hipengine.kernels.cpu_reference.hy4 import sigmoid
from hipengine.kernels.hip_gfx1100.quant.gguf_k_gemv import q8_0_coltile_checked_int32_admissible
from hipengine.kernels.hip_gfx1100.quant.gguf_screened_head import SCREENED_HEAD_ROWS, ScreenedHead
from hipengine.kernels.registry import KernelKey, is_registered, resolve
from hipengine.loading.hy4_engram import ENGRAM_TABLE
from hipengine.loading.hy4_gguf import Hy4ModelMap
from hipengine.quant.gguf import GGMLQuantizationType as Q, dequantize_gguf_data, numpy_storage_dtype
from hipengine.quant.int4_g128 import INT4_G128
from hipengine.runtime.head_sketch import sketch_of


# All three leaves preserve FP32 activations and accumulators. On gfx1151,
# the backend package registers the corresponding RDNA3 implementation.
_LINEAR_KEYS = {
    Q.Q8_0: ("linear", "gguf_q8_0", "gemv_f32_f32_out"),
    Q.Q4_K: ("linear", "gguf_q4_k", "gemv_f32_f32_out"),
    Q.BF16: ("dense_gemv", "bf16", "f32_hidden_f32_out"),
    # Routed experts only: the selected projection is also the single-matrix one.
    INT4_G128.name: ("linear", "int4_g128", "selected_gemv_f32_f32_out"),
}
_DENSE_TILES = {
    (Q.Q8_0, False): "pack8_gemv_f32_f32_out",
    (Q.Q8_0, True): "coltile8_rowbatch4_wave_scale_pipelined_dpp_f32_f32_out",
}
_DENSE_IU8_VARIANT = "iu8_wmma_prefill_f32_f32_out"
# The 128-wide indexer projection (n == 128) measures slower under WMMA
# (0.81x kernel time), so WMMA dispatch requires a wider output.
_DENSE_IU8_MIN_N = 256
# The kernel has a flat launch cost of 0.1-0.65 ms that does not depend on the
# row count: at eight rows or fewer it is 0.61-0.98x the scalar tile summed over
# four per-layer shapes, from nine rows it is faster (1.2-1.9x, and 1.6x and
# above from 17 rows). Evidence:
# benchmarks/results/2026-11-25-gfx1151-hy4-iu8-row-sweep.json.
_DENSE_IU8_MIN_ROWS = 9
_DENSE_CHECKED_VARIANT = "coltile8_rowbatch4_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out"
_ATTN_OUTPUT_ROWS8_VARIANT = "coltile8_rowbatch8_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out"
_COPY_BYTES = 8 << 20
_ARENA_BYTES = 64 << 20
_ALIGNMENT = 4096
# Bound intermediate activations and selected rows on both the host and device.
# Grouping more prompt rows reduces padding in the routed-expert matrix tiles.
HY4_PREFILL_ROWS = 512


def _align(size: int) -> int:
    return (size + _ALIGNMENT - 1) & -_ALIGNMENT


def _placement(sizes: list[int]) -> tuple[list[int], list[int]]:
    """Plan bounded allocation owners, grouping small tensors in load order."""
    owners, placement = [], []
    small = None
    used = 0
    for nbytes in sizes:
        if nbytes >= _ARENA_BYTES:
            placement.append(len(owners))
            owners.append(_align(nbytes))
            continue
        if small is None or _align(used) + nbytes > _ARENA_BYTES:
            small, used = len(owners), 0
            owners.append(0)
        placement.append(small)
        used = _align(used) + nbytes
        owners[small] = _align(used)
    return owners, placement


def _codec(tensor):
    """The GGML type of a GGUF tensor, or the declared codec of a converted one."""
    codec = getattr(tensor, "codec", None)
    return Q(tensor.ggml_type) if codec is None else codec


def _build_g128_library():
    from hipengine.kernels.hip_gfx1151.int4_g128_expert import build_int4_g128_expert

    return build_int4_g128_expert()


def _is_device_linear(tensor) -> bool:
    # Auxiliary vectors/matrices are read by the host math, not by GEMV.
    host_suffixes = (
        ".engram_gate.weight", ".engram_hc_scale.weight", ".engram_kv_b.weight",
        ".engram_lookup_norm.weight", ".indexer_compressor_ape.weight",
    )
    return len(tensor.shape) >= 2 and _codec(tensor) in _LINEAR_KEYS and not tensor.name.endswith(host_suffixes)


def _expert_pair_map(ids: np.ndarray) -> np.ndarray:
    """Pair routes to the same expert, keeping their original output indices."""
    flat = ids.ravel()
    order = flat.argsort(kind="stable")
    sorted_ids = flat[order]
    starts = np.r_[0, np.flatnonzero(sorted_ids[1:] != sorted_ids[:-1]) + 1, flat.size]
    pos = np.arange(flat.size)
    within = pos - np.repeat(starts[:-1], np.diff(starts))
    first = pos[within % 2 == 0]
    next_pos = np.minimum(first + 1, flat.size - 1)
    partner = np.where((next_pos > first) & (sorted_ids[first] == sorted_ids[next_pos]), order[next_pos], -1)
    return np.column_stack((sorted_ids[first], order[first], partner)).astype(np.int32)


class RoutedDecode(NamedTuple):
    """Selected projection with staged int8 activations, for the widths it supports."""

    launch: Callable
    library: object
    supports: Callable[[int], bool]
    shared: Callable | None = None  # Up to 8 tokens, reading each distinct expert once.


class Hy4Weights:
    """Own the HIP allocations; never map or upload the Engram table."""

    prefill_rows = HY4_PREFILL_ROWS
    head_sketch = head_screen = None  # What finds likely tokens without the whole output head.

    def __init__(self, model: Hy4ModelMap, backend: str):
        load_backend_kernel_package(backend)
        self.runtime = get_hip_runtime()
        self._owned = ExitStack()
        self._host = {}
        self._device = {}
        self._launch = {}
        self._dense_tiles = {}
        self._selected = {}
        self._selected_tiles = {}
        # Bound by the production and fast profiles, keyed by expert codec.
        self._decode_dot4: dict[object, RoutedDecode] = {}
        self._g128_gemm = self._g128_gate_up = None
        self._decode_rows: dict[object, Callable] = {}  # Dense projections of 2 to 8 rows, by codec.
        self._decode_heads: Callable | None = None  # Per-head projections of up to 8 rows.
        self._closed = False
        affinity = getattr(os, 'sched_getaffinity', None)
        self._threaded_router = (len(affinity(0)) if affinity is not None else (os.cpu_count() or 1)) >= 4
        self._router_pool: ThreadPoolExecutor | None = None
        gpu_refs = []
        for name, (_, tensor) in model.weights.items():
            if name == ENGRAM_TABLE or name == "token_embd.weight":
                continue
            qtype = _codec(tensor)
            if _is_device_linear(tensor):
                gpu_refs.append(tensor)
                if qtype not in self._launch:
                    key = KernelKey(backend, *_LINEAR_KEYS[qtype])
                    if not is_registered(key):
                        raise ValueError(f"Hy4 requires kernel {key.display()}")
                    self._launch[qtype] = resolve(backend=backend, layer=key.layer, quant=key.quant, variant=key.variant)
                if len(tensor.shape) == 3 and qtype not in self._selected:
                    key = KernelKey(backend, "linear", _LINEAR_KEYS[qtype][1], "selected_gemv_f32_f32_out")
                    if is_registered(key):
                        self._selected[qtype] = resolve(backend=backend, layer=key.layer, quant=key.quant,
                                                        variant=key.variant)
        for (qtype, multiple_rows), variant in _DENSE_TILES.items():
            if qtype not in self._launch:
                continue
            layer, quant, _ = _LINEAR_KEYS[qtype]
            if is_registered(KernelKey(backend, layer, quant, variant)):
                self._dense_tiles[qtype, multiple_rows] = (
                    variant, resolve(backend=backend, layer=layer, quant=quant, variant=variant),
                )
        checked_key = KernelKey(backend, "linear", "gguf_q8_0", _DENSE_CHECKED_VARIANT)
        self._dense_checked = (
            resolve(backend=backend, layer=checked_key.layer, quant=checked_key.quant, variant=checked_key.variant)
            if (Q.Q8_0, True) in self._dense_tiles and is_registered(checked_key) else None
        )
        iu8_key = KernelKey(backend, "linear", "gguf_q8_0", _DENSE_IU8_VARIANT)
        self._dense_iu8 = (
            resolve(backend=backend, layer=iu8_key.layer, quant=iu8_key.quant, variant=iu8_key.variant)
            if (Q.Q8_0, True) in self._dense_tiles and is_registered(iu8_key) else None
        )
        rows8_key = KernelKey(backend, "linear", "gguf_q8_0", _ATTN_OUTPUT_ROWS8_VARIANT)
        self._attn_output_rows8 = (
            resolve(backend=backend, layer=rows8_key.layer, quant=rows8_key.quant, variant=rows8_key.variant)
            if is_registered(rows8_key) else None
        )
        for qtype in self._selected:
            layer, quant, _ = _LINEAR_KEYS[qtype]
            variants = ("selected_wavecol_gemv_f32_f32_out", "selected_pack8_gemv_f32_f32_out")
            for variant in variants:
                if is_registered(KernelKey(backend, layer, quant, variant)):
                    self._selected_tiles[qtype] = resolve(backend=backend, layer=layer, quant=quant, variant=variant)
                    break
        self._decode_wavecol = None
        if Q.Q4_K in self._selected_tiles:
            for variant in (
                "selected_wavecol_uniform_fixed_gemv_f32_f32_out",
                "selected_wavecol_uniform_gemv_f32_f32_out",
                "selected_wavecol_aligned_gemv_f32_f32_out",
            ):
                if is_registered(KernelKey(backend, "linear", "gguf_q4_k", variant)):
                    self._decode_wavecol = resolve(backend=backend, layer="linear", quant="gguf_q4_k", variant=variant)
                    break
        head_key = KernelKey(backend, "linear", "gguf_q8_0", "head_pairrows_f32")
        self._head_pairs = (resolve(backend=backend, layer=head_key.layer, quant=head_key.quant,
                                    variant=head_key.variant)
                            if Q.Q8_0 in self._selected_tiles and is_registered(head_key) else None)
        four_key = KernelKey(backend, head_key.layer, head_key.quant, "head_fourrows_f32")
        self._head_fourrows = (resolve(backend=backend, layer=four_key.layer, quant=four_key.quant,
                                       variant=four_key.variant)
                               if self._head_pairs is not None and is_registered(four_key) else None)
        # Use separate bounded owners; one 80+ GiB hipMalloc exceeds the
        # per-allocation limit on some UMA setups. Keep raw GGUF quant bytes.
        capacities, placement = _placement([t.nbytes for t in gpu_refs])
        owner_index = {t.name: idx for t, idx in zip(gpu_refs, placement, strict=True)}
        self.resident_bytes = sum(capacities)
        cfg = model.config
        max_heads = max(cfg.heads)
        input_count = max(max_heads * cfg.kv_rank, max_heads * (cfg.qk - cfg.rope),
                          max_heads * cfg.value, cfg.dense_ff, cfg.expert_ff * cfg.shared,
                          cfg.hidden * cfg.hc, cfg.engram.width * cfg.engram.columns, cfg.q_rank, cfg.index_key,
                          cfg.top_k * cfg.expert_ff, cfg.top_k * cfg.latent)
        output_count = max(cfg.vocab, max_heads * cfg.kv_rank, max_heads * cfg.qk, max_heads * cfg.value,
                           cfg.dense_ff, cfg.expert_ff * cfg.shared, (cfg.hc + 1) * cfg.hidden,
                           cfg.index_heads * cfg.index_key, cfg.top_k * cfg.latent, 2 * cfg.hc,
                           cfg.top_k * cfg.expert_ff, cfg.experts)
        sum_key = KernelKey(backend, "moe_weighted_sum", "fp32", "ordered")
        self._routed_sum = (resolve(backend=backend, layer=sum_key.layer, quant=sum_key.quant,
                                    variant=sum_key.variant) if self._selected and is_registered(sum_key) else None)
        pair_key = KernelKey(backend, "linear", "gguf_q4_k", "selected_wavecol_pairrows_f32")
        self._pair_rows = (resolve(backend=backend, layer=pair_key.layer, quant=pair_key.quant,
                                   variant=pair_key.variant)
                           if Q.Q4_K in self._selected and is_registered(pair_key) else None)
        grouped_key = KernelKey(backend, "linear", "gguf_q4_k", "grouped_i8_wmma_prefill_f32_f32")
        self._expert_grouped_i8 = (resolve(backend=backend, layer=grouped_key.layer, quant=grouped_key.quant,
                                           variant=grouped_key.variant)
                                   if self._pair_rows is not None and is_registered(grouped_key) else None)
        super_key = KernelKey(backend, grouped_key.layer, grouped_key.quant, "grouped_superblock_wmma_prefill_f32_f32")
        self._expert_super = (resolve(backend=backend, layer=super_key.layer, quant=super_key.quant,
                                      variant=super_key.variant)
                              if self._expert_grouped_i8 is not None and is_registered(super_key)
                              and cfg.latent == cfg.expert_ff and cfg.latent % 256 == 0 else None)
        gate_up_key = KernelKey(backend, 'moe_gate_up', super_key.quant, 'grouped_superblock_swiglu_f32')
        self._expert_gate_up = (resolve(backend=backend, layer=gate_up_key.layer, quant=gate_up_key.quant,
                                        variant=gate_up_key.variant)
                                if self._expert_super is not None and is_registered(gate_up_key) else None)
        value_key = KernelKey(backend, "attention_value", "fp32", "full_strided_solution")
        self._value_product = (resolve(backend=backend, layer=value_key.layer, quant=value_key.quant,
                                       variant=value_key.variant) if is_registered(value_key) else None)
        grouped_q8_key = KernelKey(backend, "linear", "gguf_q8_0", "grouped_i8_wmma_prefill_f32_f32")
        self._head_grouped_i8 = (resolve(backend=backend, layer=grouped_q8_key.layer, quant=grouped_q8_key.quant,
                                         variant=grouped_q8_key.variant)
                                 if self._head_fourrows is not None and is_registered(grouped_q8_key) else None)
        panel_key = KernelKey(backend, grouped_q8_key.layer, grouped_q8_key.quant, 'dense_panel_i8_wmma_prefill_f32_f32')
        self._dense_panel_gemm = (resolve(backend=backend, layer=panel_key.layer, quant=panel_key.quant,
                                          variant=panel_key.variant)
                                  if self._head_grouped_i8 and is_registered(panel_key) else None)
        self._dense_panels = {}
        head_panel_key = KernelKey(backend, head_key.layer, head_key.quant, 'head_panel_i8_wmma_prefill_f32_f32')
        self._head_panel_gemm = (resolve(backend=backend, layer=head_key.layer, quant=head_key.quant,
                                         variant=head_panel_key.variant)
                                 if self._head_grouped_i8 and is_registered(head_panel_key) else None)
        self._head_panels = {}
        self._max_selected = max(max_heads, cfg.top_k) * HY4_PREFILL_ROWS
        selected_bytes = 8 * self._max_selected if self._selected else 0
        if self._pair_rows is not None:
            selected_bytes = max(selected_bytes, 12 * cfg.top_k * HY4_PREFILL_ROWS)
        self._index_bytes = selected_bytes
        route_weight_bytes = 4 * self._max_selected if self._routed_sum is not None else 0
        input_count *= HY4_PREFILL_ROWS
        output_count *= HY4_PREFILL_ROWS
        scratch_bytes = (_align(4 * input_count) + _align(4 * output_count) + _align(selected_bytes)
                         + _align(route_weight_bytes))
        required = self.resident_bytes + scratch_bytes
        free, _ = self.runtime.mem_get_info()
        if required > free:
            raise MemoryError(f"Hy4 GPU weights and linear scratch need {required} bytes, HIP reports {free} free")
        mul_key = KernelKey(backend, "elementwise", "fp32", "mul")
        self._attn_mul = None
        self._attn_factor_count = 0
        factor_count = HY4_PREFILL_ROWS * max_heads * cfg.value
        factor_bytes = _align(4 * factor_count)
        if self._head_fourrows is not None and required + factor_bytes <= free and is_registered(mul_key):
            self._attn_mul = resolve(backend=backend, layer=mul_key.layer, quant=mul_key.quant,
                                     variant=mul_key.variant)
            self._attn_factor_count = factor_count
            scratch_bytes += factor_bytes
        self._max_input, self._max_output = input_count, output_count
        # Pin the selected backend's library once, before allocating weights.
        with hip_target_arch_environment(hip_target_arch_for_backend(backend)):
            from hipengine.kernels.hip_gfx1100.linear.dense_gemv import build_dense_gemv
            from hipengine.kernels.hip_gfx1100.quant.gguf_k_gemv import build_gguf_k_gemv
            from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_gemv import build_gguf_q4_k_gemv

            builders = {Q.Q8_0: build_gguf_k_gemv, Q.Q4_K: build_gguf_q4_k_gemv, Q.BF16: build_dense_gemv,
                        INT4_G128.name: _build_g128_library}
            self._libraries = {qtype: builders[qtype]() for qtype in self._launch}
            if self._attn_mul is not None:
                from hipengine.kernels.hip_gfx1100.speculative.mtp_nextn import build_mtp_nextn

                self._attn_mul_library = build_mtp_nextn()
            if self._routed_sum is not None:
                from hipengine.kernels.hip_gfx1151.hy4_routed_sum import build_hy4_routed_sum

                self._routed_sum_library = build_hy4_routed_sum()
            if self._expert_grouped_i8 is not None or self._head_grouped_i8 is not None:
                from hipengine.kernels.hip_gfx1151.hy4_expert_i8 import build_hy4_expert_i8

                self._expert_i8_library = build_hy4_expert_i8()
            if self._expert_super is not None:
                from hipengine.kernels.hip_gfx1151.hy4_expert_super import build_hy4_expert_super

                self._expert_super_library = build_hy4_expert_super()
        try:
            with ExitStack() as files:
                fd_by_path = {}
                arenas: dict[int, DeviceMemoryArena] = {}
                for name, (path, tensor) in model.weights.items():
                    if name == ENGRAM_TABLE:
                        continue
                    if getattr(tensor, "chunks", None) is not None:
                        self._load_converted(name, path, tensor, owner_index, arenas, capacities)
                        continue
                    if path not in fd_by_path:
                        fd_by_path[path] = os.open(path, os.O_RDONLY)
                        files.callback(os.close, fd_by_path[path])
                    fd = fd_by_path[path]
                    qtype = Q(tensor.ggml_type)
                    if name == "token_embd.weight":
                        # Token embeddings need only one row per position.
                        self._embedding = path, tensor
                        continue
                    if name not in owner_index:
                        data = os.pread(fd, tensor.nbytes, tensor.data_offset)
                        if len(data) != tensor.nbytes:
                            raise EOFError(f"short Hy4 tensor read for {name}")
                        raw = np.frombuffer(data, dtype=numpy_storage_dtype(qtype)).reshape(tensor.byte_shape)
                        self._host[name] = dequantize_gguf_data(raw, qtype)
                        continue
                    idx = owner_index[name]
                    arena = arenas.get(idx)
                    if arena is None:
                        arena = arenas[idx] = self._arena(capacities[idx])
                    buffer = arena.allocate(tensor.nbytes)
                    self._device[name] = (buffer.ptr, tensor.shape, qtype, tensor.nbytes)
                    for off in range(0, tensor.nbytes, _COPY_BYTES):
                        size = min(_COPY_BYTES, tensor.nbytes - off)
                        data = os.pread(fd, size, tensor.data_offset + off)
                        if len(data) != size:
                            raise EOFError(f"short Hy4 tensor read for {name} at byte {off}")
                        address = np.frombuffer(data, dtype=np.uint8).ctypes.data
                        self.runtime.memcpy(buffer.ptr + off, address, size, MemcpyKind.HOST_TO_DEVICE)
            self._io = self._arena(scratch_bytes)
            self._input = self._io.allocate(4 * input_count).ptr
            self._output = self._io.allocate(4 * output_count).ptr
            if selected_bytes:
                self._indices = self._io.allocate(selected_bytes).ptr
            if route_weight_bytes:
                self._route_weights = self._io.allocate(route_weight_bytes).ptr
            if self._attn_factor_count:
                self._attn_factor = self._io.allocate(4 * self._attn_factor_count).ptr
            path, tensor = self._embedding
            if getattr(tensor, "row", None) is None:
                self._embedding_fd = os.open(path, os.O_RDONLY)
                self._owned.callback(os.close, self._embedding_fd)
            if self._dense_panel_gemm is not None:
                self._prepare_weight_panels(per_head=False)
            if self._head_panel_gemm is not None:
                self._prepare_weight_panels(per_head=True)
        except BaseException:
            self.close()
            raise

    def _load_converted(self, name, path, tensor, owner_index, arenas, capacities):
        """Load a tensor whose bytes are produced in order by its checkpoint."""
        if name == "token_embd.weight":
            self._embedding = path, tensor
            return
        if name not in owner_index:
            if tensor.codec is not Q.F32:
                raise ValueError(f"Hy4 host operand {name} must be FP32")
            self._host[name] = tensor.payload().view("<f4").reshape(tensor.shape)
            return
        idx = owner_index[name]
        if idx not in arenas:
            arenas[idx] = self._arena(capacities[idx])
        buffer = arenas[idx].allocate(tensor.nbytes)
        self._device[name] = (buffer.ptr, tensor.shape, tensor.codec, tensor.nbytes)
        self.upload_chunks(tensor, buffer.ptr)

    def upload_chunks(self, tensor, ptr):
        done = 0
        for chunk in tensor.chunks():
            if done + chunk.nbytes > tensor.nbytes:
                raise ValueError(f"{tensor.name}: converted payload exceeds {tensor.nbytes} bytes")
            self.runtime.memcpy(ptr + done, chunk.ctypes.data, chunk.nbytes, MemcpyKind.HOST_TO_DEVICE)
            done += chunk.nbytes
        if done != tensor.nbytes:
            raise EOFError(f"{tensor.name}: converted payload has {done} of {tensor.nbytes} bytes")

    def upload_embedding(self, ptr):
        """Copy the whole token table to the device."""
        _, tensor = self._embedding
        if getattr(tensor, "chunks", None) is not None:
            self.upload_chunks(tensor, ptr)
            return
        for offset in range(0, tensor.nbytes, _COPY_BYTES):
            size = min(_COPY_BYTES, tensor.nbytes - offset)
            data = os.pread(self._embedding_fd, size, tensor.data_offset + offset)
            if len(data) != size:
                raise EOFError("short Hy4 token embedding read")
            self.runtime.memcpy(ptr + offset, np.frombuffer(data, dtype=np.uint8).ctypes.data, size,
                                MemcpyKind.HOST_TO_DEVICE)

    @property
    def embedding_codec(self):
        return _codec(self._embedding[1])

    @property
    def expert_codecs(self):
        return {codec for name, (_, _, codec, _) in self._device.items() if name.endswith("_exps.weight")}

    def _prepare_weight_panels(self, *, per_head):
        """Create optional prefill copies; raw pointers remain valid for every fallback."""
        from hipengine.kernels.hip_gfx1151.hy4_expert_i8 import hy4_pack_dense_panel

        refs = []
        cache = self._head_panels if per_head else self._dense_panels
        for name, (ptr, shape, qt, size) in self._device.items():
            if qt != Q.Q8_0 or len(shape) != (3 if per_head else 2):
                continue
            n, k = shape[-2:]
            if n % 16 or k % 64 or k // 32 > 65535:
                continue
            if per_head:
                if not name.endswith(('.attn_k_b.weight', '.attn_v_b.weight')):
                    continue
                n *= shape[0]  # Flatten complete panels; each head starts on a panel boundary.
            elif n < 1024:
                continue
            refs.append((ptr, (n, k), size))
        capacities, placement = _placement([size for _, _, size in refs])
        # Do not spend the last free bytes on a redundant weight layout. KV,
        # embeddings and the request arena are allocated after weight preparation.
        if not refs or self.runtime.mem_get_info()[0] < sum(capacities) + (8 << 30):
            return
        with ExitStack() as owners:
            arenas = []
            try:
                for size in capacities:
                    arena = DeviceMemoryArena.create(size, runtime=self.runtime)
                    owners.callback(arena.close)
                    arenas.append(arena)
            except HipError as exc:
                if exc.code == 2:  # hipErrorOutOfMemory; no kernels have been launched
                    return
                raise
            panels = {}
            for (ptr, (n, k), size), owner in zip(refs, placement, strict=True):
                packed = arenas[owner].allocate(size)
                hy4_pack_dense_panel(ptr, packed.ptr, n, k, library=self._expert_i8_library, runtime=self.runtime)
                panels[ptr] = packed.ptr
            self.runtime.stream_synchronize(0)
            self._owned.callback(owners.pop_all().close)
            self.resident_bytes += sum(capacities)
            cache.update(panels)

    def _arena(self, size: int) -> DeviceMemoryArena:
        arena = DeviceMemoryArena.create(size, runtime=self.runtime)
        self._owned.callback(arena.close)
        return arena

    def host(self, name):
        return self._host[name]

    def optional_host(self, name, default):
        return self._host.get(name, default)

    def embedding(self, token: int) -> np.ndarray:
        if self._closed:
            raise RuntimeError("Hy4 weights are closed")
        path, tensor = self._embedding
        if getattr(tensor, "row", None) is not None:
            return tensor.row(token)
        size = tensor.nbytes // tensor.shape[0]
        data = os.pread(self._embedding_fd, size, tensor.data_offset + token * size)
        if len(data) != size:
            raise EOFError(f"{path}: short Hy4 token embedding read for ID {token}")
        return dequantize_gguf_data(np.frombuffer(data, dtype=numpy_storage_dtype(tensor.ggml_type)), tensor.ggml_type)

    def _dense_launch(self, qtype, rows, k, n):
        # Both raw Q8_0 leaves consume eight aligned output columns at a time.
        if 1 <= rows <= HY4_PREFILL_ROWS and k % 32 == 0 and n % 8 == 0:
            tile = self._dense_tiles.get((qtype, rows > 1))
            if tile is not None:
                if (qtype == Q.Q8_0 and rows >= _DENSE_IU8_MIN_ROWS
                        and self._dense_iu8 is not None and n >= _DENSE_IU8_MIN_N):
                    # Three-plane int8 WMMA prefill (weights exact, fp32
                    # activation split with a bounded residual plane);
                    # measured 2.0-2.6x over the checked scalar path at
                    # 256-row chunks on gfx1151.
                    return self._dense_iu8
                if qtype == Q.Q8_0 and rows > 1:
                    if (self._dense_checked is not None
                            and q8_0_coltile_checked_int32_admissible(rows, k, n)):
                        return self._dense_checked
                return tile[1]
        return self._launch[qtype]

    def dense_group(self, names: tuple[str, ...], x: np.ndarray) -> tuple[np.ndarray, ...]:
        """Share staging across independent dense projections of one activation."""
        if self._closed:
            raise RuntimeError("Hy4 weights are closed")
        mats = tuple(self._device.get(name) for name in names)
        if len(mats) > 1 and all(mat is not None and len(mat[1]) == 2 for mat in mats):
            x = np.ascontiguousarray(x, dtype=np.float32)
            k = mats[0][1][1]
            if (x.ndim in (1, 2) and x.size and x.shape[-1] == k
                    and all(shape[1] == k and shape[0] % 8 == 0 for _, shape, _, _ in mats)):
                rows = x.size // k
                size = rows * sum(shape[0] for _, shape, _, _ in mats)
                if x.size <= self._max_input and size <= self._max_output:
                    output = np.empty(size, dtype=np.float32)
                    rt = self.runtime
                    rt.memcpy(self._input, x.ctypes.data, x.nbytes, MemcpyKind.HOST_TO_DEVICE)
                    offset = 0
                    results = []
                    for ptr, (n, _), qtype, _ in mats:
                        self._dense_launch(qtype, rows, k, n)(
                            self._input, ptr, self._output + offset * output.itemsize, rows, k, n,
                            runtime=rt, library=self._libraries[qtype],
                        )
                        end = offset + rows * n
                        results.append(output[offset:end].reshape(*x.shape[:-1], n))
                        offset = end
                    rt.memcpy(output.ctypes.data, self._output, output.nbytes, MemcpyKind.DEVICE_TO_HOST)
                    return tuple(results)
        return tuple(self.linear(name, x) for name in names)

    def project_heads(self, name: str, x: np.ndarray) -> np.ndarray:
        """Project each head with its own matrix, preserving token-major order."""
        if self._closed:
            raise RuntimeError("Hy4 weights are closed")
        tokens, heads, k = x.shape
        device = self._device.get(name)
        if self._head_pairs is not None and device is not None:
            ptr, shape, qtype, _ = device
            if len(shape) == 3:
                n = shape[1]
                if (qtype == Q.Q8_0 and shape == (heads, n, k) and 1 <= tokens <= HY4_PREFILL_ROWS
                        and 0 < heads <= 65535 and k > 0 and k % 32 == 0 and 0 < n and n % 8 == 0
                        and x.size <= self._max_input and tokens * heads * n <= self._max_output):
                    x = np.ascontiguousarray(x, dtype=np.float32)
                    out = np.empty((tokens, heads, n), dtype=np.float32)
                    rt = self.runtime
                    rt.memcpy(self._input, x.ctypes.data, x.nbytes, MemcpyKind.HOST_TO_DEVICE)
                    launch = (self._head_fourrows or self._head_pairs) if tokens % 4 == 0 else self._head_pairs
                    launch(self._input, ptr, self._output, tokens, heads, k, n,
                           runtime=rt, library=self._libraries[qtype])
                    rt.memcpy(out.ctypes.data, self._output, out.nbytes, MemcpyKind.DEVICE_TO_HOST)
                    return out
        ids = np.broadcast_to(np.arange(heads), (tokens, heads))
        return self.linear(name, x, ids)

    def _attention_output_launch(self, rows, k, n):
        if self._attn_output_rows8 is not None and (rows, k, n) in ((32, 8192, 3072), (32, 16384, 3072)):
            return self._attn_output_rows8
        return self._dense_launch(Q.Q8_0, rows, k, n)

    def prefill_attention_output(self, value_name, output_name, x, gate):
        """Keep projected Q8_0 values on device for complete four-token tiles."""
        if self._closed:
            raise RuntimeError("Hy4 weights are closed")
        tokens, heads, rank = x.shape
        if (self._attn_mul is not None and self._head_fourrows is not None
                and 4 <= tokens <= HY4_PREFILL_ROWS and tokens % 4 == 0 and gate.dtype == np.float32):
            value = self._device.get(value_name)
            output = self._device.get(output_name)
            if value is not None and output is not None and len(value[1]) == 3 and len(output[1]) == 2:
                value_ptr, shape, codec, _ = value
                out_ptr, (n, k), out_codec, _ = output
                width = shape[1]
                items = tokens * k
                if (codec == out_codec == Q.Q8_0 and shape == (heads, width, rank) and gate.shape == (tokens, k)
                        and k == heads * width and 0 < heads <= 65535 and rank >= 32 and rank % 32 == 0
                        and width >= 8 and width % 8 == 0 and k % 32 == 0 and n >= 8 and n % 8 == 0
                        and max(x.size, items) <= self._max_input
                        and max(items, tokens * n) <= self._max_output and items <= self._attn_factor_count):
                    rt = self.runtime
                    opts = dict(runtime=rt, library=self._libraries[Q.Q8_0])
                    x = np.ascontiguousarray(x, dtype=np.float32)
                    # Keep the existing host sigmoid and FP32 multiplication order.
                    factor = np.ascontiguousarray(sigmoid(gate))
                    out = np.empty((tokens, n), dtype=np.float32)
                    rt.memcpy(self._input, x.ctypes.data, x.nbytes, MemcpyKind.HOST_TO_DEVICE)
                    rt.memcpy(self._attn_factor, factor.ctypes.data, factor.nbytes, MemcpyKind.HOST_TO_DEVICE)
                    self._head_fourrows(self._input, value_ptr, self._output, tokens, heads, rank, width, **opts)
                    self._attn_mul(self._output, self._attn_factor, self._input, items,
                                   runtime=rt, library=self._attn_mul_library)
                    self._attention_output_launch(tokens, k, n)(self._input, out_ptr, self._output, tokens, k, n, **opts)
                    rt.memcpy(out.ctypes.data, self._output, out.nbytes, MemcpyKind.DEVICE_TO_HOST)
                    return out
        values = self.project_heads(value_name, x).reshape(tokens, -1)
        return self.linear(output_name, values * sigmoid(gate))

    def _selected_geometry(self, name, shape, x, ids):
        n, k = shape[-2:]
        if (len(shape) != 3 or ids.ndim not in (1, 2) or not ids.size
                or ids.dtype.kind not in 'iu' or ids.min() < 0 or ids.max() >= shape[0]):
            raise ValueError(f"Hy4 linear {name} has invalid slice indices")
        if x.shape not in ((*ids.shape[:-1], k), (*ids.shape, k)):
            raise ValueError(f"Hy4 linear {name} has incompatible activation shape {x.shape}")
        return ids.size, x.size // k

    def _selected_launch(self, qtype, n):
        tile = self._selected_tiles.get(qtype) if n % 8 == 0 else None
        return tile or self._selected[qtype]

    def _stage_expert_routes(self, qtype, n, ids):
        """Upload a route map and return its compatible projection launch."""
        pair_rows = self._pair_rows
        if (pair_rows is not None and qtype == Q.Q4_K and ids.ndim == 2 and ids.shape[0] > 1
                and ids.size <= np.iinfo(np.int32).max and ids.max() <= np.iinfo(np.int32).max):
            pairs = _expert_pair_map(ids)
            if len(pairs) < ids.size and pairs.nbytes <= self._index_bytes and len(pairs) <= 65535:
                self.runtime.memcpy(self._indices, pairs.ctypes.data, pairs.nbytes, MemcpyKind.HOST_TO_DEVICE)
                return pair_rows, {"pair_count": len(pairs)}
        selected = np.ascontiguousarray(ids, dtype=np.int64)
        self.runtime.memcpy(self._indices, selected.ctypes.data, selected.nbytes, MemcpyKind.HOST_TO_DEVICE)
        return self._selected_launch(qtype, n), {}

    def _decode_expert_launch(self, qtype, n, ids, parent):
        if ids.ndim == 1 and qtype == Q.Q4_K and n % 8 == 0 and self._decode_wavecol is not None:
            return self._decode_wavecol
        return parent

    def selected_pair(self, first, second, x, indices):
        """Project two expert tensors using the same staged activations and routes."""
        gate, up, _ = self._selected_pair(first, second, x, indices)
        return gate, up

    def _selected_pair(self, first, second, x, indices, *, decode=False):
        if self._closed:
            raise RuntimeError("Hy4 weights are closed")
        a, b = self._device.get(first), self._device.get(second)
        if a is not None and b is not None and a[1:3] == b[1:3]:
            ptr_a, shape, qtype, _ = a
            n, k = shape[-2:]
            if qtype in self._selected:
                x = np.ascontiguousarray(x, dtype=np.float32)
                ids = np.asarray(indices)
                count, x_rows = self._selected_geometry(first, shape, x, ids)
                if x.size <= self._max_input and count <= self._max_selected and 2 * count * n <= self._max_output:
                    result = np.empty((2, *ids.shape, n), dtype=np.float32)
                    self.runtime.memcpy(self._input, x.ctypes.data, x.nbytes, MemcpyKind.HOST_TO_DEVICE)
                    launch, opts = self._stage_expert_routes(qtype, n, ids)
                    if decode and not opts:
                        launch = self._decode_expert_launch(qtype, n, ids, launch)
                    kw = {"runtime": self.runtime, "library": self._libraries[qtype], **opts}
                    for i, ptr in enumerate((ptr_a, b[0])):
                        launch(self._input, self._indices, ptr, self._output + i * count * n * 4,
                               x_rows, count, shape[0], k, n, **kw)
                    self.runtime.memcpy(result.ctypes.data, self._output, result.nbytes, MemcpyKind.DEVICE_TO_HOST)
                    return result[0], result[1], ids.ndim == 1 and not opts
        return self.linear(first, x, indices), self.linear(second, x, indices), False

    def decode_routed_experts(self, gate, up, down, final, x, ids, weights, limit):
        """Keep the raw decode indices live only across this one expert chain."""
        g, u, staged = self._selected_pair(gate, up, x, ids, decode=True)
        g = np.minimum(g, limit)
        u = np.clip(u, -limit, limit)
        activation = g * sigmoid(g) * u
        # No device work between the pair and tail can overwrite the index scratch.
        # The fallback pair never grants reuse, even if it uploaded indices.
        down_ref = self._device.get(down)
        reuse = staged and down_ref is not None and self._device[gate][2] == down_ref[2]
        return self._routed_tail(down, final, activation, ids, weights, reuse_routes=reuse, decode=True)

    def routed_tail(self, down, up, x, indices, weights):
        """Project experts, reduce their outputs in route order, and project up."""
        return self._routed_tail(down, up, x, indices, weights)

    def _routed_tail(self, down, up, x, indices, weights, *, reuse_routes=False, decode=False):
        if self._closed:
            raise RuntimeError("Hy4 weights are closed")
        a, b = self._device.get(down), self._device.get(up)
        if self._routed_sum is not None and a is not None and b is not None and a[2] in self._selected:
            ptr_a, shape, qtype_a, _ = a
            ptr_b, shape_b, qtype_b, _ = b
            n, k = shape[-2:]
            if n > 1 and len(shape_b) == 2 and shape_b[1] == n:
                x = np.ascontiguousarray(x, dtype=np.float32)
                ids = np.asarray(indices)
                count, x_rows = self._selected_geometry(down, shape, x, ids)
                routes = ids.shape[-1]
                tokens = count // routes
                m = shape_b[0]
                route_weights = np.asarray(weights)
                if (route_weights.shape == ids.shape and route_weights.dtype == np.float32
                        and count <= self._max_selected
                        and max(x.size, tokens * n) <= self._max_input
                        and max(count * n, tokens * m) <= self._max_output):
                    route_weights = np.ascontiguousarray(route_weights)
                    result = np.empty((*ids.shape[:-1], m), dtype=np.float32)
                    rt = self.runtime
                    rt.memcpy(self._input, x.ctypes.data, x.nbytes, MemcpyKind.HOST_TO_DEVICE)
                    if reuse_routes:
                        down_launch, opts = self._selected_launch(qtype_a, n), {}
                    else:
                        down_launch, opts = self._stage_expert_routes(qtype_a, n, ids)
                    if decode and not opts:
                        down_launch = self._decode_expert_launch(qtype_a, n, ids, down_launch)
                    rt.memcpy(self._route_weights, route_weights.ctypes.data, route_weights.nbytes,
                              MemcpyKind.HOST_TO_DEVICE)
                    down_launch(self._input, self._indices, ptr_a, self._output,
                                x_rows, count, shape[0], k, n, runtime=rt, library=self._libraries[qtype_a], **opts)
                    self._routed_sum(self._output, self._route_weights, self._input, tokens, routes, n,
                                     runtime=rt, library=self._routed_sum_library)
                    self._dense_launch(qtype_b, tokens, n, m)(self._input, ptr_b, self._output, tokens, n, m,
                                                               runtime=rt, library=self._libraries[qtype_b])
                    rt.memcpy(result.ctypes.data, self._output, result.nbytes, MemcpyKind.DEVICE_TO_HOST)
                    return result
        y = self.linear(down, x, indices)
        return self.linear(up, np.sum(y * weights[..., None], axis=-2))

    def _project_router_tiles(self, matrix: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Split independent expert outputs without changing their reductions."""
        pool = self._router_pool
        if pool is None:
            pool = self._router_pool = self._owned.enter_context(
                ThreadPoolExecutor(max_workers=4, thread_name_prefix='hy4-router'))
        edges = [i * matrix.shape[0] // 4 for i in range(5)]
        out = np.empty((len(x), matrix.shape[0]), dtype=np.float32)
        tiles = [(lo, hi, pool.submit(np.einsum, "ij,...j->...i", matrix[lo:hi], x))
                 for lo, hi in zip(edges, edges[1:])]
        for lo, hi, tile in tiles:
            out[:, lo:hi] = tile.result()
        return out

    def linear(self, name: str, x: np.ndarray, indices=None) -> np.ndarray:
        """Multiply dense rows or selected slices in token-major order."""
        if self._closed:
            raise RuntimeError("Hy4 weights are closed")
        if name in self._host:
            mat = self._host[name]
            if indices is not None:
                ids = np.asarray(indices)
                if x.ndim == ids.ndim:
                    x = x[..., None, :]
                return np.einsum("...ijk,...ik->...ij", mat[ids], x)
            if (name.endswith('.ffn_gate_inp.weight') and self._threaded_router
                    and x.ndim == 2 and len(x) > 1 and mat.ndim == 2 and len(mat) >= 4
                    and mat.dtype == x.dtype == np.float32):
                return self._project_router_tiles(mat, x)
            return np.einsum("ij,...j->...i", mat, x)
        ptr, shape, qtype, size = self._device[name]
        n, k = shape[-2:]
        x = np.ascontiguousarray(x, dtype=np.float32)
        if indices is None:
            if len(shape) != 2:
                raise ValueError(f"Hy4 linear {name} needs selected slice indices")
            if x.ndim not in (1, 2) or x.shape[-1] != k or not x.size:
                raise ValueError(f"Hy4 linear {name} has incompatible activation shape {x.shape}")
            out_shape = (*x.shape[:-1], n)
            count = x.size // k
            x_rows = count
        else:
            ids = np.asarray(indices)
            count, x_rows = self._selected_geometry(name, shape, x, ids)
            out_shape = (*ids.shape, n)
        if x.size > self._max_input or count * n > self._max_output:
            raise ValueError(f"Hy4 linear {name} exceeds the planned input or output scratch")
        result = np.empty(out_shape, dtype=np.float32)
        self.runtime.memcpy(self._input, x.ctypes.data, x.nbytes, MemcpyKind.HOST_TO_DEVICE)
        kw = {"runtime": self.runtime, "library": self._libraries[qtype]}
        if indices is None:
            self._dense_launch(qtype, count, k, n)(self._input, ptr, self._output, count, k, n, **kw)
        elif count <= self._max_selected and qtype in self._selected:
            selected = np.ascontiguousarray(ids, dtype=np.int64)
            self.runtime.memcpy(self._indices, selected.ctypes.data, selected.nbytes, MemcpyKind.HOST_TO_DEVICE)
            self._selected_launch(qtype, n)(self._input, self._indices, ptr, self._output,
                                             x_rows, count, shape[0], k, n, **kw)
        else:
            launch = self._launch[qtype]
            stride = size // shape[0]
            lanes = count // x_rows
            for row, idx in enumerate(ids.flat):
                x_ptr = self._input + (row // lanes) * k * 4
                launch(x_ptr, ptr + int(idx) * stride, self._output + row * n * 4, 1, k, n, **kw)
        self.runtime.memcpy(result.ctypes.data, self._output, result.nbytes, MemcpyKind.DEVICE_TO_HOST)
        return result

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            for held in (self.head_screen, self.head_sketch):
                if held is not None:
                    held.close()
            self._owned.close()

    def screen_head(self, backend):
        """Find likely tokens with a sketch of the output head, where there are kernels for it."""
        ptr, (vocabulary, features), codec, _ = self._device["output.weight"]
        sketch = sketch_of(self, ptr, quant=_LINEAR_KEYS[codec][1], features=features, vocabulary=vocabulary,
                           backend=backend, runtime=self.runtime)
        if sketch is not None:
            self.head_screen = ScreenedHead(sketch, SCREENED_HEAD_ROWS, inputs="f32")
