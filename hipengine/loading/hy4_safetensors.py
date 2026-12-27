"""Hy4.1 Flash compressed-tensors checkpoint, presented as the Hy4 weight map.

The runtime consumes the tensor names and shapes of ``Hy4Config.expected_shapes``.
This module maps the published safetensors onto them:

* routed experts keep their INT4 group-128 codes and BF16 scales;
* the token embedding and output projection keep BF16;
* FP8 (E4M3 with 128x128 BF16 block scales) and BF16 projections become Q8_0,
  the storage every tuned dense kernel reads;
* small operands become FP32;
* the per-layer Engram tables stay on disk;
* the DFly drafter's layers load under ``dfly.*`` names with the same rules;
* the vision tower is validated here and read when the first image arrives.
"""
from __future__ import annotations

import ctypes
import mmap
import os
import re
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from types import MappingProxyType
from typing import Any

import numpy as np

from hipengine.loading.hy4_engram import ENGRAM_TABLE, EngramLayout
from hipengine.loading.hy4_gguf import Hy4Config, Hy4ModelMap
from hipengine.loading.hy4_vision import Hy4Vision, stored_name, vision_config
from hipengine.loading.safetensors import (
    MissingTensorError, WeightIndex, _parse_safetensors_header_and_data_start,
)
from hipengine.quant.gguf import GGMLQuantizationType as Q, bf16_to_float32
from hipengine.quant.int4_g128 import INT4_G128, dequantize_expert, expert_bytes, pack_expert
from hipengine.quant.mxfp import E4M3_MAX, E4M3_VALUES

ARCHITECTURE = "HYV4FlashForConditionalGeneration"
_BLOCK = 128
_WORKERS = min(8, os.cpu_count() or 1)
_LIBC = ctypes.CDLL(None, use_errno=True)
_LIBC.syscall.restype = ctypes.c_long
_PIDFD_OPEN, _PROCESS_MADVISE, _IOV_MAX = 434, 440, 1024  # The same numbers on every architecture; spans in one call.


class Hy4CheckpointError(ValueError):
    """The checkpoint declares a layout this loader does not implement."""


@dataclass(frozen=True)
class Slot:
    """Byte range of one tensor in a shard."""

    path: Path
    offset: int
    dtype: str
    shape: tuple[int, ...]
    nbytes: int


class ShardFiles:
    """Shared read-only descriptors; every read is a positional ``pread``."""

    def __init__(self):
        self._fds: dict[Path, int] = {}
        self._lock = Lock()

    def read(self, slot: Slot, start: int = 0, size: int | None = None) -> np.ndarray:
        size = slot.nbytes - start if size is None else size
        if start < 0 or size < 0 or start + size > slot.nbytes:
            raise ValueError("read outside a safetensors payload")
        with self._lock:
            fd = self._fds.get(slot.path)
            if fd is None:
                fd = self._fds[slot.path] = os.open(slot.path, os.O_RDONLY)
        out = np.empty(size, dtype=np.uint8)
        view, done = memoryview(out), 0
        while done < size:
            got = os.preadv(fd, [view[done:]], slot.offset + start + done)
            if not got:
                raise EOFError(f"{slot.path}: short read at byte {slot.offset + start + done}")
            done += got
        return out

    def close(self) -> None:
        with self._lock:
            fds, self._fds = self._fds, {}
        for fd in fds.values():
            os.close(fd)


@dataclass(frozen=True)
class Hy4Tensor:
    """One runtime tensor. ``codec`` is a GGML type or a registered quant name."""

    name: str
    shape: tuple[int, ...]
    codec: Any
    nbytes: int
    chunks: Callable[[], Iterator[np.ndarray]] = field(repr=False, compare=False)
    row: Callable[[int], np.ndarray] | None = field(default=None, repr=False, compare=False)  # One FP32 row.

    def payload(self) -> np.ndarray:
        return np.concatenate([np.asarray(c).view(np.uint8).reshape(-1) for c in self.chunks()])


def quantize_q8_0(x: np.ndarray) -> np.ndarray:
    """ggml's Q8_0: ``[d fp16][32 int8]`` blocks along the last axis."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.shape[-1] % 32:
        raise ValueError("Q8_0 rows must be a multiple of 32")
    blocks = x.reshape(-1, 32)
    d = np.abs(blocks).max(axis=1) / np.float32(127)
    inv = np.divide(np.float32(1), d, out=np.zeros_like(d), where=d > 0)
    out = np.empty((len(blocks), 34), dtype=np.uint8)
    out[:, :2] = d.astype("<f2")[:, None].view(np.uint8)
    out[:, 2:] = np.rint(blocks * inv[:, None]).astype(np.int8).view(np.uint8)
    return out.reshape(*x.shape[:-1], x.shape[-1] // 32 * 34)


def e4m3_round_trip(x: np.ndarray) -> np.ndarray:
    """Dynamic per-vector E4M3 round trip that the Engram lookups were trained with."""
    x = np.asarray(x, dtype=np.float32)
    peak = np.maximum(np.abs(x).max(axis=-1, keepdims=True), np.float32(1e-12))
    scale = peak / np.float32(E4M3_MAX)
    v = np.clip(x / scale, -E4M3_MAX, E4M3_MAX).astype(np.float32, copy=False)
    bits = v.view(np.uint32)
    # Keep three mantissa bits, ties to even; below 2**-6 the grid is uniform.
    normal = ((bits + np.uint32(0x7FFFF) + ((bits >> np.uint32(20)) & np.uint32(1)))
              & np.uint32(0xFFF00000)).view(np.float32)
    small = np.rint(v * np.float32(512)) / np.float32(512)
    return np.where(np.abs(v) < np.float32(2.0 ** -6), small, normal) * scale


def config_from_hf(config: Mapping[str, Any], token_map: np.ndarray) -> Hy4Config:
    """Translate the published ``config.json`` into the runtime geometry."""
    c = config.get("text_config", config)

    def get(key):
        try:
            return c[key]
        except KeyError:
            raise Hy4CheckpointError(f"config.json is missing text_config.{key}") from None

    kinds = [str(k) for k in get("layer_types")]
    n = int(get("num_hidden_layers"))
    if len(kinds) != n or set(kinds) - {"deepseek_sparse_attention", "indexed_attention", "sliding_attention"}:
        raise Hy4CheckpointError("unsupported Hy4 layer_types")
    sliding = tuple(k == "sliding_attention" for k in kinds)
    rope = get("rope_parameters")
    sparse_rope = rope.get("deepseek_sparse_attention") or rope.get("indexed_attention")
    if sparse_rope is None or any(r["rope_type"] != "default" for r in (sparse_rope, rope["sliding_attention"])):
        raise Hy4CheckpointError("Hy4 needs default RoPE for both attention kinds")
    mlps = list(get("mlp_layer_types"))
    dense = int(get("first_k_dense_replace"))
    fixed = {
        "attention_bias": False, "gated_mla": True, "learnable_sink": True, "norm_topk_prob": True,
        "n_group": 1, "topk_group": 1, "sandwich_norm": True, "enable_ihc": True, "hidden_act": "silu",
        "swa_qk_nope_head_dim": get("qk_nope_head_dim"), "swa_qk_rope_head_dim": get("qk_rope_head_dim"),
        "swa_v_head_dim": get("v_head_dim"), "tie_word_embeddings": False,
    }
    wrong = [k for k, v in fixed.items() if c.get(k, v) != v]
    if wrong or mlps != ["dense"] * dense + ["sparse"] * (n - dense):
        raise Hy4CheckpointError(f"unsupported Hy4 configuration: {', '.join(wrong) or 'mlp_layer_types'}")
    limit = float(get("swiglu_limit"))
    if limit <= 0:
        raise Hy4CheckpointError("Hy4 routed experts need a positive swiglu_limit")
    base_heads, swa_heads = int(get("num_attention_heads")), int(get("swa_num_attention_heads"))
    return Hy4Config(
        layers=n, hidden=int(get("hidden_size")), vocab=int(get("vocab_size")),
        context=int(get("max_position_embeddings")), hc=int(get("hc_mult")), eps=float(get("rms_norm_eps")),
        hc_eps=float(get("hc_eps")), hc_magnitude=float(get("hc_magnitude")), q_rank=int(get("q_lora_rank")),
        kv_rank=int(get("kv_lora_rank")), qk=int(get("qk_nope_head_dim")) + int(get("qk_rope_head_dim")),
        value=int(get("v_head_dim")), rope=int(get("qk_rope_head_dim")), rope_base=float(sparse_rope["rope_theta"]),
        swa_rope_base=float(rope["sliding_attention"]["rope_theta"]),
        heads=tuple(swa_heads if s else base_heads for s in sliding), window=int(get("sliding_window")),
        sliding=sliding, indexed=tuple(not s for s in sliding), index_heads=int(get("index_n_heads")),
        index_key=int(get("index_head_dim")), index_top_k=int(get("index_topk")),
        pool=int(get("compressed_indexer_compress_ratio")), dense_layers=dense,
        dense_ff=int(get("intermediate_size")), shared=int(get("n_shared_experts")),
        experts=int(get("n_routed_experts")), top_k=int(get("num_experts_per_tok")),
        expert_ff=int(get("moe_intermediate_size")), latent=int(get("routed_expert_hidden_size")),
        expert_scale=float(get("routed_scaling_factor")), clamps=(limit,) * n,
        engram=engram_layout(config, token_map),
    )


def engram_layout(config: Mapping[str, Any], token_map: np.ndarray) -> EngramLayout:
    """Row addressing for the per-layer tables, stacked in layer order.

    The hash multipliers are not stored: they are drawn from NumPy's default
    generator, seeded per one-based layer ID, over the compressed vocabulary.
    """
    c = config.get("text_config", config)
    ids = [int(i) for i in c["engram_layer_ids"]]
    ngram, heads = int(c["engram_max_ngram_size"]), int(c["engram_n_head_per_ngram"])
    vocab, pad = int(c["vocab_size"]), int(c["engram_pad_id"])
    token_map = np.asarray(token_map, dtype=np.int64).reshape(-1)
    if not 0 <= pad < token_map.size <= vocab or token_map.min() < 0 or ids != sorted(set(ids)) or ids[0] < 1:
        raise Hy4CheckpointError("invalid Engram token map or layer IDs")
    # IDs past the map read as padding.
    full = np.full(vocab, token_map[pad], dtype=np.int64)
    full[: token_map.size] = token_map
    bound = max(1, np.iinfo(np.int64).max // (int(token_map.max()) + 1) // 2)
    multipliers = np.array([
        np.random.default_rng(int(c["engram_seed"]) + 10007 * i).integers(0, bound, size=ngram, dtype=np.int64) * 2 + 1
        for i in ids
    ], dtype=np.uint64)
    try:
        sizes = np.array([c["engram_layer_head_vocab_sizes"][str(i)] for i in ids], dtype=np.uint64)
    except (KeyError, ValueError) as error:
        raise Hy4CheckpointError(f"invalid Engram head vocabulary sizes: {error}") from None
    if sizes.shape != (len(ids), ngram - 1, heads) or int(c["engram_n_embed_per_ngram"]) % heads:
        raise Hy4CheckpointError("Engram head vocabulary sizes do not match the n-gram geometry")
    ends = np.cumsum(sizes.reshape(-1), dtype=np.uint64)
    offsets = (ends - sizes.reshape(-1)).reshape(sizes.shape)
    # These positions own no n-gram, though later n-grams still hash them.
    masked = {pad, *(int(config[k]) for k in ("image_token_id", "video_token_id") if config.get(k) is not None)}
    for array in (full, multipliers, sizes, offsets):
        array.setflags(write=False)
    return EngramLayout(
        tuple(i - 1 for i in ids), ngram, heads, int(c["engram_n_embed_per_ngram"]) // heads, int(ends[-1]),
        int(token_map[pad]), full, multipliers, sizes, offsets, masked_tokens=tuple(sorted(masked)),
    )


def _system_call(number, *arguments):
    """Not every Python and C library here wraps these two."""
    return _LIBC.syscall(*map(ctypes.c_long, (number, *arguments)))


def _read_ahead(addresses, size):
    """Start reading the pages of ``size`` mapped bytes at each ascending address. A hint: failure changes nothing."""
    page = mmap.PAGESIZE
    first, last = addresses // page, (addresses + size - 1) // page
    pages = np.unique(np.concatenate((first, last)))
    spans = np.empty((len(pages), 2), dtype=np.int64)  # struct iovec
    spans[:, 0], spans[:, 1] = pages * page, page
    process = _system_call(_PIDFD_OPEN, os.getpid(), 0)
    if process < 0:
        return
    try:
        for at in range(0, len(spans), _IOV_MAX):
            part = spans[at:at + _IOV_MAX]
            if _system_call(_PROCESS_MADVISE, process, part.ctypes.data, len(part), mmap.MADV_WILLNEED, 0) < 0:
                return
    finally:
        os.close(process)


class EngramShardReader:
    """Selected rows of the per-layer BF16 tables, read concurrently from disk.

    Row IDs address the tables stacked in layer order. The gather is random
    192-byte reads, so throughput comes from queue depth: the kernel is asked
    for all pages at once, then a small thread pool copies the rows from a
    memory map without the GIL. Waiting for one page fault per thread instead
    takes three times as long, with any number of threads.
    """

    def __init__(self, tables: tuple[Slot, ...], layout: EngramLayout, *, workers: int = 64):
        per_layer = [int(s.sum()) for s in layout.bucket_sizes]
        if [t.shape for t in tables] != [(rows, layout.width) for rows in per_layer]:
            raise Hy4CheckpointError("Engram tables do not match the declared bucket sizes")
        if any(t.dtype != "BF16" for t in tables):
            raise Hy4CheckpointError("Engram tables must be BF16")
        self.layout = layout
        self.row_bytes = layout.width * 2
        self._starts = np.cumsum([0, *per_layer])
        self._maps: list[np.ndarray] | None = []
        try:
            for t in tables:
                if t.offset + t.nbytes > os.stat(t.path).st_size:
                    raise Hy4CheckpointError(f"{t.path}: Engram payload is truncated")
                rows = np.memmap(t.path, dtype=f"V{self.row_bytes}", mode="r", offset=t.offset, shape=(t.shape[0],))
                rows._mmap.madvise(mmap.MADV_RANDOM)
                self._maps.append(rows.view(np.ndarray))
            self._addresses = np.array([rows.ctypes.data for rows in self._maps], dtype=np.int64)
        except BaseException:
            self.close()
            raise
        self._workers = workers
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="hy4-engram")

    def read_rows(self, ids: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
        ids = np.asarray(ids)
        if ids.dtype.kind not in "iu":
            raise TypeError("Engram row IDs must be integers")
        if ids.ndim != 2 or ids.shape[1] != self.layout.columns:
            raise ValueError(f"expected Engram IDs shaped [tokens, {self.layout.columns}]")
        if np.any(ids < 0) or np.any(ids >= self.layout.row_count):
            raise IndexError(f"Engram row out of bounds for {self.layout.row_count} rows")
        valid = np.ones(len(ids), dtype=bool) if valid is None else np.asarray(valid)
        if valid.dtype != np.bool_ or valid.shape != (len(ids),):
            raise ValueError("Engram validity must be a boolean mask of shape [tokens]")
        maps = self._maps
        if maps is None:
            raise RuntimeError("Engram row reader is closed")
        unique, inverse = np.unique(ids[valid], return_inverse=True)
        unique = unique.astype(np.int64)
        raw = np.empty((len(unique), self.row_bytes), dtype=np.uint8)
        target = raw.view(f"V{self.row_bytes}")[:, 0]
        table = np.searchsorted(self._starts, unique, side="right") - 1  # Ascending, like the rows.
        _read_ahead(self._addresses[table] + (unique - self._starts[table]) * self.row_bytes, self.row_bytes)

        def gather(lo, hi):
            while lo < hi:
                n = table[lo]
                end = lo + int(np.searchsorted(table[lo:hi], n, side="right"))
                np.take(maps[n], unique[lo:end] - self._starts[n], out=target[lo:end], mode="clip")
                lo = end

        if len(unique) <= 1:
            gather(0, len(unique))
        else:  # One token's 16 rows take 0.5 ms this way and 2 ms in sequence.
            edges = np.linspace(0, len(unique), min(self._workers, len(unique)) + 1).astype(int)
            for job in [self._pool.submit(gather, lo, hi) for lo, hi in zip(edges, edges[1:])]:
                job.result()
        output = np.zeros((*ids.shape, self.layout.width), dtype=np.float32)
        if unique.size:
            rows = e4m3_round_trip(bf16_to_float32(raw.view("<u2")))
            output[valid] = rows[inverse].reshape(-1, self.layout.columns, self.layout.width)
        return output

    def close(self) -> None:
        self._maps = None
        pool = getattr(self, "_pool", None)
        if pool is not None:
            pool.shutdown(wait=True)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _slots(index: WeightIndex) -> dict[str, Slot]:
    out = {}
    for shard in index.shards:
        header, start = _parse_safetensors_header_and_data_start(shard)
        size = shard.stat().st_size
        for name, meta in header.items():
            lo, hi = meta["data_offsets"]
            if start + hi > size:
                raise Hy4CheckpointError(f"{shard.name} is truncated: the download is incomplete")
            out[name] = Slot(shard, start + lo, meta["dtype"], tuple(meta["shape"]), hi - lo)
    return out


class _Source:
    """Typed reads over the checkpoint's tensors."""

    def __init__(self, slots: Mapping[str, Slot], files: ShardFiles):
        self.slots, self.files = slots, files

    def slot(self, name: str, shape: tuple[int, ...] | None = None) -> Slot:
        slot = self.slots.get(name)
        if slot is None:
            raise MissingTensorError(f"missing Hy4 tensor {name}")
        if shape is not None and slot.shape != tuple(shape):
            raise Hy4CheckpointError(f"{name}: expected shape {tuple(shape)}, got {slot.shape}")
        return slot

    def rows(self, name: str, lo: int = 0, hi: int | None = None) -> np.ndarray:
        """FP32 values of rows ``lo:hi``, applying FP8 block scales."""
        slot = self.slot(name)
        count = slot.shape[0] if slot.shape else 1
        hi = count if hi is None else hi
        stride = slot.nbytes // max(count, 1)
        raw = self.files.read(slot, lo * stride, (hi - lo) * stride)
        shape = (hi - lo, *slot.shape[1:])
        if slot.dtype == "BF16":
            return bf16_to_float32(raw.view("<u2")).reshape(shape)
        if slot.dtype == "F32":
            return raw.view("<f4").reshape(shape)
        if slot.dtype == "I32" and name.endswith("_packed") and len(shape) == 2:
            n, k = hi - lo, slot.shape[1] * 8
            scale = self.slot(name.removesuffix("_packed") + "_scale", (slot.shape[0], k // _BLOCK))
            width = k // _BLOCK * 2
            return dequantize_expert(np.concatenate((raw, self.files.read(scale, lo * width, n * width))), n, k)
        if slot.dtype != "F8_E4M3" or len(shape) != 2:
            raise Hy4CheckpointError(f"{name}: unsupported dtype {slot.dtype}")
        n, k = slot.shape
        scale = self.slot(name + "_scale", (-(-n // _BLOCK), -(-k // _BLOCK)))
        if scale.dtype != "BF16":
            raise Hy4CheckpointError(f"{name}_scale must be BF16")
        s = bf16_to_float32(self.files.read(scale).view("<u2")).reshape(scale.shape)
        s = np.repeat(s[np.arange(lo, hi) // _BLOCK], _BLOCK, axis=1)[:, :k]
        return E4M3_VALUES[raw].reshape(shape) * s


def _parallel(rows: int, step: int, work: Callable[[int, int], np.ndarray]) -> Iterator[np.ndarray]:
    """Yield ``work(lo, hi)`` in order with a bounded number in flight."""
    spans = [(lo, min(lo + step, rows)) for lo in range(0, rows, step)]
    if len(spans) == 1:
        yield work(*spans[0])
        return
    with ThreadPoolExecutor(max_workers=_WORKERS, thread_name_prefix="hy4-load") as pool:
        pending = []
        for span in spans:
            pending.append(pool.submit(work, *span))
            if len(pending) > _WORKERS:
                yield pending.pop(0).result()
        for job in pending:
            yield job.result()


_TOP = {"token_embd.weight": "model.embed_tokens.weight", "output.weight": "lm_head.weight",
        "output_norm.weight": "model.norm.weight", "output_hc_base.weight": "model.hc_head.hc_head_base",
        "output_hc_fn.weight": "model.hc_head.hc_head_fn", "output_hc_scale.weight": "model.hc_head.hc_head_scale"}
_LAYER = {
    "attn_gate.weight": "self_attn.linear_gate.weight", "attn_kv_a_mqa.weight": "self_attn.kv_a_proj_with_mqa.weight",
    "attn_kv_a_norm.weight": "self_attn.kv_a_layernorm.weight", "attn_norm.weight": "input_layernorm.weight",
    "attn_output.weight": "self_attn.o_proj.weight", "attn_q_a.weight": "self_attn.q_a_proj.weight",
    "attn_q_a_norm.weight": "self_attn.q_a_layernorm.weight", "attn_q_b.weight": "self_attn.q_b_proj.weight",
    "attn_sinks.weight": "self_attn.learnable_sink_param", "post_attention_norm.weight": "self_attn.post_proj_norm.weight",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    "hc_attn_fn.weight": "hc_attn_layer.hc_pre.hc_fn", "hc_attn_base.weight": "hc_attn_layer.hc_pre.hc_base",
    "hc_attn_scale.weight": "hc_attn_layer.hc_pre.hc_scale", "hc_ffn_fn.weight": "hc_mlp_layer.hc_pre.hc_fn",
    "hc_ffn_base.weight": "hc_mlp_layer.hc_pre.hc_base", "hc_ffn_scale.weight": "hc_mlp_layer.hc_pre.hc_scale",
    "indexer.attn_k.weight": "self_attn.compressed_indexer.token_key_projection.weight",
    "indexer.attn_q_b.weight": "self_attn.compressed_indexer.query_projection.weight",
    "indexer.k_norm.weight": "self_attn.compressed_indexer.token_key_norm.weight",
    "indexer.proj.weight": "self_attn.compressed_indexer.head_weight_projection.weight",
    "indexer_compressor_ape.weight": "self_attn.compressed_indexer.intra_group_ape",
    "indexer_compressor_gate.weight": "self_attn.compressed_indexer.key_gate_projection.weight",
    "indexer_compressor_norm.weight": "self_attn.compressed_indexer.key_norm.weight",
    "indexer_compressor_value.weight": "self_attn.compressed_indexer.key_value_projection.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight", "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight", "ffn_gate_inp.weight": "mlp.gate.weight",
    "exp_probs_b.bias": "mlp.gate.e_score_correction_bias",
    "ffn_routed_down.weight": "mlp.routed_expert_down_proj.weight",
    "ffn_routed_up.weight": "mlp.routed_expert_up_proj.weight",
    "ffn_gate_shexp.weight": "mlp.shared_experts.gate_proj.weight",
    "ffn_up_shexp.weight": "mlp.shared_experts.up_proj.weight",
    "ffn_down_shexp.weight": "mlp.shared_experts.down_proj.weight",
    "engram_pre_gamma.weight": "engram_layer.unified_pre_gamma",
}
# Matrix operands the device reads as FP32 constants.
_FP32 = re.compile(r"(\.hc_(attn|ffn)_fn|output_hc_fn|\.indexer\.proj|\.indexer_compressor_\w+|\.ffn_gate_inp"
                   r"|\.engram_(gate|hc_scale|kv_b|lookup_norm))\.weight$")


def _fp32(name, shape, load) -> Hy4Tensor:
    def chunks():
        values = np.ascontiguousarray(load(), dtype=np.float32)
        if values.shape != shape:
            raise Hy4CheckpointError(f"{name}: expected shape {shape}, got {values.shape}")
        yield values

    return Hy4Tensor(name, shape, Q.F32, 4 * int(np.prod(shape)), chunks)


def _q8(name, shape, rows: Callable[[int, int], np.ndarray], count: int, step: int = 1024) -> Hy4Tensor:
    return Hy4Tensor(name, shape, Q.Q8_0, int(np.prod(shape)) // 32 * 34,
                     lambda: _parallel(count, step, lambda lo, hi: quantize_q8_0(rows(lo, hi))))


def _experts(name, shape, source: _Source, stem: str, row0: int, stored_rows: int) -> Hy4Tensor:
    e, n, k = shape
    codes = source.slot(stem + "_packed", (e, stored_rows, k // 8))
    scales = source.slot(stem + "_scale", (e, stored_rows, k // _BLOCK))
    if codes.dtype != "I32" or scales.dtype != "BF16":
        raise Hy4CheckpointError(f"{stem}: expected I32 codes and BF16 scales")
    cw, sw, read = k // 2, k // _BLOCK * 2, source.files.read

    def work(lo, hi):
        return np.concatenate([
            pack_expert(read(codes, (i * stored_rows + row0) * cw, n * cw).reshape(n, cw),
                        read(scales, (i * stored_rows + row0) * sw, n * sw).view("<u2").reshape(n, -1))
            for i in range(lo, hi)
        ])

    return Hy4Tensor(name, shape, INT4_G128.name, e * expert_bytes(n, k), lambda: _parallel(e, 4, work))


def _tensor(name: str, shape: tuple[int, ...], cfg: Hy4Config, src: _Source) -> Hy4Tensor:
    if name in _TOP:
        stored, suffix, base = _TOP[name], name, ""
    else:
        kind, layer, suffix = re.fullmatch(r"(blk|dfly)\.(\d+)\.(.+)", name).groups()
        base = f"model.{'layers' if kind == 'blk' else 'dfly_layers'}.{layer}."
        stored = base + _LAYER.get(suffix, "")
        attn, engram, mlp = base + "self_attn.", base + "engram_layer.", base + "mlp."
        if suffix in ("ffn_gate_exps.weight", "ffn_up_exps.weight"):
            return _experts(name, shape, src, mlp + "experts.gate_up_proj",
                            0 if "gate" in suffix else cfg.expert_ff, 2 * cfg.expert_ff)
        if suffix == "ffn_down_exps.weight":
            return _experts(name, shape, src, mlp + "experts.down_proj", 0, shape[1])
        if suffix == "post_ffw_norm.weight":
            stored = mlp + ("post_fc2_norm.weight" if int(layer) < cfg.dense_layers else "combine_output_norm.weight")
        elif suffix in ("attn_k_b.weight", "attn_v_b.weight"):
            # One stored row block per head: K rows, then V rows. The runtime projects
            # queries into the latent space instead, so K is transposed.
            heads, nope = shape[0], cfg.qk - cfg.rope
            width = nope + cfg.value
            src.slot(attn + "kv_b_proj.weight", (heads * width, cfg.kv_rank))

            def head(lo, hi):
                block = src.rows(attn + "kv_b_proj.weight", lo * width, hi * width).reshape(hi - lo, width, -1)
                return block[:, :nope].swapaxes(1, 2) if suffix == "attn_k_b.weight" else block[:, nope:]

            return _q8(name, shape, head, heads, step=8)
        elif suffix == "engram_kv.weight":
            parts = [f"{engram}key_projs.{h}.weight" for h in range(cfg.hc)] + [engram + "value_proj.weight"]
            for part in parts:
                src.slot(part, (cfg.hidden, shape[1]))

            def projection(lo, hi):
                return np.concatenate([src.rows(parts[i]) for i in range(lo, hi)])

            return _q8(name, shape, projection, len(parts), step=1)
        elif suffix == "engram_kv_b.weight":
            return _fp32(name, shape, lambda: np.stack(
                [src.rows(f"{engram}key_projs.{h}.bias") for h in range(cfg.hc)] + [src.rows(engram + "value_proj.bias")]))
        elif suffix == "engram_gate.weight":
            return _fp32(name, shape, lambda: np.stack(
                [src.rows(f"{engram}norm_key.{h}.weight") * src.rows(f"{engram}norm_query.{h}.weight")
                 for h in range(cfg.hc)]))
        elif suffix == "engram_hc_scale.weight":
            return _fp32(name, shape, lambda: np.stack(
                [src.rows(f"{engram}unified_per_hc_scales.{h}") for h in range(cfg.hc)]))
        elif suffix == "engram_lookup_norm.weight":
            return _fp32(name, shape, lambda: np.stack(
                [src.rows(f"{engram}lookup_per_head_norms.{h}.weight") for h in range(shape[0])]))
        elif suffix not in _LAYER:
            raise Hy4CheckpointError(f"no checkpoint mapping for {name}")
    slot = src.slot(stored, shape)
    if name in ("output.weight", "token_embd.weight"):
        if slot.dtype != "BF16":
            raise Hy4CheckpointError(f"{stored} must be BF16")
        return Hy4Tensor(name, shape, Q.BF16, slot.nbytes, lambda: iter((src.files.read(slot),)),
                         lambda i: src.rows(stored, i, i + 1)[0])
    if len(shape) == 1 or _FP32.search(name):
        return _fp32(name, shape, lambda: src.rows(stored))
    return _q8(name, shape, lambda lo, hi: src.rows(stored, lo, hi), shape[0])


@dataclass(frozen=True)
class DflyConfig:
    """DFly block drafter: ``block - 1`` queries per draft over the target's own keys."""

    layers: int
    target_layers: tuple[int, ...]  # Key cache and sparse selection read by each draft layer.
    queries: int
    mask_token: int
    ff: int
    correction_ff: int
    rank: int
    eps: float


def dfly_config(config: Mapping[str, Any], cfg: Hy4Config) -> DflyConfig | None:
    """The drafter declared by the checkpoint, or None when it ships without one."""
    layers = config.get("dfly_num_hidden_layers")
    if not layers:
        return None
    required = {
        "dfly_attn_causal": True, "dfly_attn_post_proj_norm": True, "dfly_mtp_fusion": "fuse012",
        "dfly_sample_from_anchor": True, "dfly_enable_ihc": False, "dfly_mlp_type": "dense",
        "dfly_enable_logit_correction": True, "dfly_enable_hidden_correction": False, "dfly_has_own_lm_head": True,
        "dfly_enable_confidence_head": True, "dfly_confidence_head_with_lc": True,
        "dfly_context_local_window": None,
    }
    wrong = sorted(k for k, v in required.items() if config.get(k) != v)
    targets = tuple(int(i) for i in config["dfly_target_kv_layers"])
    queries = int(config["dfly_block_size"]) - 1
    if (wrong or len(targets) != layers or list(targets) != list(config["dfly_target_index_layer"])
            or any(not 0 <= i < cfg.layers or not cfg.indexed[i] for i in targets) or len(set(targets)) != layers
            or int(config["dfly_target_index_topk"]) != cfg.index_top_k or queries < 3
            or int(config["dfly_logit_correction_num_slots"]) != queries):
        raise Hy4CheckpointError(f"unsupported DFly drafter: {', '.join(wrong) or 'target layers or block size'}")
    return DflyConfig(int(layers), targets, queries, int(config["dfly_mask_token_id"]),
                      int(config["dfly_intermediate_size"]), int(config["dfly_logit_correction_intermediate_size"]),
                      int(config["dfly_logit_correction_rank"]), float(config["dfly_rms_norm_eps"]))


def _dfly_tensors(d: DflyConfig, cfg: Hy4Config, src: _Source) -> dict[str, Hy4Tensor]:
    heads = cfg.heads[d.target_layers[0]]
    hidden, nope = cfg.hidden, cfg.qk - cfg.rope
    layer = {
        "attn_norm.weight": (hidden,), "attn_q_a.weight": (cfg.q_rank, hidden), "attn_q_a_norm.weight": (cfg.q_rank,),
        "attn_q_b.weight": (heads * cfg.qk, cfg.q_rank), "attn_kv_a_mqa.weight": (cfg.kv_rank + cfg.rope, hidden),
        "attn_kv_a_norm.weight": (cfg.kv_rank,), "attn_k_b.weight": (heads, cfg.kv_rank, nope),
        "attn_v_b.weight": (heads, cfg.value, cfg.kv_rank), "attn_gate.weight": (heads * cfg.value, hidden),
        "attn_output.weight": (hidden, heads * cfg.value), "attn_sinks.weight": (heads,),
        "post_attention_norm.weight": (hidden,), "ffn_norm.weight": (hidden,),
        "ffn_gate.weight": (d.ff, hidden), "ffn_up.weight": (d.ff, hidden), "ffn_down.weight": (hidden, d.ff),
    }
    out = {f"dfly.{i}.{suffix}": _tensor(f"dfly.{i}.{suffix}", shape, cfg, src)
           for i in range(d.layers) for suffix, shape in layer.items()}
    root = "model.dfly_layers."

    def add(name, stored, shape, *, small=False, packed=False):
        src.slot(root + stored, (shape[0], shape[1] // 8) if packed else shape)
        load = root + stored
        out[name] = (_fp32(name, shape, lambda: src.rows(load)) if small
                     else _q8(name, shape, lambda lo, hi: src.rows(load, lo, hi), shape[0]))

    add("dfly.fuse.weight", "mtp_fusion.eh_proj.weight", (hidden, 2 * hidden))
    for name, stored in (("dfly.fuse_embed_norm", "mtp_fusion.enorm.weight"), ("dfly.fuse_hidden_norm", "mtp_fusion.hnorm.weight"),
                         ("dfly.fuse_gate0", "mtp_fusion.gate"), ("dfly.fuse_gate1", "mtp_fusion.gate1"),
                         ("dfly.fuse_gate2", "mtp_fusion.gate2"), ("dfly.output_norm", "final_norm.weight"),
                         ("dfly.lc_hidden_norm", "logit_correction.hidden_norm.weight"),
                         ("dfly.lc_embed_norm", "logit_correction.embed_norm.weight")):
        add(name + ".weight", stored, (hidden,), small=True)
    add("dfly.output.weight", "lm_head.weight", (cfg.vocab, hidden))
    for name, stored, shape in (("gate", "gate_proj", (d.correction_ff, 2 * hidden)), ("up", "up_proj", (d.correction_ff, 2 * hidden)),
                                ("down", "down_proj", (d.rank, d.correction_ff)), ("out", "out_proj", (cfg.vocab, d.rank))):
        add(f"dfly.lc_{name}.weight", f"logit_correction.{stored}.weight_packed", shape, packed=True)
    add("dfly.lc_slot.weight", "logit_correction.slot_scale", (d.queries,), small=True)
    add("dfly.confidence.weight", "confidence_head.proj.weight", (1, hidden + d.rank), small=True)
    add("dfly.confidence.bias", "confidence_head.proj.bias", (1,), small=True)
    return out


@dataclass(frozen=True)
class Hy4Checkpoint(Hy4ModelMap):
    """A weight map whose payloads come from safetensors shards."""

    files: ShardFiles = field(repr=False, compare=False, default=None)
    tables: tuple[Slot, ...] = ()
    dfly: DflyConfig | None = None
    vision: Hy4Vision | None = None

    def open_engram(self) -> EngramShardReader:
        return EngramShardReader(self.tables, self.config.engram)


def _vision(config: Mapping[str, Any], cfg: Hy4Config, src: _Source) -> Hy4Vision | None:
    tower = vision_config(config, cfg.hidden)
    if tower is None:
        return None
    shapes = tower.shapes()
    for name, shape in shapes.items():
        src.slot(stored_name(name), shape)
    return Hy4Vision(tower, lambda name: src.rows(stored_name(name)).reshape(shapes[name]))


def build_hy4_checkpoint(index: WeightIndex) -> Hy4Checkpoint:
    """Validate the checkpoint and describe every runtime tensor without reading weights."""
    slots, files = _slots(index), ShardFiles()
    src = _Source(slots, files)
    c = index.config.get("text_config", index.config)
    prefix = "model.layers.{}.engram_layer."
    layers = [int(i) - 1 for i in c.get("engram_layer_ids") or ()]
    if not layers:
        raise Hy4CheckpointError("Hy4 Flash needs Engram layers")
    maps = [files.read(src.slot(prefix.format(i) + "lookup_table")).view("<i4") for i in layers]
    if any(not np.array_equal(maps[0], m) for m in maps[1:]):
        raise Hy4CheckpointError("Engram layers must share one token map")
    cfg = config_from_hf(index.config, maps[0])
    tables = tuple(src.slot(prefix.format(i) + "multi_head_embedding.embedding.weight") for i in layers)
    shapes = cfg.expected_shapes()
    shapes.pop(ENGRAM_TABLE)
    for i in range(cfg.dense_layers, cfg.layers):
        shapes[f"blk.{i}.exp_probs_b.bias"] = (cfg.experts,)
    weights = {name: (index.model_path, _tensor(name, shape, cfg, src)) for name, shape in shapes.items()}
    drafter = dfly_config(index.config, cfg)
    if drafter is not None:
        weights.update((name, (index.model_path, t)) for name, t in _dfly_tensors(drafter, cfg, src).items())
    return Hy4Checkpoint(cfg, MappingProxyType(weights), files, tables, drafter, _vision(index.config, cfg, src))
