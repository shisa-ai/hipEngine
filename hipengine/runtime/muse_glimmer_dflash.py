"""Muse Glimmer DFlash resident drafter (gfx11, eager bring-up).

Dual-mode draft model per ``src/models/dflash.cpp`` (basic DFlash):

* ``inject``: target residual-tap features -> fc -> enc RMSNorm -> per-layer
  K/V -> K head-norm + NEOX RoPE -> draft KV at the committed positions;
* ``draft_block``: [anchor, MASK x (block-1)] through the shared target token
  table (no embedding norm), 5 pre-norm layers with QK-norm + NEOX RoPE and
  **non-causal** attention over [injected context + whole block], SwiGLU, final
  RMSNorm, shared target lm_head. Returns logits for every block row; the
  provider reads rows 1.. as the mask-position predictions.

Norm weights are raw HF tensors applied as-is (the draft conversion folds
nothing). RoPE is NEOX — the draft keeps HF layout, so no row permutation is
needed (unlike the target). The block's K/V are discarded after drafting; only
injected context persists.
"""

from __future__ import annotations

from collections.abc import Sequence
from copy import copy
from functools import partial
from pathlib import Path

import numpy as np

from hipengine.core.hip import HipRuntime, get_hip_runtime
from hipengine.core.memory import (
    DeviceBuffer,
    copy_device_to_host,
    copy_host_array_to_device,
    free,
    malloc,
)
from hipengine.core.runtime import MemcpyKind
from hipengine.kernels.cpu_reference.muse_glimmer_dflash import MuseGlimmerDFlashConfig
from hipengine.kernels.hip_gfx1100.convert.cast import bf16_to_f32, bf16_to_f32_logits
from hipengine.kernels.hip_gfx1100.linear.dense_small_n import DENSE_16_VARIANT
from hipengine.kernels.hip_gfx1100.speculative.dflash2 import (
    dflash2_grouped_conv_f32base,
    dflash2_selector,
    dflash2_top16_rows,
)
from hipengine.kernels.hip_gfx1100.fused.gguf_ops import gguf_bf16_add
from hipengine.kernels.hip_gfx1100.attention.muse_glimmer_decode_attention import DRAFT_ROPE_VARIANT
from hipengine.kernels.hip_gfx1100.fused.paro_silu import silu_mul_separate_out_bf16
from hipengine.kernels.hip_gfx1100.attention.muse_glimmer_draft_attention import (
    muse_glimmer_draft_flash_attention,
)
from hipengine.kernels.hip_gfx1100.gemma4.gemma4_norm import gemma4_rmsnorm_f32w_bf16
from hipengine.kvcache.prompt_parts import KVRows
from hipengine.loading.gguf import GGUFReader
from hipengine.loading.materialize import DeviceTensorAllocation, DeviceWeightMap
from hipengine.loading.muse_glimmer_gguf import (
    RAW_QUANT_KEYS,
    MuseGlimmerDeviceWeight,
)
from hipengine.runtime.gguf_embedding import launch_gguf_embedding
from hipengine.runtime.gguf_linear import launch_gguf_linear, launch_gguf_linear_exact_rows
from hipengine.kernels.registry import KernelKey, is_registered, resolve
from hipengine.kernels.hip_gfx1100.quant.gguf_iq_source_mmq_prefill import iq_dense_mmq_session
from hipengine.runtime.muse_glimmer import (
    UniformVerifier,
    _dense_iq_policy_present,
    _rope_tables_neox,
)

_RAW_QUANT_KEYS = RAW_QUANT_KEYS


class MuseGlimmerDFlashDrafter:
    """Resident draft weights + draft KV; shares the target's embd/head."""

    # Injection builds the draft KV from target taps over the whole prompt; it
    # owes no bit-exactness (the draft only proposes, verify corrects). Large
    # chunks let the WMMA prefill projections amortize each weight read over
    # many rows (~5x over the 8-row exact rowtile at 1024 rows), cutting the
    # linear fresh-conversation inject TTFT. Draft block stays block_size.
    _INJECT_CHUNK = 1024

    def __init__(
        self,
        reader: GGUFReader,
        config: MuseGlimmerDFlashConfig,
        *,
        target_weights,
        backend: str,
        max_context: int,
        runtime: HipRuntime | None = None,
    ) -> None:
        self.runtime = runtime or get_hip_runtime()
        self.config = config
        self.backend = backend
        self._append_kv = resolve(backend=backend, layer='dflash_head_rmsnorm_rotary',
                                  quant='bf16', variant=DRAFT_ROPE_VARIANT)
        self.select_tree = resolve(backend=backend, layer='dflash2_proposal_tree', quant='fp32',
                                   variant='host_15x16', missing='none')
        self.max_context = int(max_context)
        self.target_weights = target_weights
        self.vocab_size = int(target_weights.config.vocab_size)
        self._closed = False
        self._ctx_len = self._kv_start = 0
        # The tokens behind its rows. They only count as long as the target still holds the same ones.
        self.tokens = np.zeros(0, dtype=np.int64)
        self._kv_capacity = self.kv_capacity(
            self.max_context, config.sliding_window, self._INJECT_CHUNK, config.block_size,
        )
        self._owned: list[DeviceBuffer] = []
        self._weights: dict[str, MuseGlimmerDeviceWeight] = {}
        self._kv: list[tuple[DeviceBuffer, DeviceBuffer]] = []
        allocations: dict[str, DeviceTensorAllocation] = {}
        self._map = DeviceWeightMap(tensors=allocations)
        rt = self.runtime
        try:
            self._load_weights(reader, allocations)

            cfg = config
            h, q_dim, kv_dim, d = cfg.n_embd, cfg.n_heads * cfg.head_dim, cfg.n_kv_heads * cfg.head_dim, cfg.head_dim
            b = cfg.block_size
            self.hidden_a = self._alloc(b * h * 2)
            self.hidden_b = self._alloc(b * h * 2)
            self.normed = self._alloc(b * h * 2)
            self.q_rope = self._alloc(b * q_dim * 2)
            self.q_bf16 = self._alloc(b * q_dim * 2)
            self.k_bf16 = self._alloc(b * kv_dim * 2)
            self.v_bf16 = self._alloc(b * kv_dim * 2)
            self.attn_out = self._alloc(b * q_dim * 2)
            self.proj = self._alloc(b * h * 2)
            self.ff_gate = self._alloc(b * cfg.n_ff * 2)
            self.ff_up = self._alloc(b * cfg.n_ff * 2)
            self.ff_act = self._alloc(b * cfg.n_ff * 2)
            self.ff_out = self._alloc(b * h * 2)
            self.logits_f32 = self._alloc(b * self.vocab_size * 4)
            self.logits_bf16 = self._alloc(b * self.vocab_size * 2)
            self.token_ids = self._alloc(b * 8)
            cos, sin = _rope_tables_neox(self.max_context, d, cfg.rope_freq_base)
            self.cos_table = self._alloc(self.max_context * d * 4)
            self.sin_table = self._alloc(self.max_context * d * 4)
            copy_host_array_to_device(self.cos_table, cos, runtime=rt)
            copy_host_array_to_device(self.sin_table, sin, runtime=rt)
            self._ids_host = np.empty(b, dtype=np.int64)
            self._logits_host = np.empty((b, self.vocab_size), dtype=np.float32)
            # DFlash2 (1.5): grouped dynamic conv coefficients/output and the
            # candidate-selector buffers. DFlash1 configs leave these unset.
            if cfg.conv_kernel_size > 0 and cfg.conv_group_size > 0:
                groups = h // cfg.conv_group_size
                self._conv_features = 2 * cfg.conv_kernel_size * groups
                self.conv_dyn = self._alloc(b * self._conv_features * 2)
                self.conv_out = self._alloc(b * h * 2)
            else:
                self._conv_features = 0
                self.conv_dyn = None
                self.conv_out = None
            if cfg.selector_top_k > 0:
                if cfg.selector_top_k > self.vocab_size:
                    raise ValueError(
                        f"draft selector_top_k {cfg.selector_top_k} exceeds vocab {self.vocab_size}"
                    )
                selector_rows = b - 1
                top_k = cfg.selector_top_k
                rank = cfg.selector_rank
                # One owned allocation. Tree scores follow the live IDs so a
                # short block never downloads stale rows from a longer block.
                id_bytes = selector_rows * top_k * 4
                edges = self._alloc(id_bytes * (1 + top_k))
                self.topk_ids = DeviceBuffer(edges.ptr, id_bytes)
                self.topk_vals = self._alloc(selector_rows * top_k * 4)
                self.selector_h = self._alloc(selector_rows * rank * 4)
                self.selector_path = self._alloc(selector_rows * 4)
                # Chain walks keep their score scratch past the full ID range.
                self.selector_scores = DeviceBuffer(edges.ptr + id_bytes, id_bytes * top_k)
                self._path_host = np.empty(selector_rows, dtype=np.int32)
            else:
                self.topk_ids = self.topk_vals = self.selector_h = None
                self.selector_path = self.selector_scores = None
            # Dedicated large-chunk injection scratch (see _INJECT_CHUNK).
            ic = min(self._INJECT_CHUNK, self.max_context)
            self._inj_feat = self._alloc(ic * len(cfg.target_layers) * h * 2)
            self._inj_hidden = self._alloc(ic * h * 2)
            self._inj_normed = self._alloc(ic * h * 2)
            self._inj_k_bf16 = self._alloc(ic * kv_dim * 2)
            self._inj_v_bf16 = self._alloc(ic * kv_dim * 2)
            self._allocate_kv()
        except BaseException:
            self.close()
            raise

    def _allocate_kv(self) -> None:
        size = self._kv_capacity * self.config.n_kv_heads * self.config.head_dim * 2
        for _ in range(self.config.n_layers):
            self._kv.append((self._alloc(size), self._alloc(size)))

    def sibling(self) -> MuseGlimmerDFlashDrafter:
        """Another drafter with the same weights and scratch, and rows of its own for K/V and for what the target taps.

        Only one of them may run at a time. This one is closed after its siblings.
        """

        other = copy(self)
        other._owned, other._kv, other._map, other._weights = [], [], None, dict(self._weights)
        other._ctx_len = other._kv_start = 0
        other.tokens = self.tokens[:0]
        try:
            other._inj_feat = other._alloc(self._inj_feat.nbytes)
            other._allocate_kv()
        except BaseException:
            other.close()
            raise
        return other

    _embedding = staticmethod(launch_gguf_embedding)

    def _load_weights(self, reader, allocations) -> None:
        from hipengine.loading.muse_glimmer_gguf import upload_glimmer_tensor

        for tensor in reader.info.tensors:
            name = tensor.name
            raw = np.ascontiguousarray(reader.tensor_data(name))
            weight, allocs = upload_glimmer_tensor(
                name, raw, tensor.ggml_type_name, backend=self.backend, runtime=self.runtime,
                compact_uniform=getattr(self.target_weights, 'compact_uniform', False),
            )
            self._weights[name] = weight
            allocations.update((a.name, a) for a in allocs.values())

    def _alloc(self, nbytes: int) -> DeviceBuffer:
        buf = malloc(nbytes, runtime=self.runtime)
        self._owned.append(buf)
        return buf

    def _weight(self, name: str) -> MuseGlimmerDeviceWeight:
        return self._weights[name]

    def _ptr(self, name: str) -> int:
        return self._weights[name].allocation().tensor.ptr

    def _linear_bf16_dense(
        self, x: int, name: str, out: int, rows: int, inf: int, outf: int, *,
        verifier: UniformVerifier | None = None,
    ) -> None:
        """Use the small BF16 tile for full fast draft blocks."""
        weight = self._weight(name)
        if verifier is not None and rows == 16 and inf % 32 == 0:
            quant = weight.spec.quant_key
            variants = ('prefill_wmma32x64_bf16_out',)
            if inf % 64 == 0 and outf % 16 == 0:
                variants = (DENSE_16_VARIANT, *variants)
            for variant in variants:
                if is_registered(KernelKey(self.backend, 'dense_gemv', quant, variant)):
                    project = resolve(backend=self.backend, layer='dense_gemv', quant=quant, variant=variant)
                    project(x, weight.allocation().tensor.ptr, out, rows, inf, outf, runtime=self.runtime)
                    return
        launch_gguf_linear(
            weight, x, out, rows, inf, outf,
            activation_dtype="bf16", output_dtype="bf16",
            backend=self.backend, runtime=self.runtime,
            use_wmma_prefill=True,
        )

    def _conv_pair_fits(self, rows, hidden):
        cfg = self.config
        return (cfg.conv_kernel_size == 2 and cfg.conv_group_size == 16
                and hidden % 256 == 0 and rows * hidden < 2**31)

    def _linear_group(self, x, rows, inf, projections, verifier, *, conv_prefix=None, swiglu_out=None, blocks=()):
        """Share the input only through this group. Keep both sets of taps until the residual add.

        ``blocks`` are (first row, rows) of each draft if there are several: the convolution does not look back beyond one.
        """
        items = []
        if verifier is not None:
            items = [(self._weight(name), out, n) for name, out, n in projections]
            if not all(verifier.fits(w, rows, inf, n) for w, _, n in items):
                items = []  # An exact projection needs the actual BF16 convolution.
        prepared = False
        if conv_prefix is not None:
            cfg, rt = self.config, self.runtime
            self._linear_bf16_dense(x, conv_prefix + 'conv_proj.weight', self.conv_dyn.ptr,
                                    rows, inf, self._conv_features, verifier=verifier)
            base = self._ptr(conv_prefix + 'conv_base')
            if len(blocks) < 2 and items and verifier.prepare_conv is not None and self._conv_pair_fits(rows, inf):
                verifier.prepare_conv(x, self.conv_dyn.ptr, base, verifier.work, rows, inf, runtime=rt)
                prepared = True
            else:
                for first, count in blocks or ((0, rows),):
                    dflash2_grouped_conv_f32base(
                        x + first * inf * 2, self.conv_dyn.ptr + first * self._conv_features * 2, base,
                        self.conv_out.ptr + first * inf * 2, count, inf,
                        cfg.conv_group_size, cfg.conv_kernel_size, dyn_stride=self._conv_features, runtime=rt,
                    )
                x = self.conv_out.ptr
        if items:
            return verifier.linears(x, items, rows, inf, prepared=prepared,
                                    swiglu_out=swiglu_out, runtime=self.runtime)
        for name, out, outf in projections:
            prepared = self._linear(x, name, out, rows, inf, outf, verifier=verifier, prepared=prepared)

    def _next_norm(self, layer):
        """After the last block (or with no blocks), normalize for the output head."""
        return self._ptr(f'blk.{layer}.attn_norm.weight' if layer < self.config.n_layers else 'output_norm.weight')

    def _finish_branch(self, x, skip, out, weight, rows, verifier, *, conv_prefix, blocks=()):
        """Write the residual and normalize it for the next branch or the final head."""
        cfg, rt = self.config, self.runtime
        h = cfg.n_embd
        if conv_prefix is not None:
            base = self._ptr(conv_prefix + 'conv_base') + cfg.conv_kernel_size * h * 4
            fused = (verifier is not None and verifier.conv_add_norm is not None
                     and h <= 8192 and self._conv_pair_fits(rows, h))
            for first, count in blocks or ((0, rows),):
                at, dyn = first * h * 2, self.conv_dyn.ptr + first * self._conv_features * 2
                if fused:
                    verifier.conv_add_norm(x + at, dyn, base, skip + at, weight, out + at,
                                           self.normed.ptr + at, count, h, cfg.rms_eps, runtime=rt)
                    continue
                dflash2_grouped_conv_f32base(
                    x + at, dyn, base, self.conv_out.ptr + at, count, h,
                    cfg.conv_group_size, cfg.conv_kernel_size, dyn_offset=self._conv_features // 2,
                    dyn_stride=self._conv_features, runtime=rt,
                )
            if fused:
                return
            x = self.conv_out.ptr
        gguf_bf16_add(skip, x, out, rows * h, runtime=rt)
        gemma4_rmsnorm_f32w_bf16(out, weight, self.normed.ptr, rows, h, cfg.rms_eps, runtime=rt)

    def _linear(self, x: int, name: str, out: int, rows: int, inf: int, outf: int,
                f32_out: bool = False, f32_in: bool = False, *, verifier: UniformVerifier | None = None,
                prepared: bool = False) -> bool:
        weight = self._weight(name)
        if verifier is not None and not (f32_in or f32_out) and verifier.fits(weight, rows, inf, outf):
            verifier.linear(weight, x, out, rows, inf, outf, prepared=prepared, runtime=self.runtime)
            return True
        # Weight-amortized row-independent owners (Q4 rowtile ~198 GB/s; Q5/Q6
        # parent-parity rowtile). Measured far faster than the small-batch WMMA
        # prefill at the draft's row counts on gfx1151 (Q4 37->198 GB/s, Q5 head
        # 37->10 ms at rows=8). The draft only proposes, but these owners are
        # bit-identical to decode anyway.
        launch_gguf_linear_exact_rows(
            weight, x, out, rows, inf, outf,
            activation_dtype="f32" if f32_in else "bf16",
            output_dtype="f32" if f32_out else "bf16",
            backend=self.backend, runtime=self.runtime,
        )

        return False

    # -- lifecycle ---------------------------------------------------------
    @property
    def context_length(self) -> int:
        return self._ctx_len

    @staticmethod
    def kv_capacity(context: int, window: int, chunk: int, block: int) -> int:
        # Two disjoint spans permit compaction by device memcpy. Keep an extra
        # chunk so the target can rewind to a prefill boundary after eviction.
        return min(context, 2 * (window + chunk) + max(chunk, block)) if window > 0 else context

    @property
    def kv_start(self) -> int:
        return self._kv_start

    def can_resume(self, length: int) -> bool:
        return 0 <= length <= self._ctx_len and (
            not length or not self._kv_start or length >= self._kv_start + self.config.sliding_window
        )

    def _reserve(self, tokens: int) -> int:
        """Return physical append offset. Position and RoPE stay absolute."""
        held = self._ctx_len - self._kv_start
        if held + tokens <= self._kv_capacity:
            return held
        keep = self.config.sliding_window + self._INJECT_CHUNK
        if held < 2 * keep or keep + tokens > self._kv_capacity:
            raise ValueError('draft KV compaction would overlap live rows')
        stride = self.config.n_kv_heads * self.config.head_dim * 2
        for pair in self._kv:
            for buf in pair:
                self.runtime.memcpy(buf.ptr, buf.ptr + (held - keep) * stride,
                                    keep * stride, MemcpyKind.DEVICE_TO_DEVICE)
        self._kv_start = self._ctx_len - keep
        return keep

    def reset(self) -> None:
        self._ctx_len = self._kv_start = 0

    def skip_to(self, position: int) -> None:
        """Advance the absolute context, discarding resident rows before it.

        Used during long-prompt prefill to skip chunks that fall before the
        drafter's sliding window; the next inject() starts contiguously at
        ``position`` and attention uses absolute positions.
        """
        position = int(position)
        if position < self._ctx_len:
            raise ValueError("draft context must advance forward")
        if position > self.max_context:
            raise ValueError("draft context overflow")
        self._ctx_len = position
        self._kv_start = position

    def truncate(self, length: int) -> None:
        if not 0 <= length <= self._ctx_len:
            raise ValueError("draft truncate must move backward")
        if not self.can_resume(length):
            raise ValueError('draft prefix needs evicted KV rows')
        if not length:
            self._kv_start = 0
        self._ctx_len = int(length)

    def kv_rows(self) -> list[KVRows]:
        """The arrays of its K/V rows. The first row that is held is ``kv_start``."""

        size = self.config.n_kv_heads * self.config.head_dim * 2
        return [KVRows(buf.ptr, size, self._kv_capacity) for pair in self._kv for buf in pair]

    def extend_to(self, length: int) -> None:
        """The rows up to ``length`` have been put in place."""

        if not self._ctx_len <= length <= min(self.max_context, self._kv_start + self._kv_capacity):
            raise ValueError("draft rows exceed the resident context")
        self._ctx_len = int(length)

    def save_kv(self, path, rows: int) -> None:
        """Write resident rows [kv_start, rows); metadata retains the absolute start."""

        from hipengine.runtime.muse_glimmer_context import write_kv

        if not self.can_resume(rows) or rows < self._kv_start:
            raise ValueError("draft snapshot rows outside the resident context")
        cfg = self.config
        write_kv(Path(path), self._kv, rows - self._kv_start, cfg.n_kv_heads * cfg.head_dim * 2,
                 runtime=self.runtime)

    def load_kv(self, path, rows: int, *, start: int = 0) -> None:
        from hipengine.runtime.muse_glimmer_context import read_kv

        cfg = self.config
        if not 0 <= start <= rows <= self.max_context or (
            start and (not cfg.sliding_window or rows - start < cfg.sliding_window)
        ):
            raise ValueError("draft snapshot does not cover the live window")
        self.reset()
        skip = max(0, rows - start - self._kv_capacity)
        read_kv(Path(path), self._kv, rows - start, cfg.n_kv_heads * cfg.head_dim * 2,
                runtime=self.runtime, skip_rows=skip)
        self._kv_start = start + skip
        self._ctx_len = int(rows)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for buf in reversed(self._owned):
            free(buf, runtime=self.runtime)
        self._owned.clear()
        self._kv.clear()
        if getattr(self, "_map", None) is not None:
            self._map.free(runtime=self.runtime)
            self._map = None
        self._weights.clear()

    # -- injection mode ----------------------------------------------------
    def inject(self, features: np.ndarray, position_offset: int) -> None:
        """Append target-feature-derived K/V at ``position_offset``."""

        cfg, rt = self.config, self.runtime
        features = np.ascontiguousarray(features, dtype=np.float32)
        if features.size == 0:
            return
        if features.ndim == 3:
            features = features.reshape(features.shape[0], -1)
        tokens = features.shape[0]
        if features.shape[1] != len(cfg.target_layers) * cfg.n_embd:
            raise ValueError("feature width must be n_taps * n_embd")
        if position_offset != self._ctx_len:
            raise ValueError("injection must be contiguous with the draft context")
        if self._ctx_len + tokens > self.max_context:
            raise ValueError("draft KV overflow")
        if tokens > self._INJECT_CHUNK:
            # Chunk long prefill injections through the large inject scratch.
            for begin in range(0, tokens, self._INJECT_CHUNK):
                self.inject(features[begin:begin + self._INJECT_CHUNK], position_offset + begin)
            return
        # Taps are BF16-origin (target hidden states captured bf16->f32), so
        # the round trip back to BF16 bits is lossless and matches the pack8
        # activation contract.
        from hipengine.loading.materialize import float_array_to_bf16_bits

        bits = float_array_to_bf16_bits(features)
        copy_host_array_to_device(DeviceBuffer(self._inj_feat.ptr, bits.nbytes),
                                  bits, runtime=rt)
        self.inject_staged(tokens, position_offset)

    @property
    def tap_destination(self) -> DeviceBuffer:
        """Scratch borrowed by one target verify; only its committed prefix is injected."""
        return self._inj_feat

    def _inject_features(self, tokens: int, width: int, h: int, verifier: UniformVerifier | None) -> None:
        # The concatenated taps can exceed the target workspace width. The
        # normalization destination is idle until this projection completes.
        if verifier is not None and tokens <= verifier.max_rows and width % 256 == 0:
            from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_uniform import workspace_bytes

            weight = self._weight('fc.weight')
            if weight.spec.uniform_t16 and workspace_bytes(tokens, width) <= self._inj_normed.nbytes:
                local = UniformVerifier(verifier.prepare, verifier.project_for(weight), self._inj_normed.ptr,
                                        tokens, width, h)
                local.linear(weight, self._inj_feat.ptr, self._inj_hidden.ptr, tokens, width, h,
                             runtime=self.runtime)
                return
        self._inject_linear(self._inj_feat.ptr, 'fc.weight', self._inj_hidden.ptr, tokens, width, h)

    def inject_staged(self, tokens: int, position_offset: int, *,
                      verifier: UniformVerifier | None = None) -> None:
        if position_offset != self._ctx_len:
            raise ValueError("injection must be contiguous with the draft context")
        if not 0 <= tokens <= min(self._INJECT_CHUNK, self.max_context - position_offset):
            raise ValueError("draft injection overflow")
        if not tokens:
            return
        cfg, rt = self.config, self.runtime
        h = cfg.n_embd
        offset = self._reserve(tokens) * cfg.n_kv_heads * cfg.head_dim * 2
        try:
            self._inject_features(tokens, len(cfg.target_layers) * h, h, verifier)
            gemma4_rmsnorm_f32w_bf16(
                self._inj_hidden.ptr, self._ptr("enc.output_norm.weight"), self._inj_normed.ptr,
                tokens, h, cfg.rms_eps, runtime=rt,
            )
            if verifier is None or not self._inject_batch(verifier, tokens, position_offset, offset):
                self._inject_layers(verifier, tokens, position_offset, offset)
        finally:
            # Even a failed key launch can leave V writes and borrowed target
            # scratch in flight. Publish nothing until all layers have finished.
            rt.stream_synchronize(0)
        self._ctx_len += tokens

    def _inject_batch(self, verifier, tokens, position_offset, offset):
        """Prepare once, project all K/V planes and rotate only K before publication."""
        cfg, rt = self.config, self.runtime
        h, n = cfg.n_embd, cfg.n_kv_heads * cfg.head_dim
        stride = tokens * n * 2
        if (verifier.project_narrow is None or verifier.append_keys is None
                or tokens > 16 or not 1 <= cfg.n_layers <= 8 or n > 1024 or n % 16
                or cfg.n_layers * stride > self._inj_k_bf16.nbytes):
            return False
        # Check every reader before the first write. A mixed layout needs the
        # per-matrix fallback. Only the rotary table sees the absolute position.
        segments, keys = [], []
        for i, (k, v) in enumerate(self._kv):
            prefix = f'blk.{i}.attn_'
            for name, out in (('k', self._inj_k_bf16.ptr + i * stride), ('v', v.ptr + offset)):
                w = self._weight(prefix + name + '.weight')
                if not verifier.fits(w, tokens, h, n) or verifier.project_for(w) is not verifier.project:
                    return False
                segments.append((w.allocation('tiles').tensor.ptr, out))
            keys.append((self._ptr(prefix + 'k_norm.weight'), k.ptr + offset))
        verifier.prepare(self._inj_normed.ptr, verifier.work, tokens, h, runtime=rt)
        verifier.project_narrow(verifier.work, segments, tokens, h, n, runtime=rt)
        verifier.append_keys(
            self._inj_k_bf16.ptr, keys, self.cos_table.ptr, self.sin_table.ptr,
            eps=cfg.rms_eps, n_kv_heads=cfg.n_kv_heads, head_dim=cfg.head_dim,
            position_offset=position_offset, max_positions=self.max_context, tokens=tokens, runtime=rt,
        )
        return True

    def _inject_layers(self, verifier, tokens, position_offset, offset):
        cfg, rt = self.config, self.runtime
        h, kv_dim, d = cfg.n_embd, cfg.n_kv_heads * cfg.head_dim, cfg.head_dim
        # Only generated taps borrow the verifier. Every layer reads the same
        # normalized features, so one preparation covers consecutive K/V tiles.
        prepared = False

        def project(name, out):
            nonlocal prepared
            x = self._inj_normed.ptr
            if verifier is not None and verifier.fits(self._weight(name), tokens, h, kv_dim):
                verifier.linear(self._weight(name), x, out, tokens, h, kv_dim,
                                prepared=prepared, runtime=rt)
                prepared = True
            else:
                self._inject_linear(x, name, out, tokens, h, kv_dim)
                prepared = False

        for il in range(cfg.n_layers):
            p = f"blk.{il}."
            project(p + "attn_k.weight", self._inj_k_bf16.ptr)
            project(p + "attn_v.weight", self._inj_v_bf16.ptr)
            k_cache, v_cache = self._kv[il]
            self._append_kv(
                0, self._inj_k_bf16.ptr, self._inj_v_bf16.ptr, 0, self._ptr(p + 'attn_k_norm.weight'),
                self.cos_table.ptr, self.sin_table.ptr, 0, k_cache.ptr + offset, v_cache.ptr + offset,
                eps=cfg.rms_eps, n_q_heads=0, n_kv_heads=cfg.n_kv_heads, head_dim=d,
                position_offset=position_offset, max_positions=self.max_context, tokens=tokens, runtime=rt,
            )

    def _inject_linear(self, x: int, name: str, out: int, rows: int, inf: int, outf: int) -> None:
        # Injection owes no bit-exactness (it builds the draft KV from target
        # taps; the draft only proposes and verify corrects). At the large
        # inject chunk the WMMA prefill amortizes each weight read over many
        # rows (~5x over the 8-row exact rowtile), unlike the draft block's
        # small-row exact owners.
        launch_gguf_linear(
            self._weight(name), x, out, rows, inf, outf,
            use_wmma_prefill=True, activation_dtype="bf16", output_dtype="bf16",
            backend=self.backend, runtime=self.runtime,
        )

    # -- token mode --------------------------------------------------------
    def _draft_forward(self, token_ids: np.ndarray, *, verifier: UniformVerifier | None = None,
                       raw_logits: bool = False) -> int:
        """Run [anchor, MASK...] and return its width. Only the raw tree scan
        stops at BF16 logits; other consumers require transformed FP32 logits.
        """

        return self._forward_blocks(((self, token_ids),), verifier=verifier, raw_logits=raw_logits)

    def _forward_blocks(self, drafts: Sequence[tuple[MuseGlimmerDFlashDrafter, np.ndarray]], *,
                        verifier: UniformVerifier | None = None, raw_logits: bool = False) -> int:
        """Run a block of each of these siblings, one after the other in the rows, and return how many rows that is."""

        cfg, rt = self.config, self.runtime
        for drafter, block in drafts:
            if not 2 <= len(block) <= cfg.block_size:
                raise ValueError(f"draft block must be 2..{cfg.block_size} tokens")
            if drafter._ctx_len + len(block) > drafter.max_context:
                raise ValueError("draft KV overflow")
        ids = np.concatenate([np.asarray(block, dtype=np.int64) for _, block in drafts])
        tokens = int(ids.size)
        if tokens > cfg.block_size:
            raise ValueError(f"drafts of {tokens} rows need more than the {cfg.block_size} of a block")
        h, q_dim, kv_dim, d = cfg.n_embd, cfg.n_heads * cfg.head_dim, cfg.n_kv_heads * cfg.head_dim, cfg.head_dim
        use_conv = cfg.conv_kernel_size > 0 and cfg.conv_group_size > 0
        # The draft completes before target replay. Borrow scratch only for
        # this block; injected prompt rows keep their usual arithmetic.
        linear = partial(self._linear, verifier=verifier)

        self._ids_host[:tokens] = ids
        copy_host_array_to_device(self.token_ids, self._ids_host[:tokens], runtime=rt)
        # Non-causal keep mask within the SWA window over [context + block].
        # Only keys at or after the first row's window start can be kept, so
        # attention runs over that slice of the KV: the strict kernel's
        # resident logits scale with the key count, and the full context would
        # overflow its LDS past ~16K and walk masked keys for nothing.
        # The non-causal WMMA block-flash derives the window mask on-device
        # (key > position - window, no causal upper bound), so no host keep-mask
        # upload is needed.
        window, first = int(cfg.sliding_window), 0
        parts = []  # (drafter, first row, rows, position, first key, keys, where its rows go) of each block
        for drafter, block in drafts:
            position, count = drafter._ctx_len, len(block)
            key_start = max(0, position - window + 1) if window > 0 else 0
            physical = drafter._reserve(count)
            parts.append((drafter, first, count, position, key_start - drafter._kv_start, position + count - key_start, physical))
            first += count
        blocks = [part[1:3] for part in parts]

        self._embedding(
            self.target_weights.weight("token_embd.weight"),
            self.token_ids.ptr, self.hidden_a.ptr, tokens, h,
            self.target_weights.config.vocab_size,
            backend=self.backend, runtime=rt,
        )
        src, dst = self.hidden_a, self.hidden_b
        gemma4_rmsnorm_f32w_bf16(
            src.ptr, self._next_norm(0), self.normed.ptr, tokens, h, cfg.rms_eps, runtime=rt,
        )
        for il in range(cfg.n_layers):
            p = f"blk.{il}."
            attn_conv = p + 'attn_' if use_conv else None
            ffn_conv = p + 'ffn_' if use_conv else None
            self._linear_group(self.normed.ptr, tokens, h, (
                (p + "attn_q.weight", self.q_bf16.ptr, q_dim),
                (p + "attn_k.weight", self.k_bf16.ptr, kv_dim),
                (p + "attn_v.weight", self.v_bf16.ptr, kv_dim),
            ), verifier, conv_prefix=attn_conv, blocks=blocks)
            row_bytes = kv_dim * 2
            for drafter, first, count, position, key_start, span, physical in parts:
                k_cache, v_cache = drafter._kv[il]
                wide, narrow = first * q_dim * 2, first * row_bytes
                self._append_kv(
                    self.q_bf16.ptr + wide, self.k_bf16.ptr + narrow, self.v_bf16.ptr + narrow,
                    self._ptr(p + 'attn_q_norm.weight'), self._ptr(p + 'attn_k_norm.weight'),
                    self.cos_table.ptr, self.sin_table.ptr, self.q_rope.ptr + wide,
                    k_cache.ptr + physical * row_bytes, v_cache.ptr + physical * row_bytes,
                    eps=cfg.rms_eps, n_q_heads=cfg.n_heads, n_kv_heads=cfg.n_kv_heads, head_dim=d,
                    position_offset=position, max_positions=self.max_context, tokens=count, runtime=rt,
                )
                muse_glimmer_draft_flash_attention(
                    self.q_rope.ptr + wide, k_cache.ptr + key_start * row_bytes,
                    v_cache.ptr + key_start * row_bytes, self.attn_out.ptr + wide,
                    n_q_heads=cfg.n_heads, n_kv_heads=cfg.n_kv_heads, keys=span,
                    tokens=count, window=window, scale=float(d) ** -0.5, runtime=rt,
                    # The head writes all live logits after the last attention merge.
                    partials=self.logits_f32,
                )
            linear(self.attn_out.ptr, p + "attn_output.weight", self.proj.ptr, tokens, q_dim, h)
            self._finish_branch(self.proj.ptr, src.ptr, dst.ptr, self._ptr(p + 'ffn_norm.weight'),
                                tokens, verifier, conv_prefix=attn_conv, blocks=blocks)
            src, dst = dst, src
            product = self._linear_group(self.normed.ptr, tokens, h, (
                (p + "ffn_gate.weight", self.ff_gate.ptr, cfg.n_ff),
                (p + "ffn_up.weight", self.ff_up.ptr, cfg.n_ff),
            ), verifier, conv_prefix=ffn_conv, swiglu_out=self.ff_act.ptr, blocks=blocks)
            down = p + 'ffn_down.weight'
            if product is not None:
                linear(product, down, self.ff_out.ptr, tokens, cfg.n_ff, h)
            elif verifier is None or not verifier.silu_down(
                self._weight(down), self.ff_gate.ptr, self.ff_up.ptr, self.ff_out.ptr,
                tokens, cfg.n_ff, h, runtime=rt,
            ):
                silu_mul_separate_out_bf16(
                    self.ff_gate.ptr, self.ff_up.ptr, self.ff_act.ptr, tokens, cfg.n_ff, runtime=rt,
                )
                linear(self.ff_act.ptr, down, self.ff_out.ptr, tokens, cfg.n_ff, h)
            self._finish_branch(self.ff_out.ptr, src.ptr, dst.ptr, self._next_norm(il + 1),
                                tokens, verifier, conv_prefix=ffn_conv, blocks=blocks)
            src, dst = dst, src
        self._project_head(tokens, verifier=verifier)
        if raw_logits:
            return tokens
        logit_scale = float(cfg.logit_scale) if cfg.logit_scale != 0.0 else 1.0
        logit_cap = float(cfg.final_logit_softcapping)
        if logit_scale != 1.0 or logit_cap != 0.0:
            bf16_to_f32_logits(
                self.logits_bf16.ptr, self.logits_f32.ptr,
                tokens * self.vocab_size, logit_scale, logit_cap, runtime=rt,
            )
        else:
            bf16_to_f32(self.logits_bf16.ptr, self.logits_f32.ptr,
                        tokens * self.vocab_size, runtime=rt)
        return tokens

    def _project_head(self, tokens: int, *, verifier: UniformVerifier | None = None) -> None:
        rt, h = self.runtime, self.config.n_embd
        head_weight = self.target_weights.weight("output.weight")
        if verifier is not None and verifier.fits(head_weight, tokens, h, self.vocab_size):
            verifier.linear(head_weight, self.normed.ptr, self.logits_bf16.ptr,
                            tokens, h, self.vocab_size, runtime=rt)
            return
        # The draft head only proposes tokens; it owes no bit-exactness to the
        # target decode. Prefer the faster single-wave production rowtile when
        # the head quant declares it (~1.8x over the parent-parity rowtile at
        # block rows); fall back to the exact rows owner otherwise. Verify stays
        # independent of the draft projection arithmetic.
        head_variant = "t16_gemv_rowtile_single_wave_bf16_bf16_out"
        head_key = KernelKey(self.backend, "linear", head_weight.spec.quant_key, head_variant)
        head_fn = (
            resolve(
                backend=self.backend, layer="linear", quant=head_weight.spec.quant_key,
                variant=head_variant,
            )
            if is_registered(head_key)
            else None
        )
        if head_fn is not None and 2 <= tokens <= 8:
            head_fn(
                self.normed.ptr, head_weight.allocation("tiles").tensor.ptr,
                self.logits_bf16.ptr, tokens, h, self.vocab_size, runtime=rt,
            )
        else:
            # Bind the dense-IQ execution owner so an IQ target head takes the
            # local32 decode owner and its bit-identical rows sibling instead
            # of one strict GEMV per draft row.
            with iq_dense_mmq_session(_dense_iq_policy_present(self.backend)):
                launch_gguf_linear_exact_rows(
                    head_weight, self.normed.ptr,
                    self.logits_bf16.ptr, tokens, h, self.vocab_size,
                    output_dtype="bf16", backend=self.backend, runtime=rt,
                )

    def _copy_logits(self, tokens: int) -> np.ndarray:
        copy_device_to_host(
            self._logits_host.ctypes.data,
            DeviceBuffer(self.logits_f32.ptr, tokens * self.vocab_size * 4), runtime=self.runtime,
        )
        return np.ascontiguousarray(self._logits_host[:tokens], dtype=np.float32)

    def _run_selector(self, tokens: int, *, walk: bool, first: int = 0, out: int = 0) -> None:
        """Select from the rows of one block, which begins at row ``first``, into row ``out`` of the results."""

        cfg, rt = self.config, self.runtime
        rows = tokens - 1
        top_k, rank = cfg.selector_top_k, cfg.selector_rank
        h = cfg.n_embd
        ids, values = self.topk_ids.ptr + out * top_k * 4, self.topk_vals.ptr + out * top_k * 4
        logits_row1 = self.logits_f32.ptr + (first + 1) * self.vocab_size * 4
        hidden_row1 = self.normed.ptr + (first + 1) * h * 2
        dflash2_top16_rows(
            logits_row1, ids, values,
            rows, self.vocab_size, top_k, runtime=rt,
        )
        # The first int32 on little-endian HIP is the low word of the
        # int64 anchor already uploaded by _draft_forward.
        dflash2_selector(
            hidden_row1, self._ptr("selector_hidden.weight"),
            ids, values, self.token_ids.ptr + first * 8,
            self._ptr("selector_predecessor.weight"),
            self._ptr("selector_successor.weight"),
            self.selector_h.ptr + out * rank * 4, self.selector_path.ptr + out * 4 if walk else 0,
            self.selector_scores.ptr + out * top_k * 4,
            rows, h, rank, top_k, self.vocab_size, runtime=rt,
        )

    def _selector_ids(self, widths: Sequence[int]) -> list[np.ndarray]:
        """The selected path of each block of so many rows."""

        first = out = 0
        for tokens in widths:
            self._run_selector(tokens, walk=True, first=first, out=out)
            first, out = first + tokens, out + tokens - 1
        copy_device_to_host(
            self._path_host.ctypes.data,
            DeviceBuffer(self.selector_path.ptr, out * 4), runtime=self.runtime,
        )
        paths, ends = self._path_host[:out].astype(np.int64, copy=True), np.cumsum([tokens - 1 for tokens in widths])
        return np.split(paths, ends[:-1])

    def draft_block_edges(self, token_ids: np.ndarray, *, verifier: UniformVerifier | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return request-owned top-k IDs and conditional scores, excluding the anchor."""
        k = self.config.selector_top_k
        if not k:
            raise ValueError('draft edges require a DFlash2 selector')
        transition = resolve(backend=self.backend, layer='dflash2_selector', quant='bf16',
                             variant='transition_scores')
        block = np.asarray(token_ids, dtype=np.int64)
        cfg = self.config
        scan = verifier.draft_candidates if verifier is not None else None
        raw = (scan is not None and k == 16 and 4096 <= self.vocab_size <= 262144
               and cfg.logit_scale in (0., 1.) and cfg.final_logit_softcapping == 0.)
        tokens = self._draft_forward(block, verifier=verifier, raw_logits=raw)
        rows = tokens - 1
        if raw:
            # The idle FP32 allocation holds 16 partial winners per 8,192
            # vocabulary entries. Skip the anchor for both logits and hidden.
            scan(self.logits_bf16.ptr + 2 * self.vocab_size, self.normed.ptr + 2 * cfg.n_embd,
                 self._ptr('selector_hidden.weight'), self.topk_ids.ptr, self.topk_vals.ptr,
                 self.selector_h.ptr, self.logits_f32.ptr, rows, self.vocab_size, cfg.n_embd,
                 cfg.selector_rank, runtime=self.runtime)
        else:
            self._run_selector(tokens, walk=False)
        count = rows * k
        transition(self.selector_h.ptr, self.topk_ids.ptr, self.topk_vals.ptr,
                   self.token_ids.ptr, self._ptr('selector_predecessor.weight'),
                   self._ptr('selector_successor.weight'), self.topk_ids.ptr + count * 4,
                   rows, self.config.selector_rank, k, runtime=self.runtime)
        edges = np.empty(count * (1 + k), dtype=np.int32)
        copy_device_to_host(edges.ctypes.data, DeviceBuffer(self.topk_ids.ptr, edges.nbytes),
                            runtime=self.runtime)
        return edges[:count].reshape(rows, k), edges[count:].view(np.float32).reshape(rows, k, k)

    def draft_block(self, token_ids: np.ndarray) -> np.ndarray:
        """Run [anchor, MASK...] at the context edge; return [block, vocab] logits.

        The block's K/V are appended for the non-causal attention and discarded
        afterwards (the context length is restored). The block may be shorter
        than the trained block_size: only the requested mask rows are drafted,
        which cuts the draft projection compute (the draft FFN is full-width).
        """

        ids = np.asarray(token_ids, dtype=np.int64)
        tokens = self._draft_forward(ids)
        # Discard the block KV; only injected context persists.
        return self._copy_logits(tokens)

    def draft_block_ids(self, token_ids: np.ndarray, *, verifier: UniformVerifier | None = None) -> list[int]:
        """Draft mask rows: DFlash2 selector path or DFlash1 row argmax."""

        ids, = self.draft_blocks(((self, token_ids),), verifier=verifier)
        return ids

    def draft_blocks(self, drafts: Sequence[tuple[MuseGlimmerDFlashDrafter, np.ndarray]], *,
                     verifier: UniformVerifier | None = None) -> list[list[int]]:
        """What each of these siblings drafts for its own block. Together they have at most the rows of one block."""

        widths = [len(block) for _, block in drafts]
        tokens = self._forward_blocks(drafts, verifier=verifier)
        if self.config.selector_top_k > 0:
            return [[int(token) for token in path] for path in self._selector_ids(widths)]
        logits, found, first = self._copy_logits(tokens), [], 0
        for count in widths:
            found.append([int(np.argmax(logits[i])) for i in range(first + 1, first + count)])
            first += count
        return found

    def draft_block_lattice(self, token_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (logits, draft_ids) for parity tests of the DFlash2 path."""

        cfg = self.config
        ids = np.asarray(token_ids, dtype=np.int64)
        tokens = self._draft_forward(ids)
        logits = self._copy_logits(tokens)
        if cfg.selector_top_k > 0:
            return logits, self._selector_ids((tokens,))[0]
        return logits, np.argmax(logits[1:], axis=1).astype(np.int64)


__all__ = ["MuseGlimmerDFlashDrafter"]