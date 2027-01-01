"""Muse Glimmer resident text session on gfx11.

Composes registered kernels only -- no model branches in dispatch. The layer
dataflow mirrors ``hipengine.kernels.cpu_reference.muse_glimmer`` stage for
stage; the campaign doc (``docs/campaigns/MUSE-GLIMMER.md`` §3.1) owns the
primitive map and the load-time NORM->NEOX row permutation that lets the
registered NEOX head-norm+rotary kernel compute Glimmer's interleaved RoPE.

Bring-up contracts:

* KV is a contiguous per-layer BF16 cache (the gemma4 attention family ABI).
  SWA is applied inside the attention kernels from the layer window, full layers are NoPE
  (identity rotary tables), and the paged KVLiveSpans migration is a recorded
  performance-phase decision, not a silent shortcut.
* Logits leave the device as F32 after ``logit_scale`` + tanh softcap in the
  BF16->F32 logits kernel (one device pass); the host copy is unmodified.
* Prefill runs in bounded chunks so the scratch stays small; each
  chunk attends over the full live cache through the same registered wrapper.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import os
from pathlib import Path
from subprocess import CalledProcessError
from typing import TYPE_CHECKING, Any, Callable, Generator, Sequence

import numpy as np

from hipengine.core.generators import drained
from hipengine.core.hip import HipRuntime, get_hip_runtime
from hipengine.core.memory import (
    DeviceBuffer,
    copy_device_to_host,
    copy_host_array_to_device,
    free,
    malloc,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q6_k_f16_rocblas_prefill import Q6FullGemmWorkspace
from hipengine.kernels.hip_gfx1100.quant.gguf_iq_source_mmq_prefill import iq_dense_mmq_session
from hipengine.kernels.hip_gfx1100.fused.gguf_ops import gguf_gate_mul_bf16
from hipengine.kernels.hip_gfx1100.fused.paro_silu import silu_mul_separate_out_bf16
from hipengine.kernels.hip_gfx1100.gemma4.gemma4_norm import (
    gemma4_add_rmsnorm_scale_bf16,
    gemma4_rmsnorm_f32w_bf16,
    gemma4_rmsnorm_weightless_bf16,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_t16_grouped_gemv import (
    Q4_GROUPED_VARIANT,
    Q6_HOISTED_VARIANT,
)
from hipengine.kernels.registry import KernelKey, is_registered, resolve
from hipengine.kernels.backends import backend_package_capability, hip_target_arch_for_backend
from hipengine.kvcache.prompt_parts import KVRows
from hipengine.loading.muse_glimmer_gguf import MuseGlimmerLoadedWeights
from hipengine.runtime.gguf_embedding import launch_gguf_embedding
from hipengine.runtime.gguf_linear import (
    launch_gguf_linear,
    launch_gguf_linear_exact_rows,
    prefill_f16_staged_group,
    prefill_f16_staging_session,
)

if TYPE_CHECKING:
    from hipengine.core.pm4.transport import GraphSubmission, HipGraphSubmission
    from hipengine.generation.prompt_images import ImageRows
    from hipengine.speculative.solospec import Proposal

#: Prefill chunk bound for the bring-up scratch sizing. 1024
#: rows amortize the Q4/Q6 WMMA prefill projections better than 512 on
#: gfx1151 (1K prefill 327->339, 4K 293->305 tok/s with the WMMA attention);
#: 2048 adds only ~2% at 4K for double the logits scratch.
DEFAULT_PREFILL_CHUNK = 1024


def _dense_iq_policy_present(backend: str | None) -> bool:
    """True when the backend declares any dense raw-IQ row policy."""
    return bool(backend) and any(
        bool(backend_package_capability(backend, name, {}))
        for name in (
            "GGUF_IQ_DENSE_PREFILL_POLICY",
            "GGUF_IQ_DENSE_DECODE_POLICY",
            "GGUF_IQ_DENSE_VERIFY_POLICY",
        )
    )


def _rope_tables_neox(
    max_positions: int, head_dim: int, freq_base: float
) -> tuple[np.ndarray, np.ndarray]:
    """Doubled NEOX cos/sin tables indexed by element, as the rotary kernel reads.

    The frequency math matches the CPU reference's interleaved tables; the
    load-time row permutation makes the paired rotation equivalent.
    """

    positions = np.arange(max_positions, dtype=np.float32)[:, None]
    dims = np.arange(head_dim // 2, dtype=np.float32)[None, :]
    inv_freq = np.power(np.float32(freq_base), -2.0 * dims / np.float32(head_dim))
    freqs = positions * inv_freq
    cos_half = np.cos(freqs).astype(np.float32, copy=False)
    sin_half = np.sin(freqs).astype(np.float32, copy=False)
    cos = np.concatenate([cos_half, cos_half], axis=1)
    sin = np.concatenate([sin_half, sin_half], axis=1)
    return np.ascontiguousarray(cos), np.ascontiguousarray(sin)


@dataclass
class _SessionScratch:
    """Stream-owned scratch for one prefill chunk / decode step."""

    buffers: list[DeviceBuffer] = field(default_factory=list)

    def alloc(self, nbytes: int, runtime: HipRuntime) -> DeviceBuffer:
        buf = malloc(nbytes, runtime=runtime)
        self.buffers.append(buf)
        return buf

    def close(self, runtime: HipRuntime) -> None:
        for buf in reversed(self.buffers):
            free(buf, runtime=runtime)
        self.buffers.clear()


@dataclass(frozen=True)
class UniformVerifier:
    """One stream-ordered activation workspace; callers own BF16 outputs."""

    prepare: Callable
    project: Callable
    work: int
    max_rows: int
    max_k: int
    max_n: int
    project_group: Callable | None = None
    prepare_silu: Callable | None = None
    prepare_norm: Callable | None = None
    project_swiglu: Callable | None = None
    project_key: KernelKey | None = None
    prepare_conv: Callable | None = None
    conv_add_norm: Callable | None = None
    prepare_attention: Callable | None = None
    project_narrow: Callable | None = None
    append_keys: Callable | None = None
    draft_candidates: Callable | None = None
    project_attention: Callable | None = None

    def project_for(self, weight):
        """The workspace is shared; a weight's byte order selects its reader."""
        key = self.project_key
        if key is None or key.quant == weight.spec.quant_key:
            return self.project
        return resolve(backend=key.backend, layer=key.layer, quant=weight.spec.quant_key,
                       variant=key.variant)

    def fits(self, weight, rows, k, n):
        return (weight.spec.uniform_t16 and rows <= self.max_rows
                and k <= self.max_k and n <= self.max_n)

    def silu_down(self, weight, gate, up, out, rows, k, n, *, stream=0, runtime):
        """Consume the rounded SwiGLU product immediately, or leave BF16 to the caller."""
        if self.prepare_silu is None or not self.fits(weight, rows, k, n):
            return False
        self.prepare_silu(gate, up, self.work, rows, k, stream=stream, runtime=runtime)
        self.project_for(weight)(self.work, weight.allocation('tiles').tensor.ptr, out,
                                 rows, k, n, stream=stream, runtime=runtime)
        return True

    def linears(self, x, items, rows, k, *, prepared=False, swiglu_out=None, **kw):
        """Project a group that fits this workspace. Return a product only if fused."""
        if not prepared:
            self.prepare(x, self.work, rows, k, **kw)
        # Each grouped kernel has one weight reader. Mixed layouts share
        # activation preparation, but must use their own projection kernels.
        full = (rows == 16 and 2 <= len(items) <= 4
                and all(self.project_for(w) is self.project for w, _, _ in items))
        # Narrow projections reduce sixteen partials, not the fused kernel's eight.
        if (full and swiglu_out is not None and self.project_swiglu is not None
                and len(items) == 2 and items[0][2] == items[1][2] > 1024):
            (gate, _, n), (up, _, _) = items
            self.project_swiglu(self.work, gate.allocation('tiles').tensor.ptr, up.allocation('tiles').tensor.ptr,
                                swiglu_out, rows, k, n, **kw)
            return swiglu_out
        if full and self.project_group is not None:
            segments = [(w.allocation('tiles').tensor.ptr, out, n) for w, out, n in items]
            self.project_group(self.work, segments, rows, k, **kw)
        else:
            for weight, out, n in items:
                self.linear(weight, x, out, rows, k, n, prepared=True, **kw)

    def linear(self, weight, x, out, rows, k, n, *, prepared=False, attention_output=False, stream=0, runtime):
        if not prepared:
            self.prepare(x, self.work, rows, k, stream=stream, runtime=runtime)
        project = self.project_for(weight)
        if attention_output and project is self.project and self.project_attention is not None:
            project = self.project_attention
        project(self.work, weight.allocation('tiles').tensor.ptr, out, rows, k, n, stream=stream, runtime=runtime)


class MuseGlimmerResidentSession:
    """One resident Glimmer text model with a single-request KV cache."""

    _embedding = staticmethod(launch_gguf_embedding)

    def __init__(
        self,
        loaded: MuseGlimmerLoadedWeights,
        *,
        max_context: int,
        prefill_chunk: int = DEFAULT_PREFILL_CHUNK,
        graph_policy: str = 'hipgraph',
        runtime: HipRuntime | None = None,
        scratch_of: MuseGlimmerResidentSession | None = None,
    ) -> None:
        """``scratch_of`` is a session whose scratch this one works in, as ``sibling`` makes it."""

        self._scratch_of, self._graph_policy = scratch_of, graph_policy
        self.runtime = runtime or get_hip_runtime()
        self.loaded = loaded
        self.config = loaded.config
        self.backend = loaded.backend
        self._configure_decode_graph(graph_policy)
        waves = backend_package_capability(
            self.backend, "MUSE_GLIMMER_DECODE_GEMV_WAVES", None
        )
        if isinstance(waves, dict):
            self._ATTN_GROUP_WAVES = int(
                waves.get("attn_group", self._ATTN_GROUP_WAVES)
            )
            self._ATTN_OUTPUT_WAVES = int(
                waves.get("attn_output", self._ATTN_OUTPUT_WAVES)
            )
            self._FFN_GROUP_WAVES = int(
                waves.get("ffn_group", self._FFN_GROUP_WAVES)
            )
            self._FFN_DOWN_WAVES = int(
                waves.get("ffn_down", self._FFN_DOWN_WAVES)
            )
        self.max_context = int(max_context)
        self.prefill_chunk = int(prefill_chunk)
        if self.max_context <= 0 or self.prefill_chunk <= 0:
            raise ValueError("max_context and prefill_chunk must be positive")
        self._closed = False
        self._length = 0
        # Token id and visual content tag at each cached position. Text rows
        # carry tag 0; image rows carry a digest of their projected features so
        # a different image with identical placeholder ids cannot reuse KV.
        self._history = np.zeros(self.max_context, dtype=np.int64)
        self._history_tags = np.zeros(self.max_context, dtype=np.uint64)
        self._history_valid = 0
        self._images: Any = None  # ``ImageRows`` during the prefill of a prompt with images
        self._scratch: _SessionScratch | None = None
        self._prefill_fullgemm_workspace = Q6FullGemmWorkspace()
        # Bind the dense raw-IQ execution-owner session when the backend
        # declares any dense-IQ row policy (decode/verify/prefill). The
        # policies themselves decide which quants and row counts take the
        # local32 or W4A16 owners; without this binding every raw-IQ
        # projection keeps the strict per-row GEMV.
        self._use_iq_dense = _dense_iq_policy_present(self.backend)
        self._kv: list[tuple[DeviceBuffer, DeviceBuffer]] = []
        self._buffers: list[DeviceBuffer] = []
        self._allocate()

    def sibling(self) -> MuseGlimmerResidentSession:
        """Another conversation with the same weights and scratch, and K/V rows and recordings of its own.

        Only one of them may run at a time. This one is closed after its siblings.
        """

        self._require_open()
        return MuseGlimmerResidentSession(self.loaded, max_context=self.max_context, prefill_chunk=self.prefill_chunk,
                                          graph_policy=self._graph_policy, runtime=self.runtime, scratch_of=self)

    def _dense_iq_context(self):
        """Bind the dense raw-IQ execution-owner session for this backend."""
        enabled = getattr(self, "_use_iq_dense", None)
        if enabled is None:
            enabled = _dense_iq_policy_present(getattr(self, "backend", None))
        return iq_dense_mmq_session(enabled)

    # -- allocation --------------------------------------------------------
    _int8_verify: UniformVerifier | None = None
    _uniform_workspace: UniformVerifier | None = None

    @contextmanager
    def uniform_verification(self, variant: str):
        """Scope changed arithmetic to a single locked draft request."""
        from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_uniform import RESIDENT_VARIANT, workspace_bytes
        from hipengine.quant.gguf_q4_k_uniform import UNIFORM_WMMA

        self._require_open()
        if variant != RESIDENT_VARIANT:
            raise ValueError(f'expected BF16 verifier variant {RESIDENT_VARIANT}, got {variant}')
        if self._int8_verify is not None:
            raise RuntimeError('nested Glimmer verification')
        if self._uniform_workspace is None:
            eligible = [w for w in self.loaded.weights.values() if w.spec.uniform_t16]
            if not eligible:
                raise NotImplementedError('INT8 Glimmer verification needs uniform Q4_K T16 projections')
            # The first weight may be a T16 outlier, even if every other
            # projection (including the draft) uses the compact layout.
            quant = UNIFORM_WMMA if self.loaded.compact_uniform else eligible[0].spec.quant_key
            project = resolve(backend=self.backend, layer='linear', quant=quant, variant=variant)
            prepare = resolve(backend=self.backend, layer='quantize', quant=UNIFORM_WMMA,
                              variant='group_int8')
            cfg = self.config
            width = max(cfg.n_embd, cfg.qkv_dim, cfg.n_ff, cfg.kv_dim)
            # Only uniform matrices read the workspace. An unrelated wider
            # projection can have a different (non-256-aligned) geometry.
            k = (width + 255) // 256 * 256
            n = max(width, cfg.vocab_size if self.loaded.weight('output.weight').spec.uniform_t16 else 0)
            work_bytes = workspace_bytes(self._MAX_VERIFY_ROWS, k)
            scratch = self._scratch.alloc(work_bytes, self.runtime)

            def optional(layer, name, storage=quant):
                if is_registered(KernelKey(self.backend, layer, storage, name)):
                    return resolve(backend=self.backend, layer=layer, quant=storage, variant=name)
                return None

            self._uniform_workspace = UniformVerifier(
                prepare, project, scratch.ptr, self._MAX_VERIFY_ROWS, k, n,
                project_group=optional('linear_group', variant),
                project_attention=optional('linear_attention_output', variant),
                project_narrow=optional('linear_narrow_batch', variant),
                append_keys=optional('dflash_head_rmsnorm_rotary', 'muse_glimmer_draft_keys', 'bf16'),
                draft_candidates=optional('dflash2_selector', 'bf16_candidates', 'bf16'),
                prepare_silu=optional('quantize', 'silu_group_int8'),
                prepare_norm=optional('quantize', 'norm_group_int8'),
                prepare_attention=optional('attention_decode', 'muse_glimmer_gated_int8', 'bf16'),
                project_swiglu=optional('linear_swiglu', variant),
                prepare_conv=optional('dflash2_grouped_conv_f32base', 'group_int8', 'bf16'),
                conv_add_norm=optional('dflash2_grouped_conv_f32base', 'add_norm', 'bf16'),
                project_key=KernelKey(self.backend, 'linear', quant, variant),
            )
        self._int8_verify = self._uniform_workspace
        try:
            yield
        finally:
            self._int8_verify = None

    def _allocate(self) -> None:
        cfg, rt = self.config, self.runtime
        t_max = min(self.prefill_chunk, self.max_context)
        hidden = cfg.n_embd
        q_dim = cfg.qkv_dim
        kv_dim = cfg.kv_dim
        scratch = _SessionScratch()
        self._scratch = scratch
        bf16 = 2
        f32 = 4
        try:
            if self._scratch_of is not None:
                for name in self._SCRATCH:
                    setattr(self, name, getattr(self._scratch_of, name))
                self._allocate_kv(scratch)
                return
            self.hidden_a = scratch.alloc(t_max * hidden * bf16, rt)
            self.hidden_b = scratch.alloc(t_max * hidden * bf16, rt)
            self.normed = scratch.alloc(t_max * hidden * bf16, rt)
            self.q_rot_f32 = scratch.alloc(t_max * q_dim * f32, rt)
            self.q_bf16 = scratch.alloc(t_max * q_dim * bf16, rt)
            self.k_bf16 = scratch.alloc(t_max * kv_dim * bf16, rt)
            self.v_bf16 = scratch.alloc(t_max * kv_dim * bf16, rt)
            self.gate_bf16 = scratch.alloc(t_max * q_dim * bf16, rt)
            self.attn_out = scratch.alloc(t_max * q_dim * bf16, rt)
            self.attn_proj = scratch.alloc(t_max * hidden * bf16, rt)
            self.ff_gate = scratch.alloc(t_max * cfg.n_ff * bf16, rt)
            self.ff_up = scratch.alloc(t_max * cfg.n_ff * bf16, rt)
            self.ff_act = scratch.alloc(t_max * cfg.n_ff * bf16, rt)
            self.ff_out = scratch.alloc(t_max * hidden * bf16, rt)
            self.logits_f32 = scratch.alloc(cfg.vocab_size * f32, rt)
            self.logits_bf16 = scratch.alloc(t_max * cfg.vocab_size * bf16, rt)
            self.token_ids = scratch.alloc(t_max * 8, rt)
            self.positions = scratch.alloc(t_max * 8, rt)
            self.cos_table = scratch.alloc(self.max_context * cfg.head_dim * f32, rt)
            self.sin_table = scratch.alloc(self.max_context * cfg.head_dim * f32, rt)
            self.identity_cos = scratch.alloc(self.max_context * cfg.head_dim * f32, rt)
            self.identity_sin = scratch.alloc(self.max_context * cfg.head_dim * f32, rt)
            self._attn_partial_rows = max(
                self._DECODE_ATTN_BLOCKS * self._MAX_VERIFY_ROWS, 4 * t_max
            )
            self.attn_partials = scratch.alloc(
                self._attn_partial_rows * cfg.n_heads * 130 * 4, rt
            )
            # Bounded F16 activation staging workspace for the WMMA prefill
            # pre-cast route (one row-block x the widest projection input).
            self._f16_staging = scratch.alloc(
                t_max * max(hidden, cfg.n_ff, q_dim) * bf16, rt
            )
            self._logits_host = np.empty(cfg.vocab_size, dtype=np.float32)
            self._ids_host = np.empty(t_max, dtype=np.int64)
            self._pos_host = np.empty(t_max, dtype=np.int64)

            cos, sin = _rope_tables_neox(
                self.max_context, cfg.head_dim, cfg.rope_freq_base
            )
            copy_host_array_to_device(self.cos_table, cos, runtime=rt)
            copy_host_array_to_device(self.sin_table, sin, runtime=rt)
            copy_host_array_to_device(
                self.identity_cos, np.ones_like(cos), runtime=rt
            )
            copy_host_array_to_device(
                self.identity_sin, np.zeros_like(sin), runtime=rt
            )

            self._allocate_kv(scratch)
        except Exception:
            scratch.close(rt)
            self._scratch = None
            self._kv.clear()
            raise

    # What ``_allocate`` makes beside the K/V rows. Nothing in it outlives a pass.
    _SCRATCH = ("hidden_a", "hidden_b", "normed", "q_rot_f32", "q_bf16", "k_bf16", "v_bf16", "gate_bf16", "attn_out",
                "attn_proj", "ff_gate", "ff_up", "ff_act", "ff_out", "logits_f32", "logits_bf16", "token_ids", "positions",
                "cos_table", "sin_table", "identity_cos", "identity_sin", "_attn_partial_rows", "attn_partials",
                "_f16_staging", "_logits_host", "_ids_host", "_pos_host")

    def _allocate_kv(self, scratch: _SessionScratch) -> None:
        row = self.config.kv_dim * 2
        for _ in range(self.config.n_layers):
            self._kv.append((scratch.alloc(self.max_context * row, self.runtime),
                             scratch.alloc(self.max_context * row, self.runtime)))

    # -- lifecycle ---------------------------------------------------------
    @property
    def length(self) -> int:
        return self._length

    def reset(self) -> None:
        """Drop the KV content; the next prefill starts at position 0."""

        self._require_open()
        self._length = 0
        self._history_valid = 0

    @property
    def history(self) -> np.ndarray:
        """Token ids whose KV is cached and reusable, oldest first."""

        return self._history[:min(self._history_valid, self._length)]

    @property
    def history_tags(self) -> np.ndarray:
        """Visual content tags aligned with :attr:`history`."""

        tags = getattr(self, "_history_tags", None)
        if tags is None:
            return np.zeros(self.history.size, dtype=np.uint64)
        return tags[:min(self._history_valid, self._length)]

    def _active_visual_tags(self) -> np.ndarray | None:
        return None if self._images is None else self._images.tags

    def align_resume(self, tokens: int) -> int:
        return (int(tokens) // self.prefill_chunk) * self.prefill_chunk

    def _record_history(self, ids: np.ndarray, position_offset: int) -> None:
        from hipengine.generation.multimodal_prefix import TEXT_VISUAL_TAG

        keys = position_offset + int(ids.size)
        continuous = self._history_valid >= position_offset
        self._history[position_offset:keys] = ids
        tags = getattr(self, "_history_tags", None)
        if tags is None:
            tags = self._history_tags = np.zeros(self.max_context, dtype=np.uint64)
        prompt_tags = self._active_visual_tags()
        if prompt_tags is not None:
            row_tags = np.full(ids.size, TEXT_VISUAL_TAG, dtype=np.uint64)
            begin = max(position_offset, 0)
            end = min(keys, int(prompt_tags.size))
            if end > begin:
                row_tags[begin - position_offset : end - position_offset] = prompt_tags[begin:end]
            tags[position_offset:keys] = row_tags
        else:
            tags[position_offset:keys] = TEXT_VISUAL_TAG
        self._history_valid = keys if continuous else min(self._history_valid, position_offset)

    def _begin_prefill(self, ids: np.ndarray, start: int) -> None:
        from hipengine.generation.multimodal_prefix import visual_prefix_tags_match

        if not 0 <= start < ids.size:
            raise ValueError("prefill start must leave at least one prompt token")
        if start:
            if start > self.history.size or not np.array_equal(self.history[:start], ids[:start]):
                raise ValueError("prefill start exceeds the cached prefix of this prompt")
            if not visual_prefix_tags_match(self.history_tags, self._active_visual_tags(), start):
                raise ValueError("prefill start exceeds the cached prefix of this prompt")
        self._length = int(start)
        self._history_valid = min(self._history_valid, int(start))

    def _prefill_chunks(self, size: int, start: int, check_stop: Callable[[], None] | None = None):
        """Chunk bounds from ``start``, aligned to absolute multiples of the
        chunk so a resumed prefill runs the same chunk schedule as a fresh one."""

        chunk = self.prefill_chunk
        begin = start
        while begin < size:
            if check_stop is not None:
                check_stop()
            end = min(size, (begin // chunk + 1) * chunk)
            yield begin, end
            begin = end

    @contextmanager
    def image_input(self, images: ImageRows):
        """Prefill the prompt that ``images`` belongs to.

        The projected F32 rows enter *before* the weightless embedding norm,
        exactly as llama.cpp's external-embedding path feeds the graph (the norm
        applies to image rows too). A reused prefix may cross an image only when
        its content matches.
        """

        self._require_open()
        if self._images is not None:
            raise RuntimeError("nested image_input spans are not supported")
        self._images = images
        try:
            yield self
        finally:
            self._images = None

    def close(self) -> None:
        if self._closed:
            return
        rt = self.runtime
        streams = tuple(dict.fromkeys(
            stream for stream in (getattr(self, "_graph_stream", 0),
                                  getattr(self, "_vg_stream", 0)) if stream
        ))
        for stream in streams:
            rt.stream_synchronize(stream)
        self._release_decode_graph()
        self._release_verify_graphs()
        if self._graph_context is not None:
            self._graph_context.close()
            self._graph_context = None
        for stream in streams:
            rt.stream_destroy(stream)
        self._graph_stream = self._vg_stream = 0
        for name in ("_g_staging", "_vg_inputs", "_vg_tap_buf", "_vg_logits_buf"):
            buffer = getattr(self, name, None)
            if buffer is not None:
                free(buffer, runtime=rt)
                setattr(self, name, None)
        if self._draft_adapter is not None:
            self._draft_adapter.close(runtime=rt)
            self._draft_adapter = None
        self._prefill_fullgemm_workspace.close()
        if self._scratch is not None:
            self._scratch.close(rt)
            self._scratch = None
        self._kv.clear()
        self._closed = True

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("the Muse Glimmer resident session is closed")
        if getattr(self, '_decode_poisoned', False):
            raise RuntimeError('decode submission failed; close the resident session')

    # -- forward -----------------------------------------------------------
    def prefill(self, token_ids: Sequence[int], *, start: int = 0,
                check_stop: Callable[[], None] | None = None) -> np.ndarray:
        """Run the prompt in chunks; return the final row's logits (F32)."""

        return drained(self.prefill_steps(token_ids, start=start, check_stop=check_stop))

    @contextmanager
    def _prefill_context(self):
        """What one chunk of a prompt runs in. Other conversations may run between two of them."""

        with self._dense_iq_context(), prefill_f16_staging_session(
            True,
            workspace_ptr=int(self._f16_staging.ptr),
            workspace_nbytes=int(self._f16_staging.nbytes),
            workspace_owner=self._prefill_fullgemm_workspace,
        ):
            yield

    def prefill_steps(self, token_ids: Sequence[int], *, start: int = 0,
                      check_stop: Callable[[], None] | None = None) -> Generator[int, None, np.ndarray]:
        """``prefill``, which yields how many tokens have been read after each chunk.

        ``start`` resumes after a cached prefix (see ``PromptReuse``):
        positions below it keep their KV and only the suffix is computed.
        """

        self._require_open()
        ids = np.asarray(token_ids, dtype=np.int64)
        if ids.ndim != 1 or ids.size == 0:
            raise ValueError("prefill needs a non-empty 1-D token sequence")
        if ids.size > self.max_context:
            raise ValueError(
                f"prompt of {ids.size} tokens exceeds the {self.max_context}-token cache"
            )
        self._begin_prefill(ids, int(start))
        logits: np.ndarray | None = None
        for begin, end in self._prefill_chunks(ids.size, int(start), check_stop):
            with self._prefill_context():
                logits = self._forward_block(ids[begin:end], position_offset=begin)
            yield end
        assert logits is not None
        return logits

    def decode_step(self, token_id: int, *, remaining_steps: int = 1) -> np.ndarray:
        """Append one token and return its logits (F32)."""

        self._require_open()
        if self._length >= self.max_context:
            raise ValueError("the KV cache is full; reset or raise max_context")
        self._cross_attn_split_threshold()
        with self._dense_iq_context():
            if self._images is None:
                graph = self._ensure_decode_graph(remaining_steps)
                if graph is not None:
                    return self._decode_step_graph(graph, int(token_id))
            self.decode_launches['eager'] += 1
            # Use the graph's fused residual and attention schedule even when
            # capture is unavailable. The unfused prefill path can change KV.
            return self._forward_block(
                np.asarray([int(token_id)], dtype=np.int64), position_offset=self._length,
                exact_multirow=True, all_logits=True,
            )[0]

    # -- HIP graph decode --------------------------------------------------
    def _attn_split_config(self):
        """Sticky (split_keys, n_blocks) shared by every decode/verify path.

        Memoized at first use so the decode graph, the verify graphs, and the
        eager fallback all run the same split config (the row bit-identity
        contract). Short live ranges use fewer blocks (min 16, one per
        64-key split at capture, capped at 64); the threshold crossing flips
        the session to the full 64-block config.
        """
        cfg = getattr(self, "_attn_split_cfg", None)
        if cfg is None:
            if self._length <= self._ATTN_SHORT_THRESHOLD:
                n_blocks = max(self._ATTN_SHORT_MIN_BLOCKS,
                               (self._length + self._DECODE_ATTN_SPLIT_KEYS - 1)
                               // self._DECODE_ATTN_SPLIT_KEYS)
                n_blocks = min(n_blocks, self._DECODE_ATTN_BLOCKS)
            else:
                n_blocks = self._DECODE_ATTN_BLOCKS
            cfg = (self._DECODE_ATTN_SPLIT_KEYS, n_blocks)
            self._attn_split_cfg = cfg
        return cfg

    def _cross_attn_split_threshold(self):
        """Invalidate both graph families when the live range crosses the
        short-mode threshold, so decode and verify re-capture together with
        the same split config. No-op before the first config memoization."""
        cfg = getattr(self, "_attn_split_cfg", None)
        if cfg is None:
            return
        want = (self._DECODE_ATTN_BLOCKS if self._length > self._ATTN_SHORT_THRESHOLD
                else cfg[1])
        if cfg[1] == self._DECODE_ATTN_BLOCKS or want == cfg[1]:
            return
        try:
            self._release_decode_graph()
            self._release_verify_graphs()
        except BaseException:
            self._decode_poisoned = True
            raise
        self._attn_split_cfg = (self._DECODE_ATTN_SPLIT_KEYS, self._DECODE_ATTN_BLOCKS)
        self._graph_failed = self._verify_graph_failed = False
        self._graph_fallback = self._verify_graph_fallback = None

    def _configure_decode_graph(self, policy: str) -> None:
        from hipengine.core.pm4.transport import (
            resolve_submission_transport_factory, select_submission_transport,
        )

        if policy not in ('hipgraph', 'pm4_min32', 'pm4_tree16', 'pm4_min32_tree16'):
            raise ValueError(f'unknown Muse Glimmer graph policy {policy!r}')
        automatic = 'HIPENGINE_SUBMISSION_TRANSPORT' not in os.environ
        selected = ('hipgraph' if policy == 'hipgraph' else
                    select_submission_transport(default_transport='pm4'))
        resolve_submission_transport_factory(self.backend, selected)
        native_ar = policy in ('pm4_min32', 'pm4_min32_tree16')
        native_tree = policy in ('pm4_tree16', 'pm4_min32_tree16')
        self._transport = selected if native_ar else 'hipgraph'
        self._auto_native = automatic and native_ar
        self._tree_transport = selected if native_tree else 'hipgraph'
        self._auto_tree = automatic and native_tree
        self._tree_warmed = False
        self._verify_graph_fallback = None
        self.verify_launches = dict(hipgraph=0, pm4=0, aql=0)
        self._graph_context = self._graph_exec = None
        self._graph_failed = False
        self._pending_graph = 0
        self._graph_fallback = None
        self.decode_launches = dict(hipgraph=0, pm4=0, aql=0, eager=0)

    def decode_graph_stats(self, before: dict[str, int]) -> dict:
        return {'launches': {k: v - before[k] for k, v in self.decode_launches.items()},
                'fallback': self._graph_fallback}

    def _release_decode_graph(self) -> None:
        if self._graph_exec is not None:
            self._graph_exec.close()
            self._graph_exec = None
        if self._pending_graph:
            self.runtime.graph_destroy(self._pending_graph)
            self._pending_graph = 0

    def _want_native(self, remaining: int) -> bool:
        if self._transport == 'hipgraph':
            return False
        if not self._auto_native:
            return True
        # The step starting at the threshold is the last short-mode step.
        if self._attn_split_config()[1] != self._DECODE_ATTN_BLOCKS:
            remaining = min(remaining, self._ATTN_SHORT_THRESHOLD + 1 - self._length)
        return remaining >= 32

    def _native_submission(self, graph: int, stream: int, selected: str):
        from hipengine.core.pm4 import transport

        options = dict(runtime=self.runtime, backend=self.backend,
                       gfx_arch=hip_target_arch_for_backend(self.backend), transport=selected)
        if self._graph_context is None:
            self._graph_context = transport.create_graph_submission_context(**options)
        return transport.create_graph_submission(
            **options, graph=graph, stream=stream, submission_context=self._graph_context)

    def _bind_decode_graph(self, graph: int, remaining: int) -> None:
        """Consume a capture or upgrade an existing HIP executable without recapture."""
        from hipengine.core.pm4 import transport
        from hipengine.core.pm4.errors import Pm4InspectionError
        from hipengine.core.pm4.native import NativePm4Error

        options = dict(runtime=self.runtime, backend=self.backend,
                       gfx_arch=hip_target_arch_for_backend(self.backend))
        capture = dict(graph=graph, stream=self._graph_stream)
        self._pending_graph = 0
        try:
            native = self._want_native(remaining)
            if native:
                try:
                    submission = self._native_submission(graph, self._graph_stream, self._transport)
                except (Pm4InspectionError, NativePm4Error, OSError, CalledProcessError) as error:
                    if not self._auto_native:
                        raise
                    self._graph_fallback = str(error)
                else:
                    old, self._graph_exec = self._graph_exec, submission
                    if old is not None:
                        old.close()
                    return
            if self._graph_exec is None:
                try:
                    self._graph_exec = transport.create_graph_submission(
                        **options, **capture, transport='hipgraph')
                except RuntimeError as error:
                    self._graph_failed = True
                    self._graph_fallback = str(error)
                    return
            # Keep a short request's source graph for one later native
            # instantiation against the same stable staging and KV buffers.
            if self._auto_native and not native:
                self._pending_graph = graph
        finally:
            if not self._pending_graph:
                self.runtime.graph_destroy(graph)

    def _ensure_decode_graph(self, remaining_steps: int = 1):
        if self._graph_exec is not None:
            if self._pending_graph and self._want_native(remaining_steps):
                self._bind_decode_graph(self._pending_graph, remaining_steps)
            return self._graph_exec
        if self._graph_failed:
            return None
        rt = self.runtime
        try:
            stream = self._graph_stream = getattr(self, "_graph_stream", 0) or rt.stream_create()
            # One staging allocation [token, pos, key_end] (int64) so each
            # replay uploads its position-dependent inputs in a single copy.
            # Reused across threshold-crossing re-captures.
            if getattr(self, "_g_staging", None) is None:
                self._g_staging = malloc(24, runtime=rt)
            base = self._g_staging.ptr
            self._g_token = DeviceBuffer(ptr=base, nbytes=8)
            self._g_pos = DeviceBuffer(ptr=base + 8, nbytes=8)
            self._g_key_end = DeviceBuffer(ptr=base + 16, nbytes=8)
            self._g_staging_host = np.zeros(3, dtype=np.int64)
            self._softcap_host = np.empty(self.config.vocab_size, dtype=np.float32)
            # Warm every kernel on the capture stream outside capture.
            self._g_staging_host[:] = (13796, self._length, self._length + 1)
            copy_host_array_to_device(self._g_staging, self._g_staging_host, runtime=rt)
            self._decode_graph_body(stream)
            rt.stream_synchronize(stream)
            rt.stream_begin_capture(stream, mode=0)
            try:
                self._decode_graph_body(stream)
                graph = rt.stream_end_capture(stream)
            except BaseException:
                if rt.stream_is_capturing(stream):
                    rt.stream_end_capture(stream)
                raise
            if not graph:
                raise RuntimeError("decode graph capture produced no graph")
        except Exception as error:
            if not self._auto_native and self._transport != 'hipgraph':
                raise
            self._graph_failed = True
            self._graph_fallback = str(error)
            return None
        self._bind_decode_graph(graph, remaining_steps)
        return self._graph_exec

    def _decode_graph_body(self, stream: int) -> None:
        """Kernel-only decode sequence with graph-stable arguments.

        Position-dependent content lives in device staging buffers updated
        before each replay; the KV append and attention read the position and
        live extent from those buffers, so no kernel argument changes between
        steps. Mirrors the eager decode arithmetic exactly (fixed 64 splits).
        """

        from hipengine.kernels.hip_gfx1100.attention.muse_glimmer_decode_attention import (
            muse_glimmer_add_rmsnorm_rmsnorm,
            muse_glimmer_decode_attention_shared,
            muse_glimmer_qk_norm_rope_kv_append,
        )

        cfg, rt = self.config, self.runtime
        hidden = cfg.n_embd
        q_dim, kv_dim, d = cfg.qkv_dim, cfg.kv_dim, cfg.head_dim
        kw = {"stream": stream, "runtime": rt}

        self._embedding(
            self.loaded.weight("token_embd.weight"), self._g_token.ptr,
            self.hidden_a.ptr, rows=1, hidden_size=hidden,
            vocab_size=cfg.vocab_size, backend=self.backend, **kw,
        )
        gemma4_rmsnorm_weightless_bf16(
            self.hidden_a.ptr, self.hidden_b.ptr, 1, hidden, cfg.rms_eps, **kw
        )
        src, dst = self.hidden_b, self.hidden_a
        # Each residual boundary runs as one fused launch, bit-identical to
        # add_rmsnorm_scale -> rmsnorm: the branch post-norm + residual add,
        # then the next pre-norm (ffn_norm, the next layer's attn_norm, or
        # output_norm after the last layer) into ``normed``.
        gemma4_rmsnorm_f32w_bf16(
            src.ptr, self.loaded.ptr("blk.0.attn_norm.weight"), self.normed.ptr,
            1, hidden, cfg.rms_eps, **kw,
        )
        for layer in range(cfg.n_layers):
            p = f"blk.{layer}."
            is_swa = cfg.swa_pattern[layer]
            next_norm = (
                f"blk.{layer + 1}.attn_norm.weight"
                if layer + 1 < cfg.n_layers else "output_norm.weight"
            )
            self._decode_linears(self.normed.ptr, hidden, (
                (self.loaded.weight(p + "attn_q.weight"), self.q_bf16.ptr, q_dim),
                (self.loaded.weight(p + "attn_k.weight"), self.k_bf16.ptr, kv_dim),
                (self.loaded.weight(p + "attn_v.weight"), self.v_bf16.ptr, kv_dim),
                (self.loaded.weight(p + "attn_gate.weight"), self.gate_bf16.ptr, q_dim),
            ), waves=self._ATTN_GROUP_WAVES, kw=kw)
            # Fused bit-identical replacement for bf16_to_f32 x2 -> head-norm
            # rotary -> f32_to_bf16 x2 -> K/V append: rotated Q lands in the
            # decode-idle q_rot_f32 scratch (as BF16), K/V go to the cache row.
            k_cache, v_cache = self._kv[layer]
            q_rope = self.q_rot_f32
            muse_glimmer_qk_norm_rope_kv_append(
                self.q_bf16.ptr, self.k_bf16.ptr, self.v_bf16.ptr,
                self.loaded.ptr(p + "attn_q_norm.weight"),
                self.loaded.ptr(p + "attn_k_norm.weight"),
                (self.cos_table if is_swa else self.identity_cos).ptr,
                (self.sin_table if is_swa else self.identity_sin).ptr,
                self._g_pos.ptr, q_rope.ptr, k_cache.ptr, v_cache.ptr,
                eps=cfg.rms_eps, n_q_heads=cfg.n_heads, n_kv_heads=cfg.n_kv_heads,
                head_dim=d, max_positions=self.max_context, **kw,
            )
            muse_glimmer_decode_attention_shared(
                q_rope.ptr, k_cache.ptr, v_cache.ptr, self.attn_out.ptr,
                self.attn_partials.ptr,
                n_q_heads=cfg.n_heads, n_kv_heads=cfg.n_kv_heads,
                key_begin=0, key_end=self.max_context,
                split_keys=self._attn_split_config()[0], n_blocks=self._attn_split_config()[1],
                tokens=1, window=cfg.sliding_window if is_swa else 0,
                key_end_dev=self._g_key_end.ptr, gate_ptr=self.gate_bf16.ptr,
                scale=float(d) ** -0.5, **kw,
            )
            self._decode_linears(self.attn_out.ptr, q_dim, (
                (self.loaded.weight(p + "attn_output.weight"), self.attn_proj.ptr, hidden),
            ), waves=self._ATTN_OUTPUT_WAVES, kw=kw)
            muse_glimmer_add_rmsnorm_rmsnorm(
                self.attn_proj.ptr, src.ptr,
                self.loaded.ptr(p + "post_attention_norm.weight"),
                self.loaded.ptr(p + "ffn_norm.weight"), dst.ptr, self.normed.ptr,
                rows=1, hidden_size=hidden, post_eps=cfg.post_norm_eps,
                pre_eps=cfg.rms_eps, **kw,
            )
            src, dst = dst, src
            self._decode_linears(self.normed.ptr, hidden, (
                (self.loaded.weight(p + "ffn_gate.weight"), self.ff_gate.ptr, cfg.n_ff),
                (self.loaded.weight(p + "ffn_up.weight"), self.ff_up.ptr, cfg.n_ff),
            ), waves=self._FFN_GROUP_WAVES, kw=kw)
            silu_mul_separate_out_bf16(self.ff_gate.ptr, self.ff_up.ptr,
                                       self.ff_act.ptr, 1, cfg.n_ff, **kw)
            self._decode_linears(self.ff_act.ptr, cfg.n_ff, (
                (self.loaded.weight(p + "ffn_down.weight"), self.ff_out.ptr, hidden),
            ), waves=self._FFN_DOWN_WAVES, kw=kw)
            muse_glimmer_add_rmsnorm_rmsnorm(
                self.ff_out.ptr, src.ptr,
                self.loaded.ptr(p + "post_ffw_norm.weight"),
                self.loaded.ptr(next_norm), dst.ptr, self.normed.ptr,
                rows=1, hidden_size=hidden, post_eps=cfg.post_norm_eps,
                pre_eps=cfg.rms_eps, **kw,
            )
            src, dst = dst, src
        self._linear(self.loaded.weight("output.weight"), self.normed.ptr,
                     self.logits_bf16.ptr, 1, hidden, cfg.vocab_size,
                     output_dtype="bf16", backend=self.backend, **kw)
        from hipengine.kernels.hip_gfx1100.convert.cast import bf16_to_f32_logits

        bf16_to_f32_logits(
            self.logits_bf16.ptr, self.logits_f32.ptr, cfg.vocab_size,
            float(cfg.logit_scale), float(cfg.final_logit_softcapping or 0.0),
            **kw,
        )

    def _decode_step_graph(self, graph_exec, token_id: int) -> np.ndarray:
        rt = self.runtime
        pos = self._length
        self._g_staging_host[:] = (token_id, pos, pos + 1)
        copy_host_array_to_device(self._g_staging, self._g_staging_host, runtime=rt)
        try:
            graph_exec.launch(self._graph_stream)
            rt.stream_synchronize(self._graph_stream)
            copy_device_to_host(self._logits_host.ctypes.data, self.logits_f32, runtime=rt)
        except BaseException:
            # A submitted step may have written KV. Never retry it on HIP.
            self._decode_poisoned = True
            raise
        self.decode_launches[graph_exec.name] += 1
        self._record_history(np.asarray([token_id], dtype=np.int64), pos)
        self._length = pos + 1
        return self._logits_host.copy()

    # -- graph verify ------------------------------------------------------
    # On W7900 initial lowering cost 82 ms against 0.325 ms saved per tree.
    # Don't charge short-lived sessions for a second executable. There is one
    # eligible width and tap layout; keep its source only until upgrade/eviction.
    _TREE_WARMUP = 256
    _pending_tree: tuple[HipGraphSubmission, int] | None = None

    def verify_graph_stats(self, before: dict[str, int]) -> dict:
        return {'launches': {k: v - before[k] for k, v in self.verify_launches.items()},
                'fallback': self._verify_graph_fallback}

    def _release_verify_graphs(self) -> None:
        cache = getattr(self, '_verify_graph_exec', {})
        for key in tuple(cache):
            cache[key].close()
            del cache[key]
        if self._pending_tree is not None:
            self.runtime.graph_destroy(self._pending_tree[1])
            self._pending_tree = None

    def _bind_verify_graph(self, key: tuple, graph: int, *, native: bool) -> GraphSubmission:
        """Consume a capture, keeping a usable HIP executable until its replacement binds."""
        from hipengine.core.pm4 import transport
        from hipengine.core.pm4.errors import Pm4InspectionError
        from hipengine.core.pm4.native import NativePm4Error

        cache = self._verify_graph_exec
        previous = cache.get(key)
        # A queue opened by ordinary decode doesn't pay for lowering a tree.
        defer = native and self._auto_tree and previous is None and not self._tree_warmed
        retain = False
        try:
            if native and not defer:
                try:
                    submission = self._native_submission(graph, self._vg_stream, self._tree_transport)
                except (Pm4InspectionError, NativePm4Error, OSError, CalledProcessError) as error:
                    if not self._auto_tree:
                        raise
                    self._verify_graph_fallback = str(error)
                    if previous is not None:
                        return previous
                else:
                    if previous is not None:
                        try:
                            previous.close()
                        except BaseException:
                            self._decode_poisoned = True
                            submission.close()
                            raise
                    self._tree_warmed = True
                    cache[key] = submission
                    return submission
            submission = transport.create_graph_submission(
                runtime=self.runtime, backend=self.backend, gfx_arch=hip_target_arch_for_backend(self.backend),
                graph=graph, stream=self._vg_stream, transport='hipgraph')
            cache[key] = submission
            if defer:
                self._pending_tree = submission, graph
                retain = True
            return submission
        finally:
            if not retain:
                self.runtime.graph_destroy(graph)

    def _ensure_verify_graph(self, tokens: int, tap_layers: tuple[int, ...], *, tree=False, draft_rows=0):
        """Capture block verification by arithmetic and row count; replay
        removes the per-cycle host dispatch bubble (~740 eager launches, ~7 ms).
        Returns an owned submission or None (eager verify remains the fallback).
        Chains and trees use separate graphs per (tokens, tap_layers).
        Positions, live extent and ancestor rows are staged before replay;
        different trees of the same width share a graph.
        """

        key = (int(tokens), tuple(map(int, tap_layers)))
        if self._int8_verify is not None:
            key += ('uniform_int8',)
        if tree:
            key += ('tree',)
        if draft_rows:
            key += ('solospec', int(draft_rows))
        cache = getattr(self, "_verify_graph_exec", None)
        if cache is None:
            cache = self._verify_graph_exec = {}
        if key in cache:
            submission = cache[key]
            pending = self._pending_tree
            if pending is not None and pending[0] is submission and pending[0].launches >= self._TREE_WARMUP:
                self._pending_tree = None
                return self._bind_verify_graph(key, pending[1], native=True)
            return submission
        if getattr(self, "_verify_graph_failed", False):
            return None
        if not 2 <= tokens <= min(self._MAX_VERIFY_ROWS, self.prefill_chunk):
            return None
        # The fixed tap buffer is laid out for one tap_layers configuration;
        # a different one takes the eager path rather than re-laying it out.
        if getattr(self, "_vg_tap_layers", None) is not None and key[1] != self._vg_tap_layers:
            return None
        native = (tree and tokens == 16 and self._int8_verify is not None
                  and self._tree_transport != 'hipgraph')
        rt = self.runtime
        prev_exact = getattr(self, "_exact_multirow", False)
        try:
            from hipengine.kernels.hip_gfx1100.attention.muse_glimmer_decode_attention import (  # noqa: F401
                muse_glimmer_decode_attention_shared, muse_glimmer_qk_norm_rope_kv_append,
            )

            cfg = self.config
            hidden = cfg.n_embd
            n_taps = len(key[1])
            stream = self._vg_stream = getattr(self, "_vg_stream", 0) or rt.stream_create()
            self._ensure_vg_inputs()
            if getattr(self, "_vg_tap_buf", None) is None:
                self._vg_tap_buf = malloc(
                    self._MAX_VERIFY_ROWS * max(n_taps, 1) * hidden * 4, runtime=rt)
                self._vg_logits_buf = malloc(
                    self._MAX_VERIFY_ROWS * cfg.vocab_size * 4, runtime=rt)
                self._vg_tap_layers = key[1]
            self._exact_multirow = True
            # Warm every kernel on the capture stream outside capture.
            self._vg_stage_inputs(np.zeros(tokens, dtype=np.int64), self._length, tokens)
            self._verify_graph_body(stream, tokens, key[1], tree=tree, draft_rows=draft_rows)
            rt.stream_synchronize(stream)
            rt.stream_begin_capture(stream, mode=0)
            try:
                self._verify_graph_body(stream, tokens, key[1], tree=tree, draft_rows=draft_rows)
                graph = rt.stream_end_capture(stream)
            except BaseException:
                if rt.stream_is_capturing(stream):
                    rt.stream_end_capture(stream)
                raise
            if not graph:
                raise RuntimeError("verify graph capture produced no graph")
            return self._bind_verify_graph(key, graph, native=native)
        except Exception as error:
            if native and not self._auto_tree:
                raise  # An explicit transport error must not disable or downgrade later trees.
            self._verify_graph_fallback = str(error)
            self._verify_graph_failed = True
            return None
        finally:
            self._exact_multirow = prev_exact

    def _ensure_vg_inputs(self) -> None:
        if getattr(self, '_vg_inputs', None) is not None:
            return
        # Stable graph offsets: int64 key end, IDs, positions, then int32 paths.
        width = self._MAX_VERIFY_ROWS
        host = np.zeros(1 + 2 * width + width * (width + 1) // 2, dtype=np.int64)
        self._vg_inputs = malloc(host.nbytes, runtime=self.runtime)
        self._vg_host = host
        self._vg_ids_ptr = self._vg_inputs.ptr + 8
        self._vg_positions_ptr = self._vg_ids_ptr + width * 8
        self._vg_paths_ptr = self._vg_positions_ptr + width * 8
        self._vg_paths_host = host[1 + 2 * width:].view(np.int32)

    def _vg_stage_inputs(self, ids: np.ndarray, pos: int, tokens: int, positions=None) -> None:
        host = self._vg_host
        host[0] = pos + tokens
        host[1:1 + tokens] = ids
        start = 1 + self._MAX_VERIFY_ROWS
        host[start:start + tokens] = np.arange(pos, pos + tokens) if positions is None else positions
        copy_host_array_to_device(self._vg_inputs, host, runtime=self.runtime)

    def _verify_graph_body(self, stream: int, tokens: int, tap_layers: tuple[int, ...], *, tree=False,
                           draft_rows=0) -> None:
        """Kernel-only verification with graph-stable arguments.

        Mirrors the ``exact_multirow`` branch of ``_forward_block`` launch for
        launch (bit-identical row-independent projections + shared-row attention
        + fused residual boundaries). IDs, positions, paths and the live key
        end share one ``_vg_inputs`` allocation uploaded
        before replay; tap and logits land in fixed buffers. No host work.
        The last ``draft_rows`` rows take the SoloSpec adapter.
        """

        from hipengine.kernels.hip_gfx1100.attention.muse_glimmer_decode_attention import (
            muse_glimmer_qk_norm_rope_kv_append,
        )
        from hipengine.kernels.hip_gfx1100.convert.cast import bf16_to_f32

        cfg, rt = self.config, self.runtime
        hidden = cfg.n_embd
        d = cfg.head_dim
        kw = {"stream": stream, "runtime": rt}
        tap_index = {int(layer): i for i, layer in enumerate(tap_layers)}

        self._embedding(
            self.loaded.weight("token_embd.weight"), self._vg_ids_ptr,
            self.hidden_a.ptr, rows=tokens, hidden_size=hidden,
            vocab_size=cfg.vocab_size, backend=self.backend, **kw,
        )
        gemma4_rmsnorm_weightless_bf16(
            self.hidden_a.ptr, self.hidden_b.ptr, tokens, hidden, cfg.rms_eps, **kw)
        src, dst = self.hidden_b, self.hidden_a
        gemma4_rmsnorm_f32w_bf16(
            src.ptr, self.loaded.ptr("blk.0.attn_norm.weight"), self.normed.ptr,
            tokens, hidden, cfg.rms_eps, **kw)
        self._attention_linears('blk.0.', tokens, kw)
        for layer in range(cfg.n_layers):
            p = f"blk.{layer}."
            is_swa = cfg.swa_pattern[layer]
            if draft_rows:
                self._draft_qkv_delta(layer, tokens, draft_rows, kw)
            if layer in tap_index:
                slot = tap_index[layer]
                bf16_to_f32(
                    src.ptr, self._vg_tap_buf.ptr + slot * tokens * hidden * 4,
                    tokens * hidden, **kw)
            k_cache, v_cache = self._kv[layer]
            muse_glimmer_qk_norm_rope_kv_append(
                self.q_bf16.ptr, self.k_bf16.ptr, self.v_bf16.ptr,
                self.loaded.ptr(p + "attn_q_norm.weight"),
                self.loaded.ptr(p + "attn_k_norm.weight"),
                (self.cos_table if is_swa else self.identity_cos).ptr,
                (self.sin_table if is_swa else self.identity_sin).ptr,
                self._vg_positions_ptr, self.q_rot_f32.ptr, k_cache.ptr, v_cache.ptr,
                eps=cfg.rms_eps, n_q_heads=cfg.n_heads, n_kv_heads=cfg.n_kv_heads,
                head_dim=d, max_positions=self.max_context, tokens=tokens, tree=tree, **kw)
            self._verify_attention(
                self.loaded.weight(p + 'attn_output.weight'), k_cache.ptr, v_cache.ptr, tokens,
                self.max_context, cfg.sliding_window if is_swa else 0, key_end_dev=self._vg_inputs.ptr,
                paths_ptr=self._vg_paths_ptr if tree else 0, stream=stream,
            )
            if draft_rows:
                self._draft_output_delta(layer, tokens, draft_rows, kw)
            self._verify_ffn(layer, src, dst, tokens, kw)
        if draft_rows:
            from hipengine.kernels.hip_gfx1100.speculative.solospec import drop_logit

            drop_logit(self.logits_bf16.ptr, cfg.vocab_size, self._draft_adapter.mask_token_id,
                       first=tokens - draft_rows, rows=draft_rows, **kw)
        if tree:
            return  # Greedy tree replay applies the logit transform in argmax.
        from hipengine.kernels.hip_gfx1100.convert.cast import bf16_to_f32_logits

        bf16_to_f32_logits(
            self.logits_bf16.ptr, self._vg_logits_buf.ptr,
            tokens * cfg.vocab_size,
            float(cfg.logit_scale), float(cfg.final_logit_softcapping or 0.0),
            **kw,
        )

    def _verify_with_taps_graph(self, graph_exec: GraphSubmission, ids: np.ndarray,
                                tap_layers: Sequence[int], *, greedy: bool = False,
                                tap_destination: DeviceBuffer | None = None,
                                positions=None,
                                ) -> tuple[np.ndarray, np.ndarray | None]:
        rt = self.runtime
        cfg = self.config
        tokens = int(ids.size)
        pos = self._length
        hidden = cfg.n_embd
        n_taps = len(tap_layers)
        if tap_destination is not None and tap_destination.nbytes < n_taps * tokens * hidden * 2:
            raise ValueError("draft tap destination is too small")
        self._vg_stage_inputs(ids, pos, tokens, positions)
        graph_exec.launch(self._vg_stream)
        self.verify_launches[graph_exec.name] += 1
        result = self._vg_logits_buf
        if greedy:
            from hipengine.kernels.hip_gfx1100.linear.lm_head import (
                argmax_bf16_logits_rows_i32, argmax_f32_rows_i32, lm_head_argmax_stage1_blocks,
            )
            if not hasattr(self, "_vg_argmax"):
                size = self._MAX_VERIFY_ROWS * lm_head_argmax_stage1_blocks(cfg.vocab_size) * 4
                self._vg_argmax = tuple(self._scratch.alloc(n, rt) for n in (
                    size, size, self._MAX_VERIFY_ROWS * 4,
                ))
            values, indices, result = self._vg_argmax
            if positions is not None:
                argmax_bf16_logits_rows_i32(
                    self.logits_bf16.ptr, values.ptr, indices.ptr, result.ptr, None,
                    tokens, cfg.vocab_size, scale=float(cfg.logit_scale),
                    cap=float(cfg.final_logit_softcapping or 0.0), stream=self._vg_stream, runtime=rt,
                )
            else:
                argmax_f32_rows_i32(
                    self._vg_logits_buf.ptr, values.ptr, indices.ptr, result.ptr, None,
                    tokens, cfg.vocab_size, stream=self._vg_stream, runtime=rt,
                )
        if tap_destination is not None:
            from hipengine.kernels.hip_gfx1100.speculative.dspine import dspine_concat_taps

            dspine_concat_taps(
                [self._vg_tap_buf.ptr + i * tokens * hidden * 4 for i in range(n_taps)],
                tap_destination.ptr, tokens, hidden, stream=self._vg_stream, runtime=rt,
            )
        rt.stream_synchronize(self._vg_stream)
        logits = (np.empty(tokens, dtype=np.int32) if greedy else
                  np.empty((tokens, cfg.vocab_size), dtype=np.float32))
        copy_device_to_host(logits.ctypes.data, DeviceBuffer(result.ptr, logits.nbytes), runtime=rt)
        tap_host = None
        if tap_destination is None and n_taps:
            staging = np.empty((n_taps, tokens, hidden), dtype=np.float32)
            copy_device_to_host(staging.ctypes.data, DeviceBuffer(self._vg_tap_buf.ptr, staging.nbytes), runtime=rt)
            tap_host = np.ascontiguousarray(staging.transpose(1, 0, 2))
        # Branch rows are scratch until the winning path is compacted.
        if positions is None:
            self._record_history(ids, pos)
            self._length = pos + tokens
        return logits, tap_host

    # -- speculative (DFlash) surface --------------------------------------
    def prefill_with_taps(
        self, token_ids: Sequence[int], tap_layers: Sequence[int],
        tap_sink: Callable[[np.ndarray, int], None] | None = None,
        *, start: int = 0, check_stop: Callable[[], None] | None = None,
        staged_sink: tuple[DeviceBuffer, Callable[[int, int], None]] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """``prefill_with_taps_steps`` in one go."""

        return drained(self.prefill_with_taps_steps(token_ids, tap_layers, tap_sink, start=start, check_stop=check_stop,
                                                    staged_sink=staged_sink))

    def prefill_with_taps_steps(
        self, token_ids: Sequence[int], tap_layers: Sequence[int],
        tap_sink: Callable[[np.ndarray, int], None] | None = None,
        *, start: int = 0, check_stop: Callable[[], None] | None = None,
        staged_sink: tuple[DeviceBuffer, Callable[[int, int], None]] | None = None,
    ) -> Generator[int, None, tuple[np.ndarray, np.ndarray]]:
        """Prompt pass capturing layer-input taps; returns (last logits, taps).

        ``taps`` is [n_tokens, len(tap_layers), n_embd] F32 in tap_layers order
        (the DFlash feature-fusion input). With ``tap_sink`` each prefill
        chunk's taps go to ``tap_sink(taps, position_offset)`` as they are
        produced and the returned taps are empty: the whole-prompt array is
        n_taps * n_embd * 4 bytes per token (~35 GB of host memory at 256K).
        With ``staged_sink=(buffer, consume)``, fitting chunks instead write
        BF16 rows directly into the borrowed device buffer. ``consume(count,
        position_offset)`` runs before reuse. ``tap_sink`` remains the host
        fallback for unsupported kernels or larger chunks. ``start`` resumes
        after a cached prefix as in :meth:`prefill_steps`. Yields how many tokens have been read after each chunk.
        """

        self._require_open()
        ids = np.asarray(token_ids, dtype=np.int64)
        if ids.ndim != 1 or ids.size == 0:
            raise ValueError("prefill needs a non-empty 1-D token sequence")
        if ids.size > self.max_context:
            raise ValueError("prompt exceeds the KV cache")
        tap_layers = tuple(map(int, tap_layers))
        if len(set(tap_layers)) != len(tap_layers) or any(i < 0 or i >= self.config.n_layers for i in tap_layers):
            raise ValueError('prompt tap layers must be distinct layer inputs within the target')
        copy_rows = None
        if staged_sink is not None:
            if tap_sink is None:
                raise ValueError('staged prompt taps require a host fallback')
            destination, consume = staged_sink
            if tap_layers and is_registered(KernelKey(self.backend, 'bf16_copy_strided_rows', 'bf16')):
                copy_rows = resolve(backend=self.backend, layer='bf16_copy_strided_rows', quant='bf16')
        self._begin_prefill(ids, int(start))
        logits: np.ndarray | None = None
        tap_chunks: list[np.ndarray] = []
        for begin, end in self._prefill_chunks(ids.size, int(start), check_stop):
            rows, hidden = end - begin, self.config.n_embd
            stride = len(tap_layers) * hidden
            staged = copy_rows is not None and rows * stride * 2 <= destination.nbytes

            def write_tap(src, slot, rows=rows, stride=stride):
                copy_rows(src, destination.ptr, rows, hidden, stride, slot * hidden, runtime=self.runtime)

            with self._prefill_context():
                logits, taps = self._forward_block(
                    ids[begin:end], position_offset=begin, tap_layers=tap_layers, tap_writer=write_tap if staged else None,
                )
                if staged:
                    consume(rows, begin)
                elif tap_sink is not None:
                    tap_sink(taps, begin)
                else:
                    tap_chunks.append(taps)
            yield end
        assert logits is not None
        if tap_sink is not None:
            return logits, np.empty((0, len(tap_layers), self.config.n_embd), np.float32)
        return logits, np.concatenate(tap_chunks, axis=0)

    def decode_with_taps(
        self, token_id: int, tap_layers: Sequence[int]
    ) -> tuple[np.ndarray, np.ndarray]:
        self._require_open()
        if self._length >= self.max_context:
            raise ValueError("the KV cache is full")
        logits, taps = self.verify_with_taps([int(token_id)], tap_layers)
        return logits[0], taps

    def can_verify_tree(self, tap_layers, rows: int = 8) -> bool:
        """The graph owns a fixed tap layout shared by all verification widths."""
        layout = getattr(self, '_vg_tap_layers', None)
        return (min(self.prefill_chunk, self._MAX_VERIFY_ROWS) >= rows and self._images is None
                and not getattr(self, '_verify_graph_failed', False)
                and (layout is None or layout == tuple(tap_layers)))

    def verify_tree_greedy(self, batch, tap_layers, tap_destination: DeviceBuffer):
        """Verify one rooted tree, publishing only its target-selected path."""
        from hipengine.kernels.hip_gfx1100.attention.muse_glimmer_decode_attention import (
            muse_glimmer_compact_path,
        )

        self._require_open()
        n, start, rt = batch.rows, self._length, self.runtime
        if (batch.root_rows != (0,) or len(batch.request_ids) != 1 or not all(batch.active_mask)
                or self._images is not None or not 1 <= len(tap_layers) <= 5
                or len(set(tap_layers)) != len(tap_layers)
                or min(tap_layers) < 0 or max(tap_layers) >= self.config.n_layers
                or not 2 <= n <= min(self._MAX_VERIFY_ROWS, self.prefill_chunk, self.max_context - start)
                or max(batch.tokens) >= self.config.vocab_size):
            raise ValueError('expected one live text tree fitting the verification scratch and cache')
        paths = np.zeros((n, n + 1), dtype=np.int32)
        for row, parent in enumerate(batch.parent_rows):
            if parent >= 0:
                paths[row] = paths[parent]
            paths[row, 0] += 1
            paths[row, paths[row, 0]] = row
            if batch.positions[row] != start + paths[row, 0] - 1:
                raise ValueError('tree position does not follow its parent')
        self._cross_attn_split_threshold()
        self._ensure_vg_inputs()
        self._vg_paths_host[:paths.size] = paths.ravel()
        if tap_destination.nbytes < n * len(tap_layers) * self.config.n_embd * 2:
            raise ValueError('draft tap destination is too small')
        with self._dense_iq_context():
            graph = self._ensure_verify_graph(n, tuple(tap_layers), tree=True)
            if graph is None:
                raise RuntimeError('Glimmer tree verification requires a compatible verify graph')
            ids = np.asarray(batch.tokens, dtype=np.int64)
            try:
                picks, _ = self._verify_with_taps_graph(
                    graph, ids, tap_layers, greedy=True, tap_destination=tap_destination,
                    positions=batch.positions,
                )
            except BaseException:
                self._decode_poisoned = True
                raise
        result = batch.accept_from_top1(picks)
        leaf = result.selected_candidate_rows[0]
        path = paths[leaf, 1:1 + paths[leaf, 0]]
        if leaf + 1 != len(path):
            try:
                muse_glimmer_compact_path(
                    self._tree_caches(), tap_destination.ptr, self._vg_paths_ptr + leaf * paths.strides[0],
                    start, len(self._kv) * 2, self.config.kv_dim, self.config.n_embd * len(tap_layers),
                    stream=self._vg_stream, runtime=rt,
                )
                rt.stream_synchronize(self._vg_stream)
            except BaseException:
                self._decode_poisoned = True
                raise
        self._record_history(ids[path], start)
        self._length = start + len(path)
        return result

    # -- SoloSpec: the target drafts its own next block --------------------
    _draft_adapter: Any = None

    @property
    def draft_adapter(self) -> Any:
        return self._draft_adapter

    def attach_draft_adapter(self, adapter: Any) -> None:
        """Own a SoloSpec adapter. Captured graphs read it until the session closes."""
        self._require_open()
        if self._draft_adapter is not None:
            raise RuntimeError('a draft adapter is already attached')
        self._solo_h = self._scratch.alloc(self._MAX_VERIFY_ROWS * 3 * adapter.rank * 4, self.runtime)
        self._draft_adapter = adapter

    def _draft_delta(self, a, segments, hidden, tokens, rows, kw) -> None:
        from hipengine.kernels.hip_gfx1100.speculative.solospec import lora_down, lora_up

        adapter, first, h = self._draft_adapter, tokens - rows, self._solo_h.ptr
        lora_down(self._int8_verify.work, a, h, block_rows=tokens, first=first, rows=rows, hidden=hidden,
                  rank=len(segments) * adapter.rank, **kw)
        lora_up(h, segments, first=first, rows=rows, rank=adapter.rank, scale=adapter.scale, **kw)

    def _draft_qkv_delta(self, layer, tokens, rows, kw) -> None:
        """Adapt Q, K and V while the workspace still holds their shared input."""
        cfg, factors = self.config, self._draft_adapter.layers[layer]
        outputs = ((self.q_bf16.ptr, cfg.qkv_dim), (self.k_bf16.ptr, cfg.kv_dim), (self.v_bf16.ptr, cfg.kv_dim))
        self._draft_delta(factors.qkv_a, [(b, *out) for b, out in zip(factors.qkv_b, outputs)],
                          cfg.n_embd, tokens, rows, kw)

    def _draft_output_delta(self, layer, tokens, rows, kw) -> None:
        cfg, factors = self.config, self._draft_adapter.layers[layer]
        self._draft_delta(factors.out_a, [(factors.out_b, self.attn_proj.ptr, cfg.n_embd)],
                          cfg.qkv_dim, tokens, rows, kw)

    def can_draft_packed(self, rows: int) -> bool:
        """Every adapted projection must read the shared INT8 workspace."""
        cfg = self.config
        return (self._draft_adapter is not None and self._images is None
                and rows <= min(self._MAX_VERIFY_ROWS, self.prefill_chunk)
                and not getattr(self, '_verify_graph_failed', False)
                and all(self.loaded.weight(f'blk.{i}.{name}.weight').spec.uniform_t16
                        for i in range(cfg.n_layers)
                        for name in ('attn_q', 'attn_k', 'attn_v', 'attn_gate', 'attn_output')))

    _SOLO_TOP_K = 8

    def verify_and_draft(self, proposal: Proposal, draft_rows: int, *,
                         logits: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Check a proposal tree and draft the positions after its root in one pass.

        Returns the target's choice after each proposal row (with ``logits``, its
        FP32 logits there), then the adapted model's top-k ids and logits for
        positions 1..``draft_rows`` after the root. Nothing is committed: call
        :meth:`commit_path` with the rows to keep. Draft rows see the likeliest
        chain and each other, as in training, never the alternatives.
        """
        self._require_open()
        checked, start = len(proposal.tokens), self._length
        n = checked + draft_rows
        if self._int8_verify is None or not self.can_draft_packed(n):
            raise NotImplementedError('SoloSpec needs INT8 verification and uniform Q4_K attention projections')
        if draft_rows < 1 or start + n > self.max_context:
            raise ValueError('the packed block needs draft rows and room in the cache')
        self._cross_attn_split_threshold()
        self._ensure_vg_inputs()
        paths = np.zeros((n, n + 1), dtype=np.int32)
        for row, parent in enumerate(proposal.parents):
            if parent >= 0:
                paths[row] = paths[parent]
            paths[row, 0] += 1
            paths[row, paths[row, 0]] = row
        seen = np.r_[:proposal.chain, checked:n]
        paths[checked:, 0] = seen.size
        paths[checked:, 1:1 + seen.size] = seen
        self._vg_paths_host[:paths.size] = paths.ravel()
        positions = start + np.r_[proposal.depths(), 1:1 + draft_rows]
        ids = np.r_[np.asarray(proposal.tokens, dtype=np.int64),
                    np.full(draft_rows, self._draft_adapter.mask_token_id)]
        with self._dense_iq_context():
            graph = self._ensure_verify_graph(n, (), tree=True, draft_rows=draft_rows)
        if graph is None:
            raise RuntimeError(f'SoloSpec needs a captured graph: {self._verify_graph_fallback}')
        try:
            picks, _ = self._verify_with_taps_graph(graph, ids, (), greedy=True, positions=positions)
            if logits:
                picks = np.empty((checked, self.config.vocab_size), dtype=np.float32)
                self._solo_logits(0, checked)
                self.runtime.stream_synchronize(self._vg_stream)
                copy_device_to_host(picks.ctypes.data, DeviceBuffer(self._vg_logits_buf.ptr, picks.nbytes),
                                    runtime=self.runtime)
            top_ids, top_logits = self._draft_top_k(checked, draft_rows)
        except BaseException:
            self._decode_poisoned = True
            raise
        self._solo_block = ids[:checked], paths[:checked]
        return picks[:checked], top_ids, top_logits

    def _solo_logits(self, first: int, rows: int) -> None:
        from hipengine.kernels.hip_gfx1100.convert.cast import bf16_to_f32_logits

        cfg = self.config
        bf16_to_f32_logits(self.logits_bf16.ptr + first * cfg.vocab_size * 2, self._vg_logits_buf.ptr,
                           rows * cfg.vocab_size, float(cfg.logit_scale),
                           float(cfg.final_logit_softcapping or 0.0), stream=self._vg_stream, runtime=self.runtime)

    def _draft_top_k(self, first: int, rows: int) -> tuple[np.ndarray, np.ndarray]:
        from hipengine.kernels.hip_gfx1100.speculative.dflash2 import dflash2_top16_rows

        cfg, rt, k, stream = self.config, self.runtime, self._SOLO_TOP_K, self._vg_stream
        if not hasattr(self, '_solo_top'):
            self._solo_top = self._scratch.alloc(self._MAX_VERIFY_ROWS * k * 8, rt)
        size = rows * k * 4
        self._solo_logits(first, rows)
        dflash2_top16_rows(self._vg_logits_buf.ptr, self._solo_top.ptr, self._solo_top.ptr + size,
                           rows, cfg.vocab_size, k, stream=stream, runtime=rt)
        rt.stream_synchronize(stream)
        host = np.empty((2, rows, k), dtype=np.int32)
        copy_device_to_host(host.ctypes.data, DeviceBuffer(self._solo_top.ptr, host.nbytes), runtime=rt)
        return host[0], host[1].view(np.float32)

    def commit_path(self, rows: Sequence[int]) -> None:
        """Keep one root-to-leaf path of the last packed block, closing any gaps in the cache."""
        ids, paths = self._solo_block
        leaf = rows[-1]
        if list(rows) != paths[leaf, 1:1 + paths[leaf, 0]].tolist():
            raise ValueError('expected a path from the root of the last proposal')
        if leaf + 1 != len(rows):
            from hipengine.kernels.hip_gfx1100.attention.muse_glimmer_decode_attention import (
                muse_glimmer_compact_path,
            )

            try:
                muse_glimmer_compact_path(self._tree_caches(), 0, self._vg_paths_ptr + leaf * paths.strides[0], self._length,
                                          len(self._kv) * 2, self.config.kv_dim, 0,
                                          stream=self._vg_stream, runtime=self.runtime)
                self.runtime.stream_synchronize(self._vg_stream)
            except BaseException:
                self._decode_poisoned = True
                raise
        self._record_history(ids[list(rows)], self._length)
        self._length += len(rows)

    def _tree_caches(self) -> int:
        """Device table of every layer's K and V cache."""
        if not hasattr(self, '_tree_cache'):
            pointers = np.asarray([b.ptr for pair in self._kv for b in pair], dtype=np.uintp)
            cache = self._scratch.alloc(pointers.nbytes, self.runtime)
            copy_host_array_to_device(cache, pointers, runtime=self.runtime)
            self._tree_cache = cache
        return self._tree_cache.ptr

    def verify_greedy_with_taps(
        self, token_ids: Sequence[int], tap_layers: Sequence[int], *,
        tap_destination: DeviceBuffer | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Return picks and host taps, or None for taps staged directly on device."""
        return self._verify(token_ids, tap_layers, greedy=True, tap_destination=tap_destination)

    def verify_with_taps(
        self, token_ids: Sequence[int], tap_layers: Sequence[int], *,
        tap_destination: DeviceBuffer | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Return logits and host taps, or None for taps staged directly on device."""
        return self._verify(token_ids, tap_layers, greedy=False, tap_destination=tap_destination)

    def _verify(
        self, token_ids: Sequence[int], tap_layers: Sequence[int], *, greedy: bool,
        tap_destination: DeviceBuffer | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Append a draft block; return (logits for every row, taps).

        Outside the explicit uniform_verification scope, the whole block runs in one forward whose
        projections use the bit-identical row-independent decode owners
        (weight-amortized rowtile / row-independent GEMV) and whose attention
        is decode-equivalent (per-row causal+SWA clamp at the decode split
        count). Each row's KV and logits therefore equal true AR decode
        bit-for-bit, while the weight reads amortize across the block. The
        caller compares each row's argmax against the draft and ``truncate``s
        to the accepted prefix (+1 corrected token).
        """

        self._require_open()
        self._cross_attn_split_threshold()
        ids = np.asarray(token_ids, dtype=np.int64)
        if ids.ndim != 1 or ids.size == 0:
            raise ValueError("verify needs a non-empty block")
        if self._length + ids.size > self.max_context:
            raise ValueError("verify block overruns the KV cache")
        if self._int8_verify is not None and ids.size > min(self._MAX_VERIFY_ROWS, self.prefill_chunk):
            raise ValueError('block exceeds INT8 verification workspace')
        with self._dense_iq_context():
            if self._images is None:
                graph = self._ensure_verify_graph(int(ids.size), tuple(map(int, tap_layers)))
                if graph is not None:
                    return self._verify_with_taps_graph(
                        graph, ids, tap_layers, greedy=greedy,
                        tap_destination=tap_destination if 1 <= len(tap_layers) <= 5 else None,
                    )
            logits, taps = self._forward_block(
                ids, position_offset=self._length, tap_layers=tap_layers,
                all_logits=True, exact_multirow=True,
            )
        if greedy:
            logits = np.argmax(logits, axis=1).astype(np.int32)
        return np.asarray(logits), np.asarray(taps)

    def truncate(self, length: int) -> None:
        """Roll the KV back to ``length`` (contiguous cache: data beyond is
        overwritten by the next append)."""

        self._require_open()
        if not 0 <= length <= self._length:
            raise ValueError("truncate must move the length backward")
        self._length = int(length)
        self._history_valid = min(self._history_valid, self._length)

    # -- context snapshots -------------------------------------------------
    @property
    def kv_geometry(self) -> dict[str, int]:
        return {"n_layers": int(self.config.n_layers), "kv_dim": int(self.config.kv_dim)}

    # What prompt reuse needs to know. See ``PromptSession`` in ``kvcache/prompt_reuse.py``.
    stays = True

    @property
    def prefill_rows(self) -> int:
        """The projections depend on a chunk's row count, so only whole chunks repeat a cold prefill's arithmetic."""

        return self.prefill_chunk

    @property
    def held_tokens(self) -> tuple[np.ndarray, np.ndarray]:
        return self.history, self.history_tags

    def kv_rows(self) -> list[KVRows]:
        return [KVRows(buf.ptr, self.config.kv_dim * 2, self.max_context) for pair in self._kv for buf in pair]

    # A drafter that keeps rows of the same prompts sets this.
    drafter_rows: Any = None

    def other_state(self) -> tuple[Any, ...]:
        return () if self.drafter_rows is None else (self.drafter_rows,)

    def resume(self, tokens: Sequence[int], tags: np.ndarray | None = None) -> None:
        """Continue after ``tokens``, whose rows are in place."""

        self._require_open()
        end = len(tokens)
        if end > self.max_context:
            raise ValueError("the tokens exceed the resident context")
        self._history[:end] = tokens
        self._history_tags[:end] = 0 if tags is None else tags[:end]
        self._length = self._history_valid = end

    def save_kv(self, path: Path) -> int:
        """Write the reusable prefix's KV (see ``muse_glimmer_context``); returns its rows."""

        from hipengine.runtime.muse_glimmer_context import write_kv

        self._require_open()
        rows = int(self.history.size)
        write_kv(Path(path), self._kv, rows, self.config.kv_dim * 2, runtime=self.runtime)
        return rows

    def load_kv(
        self,
        path: Path,
        tokens: np.ndarray,
        *,
        visual_tags: np.ndarray | None = None,
    ) -> None:
        """Restore ``save_kv`` output whose positions hold ``tokens``.

        ``visual_tags`` restores the content tags of a snapshot taken with
        images; omitted or zero tags keep the conservative text-snapshot path.
        """

        from hipengine.runtime.muse_glimmer_context import read_kv

        self._require_open()
        ids = np.asarray(tokens, dtype=np.int64)
        if ids.ndim != 1 or ids.size > self.max_context:
            raise ValueError(
                f"a {ids.size}-token snapshot does not fit the {self.max_context}-token cache"
            )
        restored_tags = None
        if visual_tags is not None:
            restored_tags = np.asarray(visual_tags, dtype=np.uint64).reshape(-1)
            if restored_tags.size != ids.size:
                raise ValueError("snapshot visual tags must match its token count")
        self._length = 0
        self._history_valid = 0
        read_kv(Path(path), self._kv, ids.size, self.config.kv_dim * 2, runtime=self.runtime)
        self._history[:ids.size] = ids
        tags = getattr(self, "_history_tags", None)
        if tags is None:
            tags = self._history_tags = np.zeros(self.max_context, dtype=np.uint64)
        tags[:] = 0
        if restored_tags is not None:
            tags[:ids.size] = restored_tags
        self._length = self._history_valid = int(ids.size)

    def _forward_block(
        self, ids: np.ndarray, *, position_offset: int,
        tap_layers: Sequence[int] | None = None, all_logits: bool = False,
        exact_multirow: bool = False, tap_writer: Callable[[int, int], None] | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None] | np.ndarray:
        cfg, rt = self.config, self.runtime
        # Verification uses decode attention splits. Only the fast verifier
        # substitutes INT8 arithmetic for eligible decode projections.
        self._exact_multirow = bool(exact_multirow)
        tokens = int(ids.size)
        keys = position_offset + tokens
        if keys > self.max_context:
            raise ValueError("block overruns the KV cache")
        hidden = cfg.n_embd
        q_dim, d = cfg.qkv_dim, cfg.head_dim

        self._ids_host[:tokens] = ids
        copy_host_array_to_device(self.token_ids, self._ids_host[:tokens], runtime=rt)
        self._pos_host[:tokens] = np.arange(
            position_offset, position_offset + tokens, dtype=np.int64
        )
        copy_host_array_to_device(self.positions, self._pos_host[:tokens], runtime=rt)

        self._embedding(
            self.loaded.weight("token_embd.weight"),
            self.token_ids.ptr,
            self.hidden_a.ptr,
            rows=tokens,
            hidden_size=hidden,
            vocab_size=cfg.vocab_size,
            backend=self.backend,
            runtime=rt,
        )
        if self._images is not None:
            from hipengine.core.memory import DeviceBuffer
            from hipengine.loading.materialize import float_array_to_bf16_bits

            for offset, rows in self._images.runs(position_offset, tokens):
                bits = float_array_to_bf16_bits(rows)
                copy_host_array_to_device(
                    DeviceBuffer(self.hidden_a.ptr + offset * hidden * 2, bits.nbytes), bits, runtime=rt,
                )
        gemma4_rmsnorm_weightless_bf16(
            self.hidden_a.ptr, self.hidden_b.ptr, tokens, hidden,
            cfg.rms_eps, runtime=rt,
        )
        src, dst = self.hidden_b, self.hidden_a

        tap_index = {int(layer): i for i, layer in enumerate(tap_layers or ())}
        tap_buf = None
        if tap_index and tap_writer is None:
            from hipengine.kernels.hip_gfx1100.convert.cast import bf16_to_f32

            n_taps = len(tap_layers)
            tap_buf = malloc(tokens * n_taps * hidden * 4, runtime=rt)

        if self._exact_multirow:
            # Later attention projections consume the preceding residual boundary.
            gemma4_rmsnorm_f32w_bf16(
                src.ptr, self.loaded.ptr("blk.0.attn_norm.weight"), self.normed.ptr,
                tokens, hidden, cfg.rms_eps, runtime=rt,
            )
            self._attention_linears('blk.0.', tokens, {'runtime': rt})
        for layer in range(cfg.n_layers):
            p = f"blk.{layer}."
            is_swa = cfg.swa_pattern[layer]
            if layer in tap_index:
                slot = tap_index[layer]
                if tap_writer is not None:
                    tap_writer(src.ptr, slot)
                else:
                    bf16_to_f32(
                        src.ptr, tap_buf.ptr + slot * tokens * hidden * 4,
                        tokens * hidden, runtime=rt,
                    )
            if not self._exact_multirow:
                gemma4_rmsnorm_f32w_bf16(
                    src.ptr, self.loaded.ptr(p + "attn_norm.weight"), self.normed.ptr,
                    tokens, hidden, cfg.rms_eps, runtime=rt,
                )
                with prefill_f16_staged_group():
                    self._attention_linears(p, tokens, {"runtime": rt})
            k_cache, v_cache = self._kv[layer]
            # Fused decode glue: Q/K head-norm + rotary + K/V append in one
            # launch, bit-identical per row to the unfused chain. Rotated Q
            # lands in the decode-idle q_rot_f32 scratch (BF16); K/V go
            # straight to the cache rows.
            from hipengine.kernels.hip_gfx1100.attention.muse_glimmer_decode_attention import (
                muse_glimmer_qk_norm_rope_kv_append,
            )
            muse_glimmer_qk_norm_rope_kv_append(
                self.q_bf16.ptr, self.k_bf16.ptr, self.v_bf16.ptr,
                self.loaded.ptr(p + "attn_q_norm.weight"),
                self.loaded.ptr(p + "attn_k_norm.weight"),
                (self.cos_table if is_swa else self.identity_cos).ptr,
                (self.sin_table if is_swa else self.identity_sin).ptr,
                self.positions.ptr, self.q_rot_f32.ptr, k_cache.ptr, v_cache.ptr,
                eps=cfg.rms_eps, n_q_heads=cfg.n_heads, n_kv_heads=cfg.n_kv_heads,
                head_dim=d, max_positions=self.max_context, tokens=tokens,
                runtime=rt,
            )
            output = self.loaded.weight(p + 'attn_output.weight')
            if self._exact_multirow:
                self._verify_attention(output, k_cache.ptr, v_cache.ptr, tokens, keys,
                                       cfg.sliding_window if is_swa else 0)
                self._verify_ffn(layer, src, dst, tokens, {'runtime': rt})
                continue
            q_attn_ptr = self.q_rot_f32.ptr
            if tokens > 1:
                # Bulk prefill: WMMA GQA-packed flash attention (16 Q heads
                # share each KV read; QK^T/PV on the 16x16x16 f16 WMMA).
                # Measured 1.3-1.6x over the scalar key-split owner.
                from hipengine.kernels.hip_gfx1100.attention.muse_glimmer_flash_prefill import (
                    muse_glimmer_flash_prefill,
                )
                muse_glimmer_flash_prefill(
                    q_attn_ptr, k_cache.ptr, v_cache.ptr, self.attn_out.ptr,
                    n_q_heads=cfg.n_heads, n_kv_heads=cfg.n_kv_heads,
                    key_begin=0, key_end=keys, tokens=tokens,
                    window=cfg.sliding_window if is_swa else 0,
                    scale=float(d) ** -0.5, runtime=rt,
                )
            else:
                from hipengine.kernels.hip_gfx1100.attention.muse_glimmer_decode_attention import (
                    muse_glimmer_decode_attention_shared,
                )
                muse_glimmer_decode_attention_shared(
                    q_attn_ptr, k_cache.ptr, v_cache.ptr, self.attn_out.ptr,
                    self.attn_partials.ptr,
                    n_q_heads=cfg.n_heads, n_kv_heads=cfg.n_kv_heads,
                    key_begin=0, key_end=keys,
                    split_keys=self._attn_split_config()[0],
                    n_blocks=self._attn_split_config()[1],
                    tokens=tokens, window=cfg.sliding_window if is_swa else 0,
                    scale=float(d) ** -0.5, runtime=rt,
                )
            gguf_gate_mul_bf16(
                self.attn_out.ptr, self.gate_bf16.ptr, self.attn_out.ptr,
                tokens * q_dim, runtime=rt,
            )
            self._linear(output, self.attn_out.ptr, self.attn_proj.ptr, tokens, q_dim, hidden,
                         backend=self.backend, runtime=rt)
            gemma4_add_rmsnorm_scale_bf16(
                self.attn_proj.ptr, src.ptr,
                self.loaded.ptr(p + "post_attention_norm.weight"), 0,
                dst.ptr, tokens, hidden, cfg.post_norm_eps, runtime=rt,
            )
            src, dst = dst, src
            gemma4_rmsnorm_f32w_bf16(
                src.ptr, self.loaded.ptr(p + "ffn_norm.weight"), self.normed.ptr,
                tokens, hidden, cfg.rms_eps, runtime=rt,
            )
            with prefill_f16_staged_group():
                self._ffn_linears(p, tokens, {"runtime": rt})
            silu_mul_separate_out_bf16(
                self.ff_gate.ptr, self.ff_up.ptr, self.ff_act.ptr,
                tokens, cfg.n_ff, runtime=rt,
            )
            self._linear(
                self.loaded.weight(p + "ffn_down.weight"), self.ff_act.ptr,
                self.ff_out.ptr, tokens, cfg.n_ff, hidden,
                backend=self.backend, runtime=rt,
            )
            gemma4_add_rmsnorm_scale_bf16(
                self.ff_out.ptr, src.ptr,
                self.loaded.ptr(p + "post_ffw_norm.weight"), 0,
                dst.ptr, tokens, hidden, cfg.post_norm_eps, runtime=rt,
            )
            src, dst = dst, src

        self._record_history(ids, position_offset)
        self._length = keys
        from hipengine.kernels.hip_gfx1100.convert.cast import bf16_to_f32

        if all_logits:
            # Verification projected the head at the last residual boundary.
            if not self._exact_multirow:
                gemma4_rmsnorm_f32w_bf16(
                    src.ptr, self.loaded.ptr("output_norm.weight"), self.normed.ptr,
                    tokens, hidden, cfg.rms_eps, runtime=rt,
                )
                self._linear(
                    self.loaded.weight("output.weight"), self.normed.ptr,
                    self.logits_bf16.ptr, tokens, hidden, cfg.vocab_size,
                    output_dtype="bf16", backend=self.backend, runtime=rt,
                )
            from hipengine.kernels.hip_gfx1100.convert.cast import bf16_to_f32_logits

            logits_buf = malloc(tokens * cfg.vocab_size * 4, runtime=rt)
            try:
                bf16_to_f32_logits(
                    self.logits_bf16.ptr, logits_buf.ptr,
                    tokens * cfg.vocab_size,
                    float(cfg.logit_scale),
                    float(cfg.final_logit_softcapping or 0.0),
                    runtime=rt,
                )
                logits_host = np.empty((tokens, cfg.vocab_size), dtype=np.float32)
                copy_device_to_host(logits_host.ctypes.data, logits_buf, runtime=rt)
            finally:
                free(logits_buf, runtime=rt)
        else:
            # Only the final row feeds generation; the head runs on that row alone.
            last_row_ptr = src.ptr + (tokens - 1) * hidden * 2
            gemma4_rmsnorm_f32w_bf16(
                last_row_ptr, self.loaded.ptr("output_norm.weight"), self.normed.ptr,
                1, hidden, cfg.rms_eps, runtime=rt,
            )
            self._linear(
                self.loaded.weight("output.weight"), self.normed.ptr,
                self.logits_bf16.ptr, 1, hidden, cfg.vocab_size,
                output_dtype="bf16", backend=self.backend, runtime=rt,
            )
            from hipengine.kernels.hip_gfx1100.convert.cast import bf16_to_f32_logits

            bf16_to_f32_logits(
                self.logits_bf16.ptr, self.logits_f32.ptr, cfg.vocab_size,
                float(cfg.logit_scale),
                float(cfg.final_logit_softcapping or 0.0),
                runtime=rt,
            )
            copy_device_to_host(
                self._logits_host.ctypes.data, self.logits_f32, runtime=rt
            )
            logits_host = self._logits_host[None, :].copy()
        logits = np.ascontiguousarray(logits_host, dtype=np.float32)
        if tap_layers is None:
            return logits[0] if not all_logits else logits
        if tap_writer is not None:
            return (logits if all_logits else logits[0]), None
        if len(tap_layers) == 0:
            return (logits if all_logits else logits[0]), np.empty((tokens, 0, hidden), dtype=np.float32)
        assert tap_buf is not None
        try:
            staging = np.empty((len(tap_layers), tokens, hidden), dtype=np.float32)
            copy_device_to_host(staging.ctypes.data, tap_buf, runtime=rt)
            tap_host = np.ascontiguousarray(staging.transpose(1, 0, 2))
        finally:
            free(tap_buf, runtime=rt)
        return (logits if all_logits else logits[0]), tap_host

    # Rows-1 decode projection owners. Both are bit-identical to the
    # launch_gguf_linear decode owners they replace (dense_single_local32 Q4,
    # qmicro-planar Q6), so the exact-rows verify owners that match those
    # parents still match the AR decode KV. Wave counts come from the backend
    # capability MUSE_GLIMMER_DECODE_GEMV_WAVES (gfx1100: 2/8/2/8 swept on the
    # W7900; gfx1151 retains 2/4/1/1); each choice keeps decode logits
    # bit-identical while cutting ~5% of W7900 step time over (2,4,1,1).
    # Shared-row decode attention geometry, identical for AR decode and the
    # decode-equivalent verify (exactness depends on it): absolute key splits
    # of 64 keys owned round-robin by 64 blocks per KV head. On gfx1151 this
    # was the best verify setting at 8K-262K and on 2048-key SWA layers, and
    # within ~15% of the best single-row setting on full layers
    # (scripts/muse_glimmer_decode_attn_scale.py --kernel shared). Also the
    # largest verify block the partial scratch holds.
    _DECODE_ATTN_SPLIT_KEYS = 64
    _DECODE_ATTN_BLOCKS = 64
    # Short live ranges launch fewer split blocks. Blocks above the live
    # end return early and the combine skips their partials, but the grid
    # still costs work to dispatch. Decode, verify and eager fallback need
    # the same split count for bit-identical rows. Both graph families
    # recapture together when the session crosses to the full 64 blocks.
    _ATTN_SHORT_THRESHOLD = 2048
    _ATTN_SHORT_MIN_BLOCKS = 16
    _MAX_VERIFY_ROWS = 32
    _ATTN_GROUP_WAVES = 2
    _ATTN_OUTPUT_WAVES = 8
    _FFN_GROUP_WAVES = 2
    _FFN_DOWN_WAVES = 8

    def _verify_attention(self, weight, k_cache, v_cache, rows, key_end, window, *,
                          key_end_dev=0, paths_ptr=0, stream=0):
        """Use the same gated merge and immediate projection for eager and captured verification."""
        from hipengine.kernels.hip_gfx1100.attention.muse_glimmer_decode_attention import (
            muse_glimmer_decode_attention_shared,
        )

        if rows * self._DECODE_ATTN_BLOCKS > self._attn_partial_rows:
            raise ValueError(f'exact verify supports at most {self._MAX_VERIFY_ROWS} rows')
        cfg, verifier = self.config, self._int8_verify
        k, n = cfg.qkv_dim, cfg.n_embd
        direct = (verifier is not None and verifier.prepare_attention is not None
                  and verifier.fits(weight, rows, k, n))
        attention = verifier.prepare_attention if direct else muse_glimmer_decode_attention_shared
        output = verifier.work if direct else self.attn_out.ptr
        split_keys, n_blocks = self._attn_split_config()
        kw = dict(stream=stream, runtime=self.runtime)
        attention(
            self.q_rot_f32.ptr, k_cache, v_cache, output, self.attn_partials.ptr,
            n_q_heads=cfg.n_heads, n_kv_heads=cfg.n_kv_heads, key_begin=0, key_end=key_end,
            split_keys=split_keys, n_blocks=n_blocks, tokens=rows, window=window,
            scale=float(cfg.head_dim) ** -0.5, gate_ptr=self.gate_bf16.ptr,
            key_end_dev=key_end_dev, paths_ptr=paths_ptr, **kw,
        )
        if direct:
            verifier.linear(weight, output, self.attn_proj.ptr, rows, k, n, prepared=True, attention_output=True, **kw)
        else:
            self._linear(weight, output, self.attn_proj.ptr, rows, k, n, backend=self.backend, **kw)

    def _verify_ffn(self, layer, src, dst, rows, kw):
        """Consume each boundary in place. Two residual adds leave the next tap in src."""
        cfg = self.config
        p = f'blk.{layer}.'
        product = self._ffn_linears(p, rows, kw, boundary=(
            self.attn_proj.ptr, src.ptr, self.loaded.ptr(p + 'post_attention_norm.weight'),
            self.loaded.ptr(p + 'ffn_norm.weight'), dst.ptr,
        ))
        down = self.loaded.weight(p + 'ffn_down.weight')
        verifier = self._int8_verify
        if product is None:
            if verifier is None or not verifier.silu_down(
                down, self.ff_gate.ptr, self.ff_up.ptr, self.ff_out.ptr, rows, cfg.n_ff, cfg.n_embd, **kw,
            ):
                product = self.ff_act.ptr
                silu_mul_separate_out_bf16(self.ff_gate.ptr, self.ff_up.ptr, product, rows, cfg.n_ff, **kw)
        if product is not None:
            self._linear(down, product, self.ff_out.ptr, rows, cfg.n_ff, cfg.n_embd,
                         backend=self.backend, **kw)
        last = layer + 1 == cfg.n_layers
        following = f'blk.{layer + 1}.'
        boundary = (self.ff_out.ptr, dst.ptr, self.loaded.ptr(p + 'post_ffw_norm.weight'),
                    self.loaded.ptr('output_norm.weight' if last else following + 'attn_norm.weight'), src.ptr)
        if last:
            head = (self.loaded.weight('output.weight'), self.logits_bf16.ptr, cfg.vocab_size)
            self._block_linears(self.normed.ptr, cfg.n_embd, (head,), rows=rows, kw=kw, boundary=boundary)
        else:
            self._attention_linears(following, rows, kw, boundary=boundary)

    def _attention_linears(self, prefix, rows, kw, *, boundary=None):
        cfg = self.config
        self._block_linears(self.normed.ptr, cfg.n_embd, (
            (self.loaded.weight(prefix + "attn_q.weight"), self.q_bf16.ptr, cfg.qkv_dim),
            (self.loaded.weight(prefix + "attn_k.weight"), self.k_bf16.ptr, cfg.kv_dim),
            (self.loaded.weight(prefix + "attn_v.weight"), self.v_bf16.ptr, cfg.kv_dim),
            (self.loaded.weight(prefix + "attn_gate.weight"), self.gate_bf16.ptr, cfg.qkv_dim),
        ), rows=rows, kw=kw, boundary=boundary)

    def _ffn_linears(self, prefix, rows, kw, *, boundary=None):
        cfg = self.config
        return self._block_linears(self.normed.ptr, cfg.n_embd, (
            (self.loaded.weight(prefix + "ffn_gate.weight"), self.ff_gate.ptr, cfg.n_ff),
            (self.loaded.weight(prefix + "ffn_up.weight"), self.ff_up.ptr, cfg.n_ff),
        ), rows=rows, kw=kw, boundary=boundary, swiglu_out=self.ff_act.ptr if boundary is not None else None)

    def _block_linears(self, x_ptr, in_features, items, *, rows, kw, boundary=None, swiglu_out=None):
        """Return the product pointer only when gate and up were not materialized."""
        verifier = self._int8_verify if self._exact_multirow else None
        uniform = verifier is not None and all(verifier.fits(w, rows, in_features, n) for w, _, n in items)
        prepared = False
        if boundary is not None:
            # A mixed group still needs BF16. Never consume stale x_ptr after
            # the producer has written only the prepared activation workspace.
            cfg = self.config
            if uniform and verifier.prepare_norm is not None and in_features <= 8192:
                verifier.prepare_norm(*boundary, verifier.work, rows, in_features,
                                      cfg.post_norm_eps, cfg.rms_eps, **kw)
                prepared = True
            else:
                from hipengine.kernels.hip_gfx1100.attention.muse_glimmer_decode_attention import (
                    muse_glimmer_add_rmsnorm_rmsnorm,
                )
                muse_glimmer_add_rmsnorm_rmsnorm(*boundary, x_ptr, rows=rows, hidden_size=in_features,
                                                 post_eps=cfg.post_norm_eps, pre_eps=cfg.rms_eps, **kw)
        if uniform:
            return verifier.linears(x_ptr, items, rows, in_features, prepared=prepared,
                                    swiglu_out=swiglu_out, **kw)
        for weight, out_ptr, n in items:
            if verifier is not None and weight.spec.uniform_t16:
                verifier.linear(weight, x_ptr, out_ptr, rows, in_features, n, prepared=prepared, **kw)
                prepared = True
            else:
                self._linear(weight, x_ptr, out_ptr, rows, in_features, n, backend=self.backend, **kw)

    def _decode_linears(self, x_ptr, in_features, items, *, waves, kw):
        """Launch rows-1 projections that share ``x_ptr``.

        Weights whose quant has a registered ``linear_group`` owner run as one
        grouped launch per quant; a quant with the registered hoisted single
        owner runs that; anything else takes ``_linear``.
        """

        groups: dict[str, list[tuple[int, int, int]]] = {}
        for weight, out_ptr, out_features in items:
            quant = weight.spec.quant_key
            group_key = KernelKey(self.backend, "linear_group", quant, Q4_GROUPED_VARIANT)
            single_key = KernelKey(self.backend, "linear", quant, Q6_HOISTED_VARIANT)
            if is_registered(group_key):
                groups.setdefault(quant, []).append(
                    (weight.allocation("tiles").tensor.ptr, out_ptr, out_features)
                )
            elif is_registered(single_key):
                fn = resolve(backend=self.backend, layer="linear", quant=quant,
                             variant=Q6_HOISTED_VARIANT)
                fn(x_ptr, weight.allocation("tiles").tensor.ptr, out_ptr, 1,
                   in_features, out_features, **kw)
            else:
                self._linear(weight, x_ptr, out_ptr, 1, in_features, out_features,
                             backend=self.backend, **kw)
        for quant, segments in groups.items():
            fn = resolve(backend=self.backend, layer="linear_group", quant=quant,
                         variant=Q4_GROUPED_VARIANT)
            fn(x_ptr, segments, in_features, waves=waves, **kw)

    def _linear(self, weight, x_ptr, out_ptr, rows, in_features, out_features, **kwargs):
        if getattr(self, "_exact_multirow", False):
            if self._int8_verify is not None and weight.spec.uniform_t16:
                self._int8_verify.linear(weight, x_ptr, out_ptr, rows, in_features, out_features,
                                         stream=kwargs.get('stream', 0), runtime=self.runtime)
                return
            # Bit-identical row-independent decode owners (weight-amortized
            # rowtile / row-independent GEMV); never the reassociating WMMA
            # prefill family, so verify-written KV equals true AR.
            launch_gguf_linear_exact_rows(
                weight, x_ptr, out_ptr, rows, in_features, out_features,
                backend=kwargs.pop("backend", self.backend),
                runtime=kwargs.pop("runtime", self.runtime), **kwargs,
            )
            return
        # WMMA prefill opt-in: the dispatcher rewrites rows>1 raw-Q4_K/Q6_K
        # projections to the registered WMMA family; rows<=1 (decode) is a
        # no-op, so the GEMV decode path and its KV arithmetic are unchanged.
        launch_gguf_linear(
            weight, x_ptr, out_ptr, rows, in_features, out_features,
            use_wmma_prefill=True, use_q4_pack8_wmma=True, **kwargs,
        )

    # -- introspection -----------------------------------------------------
    def execution_path(self) -> str:
        return "muse_glimmer_gguf_resident_ar"


__all__ = ["DEFAULT_PREFILL_CHUNK", "MuseGlimmerResidentSession"]