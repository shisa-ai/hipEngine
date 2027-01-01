"""Gemma 4 GPU runner over a resident GGUF artifact.

Loads the artifact into device-resident weights, then runs the decoder forward
pass and returns logits. This is the layer between the GGUF loader and whatever
wants to generate tokens from it.

Nothing here chooses a kernel by quant name or backend name. Each stage resolves
its own dispatch through the four-axis registry:

===================  ==================================================
stage                route
===================  ==================================================
embedding gather     ``embedding/<quant>/lookup_bf16_out`` (raw layout)
embedding scale      ``scale/<quant>/gemma4_plain``
layer forward        the Gemma 4 layer family
expert projections   ``linear/<quant>/selected_gemv_bf16_bf16_out``
final norm           ``rmsnorm/<quant>/gemma4_plain``
lm head              ``launch_gguf_linear``, ``output_dtype="f32"``
===================  ==================================================

so an unfamiliar artifact whose tensors the kernels can execute runs, and one
whose tensors they cannot fails inside the dispatch that could not serve it.
"""

from __future__ import annotations

import contextlib
import ctypes
import json
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np

from hipengine.core.dtype import DType
from hipengine.core.memory import (
    DeviceBuffer,
    copy_device_to_host,
    enqueue_host_to_device,
    free,
    host_array_ptr,
    malloc,
)
from hipengine.kernels.cpu_reference.gemma4 import (
    SLIDING_ATTENTION,
    Gemma4AttentionGeometry,
    Gemma4RopeConfig,
    Gemma4TextConfig,
    gemma4_text_config_from_hf,
)
from hipengine.kernels.hip_gfx1100.gemma4.gemma4_attention import (
    Gemma4AttentionScratch,
    gemma4_attention_serves_keys,
)
from hipengine.kernels.hip_gfx1100.gemma4.gemma4_experts import Gemma4ExpertScratch
from hipengine.kernels.hip_gfx1100.gemma4.gemma4_rope import gemma4_rope_cos_sin_tables
from hipengine.kernels.hip_gfx1100.gemma4.gemma4_layer import (
    Gemma4SharedLayerBuffers,
    Gemma4LayerGeometry,
    Gemma4LayerKV,
    Gemma4PackedSegment,
    Gemma4RowDecodeAttention,
    Gemma4LayerPointers,
    Gemma4LayerScratch,
    gemma4_layer_forward_bf16,
)
from hipengine.kernels.hip_gfx1100.gemma4.gemma4_norm import (
    gemma4_logit_argmax_f32,
    gemma4_logit_argmax_scratch_bytes,
    gemma4_logit_softcap_f32,
    gemma4_rmsnorm_f32w_bf16,
    gemma4_scale_bf16,
)
from hipengine.loading.gguf import GGUFReader
from hipengine.loading.gemma4_gguf import Gemma4GGUFConfig, gemma4_gguf_config_from_metadata
from hipengine.loading.gemma4_gguf_device import (
    LAYOUT_RAW_GGUF,
    Gemma4GGUFDeviceWeight,
    Gemma4GGUFWeightSpec,
    can_fuse_gguf_device_weights,
    materialize_fused_gguf_device_weight,
    materialize_gemma4_gguf_device_weight,
    plan_gemma4_gguf_resident_specs,
)
from hipengine.loading.materialize import DeviceTensorAllocation, load_host_array_to_device_as_dtype
from hipengine.quant.gguf import GGMLQuantizationType
from hipengine.runtime.gguf_embedding import launch_gguf_embedding
from hipengine.runtime.gguf_linear import (
    _WMMA_PREFILL_ENV,
    launch_gguf_linear,
    pack8_gemv_exact_threads_session,
    q8_mmq_prefill_session,
    wmma_prefill_session,
)
from hipengine.runtime.gemma4_int8_kv import (
    Gemma4Int8KVCache,
    int8_kv_resident_bytes,
)

_BF16_BYTES = 2


@dataclass(frozen=True)
class Gemma4SharedKV:
    """A read view of one layer's KV cache, for a consumer that shares it.

    The assistant head attends against this model's KV rather than holding its
    own, so it needs the two buffer addresses and the live position count, but
    must not be able to append. This type is that capability: it carries no
    write offset and no reference to the runner.
    """

    layer_index: int
    key_cache: int
    value_cache: int
    capacity: int
    live: int
    num_kv_heads: int
    head_dim: int
    #: Absolute position cache slot 0 holds. 0 for a global layer, which is
    #: indexed by absolute position, and nonzero for a bounded sliding layer
    #: whose retained band has been rebased. Slot ``s`` holds absolute position
    #: ``base + s``, so a consumer converting an absolute position ``p`` to a
    #: slot subtracts ``base`` (``p - base``); converting a slot back to an
    #: absolute position adds it.
    base: int = 0

    @property
    def kv_width(self) -> int:
        """Elements per position: ``num_kv_heads * head_dim``."""

        return self.num_kv_heads * self.head_dim

    @property
    def live_bytes(self) -> int:
        """BF16 bytes of the live region, which is the readable span."""

        return self.live * self.kv_width * _BF16_BYTES
_F32_BYTES = 4
_I64_BYTES = 8
# The quantized lm-head's small-block kernel reuses each weight row across at
# most this many rows; a wider projection falls to a kernel that reads the
# whole vocabulary matrix once per row (21.9 ms against 2.4 ms at nine rows on
# W7900). Both compute every row the same way, so splitting changes nothing but
# the launch count.
_LOGITS_ROW_CHUNK = 8

# Widest block a single forward call hands to the kernels when the caller does
# not ask for a specific one. The per-layer scratch is sized from this, and the
# scratch is what makes the difference between a context that loads and one
# that does not: on the real 26B UD-Q4_K_XL artifact, sizing it for the whole
# 8192-token context originally cost 52.68 GB against 3.29 GB at 512 rows, on
# top of 17.00 GB of resident blocks and 1.85 GB of KV. Wider prompts run as
# consecutive blocks. A backend may supply its own automatic limit below.
#
# Raising this to 1024 to match llama.cpp's ubatch was measured in an earlier
# pass and did not pay: the weight-reuse argument (64 tokens per expert against
# 32) was expected to help, but the int8 MMQ path was compute-bound on the WMMA
# units rather than memory-bound on those weights, so halving the reads bought
# almost nothing. That pass recorded prompt 1024 at 1373/1367/1367 (512) against
# 1351/1397/1397 (1024) and called it a wash, so 512 stayed.
#
# Re-tested on 2026-09-29 (GEMMA4-26B-A4B-PUNCHLIST P13) after the Q5_K depth-16
# kernel, the lm_head final-block fix, the Q5_K plan-override removal, the packed
# Q4_K gate_up, the int8 scratch-contract fix and the two-stream MoE branch had
# all landed. The conclusion reversed:
#
#     prompt 1024   block 512:  prefill 456.9 ms (2241 tok/s)  decode 40.99
#                   block 1024: prefill 417.3 ms (2454 tok/s)  decode 40.78
#     prompt 2048   block 512:  prefill 1293.3 ms (1584)       decode 39.62
#                   block 1024: prefill 1218.7 ms (1681)       decode 39.55
#
# Prefill improves 9.5% and 6.1%; decode moves 0.5% and 0.2%, i.e. it is flat,
# not the 2% regression the earlier pass measured. End-to-end at prompt 1024
# plus 64 new tokens is 1987 ms against 2018 ms. The cost is the per-layer
# scratch, which scales with the block: 6.58 GB against 3.29 GB, so a resident
# context goes from 22.14 GB to 25.43 GB -- still inside the 48 GB the real
# 26B UD-Q4_K_XL artifact already needs room for, and self-limiting because
# max_block is min(capacity, this). 1024 stays while the measurement holds.
DEFAULT_PREFILL_BLOCK = 1024


# Headroom kept free above the computed resident set: allocator rounding,
# per-forward temporaries the layers do not name as scratch, and the kernel
# image. Half a gigabyte against a 3.29 GB difference between the two blocks.
_FIT_RESERVE_BYTES = 512 * 1024 * 1024

#: Positions per decode-graph capture window. A bounded sliding cache keeps one
#: such window of history extra so the graph's frozen bucket origin (one window
#: below the bucket start) and frozen bucket end are always inside the retained
#: band. Without it a rebase moves the base past the frozen origin, the captured
#: attention shape has to be clamped, and the presented key count -- and with it
#: the flash/split partition -- changes across the rebase.
GEMMA4_SLIDING_BUCKET_WIDTH = 64


def _shared_expert_scratch(block: int, *, hidden: int, config: Any) -> Gemma4ExpertScratch:
    """The one expert workspace a runner's layers share.

    Layers run serially and every Gemma 4 layer has the same expert shape, so
    layer N+1's experts start only after layer N's combine has consumed its
    output. A per-layer owner multiplied the workspace by the layer count in
    every runner; a resident server builds several runners.
    """

    return Gemma4ExpertScratch(
        tokens=block,
        top_k=config.top_k_experts,
        hidden_size=hidden,
        intermediate=config.moe_intermediate_size,
        num_experts=config.num_experts,
    )


def _resident_bytes(
    *,
    block: int,
    capacity: int,
    hidden: int,
    config: Any,
    dense_widths: Sequence[int],
    kv_storage: str = "bf16",
    kv_scale_dtype: DType = DType.FP16,
    sliding_reserve: int = GEMMA4_SLIDING_BUCKET_WIDTH,
) -> int:
    """Bytes the runner holds for a prefill block of ``block`` rows.

    Everything except the weights, which are already resident by the time the
    runner is constructed: the runner's own buffers, the per-layer KV cache, and
    every scratch buffer the layers can take. Asking a scratch its size
    allocates no device memory, because every buffer in one is created on first
    use. The scratch sum is deliberately an upper bound over its whole table
    rather than over the names one path touches.

    The KV term follows the selected storage: BF16 K/V planes, or the INT8
    payload, scale planes and FP32 consumer scratch of the INT8 owner. A BF16
    sliding layer is charged only the ``window + block - 1`` band it can read,
    not the whole context, plus the runner's one compaction-staging plane for
    the widest bounded sliding layer.
    """
    total = (
        block * _I64_BYTES
        + block * hidden * _BF16_BYTES
        + hidden * _BF16_BYTES
        + int(config.vocab_size or 0) * _F32_BYTES
    )
    # Every layer shares the runner's one expert owner and one temporaries
    # pool, so each is charged once; a layer charges only its own router.
    experts = _shared_expert_scratch(block, hidden=hidden, config=config)
    layers = [
        Gemma4LayerScratch(
            tokens=block,
            hidden_size=hidden,
            dense_intermediate=dense_widths[index],
            geometry=_layer_geometry(attention),
            num_experts=config.num_experts,
            top_k=config.top_k_experts,
            expert_intermediate=config.moe_intermediate_size,
            experts=experts,
        )
        for index, attention in enumerate(config.attention)
    ]
    shared = Gemma4SharedLayerBuffers.for_layers(layers)
    total += experts.resident_bytes() + shared.resident_bytes()
    for scratch in layers:
        scratch.shared_buffers = shared
        total += scratch.resident_bytes()
    if kv_storage == "int8_per_token_head":
        attentions = tuple(
            (a.num_heads, a.num_kv_heads, a.head_dim) for a in config.attention
        )
        total += int8_kv_resident_bytes(
            capacity=capacity,
            max_block=block,
            attentions=attentions,
            scale_dtype=kv_scale_dtype,
        )
    else:
        for attention in config.attention:
            rows = gemma4_sliding_cache_rows(
                attention, capacity, rows=block, reserve=sliding_reserve
            )
            total += rows * attention.num_kv_heads * attention.head_dim * _BF16_BYTES * 2
        # Compaction staging: one plane, owned once, sized for the widest
        # bounded sliding layer's retained tail. A rebase shifts at most
        # ``window - 1 + reserve`` rows through it.
        staging = 0
        for attention in config.attention:
            if attention.sliding_window is None:
                continue
            rows = gemma4_sliding_cache_rows(
                attention, capacity, rows=block, reserve=sliding_reserve
            )
            if rows >= capacity:
                continue
            retained = max(0, int(attention.sliding_window) - 1 + int(sliding_reserve))
            staging = max(
                staging,
                retained * attention.num_kv_heads * attention.head_dim * _BF16_BYTES,
            )
        total += staging
    return total


def _fit_prefill_block(
    block: int,
    *,
    capacity: int,
    hidden: int,
    config: Any,
    dense_widths: Sequence[int],
    kv_storage: str = "bf16",
    kv_scale_dtype: DType = DType.FP16,
    sliding_reserve: int = GEMMA4_SLIDING_BUCKET_WIDTH,
) -> int:
    """Shrink ``block`` until the resident set fits free device memory.

    Scratch scales with the block and is taken lazily on the first forward, so a
    block that does not fit does not fail at load -- it fails as an out of memory
    error partway through decode, after the model has already loaded and long
    after anything could diagnose it. Sizing against ``hipMemGetInfo`` keeps the
    larger block on cards that can hold it and steps down where they cannot:
    automatic selection between two working block sizes, not a flag and not a
    blanket revert. A runtime that will not answer the query returns the block
    unchanged, because a missing measurement is not a reason to refuse to run.
    """
    from hipengine.core.hip import get_hip_runtime

    runtime = get_hip_runtime()
    mem_get_info = getattr(runtime, "mem_get_info", None)
    if not callable(mem_get_info):
        return block
    try:
        free_bytes, _total_bytes = mem_get_info()
    except Exception:
        return block
    budget = max(0, int(free_bytes) - _FIT_RESERVE_BYTES)
    while block > 1:
        needed = _resident_bytes(
            block=block,
            capacity=capacity,
            hidden=hidden,
            config=config,
            dense_widths=dense_widths,
            kv_storage=kv_storage,
            kv_scale_dtype=kv_scale_dtype,
            sliding_reserve=sliding_reserve,
        )
        if needed <= budget:
            return block
        block //= 2
    return 1

# Which layer field each artifact slot feeds. The slot names are the loader's;
# the fields are the layer's. Kept as one table so the two cannot drift apart
# silently.
#
# ``ffn_gate`` and ``ffn_up`` are deliberately absent: both read the same
# normalized hidden state and are numerically separable, so they are fused into
# one resident weight and one launch (see ``_GATE_UP_FUSION``). The artifact
# still stores them as two tensors, so both slots remain required.
_GATE_UP_FUSION = ("ffn_gate", "ffn_up", "mlp_gate_up_proj")

_SLOT_TO_FIELD = {
    "attn_norm": "input_layernorm",
    "attn_q": "q_proj",
    "attn_k": "k_proj",
    "attn_v": "v_proj",
    "attn_output": "o_proj",
    "attn_q_norm": "q_norm",
    "attn_k_norm": "k_norm",
    "post_attention_norm": "post_attention_layernorm",
    "ffn_norm": "pre_feedforward_layernorm",
    "ffn_down": "mlp_down_proj",
    "post_ffw_norm": "post_feedforward_layernorm",
    "ffn_gate_inp": "router_proj",
    "ffn_gate_inp_scale": "router_scale",
    "ffn_down_exps_scale": "router_per_expert_scale",
    "pre_ffw_norm_2": "pre_feedforward_layernorm_2",
    "ffn_gate_up_exps": "experts_gate_up_proj",
    "ffn_down_exps": "experts_down_proj",
    "post_ffw_norm_1": "post_feedforward_layernorm_1",
    "post_ffw_norm_2": "post_feedforward_layernorm_2",
    "layer_output_scale": "layer_scalar",
}

# Fields that hold a plain f32 device pointer rather than a projection.
_SCALAR_FIELDS = frozenset(
    {
        "input_layernorm",
        "q_norm",
        "k_norm",
        "post_attention_layernorm",
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
        "router_scale",
        "router_proj",
        "router_per_expert_scale",
        "pre_feedforward_layernorm_2",
        "post_feedforward_layernorm_1",
        "post_feedforward_layernorm_2",
        "layer_scalar",
    }
)

# Projection fields, in the order the layer reads them. Only used to report
# which slots were missing when a layer cannot be assembled.
_PROJECTION_FIELDS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "qkv_proj",
    "o_proj",
    "mlp_gate_up_proj",
    "mlp_down_proj",
    "experts_gate_up_proj",
    "experts_down_proj",
)


@dataclass
class Gemma4DeviceWeights:
    """Every device-resident tensor the forward pass needs, plus ownership."""

    config: Gemma4TextConfig
    embed_tokens: Gemma4GGUFDeviceWeight
    final_norm: DeviceTensorAllocation
    layers: tuple[Gemma4LayerPointers, ...]
    backend: str
    lm_head: Gemma4GGUFDeviceWeight | None = None
    # Per-layer dense-MLP widths, in layer order. The artifact's
    # ``feed_forward_length`` may differ by layer, and the kernels read the
    # width from the scratch they are handed; carrying the real widths here is
    # what keeps each layer's scratch at its own size instead of the maximum.
    # Empty on a synthetic/legacy weights object, which falls back to the
    # config's single value.
    dense_intermediate: tuple[int, ...] = ()
    head_sketch: Any = field(default=None, repr=False)  # Of the output head, made by its first user.
    _owned: list[Any] = field(default_factory=list, repr=False)
    _freed: bool = field(default=False, repr=False)

    def free(self) -> None:
        """Release every allocation this object owns. Idempotent."""

        if self._freed:
            return
        self._freed = True
        if self.head_sketch is not None:
            self.head_sketch.close()
        for item in self._owned:
            item.free()
        self._owned.clear()

    # Device memory that must stay free after the pre-converted dense weights
    # are resident: headroom for the attention workspaces and staging buffers a
    # runner grows on demand after construction.
    DENSE_F16W_RESERVE_BYTES = 2 << 30

    def ensure_dense_f16w(self) -> str:
        """Hold the dense Q8_0 projections' prefill operand pre-converted, if it fits.

        The multi-wave Q8_0 T16 prefill spends about half its time converting
        int8 weights to the half operand it multiplies. Every dense projection
        that carries T16 ``tiles`` gets a second, f16 copy of that operand
        (``in * out * 2`` bytes, 3.3 GB over Gemma 4 26B-A4B's 1.645 G dense
        elements), built on the device from the tiles with the kernel's own
        expression and kept as an ``f16w`` sidecar of the weight it belongs to.
        The weight's ``free()`` releases it, and dispatch reaches it through
        ``weight.allocation("f16w")``. The output is bit-identical either way.

        This is a memory-for-speed trade the caller did not ask for, so it is
        taken only when the device keeps ``DENSE_F16W_RESERVE_BYTES`` free
        afterwards, and it is all or nothing. Called once a runner has
        allocated its KV and scratch, so the context the user asked for is
        never what gives way. Returns the outcome, also kept on
        ``dense_f16w_status``; idempotent.
        """

        status = self.__dict__.get("dense_f16w_status")
        if status is not None:
            return status
        targets = []
        for item in self._owned:
            checker = getattr(item, "has_allocation", None)
            spec = getattr(item, "spec", None)
            if checker is None or spec is None or not checker("tiles"):
                continue
            if getattr(spec, "quant_key", None) != "gguf_q8_0":
                continue
            # Selected only if the weight can take the operand: a weight type
            # without a mutable sidecar map is not a target, so the publish
            # below has no way to fail halfway through the list.
            if not isinstance(getattr(item, "sidecars", None), dict):
                continue
            tiles = item.allocation("tiles")
            shape = tuple(int(dim) for dim in tiles.tensor.shape)
            if len(shape) != 3:
                continue
            targets.append((item, shape[1] * 32, shape[0] * 16))
        if not targets:
            return self._set_dense_f16w_status("none: no dense Q8_0 projection carries T16 tiles")

        # The copies are filled by a kernel before this returns, so they come
        # from the device allocator itself rather than this module's runner
        # allocator, which a caller may have replaced.
        from hipengine.core import memory as device_memory
        from hipengine.core.hip import HipError, get_hip_runtime
        from hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_t16_prefill import (
            gguf_q8_0_t16_f16w_bytes,
            gguf_q8_0_t16_tiles_to_f16w,
        )
        from hipengine.loading.materialize import device_allocation_from_buffer

        runtime = get_hip_runtime()
        need = sum(gguf_q8_0_t16_f16w_bytes(i, o) for _, i, o in targets)
        free_bytes, _total = runtime.mem_get_info()
        if free_bytes - need < self.DENSE_F16W_RESERVE_BYTES:
            return self._set_dense_f16w_status(
                f"skipped: insufficient memory, {need} bytes needed with "
                f"{self.DENSE_F16W_RESERVE_BYTES} to stay free and {free_bytes} free"
            )
        filled: list[tuple[Any, Any, int, int]] = []
        try:
            for item, in_features, out_features in targets:
                buffer = device_memory.malloc(gguf_q8_0_t16_f16w_bytes(in_features, out_features))
                filled.append((item, buffer, in_features, out_features))
                gguf_q8_0_t16_tiles_to_f16w(
                    item.allocation("tiles").tensor.ptr,
                    buffer.ptr,
                    in_features,
                    out_features,
                    runtime=runtime,
                )
            # The conversions are queued on the default stream; they are
            # complete before any launch that could read them is dispatched.
            runtime.device_synchronize()
        except HipError as error:
            for _, buffer, _, _ in filled:
                device_memory.free(buffer)
            return self._set_dense_f16w_status(f"skipped: allocation failed ({error})")
        # Attached only after the sync: no launch can observe a half-written
        # operand, and the weight owns it from here on. The wrappers are built
        # before any is published so a rejected wrapper cannot leave the copies
        # attached to some weights and the remaining buffers unreferenced;
        # nothing reads a sidecar until the publish loop below.
        try:
            built = [
                (
                    item,
                    device_allocation_from_buffer(
                        f"{item.spec.source.name}:f16w",
                        buffer,
                        (out_features, in_features),
                        "fp16",
                    ),
                )
                for item, buffer, in_features, out_features in filled
            ]
        except (TypeError, ValueError) as error:
            for _, buffer, _, _ in filled:
                device_memory.free(buffer)
            return self._set_dense_f16w_status(f"skipped: sidecar rejected ({error})")
        for item, allocation in built:
            item.sidecars["f16w"] = allocation
        return self._set_dense_f16w_status(
            f"resident: {len(targets)} projections, {need} bytes"
        )

    def _set_dense_f16w_status(self, status: str) -> str:
        self.__dict__["dense_f16w_status"] = status
        return status


def _tensor_values(reader: GGUFReader, spec: Gemma4GGUFWeightSpec) -> np.ndarray:
    """Read one f32 tensor as a contiguous float32 array.

    GGML stores f32 little-endian, so this is a byte reinterpretation rather
    than a dequantization; the dtype check is what makes that safe to assume.
    """

    info = reader.tensor_info(spec.source.name)
    if info.ggml_type != GGMLQuantizationType.F32:
        raise ValueError(
            f"{spec.slot_path} is {info.ggml_type.name}, not F32; the scalar slots are "
            "F32 in every artifact this loader plans"
        )
    values = np.frombuffer(reader.tensor_data(spec.source.name), dtype="<f4").astype(np.float32)
    expected = int(np.prod(spec.source.shape))
    if values.size != expected:
        raise ValueError(
            f"{spec.slot_path} holds {values.size} values but declares {expected}"
        )
    return np.ascontiguousarray(values)


def gemma4_text_config_from_gguf(
    gguf: Gemma4GGUFConfig,
    *,
    tensor_names: Sequence[str] = (),
) -> Gemma4TextConfig:
    """Build the text config from the artifact's own metadata.

    A user who has a ``.gguf`` file has a ``.gguf`` file; requiring a separate HF
    ``config.json`` beside it would be a second thing to get wrong. Every field
    the forward pass reads is in the GGUF metadata, including the per-layer
    attention geometry and both RoPE contracts.

    ``tensor_names`` is optional and only used for the two facts the metadata
    cannot state: whether the lm head is tied, and which layers reuse the raw K
    projection as V. Both are derivable from the tensor list, so they are read
    from it rather than assumed.
    """

    names = set(tensor_names)
    block_count = gguf.block_count
    if len(gguf.layer_types) != block_count:
        raise ValueError(
            f"metadata declares {block_count} blocks but {len(gguf.layer_types)} layer types"
        )

    def per_layer(values: Sequence[int], index: int) -> int:
        if not values:
            raise ValueError("metadata carries no per-layer values for a required field")
        return int(values[index] if len(values) > 1 else values[0])

    attention = []
    for index in range(block_count):
        layer_type = gguf.layer_types[index]
        sliding = layer_type == SLIDING_ATTENTION
        head_dim = int(gguf.key_length_swa if sliding else gguf.key_length)
        rope = gguf.swa_rope if sliding else gguf.full_rope
        attention.append(
            Gemma4AttentionGeometry(
                layer_type=layer_type,
                num_heads=per_layer(gguf.head_counts, index),
                num_kv_heads=per_layer(gguf.head_count_kv, index),
                head_dim=head_dim,
                rope=Gemma4RopeConfig(
                    rope_theta=float(rope.freq_base),
                    head_dim=head_dim,
                    rope_angles=int(rope.rotated_pairs),
                    rope_type=rope.rope_type,
                ),
                sliding_window=int(gguf.sliding_window) if sliding else None,
                # A layer with no attn_v tensor takes the raw K projection as V.
                k_eq_v=names and f"blk.{index}.attn_v.weight" not in names,
            )
        )

    # GGUF omits output.weight when the lm head is tied to the embedding.
    tied = not names or "output.weight" not in names
    return Gemma4TextConfig(
        hidden_size=int(gguf.hidden_size),
        intermediate_size=max(int(v) for v in gguf.feed_forward_lengths),
        moe_intermediate_size=int(gguf.expert_feed_forward_length),
        num_experts=int(gguf.expert_count),
        top_k_experts=int(gguf.expert_used_count),
        rms_norm_eps=float(gguf.rms_norm_eps),
        attention=tuple(attention),
        final_logit_softcapping=gguf.final_logit_softcapping,
        tie_word_embeddings=bool(tied),
        vocab_size=int(gguf.vocab_size),
    )


def gemma4_text_config_from_reader(
    reader: GGUFReader,
    *,
    hf_config: Mapping[str, Any] | None = None,
) -> Gemma4TextConfig:
    """Derive the text config from artifact metadata, loading no tensor.

    Split out of :func:`load_gemma4_device_weights` so the attention geometry is
    available before any weight is resident. The geometry is what decides whether
    a requested context length is servable, and a caller that discovers that only
    after loading the artifact has already paid the load.
    """

    if hf_config is not None:
        return gemma4_text_config_from_hf(hf_config)
    info = reader.info
    tensor_names = tuple(t.name for t in info.tensors)
    gguf = gemma4_gguf_config_from_metadata(info)
    return gemma4_text_config_from_gguf(gguf, tensor_names=tensor_names)


def gemma4_layer_key_count(
    attention: Gemma4AttentionGeometry, capacity: int, *, rows: int = 1
) -> int:
    """Return the cached key span presented by a layer's widest block.

    A windowless (global) layer reads the whole context; a sliding layer reads
    at most ``window + rows - 1`` keys for any block of ``rows``. This is the
    span the LDS admission charges, and it is a lower bound on the cache rows a
    sliding layer must own. The cache owns a little more than this -- see
    :func:`gemma4_sliding_cache_rows` -- so the decode graph's frozen bucket
    origin and end stay inside the retained band.
    """

    capacity = int(capacity)
    if attention.sliding_window is None:
        return capacity
    return min(capacity, int(attention.sliding_window) + int(rows) - 1)


def gemma4_sliding_cache_rows(
    attention: Gemma4AttentionGeometry,
    capacity: int,
    *,
    rows: int,
    reserve: int = GEMMA4_SLIDING_BUCKET_WIDTH,
) -> int:
    """KV rows a layer's cache owns, including the graph history reserve.

    A windowless layer keeps the whole context. A sliding layer keeps
    ``window - 1 + reserve + max(rows, reserve)`` rows: the ``window + rows - 1``
    band it reads, plus ``reserve`` rows of history below the first live key and
    ``reserve`` rows above the block, so that for any decode-graph bucket the
    frozen origin and end both fall inside the cache (see
    :func:`gemma4_sliding_cache_base`). Never more than the context.
    """

    capacity = int(capacity)
    if attention.sliding_window is None:
        return capacity
    reserve = int(reserve)
    band = int(attention.sliding_window) - 1 + reserve + max(int(rows), reserve)
    return min(capacity, band)


def gemma4_sliding_cache_base(
    *,
    base: int,
    capacity: int,
    window: int,
    start: int,
    rows: int,
    reserve: int = GEMMA4_SLIDING_BUCKET_WIDTH,
) -> int:
    """Absolute position a sliding layer's cache slot 0 must hold for a block.

    ``base`` is where slot 0 currently sits and ``capacity`` is how many rows the
    cache owns. While the block and the decode graph's bucket fit -- ``start +
    max(rows, reserve) <= base + capacity`` -- the base is returned unchanged and
    nothing is copied. Otherwise the cache is rebased to ``max(0, start - window
    + 1 - reserve)``: the earliest position any row of the block can read, minus
    one bucket of history.

    The extra ``reserve`` rows are what keep the frozen bucket origin
    ``(start // reserve) * reserve - window`` at or above the base. Without it
    the base can land up to ``reserve - 1`` above that origin, and the graph
    would have to clamp its first key -- changing the presented key count and
    the flash/split partition across the rebase.

    The base only ever moves forward (a block that overflows starts past the
    first live key of the previous block), so a retained position is never
    overwritten by a later copy.
    """

    base = int(base)
    capacity = int(capacity)
    start = int(start)
    rows = int(rows)
    window = int(window)
    reserve = int(reserve)
    if start + max(rows, reserve) <= base + capacity:
        return base
    return max(0, start - window + 1 - reserve)


def gemma4_require_context_capacity(
    config: Gemma4TextConfig,
    capacity: int,
    *,
    rows: int | None = None,
    kv_storage: str = "bf16",
    variants: Sequence[str] | None = None,
) -> None:
    """Raise if no selected attention path can serve ``capacity`` positions.

    The question is asked of the *selected* consumer, and of the family rather
    than of one kernel in it.

    BF16 256/512-head attention moves its logits to request-owned global scratch
    when a resident row would exceed the LDS budget, so that geometry is
    servable at any key count. Other BF16 geometries are charged the layer's
    actual key band. The INT8 consumer walks its keys in tiles and has no bound.

    ``gemma4_attention_serves_keys`` holds the strict kernel to one logit per
    live key in LDS. Each layer is charged the key count it actually presents,
    from :func:`gemma4_layer_key_count`: the whole context for a windowless
    layer, and ``window + rows - 1`` for a windowed one.

    A layer the strict kernel cannot serve is not automatically unservable. The
    WMMA flash prefills stage a fixed K/V tile and walk the keys in online-softmax
    batches, so their shared memory does not grow with the context, and a
    ``variants`` request that selects one of them for this geometry serves the
    layer. The question is asked through
    :func:`gemma4_attention_serves_keys`, which owns it, so the answer cannot
    drift from what the launchers do.

    ``rows`` is the widest block that will be submitted, and it widens a windowed
    layer's band. It defaults to the portable runner limit. A generator requesting
    a different automatic limit must pass that width here before loading weights.

    This is a capability refusal and it is deliberately loud and named. It is also
    deliberately callable without weights, so a caller can raise it before paying
    for a load rather than after.
    """

    capacity = int(capacity)
    if rows is None:
        rows = min(capacity, DEFAULT_PREFILL_BLOCK)
    resolved = str(kv_storage or "auto")
    if resolved == "auto":
        resolved = "bf16"
    if resolved == "int8_per_token_head":
        # The INT8 kernels walk a longer history in tiles, so every capacity runs.
        return
    for attention in config.attention:
        keys = gemma4_layer_key_count(attention, capacity, rows=int(rows))
        reason = gemma4_attention_serves_keys(
            head_dim=attention.head_dim,
            num_heads=attention.num_heads,
            num_kv_heads=attention.num_kv_heads,
            keys=keys,
            requested_variant=variants,
        )
        if reason is not None:
            raise NotImplementedError(
                f"no attention path serves {keys} keys for head_dim="
                f"{attention.head_dim} with {attention.num_heads}q/"
                f"{attention.num_kv_heads}kv at capacity {capacity}: {reason}"
            )


def load_gemma4_device_weights(
    reader: GGUFReader,
    *,
    hf_config: Mapping[str, Any] | None = None,
    backend: str = "hip_gfx1100",
) -> Gemma4DeviceWeights:
    """Load a Gemma 4 GGUF artifact into device-resident weights.

    The config comes from the artifact's GGUF metadata. ``hf_config`` overrides
    it for a checkpoint whose HF config.json is authoritative, such as a
    conversion the GGUF metadata cannot describe.
    """

    config = gemma4_text_config_from_reader(reader, hf_config=hf_config)
    specs = plan_gemma4_gguf_resident_specs(reader)
    by_slot = {spec.slot_path: spec for spec in specs}

    def require(slot: str) -> Gemma4GGUFWeightSpec:
        try:
            return by_slot[slot]
        except KeyError:
            raise KeyError(
                f"artifact has no tensor for {slot!r}; "
                f"planned slots are {sorted(by_slot)[:6]}..."
            ) from None

    owned: list[Any] = []
    try:
        embed = materialize_gemma4_gguf_device_weight(
            reader, require("token_embedding"), backend=backend
        )
        owned.append(embed)
        final_norm = load_host_array_to_device_as_dtype(
            "output_norm", _tensor_values(reader, require("output_norm")), "fp32"
        )
        owned.append(final_norm)

        # A tied checkpoint has no separate lm-head tensor, so the embedding
        # matrix is reused. That is a property of the artifact, not a fallback:
        # the reference ties the two when `tie_word_embeddings` is set.
        lm_head = None
        if not config.tie_word_embeddings:
            lm_head = materialize_gemma4_gguf_device_weight(
                reader, require("lm_head"), backend=backend
            )
            owned.append(lm_head)

        layers = []
        for index in range(config.num_hidden_layers):
            layers.append(_build_layer(reader, index, by_slot, config, backend, owned))

        # Dense MLP width is a per-layer property of the artifact. The metadata
        # carries a ``feed_forward_length`` array that may differ across layers,
        # and the kernels size the dense projections from the width they are
        # handed. Read each layer's width from its planned ``ffn_gate`` spec (the
        # logical shape's leading dimension is the projection's out_features) so
        # a narrower layer is never dispatched at the widest layer's size.
        dense_intermediate = tuple(
            int(by_slot[f"layers.{index}.ffn_gate"].source.shape[0])
            for index in range(config.num_hidden_layers)
        )
    except BaseException:
        for item in owned:
            item.free()
        raise

    return Gemma4DeviceWeights(
        config=config,
        embed_tokens=embed,
        final_norm=final_norm,
        layers=tuple(layers),
        backend=backend,
        lm_head=lm_head,
        dense_intermediate=dense_intermediate,
        _owned=owned,
    )


def _build_layer(
    reader: GGUFReader,
    index: int,
    by_slot: Mapping[str, Gemma4GGUFWeightSpec],
    config: Gemma4TextConfig,
    backend: str,
    owned: list[Any],
) -> Gemma4LayerPointers:
    """Assemble one layer's pointers from the artifact's slots."""

    prefix = f"layers.{index}."
    fields: dict[str, Any] = {}
    missing: list[str] = []

    gate_slot, up_slot, fused_field = _GATE_UP_FUSION
    gate_spec = by_slot.get(prefix + gate_slot)
    up_spec = by_slot.get(prefix + up_slot)
    if gate_spec is None or up_spec is None:
        # Both halves are required. A layer missing either is a real gap and is
        # reported by name rather than defaulted to a split projection.
        for slot, spec in ((gate_slot, gate_spec), (up_slot, up_spec)):
            if spec is None:
                missing.append(slot)
    else:
        fused = materialize_fused_gguf_device_weight(
            reader, (gate_spec, up_spec), backend=backend
        )
        owned.append(fused)
        fields[fused_field] = fused

    # Attention projections: one resident q|k|v weight and one launch instead
    # of three, whenever the artifact's storage can express it (see
    # ``can_fuse_gguf_device_weights``).
    #
    # Deliberately *not* fused on k_eq_v layers. Those run two projections
    # today (q and k -- there is no attn_v), and fusing them would be one
    # projection plus the post-projection split: still two launches, so the
    # split's 5.7-19.7 us and the transient fused buffer would be bought for
    # no reduction at all. Measured on the fixture geometry in the P6 split
    # investigation; re-check that number if the split's cost moves.
    fused_slots: frozenset[str] = frozenset()
    qkv_candidates = [by_slot.get(prefix + slot) for slot in ("attn_q", "attn_k", "attn_v")]
    if (
        not config.geometry(index).k_eq_v
        and all(spec is not None for spec in qkv_candidates)
    ):
        qkv_specs = tuple(spec for spec in qkv_candidates if spec is not None)
        if can_fuse_gguf_device_weights(qkv_specs):
            qkv = materialize_fused_gguf_device_weight(reader, qkv_specs, backend=backend)
            owned.append(qkv)
            fields["qkv_proj"] = qkv
            fused_slots = frozenset({"attn_q", "attn_k", "attn_v"})

    for slot, field_name in _SLOT_TO_FIELD.items():
        if slot in fused_slots:
            # Already carried by the fused weight above; materialising them
            # again would hold two copies of the same rows resident.
            continue
        spec = by_slot.get(prefix + slot)
        if spec is None:
            # v_proj genuinely does not exist on attention_k_eq_v layers; the
            # layer treats 0 as "reuse the raw K projection". Anything else
            # missing is a real gap and is reported rather than defaulted.
            if field_name == "v_proj" and config.geometry(index).k_eq_v:
                fields[field_name] = 0
                continue
            missing.append(slot)
            continue
        if field_name in _SCALAR_FIELDS:
            allocation = load_host_array_to_device_as_dtype(
                f"layers.{index}.{slot}", _tensor_values(reader, spec), "fp32"
            )
            owned.append(allocation)
            fields[field_name] = allocation.buffer.ptr
        else:
            weight = materialize_gemma4_gguf_device_weight(reader, spec, backend=backend)
            owned.append(weight)
            fields[field_name] = weight

    if missing:
        raise KeyError(
            f"layer {index} is missing {sorted(missing)}; the artifact does not "
            f"carry every tensor this layer's forward pass reads"
        )
    for name in _PROJECTION_FIELDS:
        if name not in fields:
            fields[name] = 0
    if "v_proj" not in fields:
        fields["v_proj"] = 0
    return Gemma4LayerPointers(**fields)


def _bf16_bits(values: np.ndarray) -> np.ndarray:
    """Round float32 to bfloat16 bit patterns, the way the kernels read them."""

    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    # Round to nearest even on the 16 discarded bits rather than truncating.
    rounding = ((bits >> 16) & 1) + np.uint32(0x7FFF)
    return ((bits + rounding) >> 16).astype(np.uint16)


def _gemma4_block_wmma_session(enabled: bool):
    """Scope the WMMA dense prefill opt-in to one Gemma 4 prefill block.

    An explicitly set ``HIPENGINE_GGUF_WMMA_PREFILL`` wins outright, so the env
    var stays a working rollback lever rather than something this wrapper
    silently overrides. When it is unset, a full block opts in and a partial
    block opts out.
    """

    if os.environ.get(_WMMA_PREFILL_ENV, "").strip():
        return contextlib.nullcontext()
    return wmma_prefill_session(enabled)
# The dense Q8_0 projections, admitted to the guarded d4x3 MMQ chain per shape.
#
# **Calibrated against the exact owner, and only reachable where that is the
# incumbent.** Every value here compares the chain with the strict
# `prefill_bf16_bf16_out` route, which is what a shape runs when WMMA prefill is
# off. With WMMA prefill on -- the default -- `_wmma_prefill_dispatch` claims the
# variant name first and the chain never sees the shape. That is the right
# outcome rather than a gap: measured against the WMMA owner at 512 rows the
# chain is **1.44x slower** (258.6 -> 373.2 ms for a 512-token prefill, campaign
# iteration 154), so a reorder that let it outrank the WMMA rewrite would
# regress the default prefill path by 44%. `tests/
# test_unit_gguf_q8_mmq_prefill_ordering.py` is the guard that makes such a
# reorder fail loudly instead of silently.
#
# risk_threshold governs how much of the matrix the sparse correction repairs,
# and the guard queues *more* as the threshold rises: measured on this model's
# real Q8_0 weights at 512 rows, 1e-8 queues 0.0% (and leaves 271-985 elements
# wrong), 1e-6 queues 0.2-0.3%, 1e-5 queues 1.5-2.5% and is bit-identical to the
# exact owner on every shape tried, 1e-4 queues 10-16%, and 1e-2 queues 100%.
# So 1e-5 is the setting where the chain is both exact and cheap; the same value
# the Qwen policies use. Repairing 10-16% of the elements at in_features MACs
# each costs about what the GEMM itself costs, which is why 1e-4 measured slower
# than the exact owner rather than faster.
#
# min_rows is per shape because the chain loses below 512 rows (0.45x-0.55x)
# against the exact owner, so the 64-row tail keeps it. (2112, 2816) is absent
# deliberately: 2112 is not a multiple of 128, so the d4 packing cannot serve it
# and that shape keeps its exact owner too. This table was calibrated at
# 512 rows. Larger runner blocks do not raise GEMMA4_Q8_MMQ_MAX_ROWS.
GEMMA4_Q8_MMQ_MIN_ROWS: dict[tuple[int, int], int] = {
    (2816, 2112): 512,
    (2816, 2048): 512,
    (4096, 2816): 512,
    (2816, 4096): 512,
    (8192, 2816): 512,
    (2816, 8192): 512,
}
GEMMA4_Q8_MMQ_MAX_ROWS = 4096
GEMMA4_Q8_MMQ_RISK_THRESHOLD = 1.0e-5
GEMMA4_Q8_MMQ_MAX_OUT_FEATURES = 8192


@dataclass
class Gemma4Runner:
    """Runs the Gemma 4 decoder forward pass over a KV cache.

    ``capacity`` is the number of positions the cache holds. Prefill and decode
    share one path: both append their tokens at the current offset and attend
    over everything written so far, so a decode step is a prefill of one token.
    """

    weights: Gemma4DeviceWeights
    capacity: int
    max_block: int = 0
    #: Unlike an explicit max_block, a backend's preferred width is subject
    #: to the same free-memory check as the portable default.
    auto_block_limit: int = field(default=DEFAULT_PREFILL_BLOCK, kw_only=True)
    #: History reserve, in rows, kept below the first live key of a bounded
    #: sliding layer so the decode graph's frozen bucket origin and end stay
    #: inside the cache. Defaults to the graph's bucket width; the graph refuses
    #: a runner whose reserve is smaller than its bucket. Lowering it only saves
    #: a few hundred rows per sliding layer.
    sliding_reserve: int = GEMMA4_SLIDING_BUCKET_WIDTH
    #: Bound on the logits projection buffers, in rows. A speculative verify
    #: reads one row per verified position; the default of one row is what keeps
    #: a wide prefill from sizing its logits scratch for the whole block.
    max_logits_rows: int = 1
    #: Whether a ``verification=True`` block runs its dense projections on the
    #: row-exact schedule, which makes every verify row bit-identical to the
    #: one-token decode step for that position. False runs them on the WMMA
    #: prefill kernels: faster for a wide block, and equal to one-token decode
    #: only within the production numerical envelope.
    verify_dense_exact: bool = True
    #: Whether :meth:`forward_batch` finds the tokens of greedy requests with the
    #: sketch of the output head, where there are kernels for it. Needs 2 MB for
    #: each logits row, and 210 MB for the sketch that all runners share.
    screened_head: bool = False
    #: The prefill-attention variants the execution profile requests, or ``None``
    #: for the layer's own automatic route selection. Verification passes the
    #: explicit strict variant rather than ``None`` so a verify block does not
    #: fall onto a production prefill route.
    prefill_attention_variants: tuple[str, ...] | None = None
    #: The decode-attention variants the execution profile requests, or ``None``
    #: for the strict native kernel. Consumed only at the layer's native/exact
    #: attention call site; the prefill routes are unaffected.
    decode_attention_variants: tuple[str, ...] | None = None
    #: The exact-prefill attention variants the execution profile requests, or
    #: ``None`` for the strict native kernel. Consumed only at the layer's
    #: native/exact attention call site and only for a multi-row sliding block;
    #: the tiled, aotriton, and profile-selected prefill routes are unaffected.
    exact_prefill_attention_variants: tuple[str, ...] | None = None
    #: KV storage request. ``bf16`` is the BF16 comparison path; ``auto`` is
    #: resolved to ``bf16``. ``int8_per_token_head`` selects the BF16-source INT8
    #: writer and the direct INT8 consumers over the owned INT8 cache.
    kv_storage: str = "bf16"
    kv_scale_dtype: str = "fp16"
    kv_scale_granularity: str = "per_token_head"
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))
    _buffers: list[DeviceBuffer] = field(default_factory=list, repr=False)
    _scratches: list[Gemma4LayerScratch] = field(default_factory=list, repr=False)
    _kv: list[Gemma4LayerKV] = field(default_factory=list, repr=False)
    #: Rows of KV each layer's cache owns: the full context for a global layer,
    #: the ``window - 1 + reserve + max(max_block, reserve)`` band for a sliding
    #: one. Parallel to ``_kv``.
    _kv_capacity: list[int] = field(default_factory=list, repr=False)
    #: Absolute position of each layer's cache slot 0. 0 for a global layer;
    #: a sliding layer's base moves forward as its bounded cache is rebased.
    _kv_base: list[int] = field(default_factory=list, repr=False)
    #: True when at least one layer's cache is smaller than ``capacity``.
    _bounded_sliding: bool = field(default=False, repr=False)
    #: Reusable staging buffer for a rebase copy, allocated once at
    #: construction for the widest bounded sliding layer. A rebase shifts the
    #: retained band toward slot 0, and the source and destination can overlap,
    #: so the copy goes through here rather than risking an undefined
    #: overlapping device memcpy. One plane serves every layer.
    _compact_staging: Any = field(default=None, repr=False)
    _int8_kv: Any = field(default=None, repr=False)
    _kv_storage_resolved: str = field(default="bf16", repr=False)
    _kv_scale_dtype_resolved: DType = field(default=DType.FP16, repr=False)
    _caches: list[DeviceBuffer] = field(default_factory=list, repr=False)
    _staging: dict[str, tuple[DeviceBuffer, int]] = field(default_factory=dict, repr=False)
    # One host-only multirow range per immutable RoPE config. Decode bypasses
    # this cache so single-token steps do not evict reusable prefill tables.
    _rope_prefill_tables: dict[
        Gemma4RopeConfig, tuple[int, int, np.ndarray, np.ndarray]
    ] = field(default_factory=dict, init=False, repr=False)
    _position: int = field(default=0, repr=False)
    # Rows of the most recent block, which is what ``hidden_state`` indexes.
    _last_rows: int = field(default=0, repr=False)
    # Logits rows the most recent launch projected, which is what ``_collect_block``
    # copies home (one, or the verify block's trailing rows).
    _last_logits_rows: int = field(default=1, repr=False)
    # Rows of post-output_norm state left in ``_normalized`` by the most recent
    # forward that asked for ``return_hidden``; 0 when the caller did not.
    _normalized_hidden_rows: int = field(default=0, repr=False)
    _screen: Any = field(default=None, repr=False)
    _closed: bool = field(default=False, repr=False)
    _q8_mmq_policy: Any = field(default=None, repr=False)
    _q8_mmq_library: Any = field(default=None, repr=False)
    _q8_mmq_workspace: Any = field(default=None, repr=False)
    _q8_mmq_risk_count: Any = field(default=None, repr=False)
    _q8_mmq_risk_indices: Any = field(default=None, repr=False)

    def __post_init__(self) -> None:
        config = self.weights.config
        if self.capacity <= 0:
            raise ValueError("capacity must be positive")
        if self.sliding_reserve < 0:
            raise ValueError(
                f"sliding_reserve must be non-negative, got {self.sliding_reserve}"
            )
        # Remember whether the block was chosen here rather than handed in, so
        # the fit check below may shrink only the block we picked. An explicit
        # block is the caller's request and fails loudly if it does not fit.
        auto_block = self.max_block <= 0
        if auto_block:
            if self.auto_block_limit <= 0:
                raise ValueError("auto_block_limit must be positive")
            self.max_block = min(self.capacity, self.auto_block_limit)
        if self.max_block > self.capacity:
            raise ValueError("max_block must not exceed capacity")
        # A capability refusal, raised here rather than at request time. Callers
        # that can reach the geometry without loading weights should call
        # gemma4_require_context_capacity first so the refusal costs nothing.
        self._resolve_kv_storage()
        self._validate_attention_shared_memory(config)

        hidden = config.hidden_size
        # Each layer's dense MLP can have its own width. Use the per-layer
        # widths the loader recorded from the artifact; a synthetic weights
        # object that carries none falls back to the config's single value.
        dense_widths = getattr(self.weights, "dense_intermediate", ()) or (
            config.intermediate_size,
        ) * len(config.attention)
        if len(dense_widths) != len(config.attention):
            raise ValueError(
                f"weights carry {len(dense_widths)} dense widths but the config "
                f"has {len(config.attention)} layers"
            )
        if auto_block:
            self.max_block = _fit_prefill_block(
                self.max_block,
                capacity=self.capacity,
                hidden=hidden,
                config=config,
                dense_widths=dense_widths,
                kv_storage=self._kv_storage_resolved,
                kv_scale_dtype=self._kv_scale_dtype_resolved,
                # The fit must charge the same reserve the allocation below
                # uses, or a non-default reserve would make the chosen block
                # overrun the device budget it was picked against.
                sliding_reserve=self.sliding_reserve,
            )
        # A verify block projects one logits row per verified position, so the
        # projection buffers are sized from this bound. Validated after the fit
        # shrink because a block smaller than the bound cannot carry the rows.
        if self.max_logits_rows <= 0:
            raise ValueError("max_logits_rows must be positive")
        if self.max_logits_rows > self.max_block:
            raise ValueError("max_logits_rows must not exceed max_block")
        # Every buffer taken below is owned by this runner, so a failure
        # partway through construction must release the ones already taken
        # rather than leaving them to the garbage collector, which does not own
        # device memory. The scratch objects are in the same list: they hold no
        # device buffers until a forward pass asks for one, but cleanup still
        # runs over them for symmetry with close().
        try:
            self._token_ids = self._alloc(self.max_block * _I64_BYTES)
            self._hidden = self._alloc(self.max_block * hidden * _BF16_BYTES)
            # Block-sized rather than single-row: the default path still
            # normalizes and projects only the last row, but ``return_hidden``
            # (M2) keeps every row's post-output_norm state here so a multi-row
            # lm_head can consume them without recomputing. 2.9 MB at a
            # 512-token block of 2816-wide states, against 25 GB in use.
            self._normalized = self._alloc(self.max_block * hidden * _BF16_BYTES)
            # Sized for the largest verify block's trailing rows, not one row:
            # the default of one row still only fills the base slice, so the
            # extra capacity is unread unless a caller asks for ``logits_rows``.
            self._logits = self._alloc(
                self.max_logits_rows * int(config.vocab_size or 0) * _F32_BYTES
            )
            # Greedy argmax route (D10): the 16-byte (index, value) result and
            # its partial scratch, pre-allocated beside _logits so no malloc
            # can happen inside a decode step or a captured graph.
            self._argmax_out = self._alloc(16)
            self._argmax_scratch = self._alloc(
                gemma4_logit_argmax_scratch_bytes(int(config.vocab_size or 0))
            )

            if self.screened_head:
                self._screen = self._make_screen()

            # One attention workspace serves every layer. The workspace is
            # transient -- a layer's launch chain finishes with it before the
            # next layer's starts -- and the block submits its layers serially
            # on one stream (the layer forward's default stream 0), so a later
            # layer's kernels are ordered behind the earlier layer's reads and
            # one allocation can serve them all. A per-layer owner instead
            # retains each layer's growth chain separately, which is what makes
            # a deep prefill's workspace scale with the layer count. Sharing
            # stays safe for anything queued elsewhere: the scratch keys its
            # buffers by stream, so another stream gets its own allocation
            # rather than one a kernel here may still be reading. Cleanup is
            # unchanged: every layer scratch still closes the owner it was
            # handed, and ``Gemma4AttentionScratch.close`` is idempotent, so the
            # workspace is synchronized and freed exactly once.
            shared_attention = Gemma4AttentionScratch()
            # The expert workspace is shared the same way; its free() is
            # idempotent, so every layer scratch can still release it.
            shared_experts = _shared_expert_scratch(
                self.max_block, hidden=hidden, config=config
            )
            for index, attention in enumerate(config.attention):
                self._scratches.append(
                    Gemma4LayerScratch(
                        tokens=self.max_block,
                        hidden_size=hidden,
                        dense_intermediate=dense_widths[index],
                        geometry=_layer_geometry(attention),
                        num_experts=config.num_experts,
                        top_k=config.top_k_experts,
                        expert_intermediate=config.moe_intermediate_size,
                        attention=shared_attention,
                        experts=shared_experts,
                    )
                )
                if self._kv_storage_resolved == "int8_per_token_head":
                    continue
                # A sliding layer reads only its window band, plus the decode
                # graph's history reserve, so it owns only that many rows. The
                # global layers keep the whole context; the INT8 owner below
                # keeps its own full-context layout.
                layer_capacity = gemma4_sliding_cache_rows(
                    attention,
                    self.capacity,
                    rows=self.max_block,
                    reserve=self.sliding_reserve,
                )
                self._kv_capacity.append(layer_capacity)
                self._kv_base.append(0)
                key = self._alloc(
                    layer_capacity * attention.num_kv_heads * attention.head_dim * _BF16_BYTES
                )
                value = self._alloc(
                    layer_capacity * attention.num_kv_heads * attention.head_dim * _BF16_BYTES
                )
                self._caches.extend((key, value))
                self._kv.append(
                    Gemma4LayerKV(
                        key_cache=key.ptr,
                        value_cache=value.ptr,
                        capacity=layer_capacity,
                        write_offset=0,
                    )
                )
            # The layers take their temporaries from one pool sized for the
            # widest layer, for the same reason they share the attention and
            # expert owners. Its free() is idempotent like theirs.
            shared_buffers = Gemma4SharedLayerBuffers.for_layers(self._scratches)
            for scratch in self._scratches:
                scratch.shared_buffers = shared_buffers
            self._bounded_sliding = any(
                bounded < self.capacity for bounded in self._kv_capacity
            )
            if self._bounded_sliding:
                # One staging plane, sized once for the widest bounded sliding
                # layer's retained tail. Allocating on demand retained every
                # superseded plane in ``_buffers`` for the runner's lifetime and
                # made ``_resident_bytes`` undercount the real peak.
                staging_bytes = 0
                for index, attention in enumerate(config.attention):
                    if attention.sliding_window is None:
                        continue
                    if self._kv_capacity[index] >= self.capacity:
                        continue
                    retained = int(attention.sliding_window) - 1 + self.sliding_reserve
                    staging_bytes = max(
                        staging_bytes,
                        retained
                        * attention.num_kv_heads
                        * attention.head_dim
                        * _BF16_BYTES,
                    )
                if staging_bytes:
                    self._compact_staging = self._alloc(staging_bytes)
            if self._kv_storage_resolved == "int8_per_token_head":
                # The INT8 owner allocates the payload, scale planes, page table
                # and FP32 consumer scratch; the runner keeps no BF16 K/V cache
                # and no full BF16 shadow.
                attentions = tuple(
                    (a.num_heads, a.num_kv_heads, a.head_dim) for a in config.attention
                )
                self._int8_kv = Gemma4Int8KVCache(
                    capacity=self.capacity,
                    max_block=self.max_block,
                    attentions=attentions,
                    backend=str(getattr(self.weights, "backend", "hip_gfx1100")),
                    scale_dtype=self._kv_scale_dtype_resolved,
                )
        except BaseException:
            # Mark closed first so a later close() cannot free the same buffers
            # a second time, then release everything taken so far.
            self._closed = True
            self._release_owned()
            raise
        # Last, with this runner's KV and scratch already resident: the dense
        # projections' pre-converted prefill operand, when the device has the
        # memory to spare. A weights object that cannot express it is skipped.
        ensure_dense_f16w = getattr(self.weights, "ensure_dense_f16w", None)
        if ensure_dense_f16w is not None:
            ensure_dense_f16w()

    def _validate_attention_shared_memory(self, config: Any) -> None:
        """Refuse a context the *selected* attention consumer cannot fit.

        Delegates to :func:`gemma4_require_context_capacity` so the pre-load
        check the generator runs and the construction check here cannot drift.
        """

        gemma4_require_context_capacity(
            config,
            self.capacity,
            rows=self.max_block,
            kv_storage=self._kv_storage_resolved,
            variants=self.prefill_attention_variants,
        )

    def _resolve_kv_storage(self) -> None:
        """Resolve the storage request to a concrete, supported mode.

        ``auto`` is the BF16 comparison path. ``int8_per_token_head`` is the
        only INT8 layout the writer and consumers implement (per-token/head
        scales, fp16 or fp32). Anything else is a named capability miss rather
        than a silent downgrade to BF16.
        """

        requested = str(self.kv_storage or "auto")
        if requested == "auto":
            requested = "bf16"
        if requested not in {"bf16", "int8_per_token_head"}:
            raise ValueError(
                f"unsupported KV storage {self.kv_storage!r}; the Gemma 4 runner "
                "implements 'bf16' and 'int8_per_token_head'"
            )
        self._kv_storage_resolved = requested
        if requested != "int8_per_token_head":
            self._kv_scale_dtype_resolved = DType.FP16
            return
        granularity = str(self.kv_scale_granularity or "per_token_head")
        if granularity != "per_token_head":
            raise ValueError(
                "the Gemma 4 INT8 KV cache implements per_token_head scale "
                f"granularity only; got {granularity!r}"
            )
        scale_dtype = DType.parse(self.kv_scale_dtype or "fp16")
        if scale_dtype not in {DType.FP16, DType.FP32}:
            raise ValueError(
                "the Gemma 4 INT8 KV cache implements fp16 or fp32 scales; "
                f"got {self.kv_scale_dtype!r}"
            )
        self._kv_scale_dtype_resolved = scale_dtype

    @property
    def uses_int8_kv(self) -> bool:
        """Whether this runner holds the INT8 per-token/head KV cache."""

        return self._int8_kv is not None

    @property
    def kv_cache(self) -> Gemma4Int8KVCache | None:
        """The owned INT8 KV cache, or ``None`` on the BF16 path."""

        return self._int8_kv

    @property
    def kv_storage_resolved(self) -> str:
        """The concrete storage mode this runner was built with."""

        return self._kv_storage_resolved

    @property
    def kv_scale_dtype_resolved(self) -> DType:
        """The concrete INT8 scale dtype this runner was built with."""

        return self._kv_scale_dtype_resolved

    def _alloc(self, nbytes: int) -> DeviceBuffer:
        if nbytes <= 0:
            raise ValueError(f"refusing to allocate {nbytes} bytes")
        buffer = malloc(nbytes)
        self._buffers.append(buffer)
        return buffer

    def _staging_buffer(self, name: str, nbytes: int) -> DeviceBuffer:
        """Return a reusable device buffer of at least ``nbytes``.

        Grown on demand and otherwise kept, never freed after a kernel launch.
        Freeing a buffer that an in-flight kernel still reads is a use-after-free
        the driver may only notice later, as a page-not-present fault somewhere
        else entirely. It also puts a device synchronization point on every layer
        of every token, which is most of what a decode step would otherwise cost.
        Growth is rare and geometric: a buffer is replaced only when a call
        needs more than any previous call did, and then it at least doubles, so a
        rising request replaces the buffer O(log) times over a session rather
        than several times per token. Replaced allocations are retained, never
        freed, so the memory a name holds stays within a constant factor of its
        largest request instead of growing with the number of requests.
        """

        held = self._staging.get(name)
        if held is not None:
            if held[1] >= nbytes:
                return held[0]
            # Geometric growth: at least double the current capacity, so a
            # request that keeps rising replaces the buffer O(log) times over a
            # session. Keeping the replaced allocation makes the retained total
            # O(largest request) rather than the sum of every request; freeing
            # it would be a use-after-free for an in-flight kernel.
            capacity = max(nbytes, held[1] * 2)
        else:
            capacity = nbytes
        buffer = malloc(capacity)
        self._buffers.append(buffer)
        self._staging[name] = (buffer, capacity)
        return buffer

    def reset(self) -> None:
        """Rewind to an empty sequence without freeing the cache."""

        self._position = 0
        self._last_rows = 0
        # The exposed states belonged to the sequence just rewound; a consumer
        # must not read them for a prompt that no longer exists.
        self._normalized_hidden_rows = 0
        if self._int8_kv is not None:
            self._int8_kv.reset()
        for index in range(len(self._kv)):
            self._kv[index] = Gemma4LayerKV(
                key_cache=self._kv[index].key_cache,
                value_cache=self._kv[index].value_cache,
                capacity=self._kv_capacity[index],
                write_offset=0,
            )
            self._kv_base[index] = 0

    def _make_screen(self) -> Any:
        """What finds greedy tokens without the whole output head, or None without kernels for it."""

        from hipengine.kernels.hip_gfx1100.quant.gguf_screened_head import ScreenedHead
        from hipengine.runtime.head_sketch import sketch_of

        config, head = self.weights.config, self.weights.lm_head or self.weights.embed_tokens
        vocab, hidden = int(config.vocab_size or 0), int(config.hidden_size)
        if head.spec.layout != LAYOUT_RAW_GGUF or tuple(head.spec.source.shape) != (vocab, hidden):
            return None
        sketch = sketch_of(self.weights, head.allocation("raw").tensor.ptr, quant=head.spec.quant_key,
                           features=hidden, vocabulary=vocab, backend=self.weights.backend)
        return None if sketch is None else ScreenedHead(sketch, self.max_logits_rows, inputs="bf16")

    def _release_owned(self) -> None:
        """Free every allocation this runner owns, once.

        Shared by :meth:`close` and the constructor's failure path. Staging
        buffers are members of ``_buffers``, so iterating that list releases
        them too, including the replaced allocations growth deliberately kept.
        """

        self._prefill_stage_release()
        if self._screen is not None:
            self._screen.close()
            self._screen = None
        for scratch in self._scratches:
            scratch.free()
        if self._int8_kv is not None:
            self._int8_kv.close()
            self._int8_kv = None
        for buffer in self._buffers:
            free(buffer)
        self._buffers.clear()
        self._staging.clear()
        self._rope_prefill_tables.clear()
        self._scratches.clear()
        self._kv.clear()
        self._caches.clear()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._release_owned()

    @property
    def position(self) -> int:
        return self._position

    @property
    def layer_count(self) -> int:
        """Number of blocks this runner holds KV for.

        Read from the config rather than from the BF16 cache list so an INT8
        runner still reports the model's layer count; a consumer that then asks
        for a BF16 :meth:`shared_kv` view gets a named capability miss instead
        of an empty iteration that silently drafts nothing.
        """

        return len(self.weights.config.attention)

    def shared_kv(self, layer_index: int) -> Gemma4SharedKV:
        """Return a read view of one layer's BF16 KV cache.

        The Gemma 4 assistant (MTP) head allocates no KV of its own: each of its
        four blocks attends against one of this model's last two layers, sharing
        the buffers written here rather than receiving a copy. This is the read
        side of that binding -- a consumer gets the two buffer addresses, how
        many positions are live, and the geometry it needs to index them, and
        has no way to append.

        ``live`` is the position count after the most recent forward, which is
        what a shared reader must attend over. A consumer that reads while a
        forward is in flight would see the previous count, so the draft step is
        expected to run between forwards rather than concurrently with one.

        The INT8 per-token/head cache has no BF16 read view -- the direct INT8
        consumer owns its own layout -- so this refuses that storage by name
        rather than returning pointers into a cache that does not exist.
        """

        if self._int8_kv is not None:
            raise NotImplementedError(
                "shared_kv requires BF16 KV storage; the INT8 per-token/head "
                "cache exposes no BF16 read view for the assistant head"
            )
        if not 0 <= layer_index < len(self._kv):
            raise IndexError(
                f"layer {layer_index} is out of range for a model with "
                f"{len(self._kv)} blocks"
            )
        attention = self.weights.config.attention[layer_index]
        entry = self._kv[layer_index]
        base = int(self._kv_base[layer_index])
        return Gemma4SharedKV(
            layer_index=int(layer_index),
            key_cache=int(entry.key_cache),
            value_cache=int(entry.value_cache),
            capacity=int(self._kv_capacity[layer_index]),
            live=int(self._position) - base,
            base=base,
            num_kv_heads=int(attention.num_kv_heads),
            head_dim=int(attention.head_dim),
        )

    def hidden_state(self, row: int = -1) -> DeviceBuffer:
        """Return the raw hidden state after the last block, for one row.

        This is the tensor the assistant head's pre-projection consumes as
        ``h_backbone``. ``row`` defaults to the last row of the most recent
        forward, which is the position the next draft step predicts from; a
        negative index counts back from that row and a positive one from the
        start of the block.

        The row count is the most recent forward's, not the accumulated position
        count: a prefill of 512 followed by a decode of 1 leaves one valid row,
        and indexing the 513 accumulated positions would read stale hidden state
        from before the decode.

        The buffer is BF16 and ``hidden_size`` wide, and is the runner's own
        scratch: it is valid until the next forward pass overwrites it.
        """

        hidden = int(self.weights.config.hidden_size)
        rows = int(self._last_rows)
        if rows <= 0:
            raise ValueError("no forward pass has run, so there is no hidden state")
        index = int(row)
        if index < 0:
            index += rows
        if not 0 <= index < rows:
            raise IndexError(
                f"row {row} is out of range for the last forward's {rows} rows"
            )
        return DeviceBuffer(
            ptr=int(self._hidden.ptr) + index * hidden * _BF16_BYTES,
            nbytes=hidden * _BF16_BYTES,
        )

    def rewind(self, position: int) -> None:
        """Drop back to an earlier position without clearing the cache.

        A speculative verify pass appends a whole draft and then accepts only a
        prefix of it, so the cache has to give back the rejected tail. The K/V
        written past ``position`` is left in place rather than cleared: the next
        forward overwrites a position before reading it, so clearing would cost
        the same write as the token that replaces it.

        ``_last_rows`` deliberately survives, because the hidden rows of the
        forward that was just rewound are still in the scratch buffer and are
        still the rows the accepted prefix was computed from. That is what lets
        a caller draft from the last accepted position after rewinding. The next
        forward replaces both, so a draft must not be taken across one.
        """

        if self._closed:
            raise RuntimeError("runner is closed")
        target = int(position)
        if not 0 <= target <= self._position:
            raise ValueError(
                f"cannot rewind to {target} from position {self._position}"
            )
        # Validate every layer before mutating: a bounded sliding layer has
        # compacted away everything below its base, and rewinding below the
        # first key the next block can read would silently attend over a
        # shifted window. Refuse by name instead, leaving the runner untouched:
        # the caller can reset and re-prefill, or rewind only within the
        # retained band. A speculative rejection rewinds to a prefix of the
        # block it just appended, which is always at or above the base.
        for index in range(len(self._kv)):
            attention = self.weights.config.attention[index]
            if attention.sliding_window is None:
                continue
            base = int(self._kv_base[index])
            first_live = _sliding_read_range(attention, target, 1)
            if first_live < base:
                raise ValueError(
                    f"cannot rewind layer {index} to position {target}: its "
                    f"sliding window starts at key {first_live}, below the "
                    f"retained cache base {base}. History below the base was "
                    "compacted away; reset() and re-prefill, or rewind only "
                    "within the retained band."
                )
        self._position = target
        for index in range(len(self._kv)):
            entry = self._kv[index]
            # The base is left in place: a rewind target inside the retained
            # band keeps the slots its positions already occupy.
            self._kv[index] = Gemma4LayerKV(
                key_cache=entry.key_cache,
                value_cache=entry.value_cache,
                capacity=self._kv_capacity[index],
                write_offset=target,
            )

    # --- cross-process KV state -----------------------------------------

    # The save/restore file schema this runner writes and accepts. Class
    # attributes, deliberately not dataclass fields: they are format constants,
    # not per-runner state.
    KV_STATE_SCHEMA = 2
    _KV_STATE_CHUNK_BYTES = 16 * 1024 * 1024

    def save_kv_state(
        self,
        path: str | Path,
        *,
        identity: Mapping[str, Any] | None = None,
        logits: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Serialize the live KV prefix to ``path`` for a later restore.

        The BF16 key and value planes of every layer are copied out up to the
        current position -- exactly the bytes a continuation's attention would
        read -- under a JSON header carrying the position, the per-layer plane
        sizes and the caller's ``identity`` mapping. ``logits``, the last
        row's FP32 logits, is stored alongside when given, so a restored
        caller can sample its first token without re-running the prefill.

        The file is a checkpoint of device bytes, not an engine input:
        :meth:`restore_kv_state` validates the capacity, the plane sizes and
        the identity, and refuses a mismatch rather than guessing.
        """
        if self._closed:
            raise RuntimeError("runner is closed")
        if self._int8_kv is not None:
            raise NotImplementedError(
                "save_kv_state requires the BF16 KV route; this runner holds "
                "an int8_per_token_head cache"
            )
        from hipengine.core.hip import HipMemcpyKind, get_hip_runtime

        runtime = get_hip_runtime()
        runtime.device_synchronize()
        position = int(self._position)
        if not 0 <= position <= self.capacity:
            raise RuntimeError(
                f"position {position} is outside capacity {self.capacity}"
            )
        if logits is not None:
            logits = np.ascontiguousarray(logits, dtype=np.float32)

        header = {
            "schema": self.KV_STATE_SCHEMA,
            "kind": "gemma4_kv_state",
            "capacity": int(self.capacity),
            "position": position,
            "layer_capacities": list(self._kv_capacity),
            "base_positions": list(self._kv_base),
            "plane_bytes": [int(cache.nbytes) for cache in self._caches],
            "identity": dict(identity) if identity is not None else None,
            "logits": None if logits is None else int(logits.size),
        }

        chunk = np.empty(self._KV_STATE_CHUNK_BYTES, dtype=np.uint8)
        chunk_ptr = host_array_ptr(chunk)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            handle.write(json.dumps(header).encode("utf-8") + b"\n")
            for index, cache in enumerate(self._caches):
                layer = index // 2
                per_position = int(cache.nbytes) // self._kv_capacity[layer]
                remaining = (position - self._kv_base[layer]) * per_position
                done = 0
                while remaining > 0:
                    take = min(self._KV_STATE_CHUNK_BYTES, remaining)
                    runtime.memcpy(
                        chunk_ptr, cache.ptr + done, take, HipMemcpyKind.DEVICE_TO_HOST
                    )
                    handle.write(memoryview(chunk)[:take])
                    done += take
                    remaining -= take
            if logits is not None:
                handle.write(logits.tobytes())
        return header

    def restore_kv_state(
        self,
        path: str | Path,
        *,
        identity: Mapping[str, Any] | None = None,
    ) -> np.ndarray | None:
        """Restore a KV prefix saved by :meth:`save_kv_state`.

        Returns the saved last-row logits when the file carries them. The
        planes are copied into this runner's own caches and the position is
        set to the saved one, so the next :meth:`forward` decodes from exactly
        the cached prefix without the prefill that produced it.

        The saved capacity, the per-layer plane sizes and -- when ``identity``
        is given -- the identity fields the caller names must match this runner.
        ``identity`` is a requirement, not a full-record comparison: each key
        the caller passes must be present with the same value in the file's
        identity, so a caller can bind a state to the fields that actually
        determine its bytes (prompt ids, artifact, geometry) while keeping
        build provenance out of the binding. A file whose identity is null
        while the caller passes one is also a mismatch: the caller knows
        something the file does not. Every mismatch raises ``ValueError``
        naming it; nothing is partially restored, because the validation runs
        before the first byte lands in a cache.
        """
        if self._closed:
            raise RuntimeError("runner is closed")
        if self._int8_kv is not None:
            raise NotImplementedError(
                "restore_kv_state requires the BF16 KV route; this runner "
                "holds an int8_per_token_head cache"
            )
        from hipengine.core.hip import HipMemcpyKind, get_hip_runtime

        runtime = get_hip_runtime()
        path = Path(path)
        with path.open("rb") as handle:
            header = json.loads(handle.readline().decode("utf-8"))
            if header.get("schema") != self.KV_STATE_SCHEMA:
                raise ValueError(
                    f"kv state schema {header.get('schema')!r} is not "
                    f"{self.KV_STATE_SCHEMA}"
                )
            if header.get("kind") != "gemma4_kv_state":
                raise ValueError(f"kv state kind {header.get('kind')!r} is unrecognized")
            if int(header["capacity"]) != int(self.capacity):
                raise ValueError(
                    f"kv state capacity {header['capacity']} does not match this "
                    f"runner's capacity {self.capacity}"
                )
            planes = [int(cache.nbytes) for cache in self._caches]
            if [int(size) for size in header["plane_bytes"]] != planes:
                raise ValueError(
                    f"kv state plane sizes {header['plane_bytes']} do not match "
                    f"this runner's {planes}"
                )
            saved_identity = header.get("identity")
            if identity is not None:
                wanted = dict(identity)
                if saved_identity is None or any(
                    saved_identity.get(key) != value for key, value in wanted.items()
                ):
                    raise ValueError(
                        f"kv state identity mismatch: file has {saved_identity!r}, "
                        f"caller requires {wanted!r}"
                    )
            position = int(header["position"])
            if not 0 <= position <= self.capacity:
                raise ValueError(
                    f"kv state position {position} is outside this runner's "
                    f"capacity {self.capacity}"
                )

            if header.get("layer_capacities") != list(self._kv_capacity):
                raise ValueError("kv state layer capacities do not match this runner")
            bases = header.get("base_positions")
            if (
                not isinstance(bases, list)
                or len(bases) != len(self._kv_capacity)
                or any(
                    type(base) is not int or not 0 <= base <= position
                    or position - base > capacity
                    for base, capacity in zip(bases, self._kv_capacity)
                )
            ):
                raise ValueError("kv state base positions are outside the layer capacities")

            logits_count = header.get("logits")
            if logits_count is not None and (
                type(logits_count) is not int or logits_count < 0
            ):
                raise ValueError("kv state logits count must be nonnegative")
            payload_bytes = sum(
                (position - bases[index // 2])
                * (int(cache.nbytes) // self._kv_capacity[index // 2])
                for index, cache in enumerate(self._caches)
            ) + (0 if logits_count is None else logits_count * 4)
            if path.stat().st_size - handle.tell() != payload_bytes:
                raise ValueError("kv state payload size does not match its layout")

            # Validation is done: rewind the exposed state, then land the bytes.
            self.reset()
            for index, cache in enumerate(self._caches):
                layer = index // 2
                per_position = int(cache.nbytes) // self._kv_capacity[layer]
                remaining = (position - bases[layer]) * per_position
                done = 0
                while remaining > 0:
                    take = min(self._KV_STATE_CHUNK_BYTES, remaining)
                    data = handle.read(take)
                    if len(data) != take:
                        raise ValueError(
                            f"kv state file {path} ends inside its planes"
                        )
                    runtime.memcpy(
                        cache.ptr + done,
                        ctypes.cast(data, ctypes.c_void_p).value or 0,
                        take,
                        HipMemcpyKind.HOST_TO_DEVICE,
                    )
                    done += take
                    remaining -= take
            logits = None
            if header.get("logits") is not None:
                raw = handle.read(int(header["logits"]) * 4)
                if len(raw) != int(header["logits"]) * 4:
                    raise ValueError(f"kv state file {path} ends inside its logits")
                logits = np.frombuffer(raw, dtype=np.float32).copy()

        for index in range(len(self._kv)):
            entry = self._kv[index]
            self._kv[index] = Gemma4LayerKV(
                key_cache=entry.key_cache,
                value_cache=entry.value_cache,
                capacity=self._kv_capacity[index],
                write_offset=position - bases[index],
            )
        self._kv_base[:] = bases
        self._position = position
        return logits

    @property
    def normalized_hidden(self) -> DeviceBuffer:
        """Post-``output_norm`` states for the last block that asked for them.

        ``rows`` worth of rows are live; see :attr:`normalized_hidden_rows`.
        The buffer is device-resident so a multi-row lm_head can launch against
        it without a round trip. Reading 0 rows means the last forward did not
        ask for ``return_hidden``.
        """

        return self._normalized

    @property
    def normalized_hidden_rows(self) -> int:
        """How many rows of :attr:`normalized_hidden` are valid (0 if none)."""

        return self._normalized_hidden_rows

    @contextmanager
    def image_input(self, embeddings: dict[int, np.ndarray], spans: Sequence[tuple[int, int]]):
        """Scope projected image rows to one request, after text embedding scaling."""

        if getattr(self, "_image_embeddings", None) is not None:
            raise RuntimeError("image input is already active on this runner")
        hidden = int(self.weights.config.hidden_size)
        image_spans = tuple((int(a), int(b)) for a, b in spans)
        previous = 0
        for begin, end in image_spans:
            if begin < previous or end <= begin or end > self.capacity:
                raise ValueError("image spans must be ordered, disjoint and within capacity")
            previous = end
        gemma4_image_block_ranges(previous, self.max_block, image_spans)
        expected = {index for begin, end in image_spans for index in range(begin, end)}
        if set(embeddings) != expected:
            raise ValueError("image embedding rows must cover exactly the image spans")
        values = {}
        for index, row in embeddings.items():
            value = np.asarray(row, dtype=np.float32)
            if value.shape != (hidden,) or not np.isfinite(value).all():
                raise ValueError(f"image embedding row must be finite and shaped ({hidden},)")
            values[index] = _bf16_bits(value)
        self._image_embeddings, self._image_spans = values, image_spans
        try:
            yield
        finally:
            self._image_embeddings, self._image_spans = None, ()

    def _image_block_active(self, start: int, rows: int) -> bool:
        return any(a < start + rows and b > start
                   for a, b in getattr(self, "_image_spans", ()))

    def _validated_tokens(self, token_ids: Sequence[int]) -> list[int]:
        """Admission checks shared by :meth:`forward` and :meth:`forward_argmax`."""

        if self._closed:
            raise RuntimeError("runner is closed")
        tokens = [int(t) for t in token_ids]
        rows = len(tokens)
        if rows == 0:
            raise ValueError("token_ids must not be empty")
        if self._position + rows > self.capacity:
            raise ValueError(
                f"{rows} tokens from position {self._position} exceeds capacity {self.capacity}"
            )
        vocab = int(self.weights.config.vocab_size or 0)
        if vocab <= 0:
            raise ValueError("config carries no vocab_size, so logits cannot be sized")
        for token in tokens:
            if not 0 <= token < vocab:
                raise ValueError(f"token id {token} is outside the vocabulary of {vocab}")
        return tokens

    def forward(
        self,
        token_ids: Sequence[int],
        *,
        apply_softcap: bool = True,
        return_hidden: bool = False,
        logits_rows: int = 1,
        capture_layers: list[np.ndarray] | None = None,
        verification: bool = False,
    ) -> np.ndarray:
        """Run ``token_ids`` through the model and return the last row's logits.

        The tokens append to the sequence at the current position, so calling
        this repeatedly with single tokens is incremental decode and calling it
        once with a prompt is prefill. Both are the same computation.

        A prompt wider than ``max_block`` is forwarded as consecutive blocks.
        ``max_block`` bounds the per-layer scratch, which is a property of the
        widest block a device is asked to hold rather than of the context: at
        the real 26B artifact's default context the difference is 52.68 GB of
        scratch against 3.29 GB. The mask uses absolute positions. Changing
        block width can change the projection and routing arithmetic, so
        production outputs need not be identical across split schedules.

        ``apply_softcap=False`` returns the raw projection, before
        ``final_logit_softcapping``. The cap is part of the model's output
        distribution and so is applied by default; the raw values are exposed
        because a saturated cap destroys the ordering information a parity
        comparison needs.

        ``return_hidden=True`` additionally keeps the final block's
        post-``output_norm`` states for **every** row of that block instead of
        only the last, exposed through :attr:`normalized_hidden` and
        :attr:`normalized_hidden_rows`. This is ``h`` -- the tensor llama.cpp
        names ``t_h_nextn`` -- which a multi-row lm_head consumes without
        recomputing. The last row's logits are unchanged by it: the norm writes
        each row independently, so the default path and this one agree
        byte-for-byte on the row the projection reads.

        ``logits_rows=k`` returns the last ``k`` rows' logits as a ``(k, vocab)``
        array instead of one row, which is what a speculative verify pass reads:
        it forwards a draft in one call and needs the target's own distribution
        at every drafted position, not just the last. ``k`` is bounded by
        ``max_logits_rows``, the constructor's bound on the projection buffers.
        The mask is built from absolute positions, so a row never depends on
        how many rows accompany it; whether its arithmetic equals a one-token
        forward's is the ``verification`` contract below.

        ``verification=True`` keeps a batched speculative block on the strict
        attention arithmetic used by target decode rather than the production
        prompt-prefill variants. The strict variant is named explicitly so a
        verify block does not fall onto the layer's automatic tiled route.
        With ``verify_dense_exact`` (the runner's default) its dense projections
        also stay on the row-exact schedule, and every returned row is then
        bit-identical to the one-token forward for that position. A runner built
        with ``verify_dense_exact=False`` runs them on the WMMA prefill kernels
        instead, and its rows match one-token decode within the production
        numerical envelope rather than bit for bit.

        ``capture_layers`` appends the residual stream after each block, as a
        ``(rows, hidden)`` BF16 array, to the list it is given. It is a
        diagnostic: it costs a device-to-host copy per layer, so a generation
        path does not pass it.
        """

        tokens = self._validated_tokens(token_ids)
        rows = len(tokens)

        wanted = int(logits_rows)
        if not 1 <= wanted <= self.max_logits_rows:
            raise ValueError(
                f"logits_rows {wanted} is outside 1..{self.max_logits_rows}, the "
                f"runner's projection buffer bound"
            )

        if wanted > rows:
            raise ValueError(f"logits_rows {wanted} exceeds this forward's {rows} rows")
        logits = None
        last_start = min(((rows - 1) // self.max_block) * self.max_block, rows - wanted)
        block_starts = [*range(0, last_start, self.max_block), last_start]
        if self._image_block_active(self._position, rows):
            if wanted != 1:
                raise ValueError("image prefill returns one logits row")
            relative_spans = tuple((a - self._position, b - self._position)
                                   for a, b in self._image_spans)
            block_starts = [a for a, _ in gemma4_image_block_ranges(rows, self.max_block, relative_spans)]
            last_start = block_starts[-1]
        # A prompt of several blocks stages each block's content off the compute
        # stream, alternating two staging slots; see ``_prefill_stage_begin``.
        pipelined = len(block_starts) > 1
        try:
            for index, start in enumerate(block_starts):
                self._prefill_stage_slot = (
                    index % self._PREFILL_STAGE_SLOTS if pipelined else None
                )
                # Only this loop's last block's logits are returned; every earlier
                # block's copy is overwritten on the next iteration, so its final
                # norm, projection and device-to-host copy are unread.
                last = start == last_start
                end = rows if last else block_starts[index + 1]
                block = tokens[start:end]
                # A full block opts into the dense WMMA prefill; a partial block or a
                # verify block stays on the strict route. An explicitly set
                # HIPENGINE_GGUF_WMMA_PREFILL wins outright inside the session.
                # Gemma 4's contract is that a block equals repeated one-row
                # forwards bit for bit, and the narrow-projection thread lever
                # reassociates the one-row reduction only, so this family keeps
                # the pack8 GEMV parent block size on every path. The lever was
                # measured on Qwen3.8 decode shapes; it needs its own Gemma 4
                # profile gate before this scope can be narrowed.
                with _gemma4_block_wmma_session(
                    not verification and len(block) == self.max_block
                ), pack8_gemv_exact_threads_session(True):
                    logits = self._forward_block(
                        block,
                        apply_softcap=apply_softcap,
                        needs_logits=last,
                        return_hidden=return_hidden,
                        logits_rows=wanted if last else 1,
                        capture_layers=capture_layers,
                        verification=verification,
                        # The semantic phase of *this call*, not of the block: a
                        # single-token forward is an incremental decode step, and a
                        # prompt chunked into blocks is prefill even when its final
                        # chunk is one row. The decode-attention preference is
                        # forwarded only for the former.
                        decode_phase=rows == 1,
                    )
        finally:
            self._prefill_stage_slot = None
        assert logits is not None
        return logits

    def forward_argmax(
        self,
        token_ids: Sequence[int],
        *,
        apply_softcap: bool = True,
    ) -> int:
        """Run ``token_ids`` and return the greedy token without the vocab copy.

        Identical computation, admission, and chunking to :meth:`forward`, but
        the collect phase argmaxes on the device behind the softcap and
        transfers the winning index — 16 bytes instead of the full-vocab logits
        (D10's greedy route; the host-side cost it removes is the ~0.118 ms
        1 MB sync D2H plus the 0.016 ms ``np.argmax`` measured on this box).

        The token equals ``int(np.argmax(forward(...)))`` exactly: the battery
        in ``tests/test_gpu_gemma4_argmax_kernel.py`` pins first-maximum index
        equality, bitwise value equality, NaN semantics, and the chained
        after-softcap comparator against what the host path reads back. The
        full-logits path stays as :meth:`forward` for diagnostics, gates, and
        any non-greedy sampler.
        """

        tokens = self._validated_tokens(token_ids)
        rows = len(tokens)
        token = -1
        last_start = ((rows - 1) // self.max_block) * self.max_block
        blocks = tuple((a, min(a + self.max_block, rows)) for a in range(0, rows, self.max_block))
        if self._image_block_active(self._position, rows):
            relative_spans = tuple((a - self._position, b - self._position)
                                   for a, b in self._image_spans)
            blocks = gemma4_image_block_ranges(rows, self.max_block, relative_spans)
            last_start = blocks[-1][0]
        pipelined = len(blocks) > 1
        try:
            for index, (start, end) in enumerate(blocks):
                self._prefill_stage_slot = (
                    index % self._PREFILL_STAGE_SLOTS if pipelined else None
                )
                block = tokens[start:end]
                with _gemma4_block_wmma_session(len(block) == self.max_block):
                    token = self._forward_block(
                        block,
                        apply_softcap=apply_softcap,
                        needs_logits=start == last_start,
                        collect_argmax=True,
                        decode_phase=rows == 1,
                    )
        finally:
            self._prefill_stage_slot = None
        assert token is not None
        return int(token)

    # --- physically packed multi-request forward ------------------------

    def forward_batch(
        self,
        runners: Sequence[Gemma4Runner],
        token_rows: Sequence[Sequence[int]],
        *,
        verification: bool = True,
        apply_softcap: bool = True,
        greedy: bool = False,
    ) -> list[np.ndarray]:
        """Run several requests through one physically packed block.

        ``self`` is a separate packed execution workspace, not one of
        ``runners``: it holds the packed block's hidden states, normalized rows
        and logits, while each runner keeps its own KV cache, position and
        hidden-state buffer. Every runner and the workspace must be built from
        the same resident :class:`Gemma4DeviceWeights`, because a packed block
        runs one layer table over every row.

        ``token_rows[i]`` are the tokens ``runners[i]`` appends. The rows are
        flattened into one physical block, so every norm, every dense
        projection, the router, the experts and the lm head run **once over all
        rows** rather than once per request. Only the rotation, the cache append
        and the attention launch repeat per request, each against that request's
        own cache, position, sliding base and keep mask. That is the difference
        between this and a loop of one-request forwards: a loop re-reads every
        weight once per request, and this reads each weight once for the whole
        block.

        Ragged widths are the point: any mix of row counts is one block, up to
        the workspace's ``max_block``. The concurrency cases the engine runs are
        C1 through C4, which differ only in how many requests contribute rows.

        ``verification=True`` (the default) is the speculative verify contract:
        the dense projections stay on the row-exact schedule, each request's
        rows are attended with that request's own one-token decode ranges, and
        the router runs row by row. Nothing a neighbor contributes reaches a
        row's positions, mask, cache or attention range, and the router and
        attention are per row, so a row cannot depend on who shares its block.
        That is what strict and batch-invariant keep.

        The dense stages are one launch over the packed rows, so a request's row
        is computed by the kernel the dispatch selects for the packed width, not
        for that request's own row count. Under ``verification=True`` both are
        the row-exact schedule -- the same one the request's own multi-row
        verify block uses -- and its per-row equality with a one-token forward
        is the ``verify_dense_exact`` contract, which packing does not change.
        The expert stage is the one that reads a width as an input: see
        ``gemma4_experts_forward_bf16``, whose route reads the scratch's declared
        token count and whose WMMA owners read the live lane count.

        ``verification=False`` runs the production prefill arithmetic. The
        dense projections are one launch over the packed block, so a request
        whose rows would individually have taken a different projection kernel
        now shares this one: one physical launch cannot carry two schedules, and
        this is a composition change the production profile allows. The WMMA
        prefill session is therefore enabled only when **every** request's own
        block would have enabled it, never because the packed total happens to
        fill the workspace. Callers that must keep the row-exact schedule --
        strict, batch-invariant, and every verify -- pass ``verification=True``.

        Returns one ``(rows, vocab)`` logits array per request, in the order
        given, with ``final_logit_softcapping`` applied unless
        ``apply_softcap=False``. With ``greedy=True`` it returns only the
        likeliest token of each row, as ``(rows,)`` integers, where
        ``screened_head`` is on and there are kernels for it. The cap keeps the
        order of the logits, so it changes no such token. Each runner's position advances by its own row
        count, its ``hidden_state(row)`` is preserved for its own rows, and its
        sliding caches are rebased exactly as its own forward would have
        rebased them.

        Everything that can be refused is refused before the first device call:
        a request over its own capacity, a token outside the vocabulary, a
        request or workspace that does not share the weights, a packed block
        wider than the workspace, INT8 KV storage, and a request whose dense
        schedule differs from the workspace's. Nothing is partially executed,
        so a refusal leaves every request exactly where it was.
        """

        batch = self._validated_batch(runners, token_rows)
        requests = list(runners)
        config = self.weights.config
        hidden = int(config.hidden_size)
        vocab = int(config.vocab_size or 0)
        row_exact = bool(verification and self.verify_dense_exact)

        offsets: list[int] = []
        cursor = 0
        for rows in batch:
            offsets.append(cursor)
            cursor += len(rows)
        total = cursor

        # Whether this block opts the dense projections into the WMMA prefill
        # kernels. A one-request block opts in only when it is a full block (see
        # ``_gemma4_block_wmma_session``), so the packed decision is the
        # conjunction of the requests' own decisions -- never the packed total
        # filling the workspace. Otherwise four one-token decode requests would
        # cross the threshold together and be promoted onto prompt-prefill
        # arithmetic that none of them would have run alone. When the requests
        # disagree, the block keeps the non-WMMA schedule: one physical launch
        # cannot carry two projection schedules, and the conservative side is the
        # one that does not promote new arithmetic.
        packed_wmma_prefill = not verification and all(
            len(rows) == runner.max_block for runner, rows in zip(requests, batch)
        )

        screen = self._screen if greedy else None
        packed_tokens = [token for rows in batch for token in rows]
        ids = np.ascontiguousarray(packed_tokens, dtype=np.int64)
        enqueue_host_to_device(
            self._token_ids, host_array_ptr(ids), ids.nbytes, stream=0
        )

        # Each request stages its own rope tables and keep mask into its own
        # staging buffers, so no two requests can share a table or a mask, and
        # rebases its own bounded sliding caches before the launches that read
        # them. Both are ordered on the launch stream ahead of the layers.
        staged = []
        for runner, rows in zip(requests, batch):
            tables, masks = runner._stage_block_content(rows, stream=0)
            runner._prepare_sliding_caches(runner.position, len(rows), stream=0)
            staged.append((tables, masks))

        def segments(index: int) -> list[Gemma4PackedSegment]:
            """This layer's segmentation: one segment per request, in row order."""

            attention = config.geometry(index)
            layer_segments: list[Gemma4PackedSegment] = []
            for runner, rows, (tables, masks), row_start in zip(
                requests, batch, staged, offsets
            ):
                rows_i = len(rows)
                base = int(runner._kv_base[index])
                entry = runner._kv[index]
                # ``key_begin`` and the write offset are cache-relative, exactly
                # as the one-request path computes them from its own base; the
                # mask keeps absolute columns, which is why it is passed
                # unshifted and indexed by the shortened key count.
                write_offset = runner.position - base
                key_begin = max(
                    0,
                    _sliding_read_range(attention, runner.position, rows_i) - base,
                )
                window = (
                    write_offset + rows_i - key_begin
                    if attention.sliding_window is None
                    else int(attention.sliding_window)
                )
                cos_buf, sin_buf = tables[attention.rope]
                mask_buf = masks[attention.sliding_window]
                layer_segments.append(
                    Gemma4PackedSegment(
                        row_start=row_start,
                        rows=rows_i,
                        kv=Gemma4LayerKV(
                            key_cache=entry.key_cache,
                            value_cache=entry.value_cache,
                            capacity=runner._kv_capacity[index],
                            write_offset=write_offset,
                        ),
                        cos_ptr=cos_buf.ptr,
                        sin_ptr=sin_buf.ptr,
                        keep_mask_ptr=mask_buf.ptr,
                        key_begin=key_begin,
                        window=window,
                        # This request's rows each repeat its own one-token
                        # step, which the router loop needs to know even when
                        # the request contributes a single row and therefore
                        # needs no per-row decode ranges.
                        row_exact=row_exact,
                        # A row-exact request attends each of its own rows over
                        # that row's own decode range; a one-row request is
                        # already that computation.
                        row_decode_attention=(
                            runner._row_decode_attention(
                                attention, runner.position, rows_i, base
                            )
                            if row_exact and rows_i > 1
                            else None
                        ),
                        **runner._attention_scope(
                            rows=rows_i,
                            verification=bool(verification),
                            row_exact=row_exact,
                            # A one-row request is a decode step's computation
                            # even when it shares the block with a wide verify.
                            decode_phase=rows_i == 1,
                        ),
                    )
                )
            return layer_segments

        with self._q8_mmq_block_session(total), _gemma4_block_wmma_session(
            packed_wmma_prefill
        ), pack8_gemv_exact_threads_session(True):
            self._launch_block(
                packed_tokens,
                tables={},
                masks={},
                kv_write_offset=0,
                key_begin_at=None,
                stream=0,
                stream_moe=-1,
                needs_logits=True,
                return_hidden=False,
                logits_rows=total,
                verification=bool(verification),
                decode_phase=False,
                packed_segments=segments,
                screen=screen,
            )

        # Hand each request its own rows of the final hidden state, so
        # ``runner.hidden_state(row)`` -- what the assistant head primes from --
        # keeps meaning that request's verify rows. The copies are enqueued on
        # the launch stream ahead of the logits copy below, which drains it.
        from hipengine.core.hip import HipMemcpyKind, get_hip_runtime

        runtime = get_hip_runtime()
        for runner, rows, offset in zip(requests, batch, offsets):
            rows_i = len(rows)
            runtime.memcpy_async(
                int(runner._hidden.ptr),
                int(self._hidden.ptr) + offset * hidden * _BF16_BYTES,
                rows_i * hidden * _BF16_BYTES,
                HipMemcpyKind.DEVICE_TO_DEVICE,
                0,
            )

        tokens = None if screen is None else self._screened_tokens(screen, total)
        cap = config.final_logit_softcapping
        if tokens is None and apply_softcap and cap:
            gemma4_logit_softcap_f32(
                self._logits.ptr, total * vocab, float(np.float32(cap)), stream=0
            )

        results: list[np.ndarray] = []
        for rows, offset in zip(batch, offsets):
            if tokens is not None:
                results.append(tokens[offset : offset + len(rows)])
                continue
            rows_i = len(rows)
            logits = np.empty((rows_i, vocab), dtype=np.float32)
            copy_device_to_host(
                host_array_ptr(logits),
                DeviceBuffer(
                    ptr=int(self._logits.ptr) + offset * vocab * _F32_BYTES,
                    nbytes=rows_i * vocab * _F32_BYTES,
                ),
                logits.nbytes,
            )
            results.append(logits)

        # Per-request bookkeeping, after every device call that can raise: a
        # position that advanced for a block whose logits were never read would
        # silently lose the request's place in the sequence.
        for runner, rows in zip(requests, batch):
            rows_i = len(rows)
            runner._position += rows_i
            runner._last_rows = rows_i
            # The normalized rows of this block live in the workspace, not in
            # the request's buffer, so a consumer must not read stale ones.
            runner._normalized_hidden_rows = 0
            for index in range(len(runner._kv)):
                entry = runner._kv[index]
                runner._kv[index] = Gemma4LayerKV(
                    key_cache=entry.key_cache,
                    value_cache=entry.value_cache,
                    capacity=runner._kv_capacity[index],
                    write_offset=runner._position - int(runner._kv_base[index]),
                )
        # The workspace holds no sequence of its own; ``hidden_state`` and
        # ``normalized_hidden`` describe the packed block it just ran.
        self._last_rows = total
        return results

    def _screened_tokens(self, screen: Any, rows: int) -> np.ndarray | None:
        """What the screen found for the rows of the last block. Where it cannot tell, None, after the whole head."""

        tokens = screen.tokens(rows)
        if tokens is not None and int(tokens.max()) < int(self.weights.config.vocab_size or 0):
            return tokens
        self._launch_head(self._normalized.ptr, rows, stream=0)  # Logits that are not finite end here as well.
        return None

    def _validated_batch(
        self,
        runners: Sequence[Gemma4Runner],
        token_rows: Sequence[Sequence[int]],
    ) -> list[list[int]]:
        """Admission for :meth:`forward_batch`, before any device work.

        Every check here is a capability question about a request or about the
        packing, and every one of them is answered before the first device call
        so a refusal cannot leave one request's cache appended and another's
        not.
        """

        if self._closed:
            raise RuntimeError("runner is closed")
        requests = list(runners)
        rows_per_request = list(token_rows)
        if not requests:
            raise ValueError("forward_batch needs at least one request")
        if len(requests) != len(rows_per_request):
            raise ValueError(
                f"forward_batch got {len(requests)} runners and "
                f"{len(rows_per_request)} token rows; they are one-to-one"
            )
        batch: list[list[int]] = []
        total = 0
        for position, (runner, tokens) in enumerate(zip(requests, rows_per_request)):
            if runner is self:
                raise ValueError(
                    "forward_batch's workspace must not be one of the requests it "
                    "executes: the workspace holds the packed block's rows, so a "
                    "request that was also the workspace would have its own hidden "
                    "state overwritten by every other request's rows"
                )
            if runner.weights is not self.weights:
                raise ValueError(
                    f"request {position} does not share this workspace's resident "
                    "weights; a packed block runs one layer table over every row, "
                    "so the workspace and every request must be built from the "
                    "same Gemma4DeviceWeights"
                )
            if runner._int8_kv is not None or self._int8_kv is not None:
                raise NotImplementedError(
                    "forward_batch requires BF16 KV storage on the workspace and "
                    "on every request; the INT8 per-token/head owner writes one "
                    "block-wide span and implements no per-request layout"
                )
            if bool(runner.verify_dense_exact) != bool(self.verify_dense_exact):
                raise ValueError(
                    f"request {position} has verify_dense_exact="
                    f"{runner.verify_dense_exact} but the workspace has "
                    f"{self.verify_dense_exact}; one packed launch runs one dense "
                    "schedule for every row"
                )
            rows = runner._validated_tokens(tokens)
            if len(rows) > runner.max_block:
                raise ValueError(
                    f"request {position} contributes {len(rows)} rows but its own "
                    f"max_block is {runner.max_block}; the packed block's rows are "
                    "copied into that request's hidden-state buffer"
                )
            total += len(rows)
            batch.append(rows)
        if total > self.max_block:
            raise ValueError(
                f"the packed block holds {total} rows but this workspace's "
                f"max_block is {self.max_block}"
            )
        if total > self.max_logits_rows:
            raise ValueError(
                f"the packed block projects {total} logits rows but this "
                f"workspace's max_logits_rows is {self.max_logits_rows}"
            )
        return batch

    def _q8_mmq_block_session(self, rows: int):
        # A fresh MMQ workspace identity defeats linear dispatch caching on
        # every decode step. Mask any outer session when no shape can use it.
        if rows < min(GEMMA4_Q8_MMQ_MIN_ROWS.values()):
            return q8_mmq_prefill_session(policy=None, workspace_ptr=0, workspace_nbytes=0)
        return self._q8_mmq_prefill_session()

    @contextmanager
    def _q8_mmq_prefill_session(self) -> Iterator[None]:
        """Admit this block's dense Q8_0 projections to the guarded MMQ chain.

        The owners and the guard live in the shared linear dispatch, which reads
        the policy off the session rather than re-resolving one from the
        registry. So a model carries its own crossover map and its own
        threshold without colliding with another model that shares its file
        type, and a shape the map does not name keeps its exact owner.
        """

        from hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_mmq_prefill import (
            Q8MMQPrefillPolicy,
            build_gguf_q8_0_mmq_prefill,
            q8_mmq_d4x3_nbytes,
        )

        if self._q8_mmq_policy is None:
            self._q8_mmq_policy = Q8MMQPrefillPolicy(
                min_rows=GEMMA4_Q8_MMQ_MIN_ROWS,
                max_rows=GEMMA4_Q8_MMQ_MAX_ROWS,
                risk_threshold=GEMMA4_Q8_MMQ_RISK_THRESHOLD,
                max_out_features=GEMMA4_Q8_MMQ_MAX_OUT_FEATURES,
            )
        if self._q8_mmq_library is None:
            self._q8_mmq_library = build_gguf_q8_0_mmq_prefill(load=True)
        if self._q8_mmq_workspace is None:
            # Sized from the policy's own shapes, not from the block: the policy
            # is what bounds which shapes reach the chain, so its widest entry
            # is the widest activation the workspace can ever be asked to hold.
            rows = min(
                int(self.max_block or 0) or GEMMA4_Q8_MMQ_MAX_ROWS,
                GEMMA4_Q8_MMQ_MAX_ROWS,
            )
            hidden = int(self.weights.config.hidden_size)
            widest_in = max([key[0] for key in GEMMA4_Q8_MMQ_MIN_ROWS] + [hidden])
            widest_out = max([key[1] for key in GEMMA4_Q8_MMQ_MIN_ROWS] + [hidden])
            self._q8_mmq_workspace = self._alloc(q8_mmq_d4x3_nbytes(rows, widest_in))
            self._q8_mmq_risk_count = self._alloc(4)
            self._q8_mmq_risk_indices = self._alloc(rows * widest_out * 4)
        with q8_mmq_prefill_session(
            workspace_ptr=self._q8_mmq_workspace.ptr,
            workspace_nbytes=self._q8_mmq_workspace.nbytes,
            risk_count_ptr=self._q8_mmq_risk_count.ptr,
            risk_count_nbytes=self._q8_mmq_risk_count.nbytes,
            risk_indices_ptr=self._q8_mmq_risk_indices.ptr,
            risk_indices_nbytes=self._q8_mmq_risk_indices.nbytes,
            policy=self._q8_mmq_policy,
            library=self._q8_mmq_library,
        ):
            yield

    def _forward_block(
        self,
        tokens: Sequence[int],
        *,
        apply_softcap: bool = True,
        needs_logits: bool = True,
        return_hidden: bool = False,
        collect_argmax: bool = False,
        logits_rows: int = 1,
        capture_layers: list[np.ndarray] | None = None,
        verification: bool = False,
        decode_phase: bool = False,
    ) -> np.ndarray | int:
        """Run one block of at most ``max_block`` tokens; see :meth:`forward`.

        The dense WMMA prefill opt-in is scoped by the caller, one block at a
        time, so this stays a plain session nest.
        """

        with self._q8_mmq_block_session(len(tokens)):
            return self._forward_block_inner(
                tokens,
                apply_softcap=apply_softcap,
                needs_logits=needs_logits,
                return_hidden=return_hidden,
                collect_argmax=collect_argmax,
                logits_rows=logits_rows,
                capture_layers=capture_layers,
                verification=verification,
                decode_phase=decode_phase,
            )

    def _forward_block_inner(
        self,
        tokens: Sequence[int],
        *,
        apply_softcap: bool = True,
        needs_logits: bool = True,
        return_hidden: bool = False,
        collect_argmax: bool = False,
        logits_rows: int = 1,
        capture_layers: list[np.ndarray] | None = None,
        verification: bool = False,
        decode_phase: bool = False,
    ) -> np.ndarray | int:
        """The block body, run under whatever session :meth:`_forward_block` set.

        ``needs_logits`` is False for a block whose output ``forward`` discards.
        ``verification``, ``logits_rows`` and ``capture_layers`` are per-call: a
        speculative verify pass keeps its batched rows on the strict attention
        kernel and projects the trailing ``logits_rows`` logit rows.

        The body splits into three phases so the decode-graph path can drive
        them separately: stage (position-dependent content, enqueued), launch
        (every device kernel, on one stream), collect (the logits copy and the
        host bookkeeping). This default path runs them in their historical
        stream order on the default stream with the actual position.
        ``collect_argmax=True`` swaps the collect phase for the device-argmax
        variant :meth:`_collect_block_argmax`; the launch phase is identical.
        """

        config = self.weights.config
        rows = len(tokens)
        if rows > self.max_block:
            raise ValueError(f"{rows} tokens exceeds max_block {self.max_block}")
        projected = int(logits_rows)
        if not 1 <= projected <= rows:
            raise ValueError(
                f"logits_rows {projected} is outside 1..{rows}, this block's rows"
            )

        stage_slot = getattr(self, "_prefill_stage_slot", None)
        tables, masks = self._stage_block_content(tokens, stream=0, slot=stage_slot)
        # Rebase any bounded sliding-layer cache before the launches that read
        # it. The mask was staged from absolute positions, so it is unaffected;
        # only the per-layer cache slot a block lands in moves.
        self._prepare_sliding_caches(self._position, rows, stream=0)
        self._launch_block(
            tokens,
            tables=tables,
            masks=masks,
            kv_write_offset=self._position,
            key_begin_at=None,
            stream=0,
            stream_moe=-1,
            needs_logits=needs_logits,
            return_hidden=return_hidden,
            logits_rows=projected,
            capture_layers=capture_layers,
            verification=verification,
            decode_phase=decode_phase,
        )
        if stage_slot is not None:
            self._prefill_stage_end(stage_slot, stream=0)
        if collect_argmax:
            return self._collect_block_argmax(
                tokens,
                apply_softcap=apply_softcap,
                needs_logits=needs_logits,
            )
        return self._collect_block(
            tokens,
            apply_softcap=apply_softcap,
            needs_logits=needs_logits,
        )

    def _collect_block_argmax(
        self,
        tokens: Sequence[int],
        *,
        apply_softcap: bool,
        needs_logits: bool,
        stream: int | None = None,
    ) -> int:
        """Softcap, argmax on the device, and bring home just the token.

        Same admission and stream contract as :meth:`_collect_block`; only the
        transfer changes. The argmax kernel is enqueued behind the softcap on
        the same stream, then a sync copy moves 16 bytes instead of the vocab.
        The drain the copy waits for is the token dependency itself — the
        sampler needs the result before the next step can launch — so what
        shrinks is the transfer and the host ``np.argmax``, not the wait.
        Non-final blocks mirror the logits path: no collect, position advance
        only, and the sentinel return is never read (the caller keeps only the
        last block's result).
        """

        rows = len(tokens)
        if not needs_logits:
            self._position += rows
            self._last_rows = rows
            return -1

        vocab = int(self.weights.config.vocab_size or 0)
        cap = self.weights.config.final_logit_softcapping
        launch_stream = int(stream) if stream is not None else 0
        if apply_softcap and cap:
            gemma4_logit_softcap_f32(
                self._logits.ptr,
                vocab,
                float(np.float32(cap)),
                stream=launch_stream,
            )
        gemma4_logit_argmax_f32(
            self._logits.ptr,
            vocab,
            self._argmax_out.ptr,
            scratch_ptr=self._argmax_scratch.ptr,
            scratch_blocks=self._argmax_scratch.nbytes // 12,
            stream=launch_stream,
        )

        if launch_stream != 0:
            from hipengine.core.hip import get_hip_runtime

            get_hip_runtime().stream_synchronize(launch_stream)

        raw = np.empty(4, dtype=np.int64)  # 16 bytes: i64 index + f32 value
        copy_device_to_host(host_array_ptr(raw), self._argmax_out, 16)
        self._position += rows
        self._last_rows = rows
        return int(raw[0])

    def _stage_block_content(
        self,
        tokens: Sequence[int],
        *,
        stream: int,
        keys_extent: int | None = None,
        key_begin_at: Callable[[Gemma4AttentionGeometry], int] | None = None,
        slot: int | None = None,
    ) -> tuple[
        dict[Gemma4RopeConfig, tuple[DeviceBuffer, DeviceBuffer]],
        dict[int | None, DeviceBuffer],
    ]:
        """Compute this block's position-dependent content and enqueue uploads.

        ``slot`` selects one of the pipelined prefill staging slots: the rope
        tables and masks then land in that slot's own buffers through the
        upload stream instead of behind ``stream``'s queue. ``None`` keeps the
        single staging set on ``stream``.

        Token ids, the rope tables for this block's positions and the keep-mask
        change every block, but each lands in a reusable staging buffer whose
        device pointer does not, so they are enqueued on ``stream`` ahead of
        every launch that reads them.

        ``keys_extent`` overrides the mask's column count: the decode-graph
        capture freezes it to its context bucket so the captured attention
        nodes never change shape, while the mask's *content* still describes
        this block's actual positions.

        ``key_begin_at`` supplies the captured launch's frozen first key.
        Otherwise masks use this block's actual sliding read range. Both the
        column extent and origin must match the launch that consumes the mask.
        """

        config = self.weights.config
        rows = len(tokens)
        start = self._position
        # Enqueued, not sync: the embedding kernel launched after this returns
        # sees the ids in stream order, while the host keeps submitting instead
        # of draining the previous step's work (0.19 ms/step of blocking
        # hipMemcpy, D8 row).
        ids = np.ascontiguousarray(tokens, dtype=np.int64)
        enqueue_host_to_device(
            self._token_ids, host_array_ptr(ids), ids.nbytes, stream=stream
        )

        upload_stream = stream if slot is None else self._prefill_stage_begin(slot)
        suffix = "" if slot is None else f"@{slot}"
        positions = np.arange(start, start + rows, dtype=np.int64)
        # Tables depend only on the rope contract and this block's positions,
        # the mask only on the sliding window and this block's range, so each
        # distinct geometry is staged once per block instead of once per layer:
        # layers of the same kind uploaded byte-identical copies 30 times per
        # decode step on the production model. Both config dataclasses are
        # frozen, so the rope config is a value key, and no buffer is rewritten
        # while the block runs — the next block's copies are stream-ordered
        # behind this block's kernels, exactly as the per-layer staging was.
        tables: dict[Gemma4RopeConfig, tuple[DeviceBuffer, DeviceBuffer]] = {}
        masks: dict[int | None, DeviceBuffer] = {}
        extent = start + rows if keys_extent is None else int(keys_extent)
        if extent < start + rows:
            raise ValueError(
                f"keys_extent {extent} must cover this block's {start + rows} key positions"
            )
        for index in range(len(self.weights.layers)):
            attention = config.geometry(index)
            # The rope tables are F32 (rows, head_dim) with the rotated half
            # doubled, which is the layout gemma4_partial_rotary_bf16 indexes.
            staged = tables.get(attention.rope)
            if staged is None:
                cached = self._rope_prefill_tables.get(attention.rope) if rows > 1 else None
                if cached is not None and cached[:2] == (start, rows):
                    cos, sin = cached[2:]
                else:
                    cos, sin = gemma4_rope_cos_sin_tables(attention.rope, positions)
                    if rows > 1:
                        self._rope_prefill_tables[attention.rope] = (start, rows, cos, sin)
                # Upload even on a host hit: decode or graph staging may have
                # overwritten these reusable device buffers since the prefill.
                staged = (
                    self._stage_upload(
                        f"cos{attention.rope}{suffix}",
                        np.ascontiguousarray(cos, dtype=np.float32),
                        stream=upload_stream,
                    ),
                    self._stage_upload(
                        f"sin{attention.rope}{suffix}",
                        np.ascontiguousarray(sin, dtype=np.float32),
                        stream=upload_stream,
                    ),
                )
                tables[attention.rope] = staged
            if attention.sliding_window not in masks:
                # ``key_begin_at`` supplies the decode graph's frozen first key,
                # which the cache's history reserve keeps at or above the
                # layer's base, so the mask's column 0 and the kernel's key
                # pointer address the same key without any clamp.
                masks[attention.sliding_window] = self._stage_upload(
                    f"mask{attention.sliding_window}{suffix}",
                    _keep_mask(
                        attention, start, rows, extent,
                        key_begin=None if key_begin_at is None else key_begin_at(attention),
                        image_spans=getattr(self, "_image_spans", ()),
                    ),
                    stream=upload_stream,
                )
        if slot is not None:
            # The uploads ran on their own stream, so nothing orders them ahead
            # of the launches that read them except this drain. That stream
            # carries only these copies, so the drain waits for them alone.
            from hipengine.core.hip import get_hip_runtime

            get_hip_runtime().stream_synchronize(upload_stream)
        return tables, masks

    # Two slots: the block being launched and the one still running ahead of it.
    _PREFILL_STAGE_SLOTS = 2

    def _prefill_stage_begin(self, slot: int) -> int:
        """Return the upload stream once ``slot``'s previous readers are done.

        An upload of megabytes from pageable host memory does not return until
        the stream it is enqueued on has drained. On the compute stream that
        made every block of a long prompt wait for the whole previous block
        before its first launch could be queued, and the device then ran dry
        while the host queued it: 6.0 of 8.1 host seconds over three 8192-token
        prefills on a W7900, and about 35 ms of idle device per 1024-token
        block. Staging through a second stream removes the wait, which leaves
        only one thing to order: a slot's buffers must not be rewritten while a
        queued block still reads them. Each block records an event when its
        launches are queued, and the block that reuses the slot two blocks
        later waits on that event first. By then the block in between is fully
        queued, so the device has work for the whole wait.
        """

        from hipengine.core.hip import get_hip_runtime

        runtime = get_hip_runtime()
        state = self.__dict__.setdefault("_prefill_stage", {"stream": 0, "events": {}})
        if not state["stream"]:
            state["stream"] = runtime.stream_create(nonblocking=True)
        pending = state["events"].get(slot)
        if pending is not None and pending[1]:
            runtime.event_synchronize(pending[0])
        return int(state["stream"])

    def _prefill_stage_end(self, slot: int, *, stream: int) -> None:
        """Mark on ``stream`` the point after which ``slot`` may be rewritten."""

        from hipengine.core.hip import get_hip_runtime

        runtime = get_hip_runtime()
        state = self.__dict__.setdefault("_prefill_stage", {"stream": 0, "events": {}})
        pending = state["events"].get(slot)
        event = runtime.event_create() if pending is None else pending[0]
        runtime.event_record(event, stream)
        state["events"][slot] = (event, True)

    def _prefill_stage_release(self) -> None:
        """Destroy the upload stream and the slot events, once."""

        state = self.__dict__.pop("_prefill_stage", None)
        if not state:
            return
        from hipengine.core.hip import get_hip_runtime

        runtime = get_hip_runtime()
        for event, _recorded in state["events"].values():
            runtime.event_destroy(event)
        if state["stream"]:
            runtime.stream_destroy(state["stream"])

    def _prepare_sliding_caches(
        self, start: int, rows: int, *, stream: int
    ) -> None:
        """Rebase every bounded sliding-layer cache so a block at ``start`` fits.

        Global layers keep absolute indexing and are untouched. A sliding
        layer's cache owns only ``window - 1 + reserve + max(rows, reserve)``
        rows, so once the block or the decode graph's bucket would run past its
        end the retained band is shifted toward slot 0 and the base moves with
        it. The shift is exact: every byte copied is a position some row of the
        block can still read, and the positions dropped are outside every row's
        window. The copy is enqueued on ``stream`` ahead of the launches that
        read the cache, so a later layer's kernels are ordered behind it.
        """

        if not self._bounded_sliding:
            return
        config = self.weights.config
        for index, attention in enumerate(config.attention):
            window = attention.sliding_window
            if window is None:
                continue
            base = int(self._kv_base[index])
            new_base = gemma4_sliding_cache_base(
                base=base,
                capacity=int(self._kv_capacity[index]),
                window=int(window),
                start=int(start),
                rows=int(rows),
                reserve=self.sliding_reserve,
            )
            if new_base == base:
                continue
            self._compact_sliding_layer(index, base, new_base, start, stream=stream)
            self._kv_base[index] = new_base

    def _compact_sliding_layer(
        self,
        index: int,
        old_base: int,
        new_base: int,
        start: int,
        *,
        stream: int,
    ) -> None:
        """Shift a sliding layer's retained band down to the rebased origin.

        The copy moves ``[new_base, start)`` to slot 0. Source and destination
        can overlap (the shift can be shorter than the retained run), so the
        bytes go through one shared staging buffer rather than an overlapping
        device memcpy whose result is undefined.
        """

        retained = int(start) - int(new_base)
        if retained <= 0:
            return
        entry = self._kv[index]
        geometry = self.weights.config.geometry(index)
        kv_width = int(geometry.num_kv_heads) * int(geometry.head_dim)
        nbytes = retained * kv_width * _BF16_BYTES
        staging = self._compact_staging
        if staging is None or staging.nbytes < nbytes:
            raise RuntimeError(
                f"sliding compaction for layer {index} needs {nbytes} bytes but "
                f"the staging plane is {0 if staging is None else staging.nbytes}"
            )
        from hipengine.core.hip import HipMemcpyKind, get_hip_runtime

        runtime = get_hip_runtime()
        src_offset = (int(new_base) - int(old_base)) * kv_width * _BF16_BYTES
        for cache_ptr in (int(entry.key_cache), int(entry.value_cache)):
            runtime.memcpy_async(
                int(staging.ptr),
                cache_ptr + src_offset,
                nbytes,
                HipMemcpyKind.DEVICE_TO_DEVICE,
                stream,
            )
            runtime.memcpy_async(
                cache_ptr,
                int(staging.ptr),
                nbytes,
                HipMemcpyKind.DEVICE_TO_DEVICE,
                stream,
            )

    def _attention_scope(
        self,
        *,
        rows: int,
        verification: bool,
        row_exact: bool,
        decode_phase: bool,
    ) -> dict[str, tuple[str, ...] | None]:
        """The attention-variant requests one request's block carries.

        This is the single definition of the execution-profile scope for a
        block. The one-request forward and a packed multi-request block both
        call it, so a packed request is handed exactly what its own forward
        would have been handed -- the strict verify scope, the decode scope, and
        the exact-prefill scope are decided here once rather than re-derived at
        a second call site that could drift.

        ``rows`` is that request's own row count, not the packed block's: a
        one-row request is a decode step's computation even when it shares a
        physical launch with a five-row verify.
        """

        step_like = decode_phase or (verification and rows == 1)
        return {
            # The prefill request serves prefill blocks. A plan that also
            # declares a decode scope owns its decode steps through that scope,
            # so a decode step forwards no prefill request and the layer's
            # decode selector decides; a plan without one keeps the prefill
            # request's own one-token routing.
            #
            # A one-row verify block is a decode step's computation and takes
            # its variants exactly. A wider verify block keeps the strict
            # prefill request as its fallback and, outside the row-exact form,
            # also carries the decode scope, whose flash variant serves the
            # whole block in one launch from the preferred entry up.
            "prefill_attention_variants": (
                None if step_like and self.decode_attention_variants is not None
                else ("gemma4_plain",) if verification
                else self.prefill_attention_variants
            ),
            "decode_attention_variants": (
                self.decode_attention_variants
                if step_like or (verification and not row_exact)
                else None
            ),
            # The exact-prefill preference is a prefill scope, so it is
            # forwarded only for a prefill call: a genuine decode step
            # (``decode_phase``) disables it outright, so the prefill scope can
            # never win on a singleton decode. A one-row prefill tail still
            # forwards it and the layer's selector keeps it native. A verify
            # block keeps the strict variant, exactly as the prefill-attention
            # scope does.
            "exact_prefill_attention_variants": (
                None
                if verification or decode_phase
                else self.exact_prefill_attention_variants
            ),
        }

    def _launch_block(
        self,
        tokens: Sequence[int],
        *,
        tables: dict[Gemma4RopeConfig, tuple[DeviceBuffer, DeviceBuffer]],
        masks: dict[int | None, DeviceBuffer],
        kv_write_offset: int,
        key_begin_at: Callable[[Gemma4AttentionGeometry], int] | None,
        stream: int = 0,
        stream_moe: int = -1,
        needs_logits: bool = True,
        return_hidden: bool = False,
        logits_rows: int = 1,
        capture_layers: list[np.ndarray] | None = None,
        verification: bool = False,
        decode_phase: bool = False,
        packed_segments: Callable[[int], Sequence[Gemma4PackedSegment]] | None = None,
        screen: Any = None,
    ) -> None:
        """Enqueue every device launch for this block on ``stream``.

        No host copy and no position bookkeeping happens here: the caller
        staged the content first and collects the logits after. Two parameters
        are position-dependent and are passed in rather than read from the
        runner so the decode-graph capture can freeze them to a context bucket:
        ``kv_write_offset`` (where this block's keys and values are appended,
        which also bounds the keys each layer attends) and ``key_begin_at``
        (how far into the cache each layer's attention starts; ``None`` takes
        the actual sliding-window range for ``kv_write_offset``).

        ``verification`` keeps this block on the strict attention variant. It
        names ``gemma4_plain`` explicitly rather than leaving the variants at
        ``None``, because ``None`` selects the layer's own automatic tiled/AOTriton
        route, which is not what a target-verify block must run.

        ``decode_phase`` is the semantic phase of the forward this block belongs
        to: true only for an incremental decode step, false for prefill -- even
        a prefill whose final chunk is one row. The decode-attention preference
        is a decode-step scope, so it is forwarded only under ``decode_phase``;
        a one-row prefill tail keeps the native kernel.

        ``packed_segments`` runs several requests through one physical block. It
        is a factory from layer index to that layer's segments, because each
        request's cache, sliding base, keep mask and rope tables are per layer.
        The embedding, every layer's norm/projection/MoE stages and the logits
        head run once over all packed rows; only the rotation, the cache append
        and the attention launch repeat per request. The one-request arguments
        describe a single request's block and are unused here, so a packed call
        passes an empty ``tables``/``masks`` set and a zero write offset.
        """

        config = self.weights.config
        rows = len(tokens)
        vocab = int(config.vocab_size or 0)
        hidden = config.hidden_size

        launch_gguf_embedding(
            self.weights.embed_tokens,
            self._token_ids.ptr,
            self._hidden.ptr,
            rows,
            hidden,
            vocab,
            stream=stream,
        )
        # sqrt(hidden_size), applied to the residual stream rather than folded
        # into the first norm: the norm is scale-invariant and would hide it,
        # but every layer adds back into this stream.
        gemma4_scale_bf16(
            self._hidden.ptr,
            self._hidden.ptr,
            rows,
            hidden,
            float(config.embed_scale),
            stream=stream,
        )

        image_rows = getattr(self, "_image_embeddings", None)
        if image_rows and packed_segments is None:
            for row in range(rows):
                bits = image_rows.get(int(kv_write_offset) + row)
                if bits is not None:
                    destination = DeviceBuffer(self._hidden.ptr + row * hidden * _BF16_BYTES,
                                               hidden * _BF16_BYTES)
                    enqueue_host_to_device(destination, host_array_ptr(bits), bits.nbytes, stream=stream)

        # INT8 storage stages this block's append positions and live counts once
        # for every layer, on the same stream, ahead of the writer and consumer
        # launches that read them.
        int8_block = None
        if self._int8_kv is not None:
            int8_block = self._int8_kv.begin_block(
                write_offset=kv_write_offset, rows=rows, stream=stream
            )

        # The frozen-origin graph capture and INT8 storage have no per-row
        # decode launch, and neither is how a verify block is run.
        row_exact = (
            verification and self.verify_dense_exact
            and key_begin_at is None and int8_block is None
        )
        for index, layer in enumerate(self.weights.layers):
            attention = config.geometry(index)
            if packed_segments is not None:
                # The block is physically packed from several requests: the
                # layer runs its dense and MoE stages once over every row and
                # its rotation/append/attention once per request, against that
                # request's own cache, positions and mask.
                gemma4_layer_forward_bf16(
                    self._hidden.ptr,
                    0,
                    0,
                    0,
                    layer,
                    scratch=self._scratches[index],
                    packed_segments=packed_segments(index),
                    rows=rows,
                    eps=config.rms_norm_eps,
                    # Every segment's mask is ``key <= query`` plus that
                    # request's window, which is the semantics ``_keep_mask``
                    # builds and the only one the flash routes may assume.
                    attention_mask_is_causal=True,
                    dense_wmma_prefill=not (
                        verification and self.verify_dense_exact
                    ),
                    stream=stream,
                    stream_moe=stream_moe,
                )
                if capture_layers is not None:
                    residual = np.empty((rows, hidden), dtype=np.uint16)
                    copy_device_to_host(
                        host_array_ptr(residual), self._hidden, residual.nbytes
                    )
                    capture_layers.append(residual)
                continue
            cos_buf, sin_buf = tables[attention.rope]
            mask_buf = masks[attention.sliding_window]
            # ``key_begin_at`` and the mask are absolute positions; the layer
            # reads cache-relative slots. A global layer's base is 0, so its
            # translation is the identity. A bounded sliding layer's base is
            # where its retained band starts; the history reserve keeps it at or
            # below both the block's first live key and the decode graph's
            # frozen bucket origin, so ``key_begin_abs >= base`` and the max is
            # the identity for every supported path.
            base = int(self._kv_base[index]) if self._kv else 0
            key_begin_abs = (
                _sliding_read_range(attention, kv_write_offset, rows)
                if key_begin_at is None
                else int(key_begin_at(attention))
            )
            key_begin = max(0, key_begin_abs - base)
            slot_write = int(kv_write_offset) - base
            gemma4_layer_forward_bf16(
                self._hidden.ptr,
                cos_buf.ptr,
                sin_buf.ptr,
                mask_buf.ptr,
                layer,
                scratch=self._scratches[index],
                kv=None
                if int8_block is not None
                else Gemma4LayerKV(
                    key_cache=self._kv[index].key_cache,
                    value_cache=self._kv[index].value_cache,
                    capacity=self._kv_capacity[index],
                    write_offset=slot_write,
                ),
                int8_kv=None
                if int8_block is None
                else self._int8_kv.layer_kv(index, int8_block),
                rows=rows,
                eps=config.rms_norm_eps,
                key_begin=key_begin,
                # ``_keep_mask`` builds exactly ``key <= query`` plus the window
                # bound, and the window bound is vacuous while the attended range
                # is no wider than the window. The layer re-checks the range; this
                # flag is the mask's *semantics*, which only the builder knows.
                attention_mask_is_causal=not (
                    attention.sliding_window is not None
                    and self._image_block_active(kv_write_offset, rows)
                ),
                # Positive window also promises a causal walk. Image blocks
                # must walk future keys and let the explicit mask decide.
                window=(
                    0 if key_begin_at is not None or (
                        attention.sliding_window is not None
                        and self._image_block_active(kv_write_offset, rows)
                    ) else (
                        slot_write + rows - key_begin
                        if attention.sliding_window is None
                        else int(attention.sliding_window)
                    )
                ),
                **({"prefill_attention_variants": ("gemma4_plain",),
                    "decode_attention_variants": None,
                    "exact_prefill_attention_variants": None}
                   if attention.sliding_window is not None and self._image_block_active(kv_write_offset, rows)
                   else self._attention_scope(
                       rows=rows,
                       verification=verification,
                       row_exact=row_exact,
                       decode_phase=decode_phase,
                   )),
                # A verify block under ``verify_dense_exact`` keeps its dense
                # projections off the WMMA prefill kernels and attends each
                # row over that row's own decode range, so each row is the
                # one-token decode computation.
                dense_wmma_prefill=not (verification and self.verify_dense_exact),
                row_decode_attention=(
                    self._row_decode_attention(
                        attention, kv_write_offset, rows, base
                    )
                    if row_exact and rows > 1
                    else None
                ),
                stream=stream,
                stream_moe=stream_moe,
            )
            if capture_layers is not None:
                residual = np.empty((rows, hidden), dtype=np.uint16)
                copy_device_to_host(
                    host_array_ptr(residual), self._hidden, residual.nbytes
                )
                capture_layers.append(residual)

        # The caller wants one next-token distribution, so only the final block
        # computes one. Skipping it here drops a norm, a vocab-wide projection
        # and a device-to-host copy per discarded block: 1 at 1024 tokens and 7
        # at 4096 under the default 512-token block.
        if not needs_logits:
            return

        # ``return_hidden`` normalizes the whole block so a multi-row lm_head
        # can read the states already computed; otherwise the projection reads
        # the trailing ``logits_rows`` rows, one for the default next-token path
        # and the verify block's rows for a speculative pass. Each row is
        # independent under rmsnorm, so the row the projection consumes is
        # identical either way -- asserted byte-for-byte by the live M2 test.
        projected = int(logits_rows)
        if not 1 <= projected <= rows:
            raise ValueError(
                f"logits_rows {projected} is outside 1..{rows}, this block's rows"
            )
        if return_hidden:
            norm_rows, norm_input = rows, self._hidden.ptr
            self._normalized_hidden_rows = rows
            head_rows = projected
            head_input = self._normalized.ptr + (rows - projected) * hidden * _BF16_BYTES
        else:
            self._normalized_hidden_rows = 0
            norm_rows = projected
            norm_input = self._hidden.ptr + (rows - projected) * hidden * _BF16_BYTES
            head_rows = projected
            head_input = self._normalized.ptr
        gemma4_rmsnorm_f32w_bf16(
            norm_input,
            self.weights.final_norm.buffer.ptr,
            self._normalized.ptr,
            norm_rows,
            hidden,
            config.rms_norm_eps,
            stream=stream,
        )
        # ``_collect_block`` copies this many rows home; the decode-graph path
        # reads the same field so a capture that leaves it at one still copies
        # exactly the row it projected.
        self._last_logits_rows = head_rows
        if screen is not None:
            screen.launch(head_input, head_rows, stream=stream)
        else:
            self._launch_head(head_input, head_rows, stream=stream)

    def _launch_head(self, head_input: int, head_rows: int, *, stream: int) -> None:
        """Project normalized rows onto the whole vocabulary, into ``_logits``."""

        head = self.weights.lm_head or self.weights.embed_tokens
        vocab, hidden = int(self.weights.config.vocab_size or 0), int(self.weights.config.hidden_size)
        chunks = -(-head_rows // _LOGITS_ROW_CHUNK)
        start = 0
        for chunk in range(chunks):
            take = (head_rows - start) // (chunks - chunk)
            launch_gguf_linear(
                head,
                head_input + start * hidden * _BF16_BYTES,
                self._logits.ptr + start * vocab * _F32_BYTES,
                take,
                hidden,
                vocab,
                output_dtype="f32",
                stream=stream,
            )
            start += take

    def _row_decode_attention(
        self,
        attention: Gemma4AttentionGeometry,
        kv_write_offset: int,
        rows: int,
        base: int,
    ) -> Gemma4RowDecodeAttention:
        """The one-token attention arguments for each row of a block.

        Row ``t`` gets the first key and window ``_launch_block`` passes when
        that row is forwarded alone, and the variant requests of a decode step.
        """

        begins = []
        windows = []
        for row in range(rows):
            position = int(kv_write_offset) + row
            begin = max(0, _sliding_read_range(attention, position, 1) - base)
            begins.append(begin)
            windows.append(
                position - base + 1 - begin
                if attention.sliding_window is None
                else int(attention.sliding_window)
            )
        return Gemma4RowDecodeAttention(
            key_begins=tuple(begins),
            windows=tuple(windows),
            prefill_attention_variants=(
                None if self.decode_attention_variants is not None
                else self.prefill_attention_variants
            ),
            decode_attention_variants=self.decode_attention_variants,
        )

    def _collect_block(
        self,
        tokens: Sequence[int],
        *,
        apply_softcap: bool,
        needs_logits: bool,
        stream: int | None = None,
    ) -> np.ndarray:
        """Copy this block's logits to the host and advance the position.

        ``stream`` names a non-default stream the launches ran on: the copy
        below is synchronous on the default stream, so work replayed on a
        capture stream has to drain there first.
        """

        rows = len(tokens)
        if not needs_logits:
            self._position += rows
            self._last_rows = rows
            return np.empty(0, dtype=np.float32)

        vocab = int(self.weights.config.vocab_size or 0)
        # The most recent launch records how many rows it projected: one for the
        # default next-token path, the verify block's trailing rows otherwise.
        # The decode-graph path reads the same field, so a capture that projected
        # one row copies exactly one.
        projected = max(1, int(self._last_logits_rows))
        # The cap is part of the model's output, applied here rather than in
        # the sampler so every consumer sees the distribution the model
        # defines (both CPU references do the same). It now runs on the
        # device: the host np.tanh over the full vocab measured 0.528 ms per
        # decode step — about a third of the measured host wall gap (X7 row)
        # — so the kernel is enqueued on the block's stream against the
        # logits buffer before the copy below. The device tanhf rounds
        # independently of numpy's libm; tests/test_gpu_gemma4_softcap_kernel
        # pins the argmax / tie / saturation contract on adversarial
        # batteries, and the workload parity tests pin the tokens.
        cap = self.weights.config.final_logit_softcapping
        if apply_softcap and cap:
            gemma4_logit_softcap_f32(
                self._logits.ptr,
                projected * vocab,
                float(np.float32(cap)),
                stream=int(stream) if stream is not None else 0,
            )

        if stream is not None and int(stream) != 0:
            from hipengine.core.hip import get_hip_runtime

            get_hip_runtime().stream_synchronize(int(stream))

        shape = (projected, vocab) if projected > 1 else (vocab,)
        logits = np.empty(shape, dtype=np.float32)
        copy_device_to_host(host_array_ptr(logits), self._logits, logits.nbytes)
        self._position += rows
        self._last_rows = rows
        return logits

    def _stage_upload(self, name: str, values: np.ndarray, *, stream: int = 0) -> DeviceBuffer:
        """Enqueue an upload of ``values`` into the reusable staging buffer."""

        buffer = self._staging_buffer(name, values.nbytes)
        # Enqueued on the caller's stream (the default stream for the normal
        # path, the capture stream for the decode graph): readers launched
        # after this return see the data in stream order, and the next step's
        # upload of the same buffer lands behind this block's readers. The sync
        # hipMemcpy here was draining the whole queued forward mid-pass -- six
        # times per decode step, 0.55 ms of host stall for KB-scale buffers
        # (D8 row; screen in scratch/d8_async_h2d_screen.py).
        enqueue_host_to_device(buffer, host_array_ptr(values), values.nbytes, stream=stream)
        return buffer

    def next_token(self, logits: np.ndarray, *, temperature: float = 0.0) -> int:
        """Pick the next token from ``logits``.

        ``temperature <= 0`` is greedy. The logits are expected to have already
        had ``final_logit_softcapping`` applied by :meth:`forward`, so this does
        not reapply it.
        """

        values = np.asarray(logits, dtype=np.float32).reshape(-1)
        if temperature <= 0:
            return int(np.argmax(values))
        scaled = values / np.float32(temperature)
        scaled -= scaled.max()
        probabilities = np.exp(scaled)
        probabilities /= probabilities.sum()
        return int(self.rng.choice(probabilities.size, p=probabilities))


def _layer_geometry(attention: Gemma4AttentionGeometry) -> Gemma4LayerGeometry:
    """Narrow the config's attention geometry to the fields the layer reads."""

    return Gemma4LayerGeometry(
        num_heads=attention.num_heads,
        num_kv_heads=attention.num_kv_heads,
        head_dim=attention.head_dim,
        scale=attention.scale,
        k_eq_v=attention.k_eq_v,
        sliding_window=attention.sliding_window,
    )


def _sliding_read_range(
    attention: Gemma4AttentionGeometry,
    start: int,
    rows: int,
) -> int:
    """First cached key this block must walk, or 0 when nothing is skipped.

    A sliding layer's keep-mask zeroes every key outside its window, but the
    mask is full width, so the attention kernel walks the whole live context
    and the walk is what costs: measured on the RX 7900 XTX, the decode kernel's
    time tracks ``keys``, not the number of live keys. Gemma 4 has 25 sliding
    layers of 30, so at context 4096 that is 3073 keys walked per layer whose
    weight is exactly zero. Prefill pays that per row, so its attention cost
    grows with the square of the prompt length while a sliding layer can never
    need more than ``window`` keys for any one row.

    Skipping them is bit-exact. A masked key contributes ``exp(-inf) = 0`` to
    the denominator and the same to the weighted sum, and dropping terms whose
    value is zero leaves the surviving terms in their original order, so the
    reduction is unchanged rather than merely close. The one thing that has to
    hold is that the skipped keys are *exactly* the masked ones; the unit tests
    pin that against the mask itself for a range of window, context and block
    lengths.

    The bound is the first row's. A block's rows sit at ``start .. start + rows
    - 1``, and a sliding layer keeps key ``k`` for query ``q`` only while
    ``q - k < window``, so ``start`` is the earliest query in the block and
    ``start - window + 1`` is the earliest key any row of it can read. Later
    rows have later windows and cannot need anything earlier, so this is exact
    for the block rather than a heuristic. For a one-row block it reduces to
    ``live - window``, which is what the decode path has always used.

    The mask has to move with this. The kernel indexes it as ``keep_mask + token
    * keys`` with ``keys`` shortened by ``key_begin``, so ``_keep_mask`` builds
    exactly that many columns starting at ``key_begin`` and the layer wrapper
    passes the mask base unshifted.
    """

    window = attention.sliding_window
    if window is None:
        return 0
    window = int(window)
    if window <= 0:
        raise ValueError(f"sliding_window must be positive, got {window}")
    return max(0, start - window + 1)


def gemma4_image_block_ranges(
    rows: int, max_block: int, spans: Sequence[tuple[int, int]],
) -> tuple[tuple[int, int], ...]:
    """Chunk prefill without separating mutually visible image tokens."""

    if rows < 0 or max_block <= 0:
        raise ValueError("rows must be nonnegative and max_block positive")
    for begin, end in spans:
        if end - begin > max_block:
            raise ValueError(f"image span ({end - begin} tokens) exceeds max_block {max_block}")
    blocks = []
    start = 0
    while start < rows:
        end = min(start + max_block, rows)
        for begin, finish in spans:
            if begin < end < finish:
                end = begin
                break
        if end <= start:
            raise ValueError("image span is not contained within this prefill")
        blocks.append((start, end))
        start = end
    return tuple(blocks)


def _keep_mask(
    attention: Gemma4AttentionGeometry,
    start: int,
    rows: int,
    keys_extent: int | None = None,
    *,
    key_begin: int | None = None,
    image_spans: Sequence[tuple[int, int]] = (),
) -> np.ndarray:
    """Build the ``(rows, keys - key_begin)`` uint8 keep-mask for one block.

    A position may attend to a key at or before it, and on a sliding layer only
    within ``sliding_window`` of it. The mask is shortened to the cached range
    this block attends: column 0 is key ``key_begin`` and the last column is key
    ``keys - 1``, where ``keys`` is ``start + rows`` by default or ``keys_extent``
    when the decode-graph capture freezes the shape to its context bucket.
    Columns past the live range are kept False, so one bucket-shaped mask reads
    as the exact mask for every position inside that bucket.
    """

    keys = start + rows if keys_extent is None else int(keys_extent)
    if keys < start + rows:
        raise ValueError(f"keys_extent {keys} must cover {start + rows} key positions")
    # Shortened to the block's own read range: column 0 is key ``key_begin``,
    # which is the same first key ``_sliding_read_range`` hands the layer and the
    # kernel indexes as ``keep_mask + token * keys`` with ``keys`` shortened by
    # the same amount. A full-width mask would address the wrong row from the
    # second row on.
    first_live = _sliding_read_range(attention, start, rows)
    key_begin = first_live if key_begin is None else int(key_begin)
    if not 0 <= key_begin <= first_live:
        raise ValueError(f"key_begin {key_begin} must be in 0..{first_live}")
    queries = np.arange(start, start + rows, dtype=np.int64)[:, None]
    key_positions = np.arange(key_begin, keys, dtype=np.int64)[None, :]
    keep = key_positions <= queries
    if attention.sliding_window is not None:
        for begin, end in image_spans:
            keep |= ((queries >= begin) & (queries < end)
                     & (key_positions >= begin) & (key_positions < end))
        keep &= (queries - key_positions) < int(attention.sliding_window)
    return np.ascontiguousarray(keep.astype(np.uint8))
