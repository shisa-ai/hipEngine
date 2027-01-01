"""Correctness-first one-layer Qwen4Exp MTP sidecar runner.

The draft consumes a token ``x[p+1]`` together with the target's authoritative
widened hidden row ``h[p]``.  Token embedding and hidden are normalized
independently, fused through the sidecar's ``eh_proj``, then executed by one
Qwen4Exp hyper-connection + dense-attention + MoE block.  The draft owns its
K/V/index cursor independently of the target and returns its widened pre-final
hidden row for intra-cycle chaining.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from hipengine.core.dtype import DType
from hipengine.core.hip import HipMemcpyKind, HipRuntime, get_hip_runtime
from hipengine.core.tensor import Tensor
from hipengine.core.memory import (
    DeviceBuffer,
    copy_device_to_host,
    copy_host_array_to_device,
    free,
    host_array_ptr,
    malloc,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_screened_head import SHORTLIST
from hipengine.kernels.backends import load_backend_kernel_package
from hipengine.kernels.hip_gfx1100.fused.gguf_ops import (
    gguf_rmsnorm_bf16_f32_weight,
)
from hipengine.kernels.hip_gfx1100.linear.lm_head import (
    argmax_f32,
    lm_head_argmax_stage1_blocks,
)
from hipengine.kernels.hip_gfx1100.fused.qwen4_exp_mtp_inputs import MTP_INPUTS_VARIANT, supports as mtp_inputs_supports
from hipengine.kernels.hip_gfx1100.quant import gguf_q8_0_wave_rows as wave_rows
from hipengine.kernels.registry import KernelKey, is_registered, resolve
from hipengine.loading.materialize import float_array_to_bf16_bits
from hipengine.loading.qwen4_exp_gguf import Qwen4ExpGGUFConfig
from hipengine.loading.qwen4_exp_mtp_materialize import Qwen4ExpMTPResidentWeights
from hipengine.loading.qwen4_exp_materialize import LAYOUT_DENSE_F32, LAYOUT_RAW_GGUF
from hipengine.quant.gguf import GGMLQuantizationType, dequantize_gguf_data
from hipengine.runtime.gguf_few_rows import few_rows, few_rows_enabled
from hipengine.runtime.gguf_linear import (
    GGUFDeviceWeight,
    GGUF_ACTIVATION_BF16,
    GGUF_ACTIVATION_F32,
    GGUF_OUTPUT_BF16,
    GGUF_OUTPUT_F32,
    launch_gguf_linear,
)
from hipengine.runtime.qwen4_exp_embedding import resolve_qwen4_embedding_kernel
from hipengine.runtime.qwen4_exp_head import draft_screen, same_matrix
from hipengine.runtime.qwen4_exp_runner import (
    Qwen4ExpDenseAttentionState,
    Qwen4ExpGRDeviceWeights,
    Qwen4ExpGRScratch,
    Qwen4ExpQSAIndexDeviceState,
    Qwen4ExpQSALayerDeviceWeights,
    Qwen4ExpQSALayerScratch,
    Qwen4ExpQSAMixerDeviceWeights,
    run_qwen4_exp_dense_qsa_layer,
    run_qwen4_exp_gr_read,
)
from hipengine.speculative.draft_policy import COPIED_DRAFTS, ChainPolicy, top_probability
from hipengine.speculative.draft_vocab import common_tokens


@dataclass(frozen=True)
class Qwen4ExpMTPDraftResult:
    token_id: int
    logits: np.ndarray | None
    hidden_seed: np.ndarray | None


@dataclass(frozen=True)
class Qwen4ExpMTPDraftSnapshot:
    position: int


def follow_target_plan(draft: Any, generator: Any) -> None:
    """Give the draft layer what the target's plan says about a layer of its shape."""

    draft.mtp_eh_prefill = bool(getattr(generator, "mtp_eh_prefill", False))
    draft.qsa_ordered_decode = bool(getattr(generator.runner, "qsa_ordered_decode", False))
    draft.qsa_ordered_decode_v2 = bool(getattr(generator.runner, "qsa_ordered_decode_v2", False))
    draft.prompt_target = generator.runner


class Qwen4ExpGGUFMTPDraftRunner:
    """One request-owned dense MTP draft with model-capacity admission."""

    gives_probabilities = True  # ``propose_chain`` can stop by a depth policy.
    # The time of one draft, in rows of the target (``qwen4_exp_request_drafts.COSTS``).
    FULL_HEAD_COST, SCREENED_COST = 1.0, 0.5  # Drafts of 2.1 and 1.1 ms on a Radeon 8060S.

    @property
    def draft_cost(self) -> float:
        return self.FULL_HEAD_COST if self._screen() is None else self.SCREENED_COST


    # QSA ordered sparse-decode prerequisite for the draft layer, published by
    # the target runner's provider at construction (see
    # ``qwen4_exp_runner.qsa_ordered_decode``). The draft is a c1 H256 QSA
    # decode consumer, so it mirrors the owning runner's plan-published value
    # instead of reading a process-wide switch; an unpublished draft keeps the
    # non-ordered sparse owner.
    qsa_ordered_decode: bool = False
    # QSA ordered-v2 sparse-decode selection for the draft layer, published by
    # the target runner's provider at construction (see
    # ``qwen4_exp_runner.qsa_ordered_decode_v2``). The draft is a c1 H256 QSA
    # decode consumer, so it mirrors the owning runner's plan-published value
    # instead of reading a process-wide switch; an unpublished draft keeps the
    # ordered v1 parent.
    qsa_ordered_decode_v2: bool = False
    # Only cache construction may batch the embedding/hidden projection.
    mtp_eh_prefill: bool = False
    # Whose prompt kernels and staging read this draft's prompts, where the backend has them for long pieces.
    prompt_target: Any = None
    scored_tokens: int | None = None  # How many first tokens of the vocabulary may be drafted now, or None for all.
    _shares_head: tuple[Any, bool] | None = None  # The target's weights, and whether their output head is this draft's.

    def __init__(
        self,
        resident: Qwen4ExpMTPResidentWeights,
        *,
        target_config: Qwen4ExpGGUFConfig,
        max_sequence_length: int = 1_024,
        backend: str = "hip_gfx1151",
        runtime: HipRuntime | None = None,
        lender: "Qwen4ExpGGUFMTPDraftRunner | None" = None,
    ) -> None:
        # Prompts are read one at a time, so the drafts of several requests share the workspace of the first.
        if lender is not None and lender.max_sequence_length != int(max_sequence_length):
            raise ValueError("drafts that share a prompt workspace need the same capacity")
        self._lender = lender
        self.resident = resident
        self.config = target_config
        self.backend = str(backend)
        self.runtime = runtime or resident.runtime or get_hip_runtime()
        self.max_sequence_length = int(max_sequence_length)
        model_capacity = int(getattr(target_config, "context_length", 0))
        if not 0 < self.max_sequence_length <= model_capacity:
            raise ValueError(
                "Qwen4Exp MTP capacity must be within the target model context "
                f"(1..{model_capacity})"
            )
        # The one-layer draft owns its own K/V plane. Refuse a requested
        # capacity that cannot be admitted with a conservative half-free-memory
        # reserve; callers can retry with a smaller explicitly admitted target
        # capacity instead of discovering the failure after partial allocation.
        free_bytes, _ = self.runtime.mem_get_info()
        kv_bytes = (
            self.max_sequence_length
            * int(self.config.attention_kv_head_count)
            * int(self.config.attention_key_length)
            * (2 + 4)
        )
        if kv_bytes > int(free_bytes) // 2:
            raise MemoryError(
                "Qwen4Exp MTP context capacity exceeds available draft KV memory: "
                f"required={kv_bytes}, free={int(free_bytes)}"
            )
        sidecar = resident.plan.config
        for field in (
            "hidden_size",
            "residual_branch_count",
            "residual_low_rank",
            "attention_head_count",
            "attention_kv_head_count",
            "attention_key_length",
            "indexer_head_count",
            "indexer_key_length",
            "expert_count",
            "expert_used_count",
            "expert_feed_forward_length",
            "shared_expert_feed_forward_length",
        ):
            if int(getattr(sidecar, field)) != int(getattr(target_config, field)):
                raise ValueError(f"MTP sidecar {field} does not match target")
        load_backend_kernel_package(self.backend)
        self._unpacked: list[DeviceBuffer] = []  # Small weights in FP32.
        self.binding = self._bind_layer()
        # A server's drafts keep their keys and values in one table, so that several can go on in one pass.
        self.slots, self.slot = getattr(lender, "slots", None), 0
        self._allocate_state()
        self.layer_scratch = Qwen4ExpQSALayerScratch.allocate(
            rows=1,
            branches=self.config.residual_branch_count,
            hidden=self.config.hidden_size,
            low_rank=self.config.residual_low_rank,
            query_heads=self.config.attention_head_count,
            kv_heads=self.config.attention_kv_head_count,
            head_dim=self.config.attention_key_length,
            ffn=self.config.expert_feed_forward_length,
            experts=self.config.expert_count,
            top_k=self.config.expert_used_count,
            index_heads=self.config.indexer_head_count,
            index_dim=self.config.indexer_key_length,
            runtime=self.runtime,
        )
        self.head_scratch = Qwen4ExpGRScratch.allocate(
            rows=1,
            branches=self.config.residual_branch_count,
            hidden=self.config.hidden_size,
            low_rank=self.config.residual_low_rank,
            runtime=self.runtime,
        )
        self._buffers: list[DeviceBuffer] = []
        self.position = 0
        self.closed = False
        self._prefill_workspace = None
        self._draft_head = None
        self.last_forward_stage_timings_ms: dict[str, float] = {}
        self.last_proposal_stage_timings_ms: dict[str, float] = {}
        try:
            self._allocate_buffers()
        except Exception:
            self.close()
            raise

    def _allocate_state(self) -> None:
        """The keys and values of this draft: a slot of the shared table, or memory of its own."""

        cache = keys = None
        if self.slots is not None:
            self.slot, cache, keys = self.slots.take()
        self.attention = Qwen4ExpDenseAttentionState.allocate(
            max_positions=self.max_sequence_length,
            block_size=256,
            kv_heads=self.config.attention_kv_head_count,
            head_dim=self.config.attention_key_length,
            runtime=self.runtime,
            cache=cache,
        )
        self.index = Qwen4ExpQSAIndexDeviceState.allocate(
            attention_state=self.attention,
            index_heads=self.config.indexer_head_count,
            index_dim=self.config.indexer_key_length,
            compression_ratio=self.config.qsa_compression_ratio,
            block_budget=self.config.qsa_block_budget,
            runtime=self.runtime,
            keys=keys,
        )

    def share_slots(self, slots: int) -> bool:
        """Move this draft, and those that borrow from it later, to one table with room for ``slots`` of them.

        ``propose_together`` then drafts for all of them in one pass. Returns whether the kernels can do that.
        A table for more than half of the free memory is refused, and a draft that cannot move stays as it is.
        """

        from hipengine.runtime.qwen4_exp_mtp_slots import MTPDraftSlots

        self._require_open()
        if self.slots is not None:
            return True
        if self.position:
            raise RuntimeError("a draft in use cannot move")
        if not MTPDraftSlots.supports(self):
            return False
        needed, (free_bytes, _) = MTPDraftSlots.state_bytes(self, slots), self.runtime.mem_get_info()
        if needed > int(free_bytes) // 2:
            raise MemoryError(f"out of memory: the draft K/V of {slots} requests takes {needed} of {int(free_bytes)} free bytes")
        before = self.index, self.attention
        self.slots = MTPDraftSlots(self, slots)
        try:
            self._allocate_state()
        except BaseException:
            self.slots.close()
            self.slots, (self.index, self.attention) = None, before
            raise
        for state in before:
            state.close()
        return True

    def _allocate_buffers(self) -> None:
        hidden = self.config.hidden_size
        residual = self.config.residual_width
        argmax_blocks = lm_head_argmax_stage1_blocks(
            self.config.vocab_size, threads=256
        )
        sizes = (
            DType.INT64.itemsize,
            hidden * DType.BF16.itemsize,
            hidden * DType.BF16.itemsize,
            residual * DType.BF16.itemsize,
            self.config.residual_branch_count * 2 * hidden * DType.BF16.itemsize,
            residual * DType.BF16.itemsize,
            residual * DType.BF16.itemsize,
            self.config.vocab_size * DType.FP32.itemsize,
            argmax_blocks * DType.FP32.itemsize,
            argmax_blocks * DType.INT64.itemsize,
            DType.FP32.itemsize,
            COPIED_DRAFTS * DType.INT64.itemsize,
        )
        self._buffers.extend(malloc(size, runtime=self.runtime) for size in sizes)

    @property
    def token_id_buffer(self) -> DeviceBuffer:
        return self._buffers[0]

    @property
    def embedding(self) -> DeviceBuffer:
        return self._buffers[1]

    @property
    def embedding_norm(self) -> DeviceBuffer:
        return self._buffers[2]

    @property
    def hidden_norm(self) -> DeviceBuffer:
        return self._buffers[3]

    @property
    def fused_input(self) -> DeviceBuffer:
        return self._buffers[4]

    @property
    def residual(self) -> DeviceBuffer:
        return self._buffers[5]

    @property
    def last_hidden(self) -> DeviceBuffer:
        return self._buffers[6]

    @property
    def logits_buffer(self) -> DeviceBuffer:
        return self._buffers[7]

    @property
    def argmax_block_values(self) -> DeviceBuffer:
        return self._buffers[8]

    @property
    def argmax_block_indices(self) -> DeviceBuffer:
        return self._buffers[9]

    @property
    def argmax_value(self) -> DeviceBuffer:
        return self._buffers[10]

    @property
    def candidate_packet(self) -> DeviceBuffer:
        return self._buffers[11]

    def _bind_layer(self) -> Qwen4ExpQSALayerDeviceWeights:
        def weight(slot: str):
            return self.resident.weight(f"layers.0.{slot}")

        def pointer(slot: str) -> int:
            return int(weight(slot).allocation("raw").tensor.ptr)

        def gr(prefix: str) -> Qwen4ExpGRDeviceWeights:
            return Qwen4ExpGRDeviceWeights(
                norm_weight_ptr=pointer(f"hc_{prefix}_norm"),
                down=weight(f"hc_{prefix}_down"),
                up=weight(f"hc_{prefix}_up"),
                inject=self._as_f32(weight(f"hc_{prefix}_inject")),
            )

        projections = (
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_output",
            "index_q",
            "index_k",
        )
        moe_slots = {
            "router": "router",
            "expert_gate": "expert_gate",
            "expert_up": "expert_up",
            "expert_down": "expert_down",
            "shared_gate": "shared_gate",
            "shared_up": "shared_up",
            "shared_down": "shared_down",
            "shared_gate_weight": "shared_expert_gate",
        }
        return Qwen4ExpQSALayerDeviceWeights(
            attention_gr=gr("attn"),
            mixer=Qwen4ExpQSAMixerDeviceWeights(
                projections=MappingProxyType(
                    {slot: weight(slot) for slot in projections}
                ),
                q_norm_weight_ptr=pointer("attn_q_norm"),
                k_norm_weight_ptr=pointer("attn_k_norm"),
                index_q_norm_weight_ptr=pointer("index_q_norm"),
                index_k_norm_weight_ptr=pointer("index_k_norm"),
            ),
            ffn_gr=gr("ffn"),
            moe=MappingProxyType(
                {target: weight(source) for target, source in moe_slots.items()}
            ),
            layer_id=0,
            layer_type="qsa",
            qsa_state_index=0,
        )

    def _as_f32(self, weight: GGUFDeviceWeight) -> GGUFDeviceWeight:
        """A Q8_0 weight of a few rows in FP32, as the target's file has it and its mixers read it."""

        if weight.spec.quant_key != "gguf_q8_0" or weight.spec.layout != LAYOUT_RAW_GGUF:
            return weight
        raw = weight.allocation("raw")
        host = np.empty(raw.buffer.nbytes, dtype=np.uint8)
        copy_device_to_host(host_array_ptr(host), raw.buffer, host.nbytes, runtime=self.runtime)
        shape = tuple(weight.spec.source.shape)
        values = np.ascontiguousarray(
            dequantize_gguf_data(host.reshape(shape[0], -1), GGMLQuantizationType.Q8_0), dtype=np.float32)
        buffer = malloc(values.nbytes, runtime=self.runtime)
        self._unpacked.append(buffer)
        copy_host_array_to_device(buffer, values, runtime=self.runtime)
        view = replace(raw, buffer=buffer, owns_buffer=False,
                       tensor=Tensor.from_handle(buffer.ptr, shape, DType.FP32, raw.tensor.device))
        return replace(weight, spec=replace(weight.spec, quant_key="f32", layout=LAYOUT_DENSE_F32), allocations={"raw": view})

    def begin_draft_vocabulary(self, special_ids: Sequence[int]) -> None:
        """Start request-local subset scoring without changing draft KV state."""
        from hipengine.runtime.mtp_draft_head import MTPSubsetHead

        self._require_open()
        self.scored_tokens = None
        if self._screen() is not None:
            return  # It looks at the whole vocabulary in a third of the time.
        special_ids = tuple(special_ids)
        head = getattr(self, "_draft_head", None)
        if head is not None and head.special_ids == special_ids:
            head.reset()
            return
        if head is not None:
            head.close()
        self._draft_head = None
        self._draft_head = MTPSubsetHead(
            self.resident.weight("root.lm_head"), vocab_size=self.config.vocab_size,
            hidden_size=self.config.hidden_size, special_ids=special_ids, runtime=self.runtime,
        )

    def _screen(self):
        """What lists the likeliest tokens without the whole output head, or None where there are no such kernels.

        It belongs to the target's output head. An MTP file often brings the same matrix in another format.
        """

        weights = getattr(self.prompt_target, "resident", None)
        if weights is None:
            return None
        if self._shares_head is None or self._shares_head[0] is not weights:
            self._shares_head = weights, same_matrix(
                weights.weight("root.lm_head"), self.resident.weight("root.lm_head"), runtime=self.runtime)
        return draft_screen(weights, backend=self.backend, vocabulary=self.config.vocab_size,
                            hidden=self.config.hidden_size, runtime=self.runtime) if self._shares_head[1] else None

    def prepare_draft_vocabulary(self, committed: Sequence[int], *, anchor: int) -> None:
        head = getattr(self, "_draft_head", None)
        if head is not None:
            head.prepare(committed, anchor=anchor)
        else:
            self.scored_tokens = common_tokens(committed, self.config.vocab_size)

    def draft_vocabulary_diagnostics(self) -> dict:
        head = getattr(self, "_draft_head", None)
        return {} if head is None else head.diagnostics()

    def reset(self) -> None:
        self._require_open()
        self.scored_tokens = None
        head = getattr(self, "_draft_head", None)
        if head is not None:
            head.reset()
        self.runtime.memset(
            self.attention.key_cache.ptr, 0, self.attention.key_cache.nbytes
        )
        self.runtime.memset(
            self.attention.value_cache.ptr, 0, self.attention.value_cache.nbytes
        )
        self.attention.set_position(0)
        self.index.reset()
        self.position = 0

    def snapshot(self) -> Qwen4ExpMTPDraftSnapshot:
        self._require_open()
        return Qwen4ExpMTPDraftSnapshot(self.position)

    def restore(self, snapshot: Qwen4ExpMTPDraftSnapshot) -> None:
        self.trim(snapshot.position)

    def trim(self, position: int) -> None:
        self._require_open()
        count = int(position)
        if count < 0 or count > self.position:
            raise ValueError("Qwen4Exp MTP trim must target the committed prefix")
        if count == 0:
            self.attention.set_position(0)
        else:
            self.attention.set_position(count - 1)
        self.index.restore_count(count)
        self.position = count

    def adopt_prefix_position(self, position: int) -> None:
        """Point the cursors at ``position`` after its rows were written back."""

        self._require_open()
        count = int(position)
        if count < 0 or count > self.max_sequence_length:
            raise ValueError("Qwen4Exp MTP prefix position exceeds capacity")
        self.attention.set_position(max(count - 1, 0))
        self.index.restore_count(count)
        self.position = count

    def _upload_hidden_seed(self, hidden_seed: np.ndarray) -> None:
        values = np.ascontiguousarray(hidden_seed, dtype=np.float32).reshape(-1)
        if values.shape != (self.config.residual_width,):
            raise ValueError(
                "Qwen4Exp MTP hidden seed must have shape "
                f"({self.config.residual_width},)"
            )
        bits = np.ascontiguousarray(float_array_to_bf16_bits(values), dtype=np.uint16)
        copy_host_array_to_device(
            self.last_hidden,
            bits,
            bits.nbytes,
            runtime=self.runtime,
        )

    def _fuse_inputs(
        self,
        token_id: int,
        hidden_seed: np.ndarray | None,
        *,
        token_id_resident: bool = False,
        hidden_seed_resident: bool = False,
    ) -> None:
        token = int(token_id)
        if not token_id_resident:
            if token < 0 or token >= self.config.vocab_size:
                raise ValueError("Qwen4Exp MTP token is outside the vocabulary")
            token_host = np.asarray([token], dtype=np.int64)
            copy_host_array_to_device(
                self.token_id_buffer,
                token_host,
                runtime=self.runtime,
            )
        if not hidden_seed_resident:
            if hidden_seed is None:
                raise ValueError("Qwen4Exp MTP host hidden seed is required")
            self._upload_hidden_seed(hidden_seed)
        embedding_weight = self.resident.weight("root.token_embedding")
        embedding = resolve_qwen4_embedding_kernel(self.backend, embedding_weight, resolve_kernel=resolve)
        embedding(
            self.token_id_buffer.ptr,
            embedding_weight.allocation("raw").tensor.ptr,
            self.embedding.ptr,
            1,
            self.config.hidden_size,
            self.config.vocab_size,
            runtime=self.runtime,
        )
        config = self.config
        gammas = [self.resident.weight(f"nextn.{name}").allocation("raw").tensor.ptr for name in ("enorm", "hnorm")]
        key = KernelKey(self.backend, "mtp_inputs", "bf16", MTP_INPUTS_VARIANT)
        if few_rows_enabled() and is_registered(key) and mtp_inputs_supports(config.hidden_size, config.residual_branch_count):
            resolve(backend=key.backend, layer=key.layer, quant=key.quant, variant=key.variant)(
                self.embedding.ptr, self.last_hidden.ptr, *gammas, self.fused_input.ptr, hidden=config.hidden_size,
                eps=config.attention_rms_epsilon, runtime=self.runtime)
        else:
            gguf_rmsnorm_bf16_f32_weight(
                self.embedding.ptr,
                gammas[0],
                self.embedding_norm.ptr,
                1,
                self.config.hidden_size,
                self.config.attention_rms_epsilon,
                runtime=self.runtime,
            )
            gguf_rmsnorm_bf16_f32_weight(
                self.last_hidden.ptr,
                gammas[1],
                self.hidden_norm.ptr,
                1,
                self.config.residual_width,
                self.config.attention_rms_epsilon,
                runtime=self.runtime,
            )
            row_bytes = 2 * self.config.hidden_size * DType.BF16.itemsize
            half_bytes = self.config.hidden_size * DType.BF16.itemsize
            for branch in range(self.config.residual_branch_count):
                destination = self.fused_input.ptr + branch * row_bytes
                self.runtime.memcpy(
                    destination,
                    self.embedding_norm.ptr,
                    half_bytes,
                    HipMemcpyKind.DEVICE_TO_DEVICE,
                )
                self.runtime.memcpy(
                    destination + half_bytes,
                    self.hidden_norm.ptr + branch * half_bytes,
                    half_bytes,
                    HipMemcpyKind.DEVICE_TO_DEVICE,
                )
        product = self.resident.weight("nextn.eh_proj")
        key = KernelKey(self.backend, "linear", product.spec.quant_key, wave_rows.variant("bf16_bf16"))
        if (few_rows_enabled() and is_registered(key) and product.spec.layout == LAYOUT_RAW_GGUF
                and wave_rows.supports(config.residual_branch_count, 2 * config.hidden_size)):
            resolve(backend=key.backend, layer=key.layer, quant=key.quant, variant=key.variant)(
                self.fused_input.ptr, product.allocation("raw").tensor.ptr, self.residual.ptr, config.residual_branch_count,
                2 * config.hidden_size, config.hidden_size, runtime=self.runtime)
            return
        launch_gguf_linear(
            product,
            self.fused_input.ptr,
            self.residual.ptr,
            self.config.residual_branch_count,
            2 * self.config.hidden_size,
            self.config.hidden_size,
            activation_dtype=GGUF_ACTIVATION_BF16,
            output_dtype=GGUF_OUTPUT_BF16,
            runtime=self.runtime,
        )

    def forward(self, token_id: int, hidden_seed: np.ndarray | None, **how) -> Qwen4ExpMTPDraftResult:
        """``_forward`` in the kernels that the target's steps use for a few rows, where its plan has them."""

        with few_rows(bool(getattr(self.prompt_target, "verify_gr_decode_rows", False))):
            return self._forward(token_id, hidden_seed, **how)

    def _forward(
        self,
        token_id: int,
        hidden_seed: np.ndarray | None,
        *,
        capture_logits: bool = True,
        capture_hidden_seed: bool = True,
        capture_token_id: bool = True,
        token_id_resident: bool = False,
        hidden_seed_resident: bool = False,
        run_head: bool = True,
        cache_only: bool = False,
    ) -> Qwen4ExpMTPDraftResult:
        """Advance one draft position, optionally omitting unused output work.

        ``run_head=False`` skips vocabulary scoring but preserves hidden carry.
        ``cache_only=True`` also skips attention and MoE output; its caller must
        supply an authoritative hidden seed for the next row. Prompt priming
        uses this for all but each chunk's final row.
        """
        self._require_open()
        if cache_only and run_head:
            raise ValueError("cache-only draft work cannot run the vocabulary head")
        if self.position >= self.max_sequence_length:
            raise ValueError("Qwen4Exp MTP draft capacity exceeded")
        stages: dict[str, float] = {}

        def finish_stage(name: str, started: float) -> None:
            stages[name] = (time.perf_counter() - started) * 1_000.0

        started = time.perf_counter()
        self._fuse_inputs(
            token_id,
            hidden_seed,
            token_id_resident=token_id_resident,
            hidden_seed_resident=hidden_seed_resident,
        )
        finish_stage("draft_input_fusion", started)
        started = time.perf_counter()
        output = run_qwen4_exp_dense_qsa_layer(
            self.residual.ptr,
            self.binding,
            attention_state=self.attention,
            index_state=self.index,
            scratch=self.layer_scratch,
            position=self.position,
            rows=1,
            branches=self.config.residual_branch_count,
            hidden=self.config.hidden_size,
            low_rank=self.config.residual_low_rank,
            query_heads=self.config.attention_head_count,
            kv_heads=self.config.attention_kv_head_count,
            head_dim=self.config.attention_key_length,
            rotary_dim=self.config.rope_dimension_count,
            theta=self.config.rope_freq_base,
            index_heads=self.config.indexer_head_count,
            index_dim=self.config.indexer_key_length,
            index_rotary_dim=self.config.rope_dimension_count,
            ffn=self.config.expert_feed_forward_length,
            experts=self.config.expert_count,
            top_k=self.config.expert_used_count,
            runtime=self.runtime,
            cache_only=cache_only,
            qsa_ordered_decode=self.qsa_ordered_decode,
            qsa_ordered_decode_v2=self.qsa_ordered_decode_v2,
        )
        finish_stage("draft_cache_only" if cache_only else "draft_layer", started)
        if cache_only:
            self.last_forward_stage_timings_ms = stages
            self.position += 1
            return Qwen4ExpMTPDraftResult(token_id=-1, logits=None, hidden_seed=None)
        self.runtime.memcpy(
            self.last_hidden.ptr,
            output.ptr,
            self.last_hidden.nbytes,
            HipMemcpyKind.DEVICE_TO_DEVICE,
        )
        if not run_head:
            self.last_forward_stage_timings_ms = stages
            self.position += 1
            return Qwen4ExpMTPDraftResult(token_id=-1, logits=None, hidden_seed=None)
        started = time.perf_counter()
        head = run_qwen4_exp_gr_read(
            output.ptr,
            self.resident.weight("root.head_hc_norm").allocation("raw").tensor.ptr,
            self.resident.weight("root.head_hc_down"),
            self.resident.weight("root.head_hc_up"),
            None,
            self.head_scratch,
            rows=1,
            branches=self.config.residual_branch_count,
            hidden=self.config.hidden_size,
            low_rank=self.config.residual_low_rank,
            runtime=self.runtime,
        )
        finish_stage("draft_head_gr", started)
        started = time.perf_counter()
        subset_head = getattr(self, "_draft_head", None)
        screen = None if capture_logits else self._screen()
        if screen is not None:
            screen.shortlist(head.mixed.ptr, 1, self.argmax_block_indices.ptr, self.argmax_block_values.ptr,
                             vocabulary=self.scored_tokens)
        elif subset_head is None:
            score_count = self.config.vocab_size
            launch_gguf_linear(
                self.resident.weight("root.lm_head"), head.mixed.ptr,
                self.logits_buffer.ptr, 1, self.config.hidden_size, score_count,
                activation_dtype=GGUF_ACTIVATION_F32,
                output_dtype=GGUF_OUTPUT_F32, runtime=self.runtime,
            )
        else:
            score_count = subset_head.project(
                head.mixed.ptr, self.logits_buffer.ptr, capture_logits=capture_logits,
            )
        finish_stage("draft_lm_head", started)
        logits = None
        if capture_logits:
            started = time.perf_counter()
            self.runtime.device_synchronize()
            finish_stage("draft_device_synchronize", started)
            logits = np.empty(self.config.vocab_size, dtype=np.float32)
            started = time.perf_counter()
            copy_device_to_host(
                host_array_ptr(logits), self.logits_buffer, runtime=self.runtime
            )
            finish_stage("draft_logits_d2h", started)
            started = time.perf_counter()
            token_id_result = int(np.argmax(logits))
            finish_stage("draft_sampler", started)
        else:
            started = time.perf_counter()
            if screen is not None:
                # The low half of the token. The high half of any token is zero.
                self.runtime.memcpy(self.token_id_buffer.ptr, self.argmax_block_indices.ptr, 4, HipMemcpyKind.DEVICE_TO_DEVICE)
                self._best_scores = SHORTLIST
            else:
                argmax_f32(
                    self.logits_buffer.ptr,
                    self.argmax_block_values.ptr,
                    self.argmax_block_indices.ptr,
                    self.token_id_buffer.ptr,
                    self.argmax_value.ptr,
                    score_count,
                    runtime=self.runtime,
                )
                if score_count != self.config.vocab_size:
                    subset_head.remap(self.token_id_buffer.ptr)
                self._best_scores = lm_head_argmax_stage1_blocks(score_count)
            token_id_result = -1
            if capture_token_id:
                token_host = np.empty(1, dtype=np.int64)
                copy_device_to_host(
                    host_array_ptr(token_host),
                    self.token_id_buffer,
                    token_host.nbytes,
                    runtime=self.runtime,
                )
                token_id_result = int(token_host[0])
                finish_stage("draft_device_argmax_and_token_d2h", started)
            else:
                finish_stage("draft_device_argmax", started)
        chained_hidden = None
        if capture_hidden_seed:
            hidden_bits = np.empty(self.config.residual_width, dtype=np.uint16)
            started = time.perf_counter()
            copy_device_to_host(
                host_array_ptr(hidden_bits), self.last_hidden, runtime=self.runtime
            )
            finish_stage("draft_hidden_d2h", started)
            chained_hidden = np.ascontiguousarray(
                (hidden_bits.astype(np.uint32) << 16).view(np.float32)
            )
        self.last_forward_stage_timings_ms = stages
        self.position += 1
        return Qwen4ExpMTPDraftResult(
            token_id=token_id_result,
            logits=logits,
            hidden_seed=chained_hidden,
        )

    def prime_prompt(
        self,
        token_ids: Sequence[int],
        target_hidden_rows: np.ndarray,
    ) -> None:
        tokens = tuple(int(token) for token in token_ids)
        hidden = np.ascontiguousarray(target_hidden_rows, dtype=np.float32)
        if not tokens:
            raise ValueError("Qwen4Exp MTP prompt priming requires tokens")
        if len(tokens) > self.max_sequence_length:
            raise ValueError("Qwen4Exp MTP prompt exceeds capacity")
        if hidden.shape != (len(tokens), self.config.residual_width):
            raise ValueError(
                "Qwen4Exp MTP target hidden rows must have shape "
                f"({len(tokens)}, {self.config.residual_width})"
            )
        self.reset()
        self.prime_prompt_chunk(tokens, hidden, previous_hidden=None)

    def prime_prompt_chunk(
        self,
        token_ids: Sequence[int],
        target_hidden_rows: np.ndarray,
        *,
        previous_hidden: np.ndarray | None,
        check_cancelled: Callable[[], None] | None = None,
        target_hidden_buffer: DeviceBuffer | None = None,
    ) -> None:
        """Append one prompt chunk without resetting the request-owned draft.

        The first token of a later chunk consumes the previous target chunk's
        final hidden row, not zeros or the current row's hidden state. A BF16
        device buffer is borrowed synchronously, never retained after return.
        """
        tokens = tuple(int(token) for token in token_ids)
        width = self.config.residual_width
        hidden = None
        if target_hidden_buffer is None:
            hidden = np.ascontiguousarray(target_hidden_rows, dtype=np.float32)
            aligned = hidden.shape == (len(tokens), width)
        else:
            aligned = target_hidden_buffer.ptr > 0 and target_hidden_buffer.nbytes == len(tokens) * width * 2
        if not tokens or not aligned:
            raise ValueError("Qwen4Exp MTP prompt chunk requires aligned hidden rows")
        if self.position + len(tokens) > self.max_sequence_length:
            raise ValueError("Qwen4Exp MTP prompt chunk exceeds capacity")
        if previous_hidden is None:
            if self.position != 0:
                raise ValueError("previous_hidden is required after the first draft chunk")
            previous = np.zeros(width, dtype=np.float32)
        else:
            previous = np.ascontiguousarray(previous_hidden, dtype=np.float32)
            if self.position == 0 or previous.shape != (width,):
                raise ValueError("previous_hidden must describe the preceding target row")
        self._require_open()
        offset = 0
        while offset + 1 < len(tokens):
            if check_cancelled is not None:
                check_cancelled()
            workspace = self._prompt_workspace()
            end = min(len(tokens) - 1, offset + workspace.rows)
            start = self.position
            try:
                if target_hidden_buffer is None:
                    shifted = np.empty((end - offset, width), dtype=np.float32)
                    shifted[0] = previous if offset == 0 else hidden[offset - 1]
                    shifted[1:] = hidden[offset:end - 1]
                    workspace.append(tokens[offset:end], shifted)
                else:
                    workspace.append(tokens[offset:end], target_hidden_buffer=target_hidden_buffer,
                        row_offset=offset, previous_hidden=previous)
                # Raw future rows may be staged, but cancellation only commits
                # the prefix whose per-token checks have completed.
                self.index.count = start
                for row in range(end - offset):
                    if row and check_cancelled is not None:
                        check_cancelled()
                    self.position += 1
                    self.index.count = self.position
            finally:
                self.index.restore_count(self.position)
                self.attention.set_position(max(0, self.position - 1))
            offset = end
        if check_cancelled is not None:
            check_cancelled()
        if target_hidden_buffer is not None and len(tokens) > 1:
            self.runtime.memcpy(self.last_hidden.ptr,
                target_hidden_buffer.ptr + (len(tokens) - 2) * width * 2,
                width * 2, HipMemcpyKind.DEVICE_TO_DEVICE)
            self.forward(tokens[-1], None, run_head=False, hidden_seed_resident=True)
        else:
            self.forward(tokens[-1], previous if len(tokens) == 1 else hidden[-2], run_head=False)

    def _prompt_workspace(self):
        if self._prefill_workspace is None:
            if self._lender is not None:
                self._prefill_workspace = self._lender._prompt_workspace()
            else:
                from hipengine.runtime.qwen4_exp_mtp_prefill import Qwen4ExpMTPPrefillWorkspace
                self._prefill_workspace = Qwen4ExpMTPPrefillWorkspace(self)
        self._prefill_workspace.owner = self  # It reads for one draft at a time.
        return self._prefill_workspace

    def read_checked_tokens(self, tokens: Sequence[int], target_hidden_rows: np.ndarray,
                            previous_hidden: np.ndarray) -> None:
        """Read tokens that the target has accepted already, in one pass and with its rows.

        ``previous_hidden`` is the target's row before the first token.
        """

        self.prime_prompt_chunk(tokens, target_hidden_rows, previous_hidden=previous_hidden)

    def prime_prompt_device_chunk(self, token_ids, hidden_buffer, *, previous_hidden,
                                  check_cancelled=None,
                                  stands_at: int | None = None) -> np.ndarray:
        """Consume borrowed BF16 target rows before their workspace is reused.

        ``stands_at`` is for drafters with a window. This one reads the whole prompt.

        Only the final target row is exported, for prefix snapshots and the
        next chunk's shifted seed. No device pointer escapes this call.
        """
        self.prime_prompt_chunk(token_ids, None, previous_hidden=previous_hidden,
            check_cancelled=check_cancelled, target_hidden_buffer=hidden_buffer)
        bits = np.empty((self.config.residual_width,), dtype=np.uint16)
        source = DeviceBuffer(hidden_buffer.ptr + hidden_buffer.nbytes - bits.nbytes, bits.nbytes)
        copy_device_to_host(host_array_ptr(bits), source, bits.nbytes, runtime=self.runtime)
        return np.ascontiguousarray((bits.astype(np.uint32) << 16).view(np.float32))

    def propose_chain(
        self,
        *,
        start_token: int,
        target_hidden_seed: np.ndarray | None,
        draft_n_max: int,
        target_hidden_seed_ptr: int | None = None,
        compact_output: bool = False,
        policy: ChainPolicy | None = None,
    ) -> tuple[Qwen4ExpMTPDraftResult, ...]:
        """Draft up to ``draft_n_max`` tokens; with a policy, only as far as it goes on.

        Under a policy the result holds the drafts worth a check, which may be none. The
        layer has read the root token and all of them but the last, as without a policy.
        """

        count = int(draft_n_max)
        most = self.candidate_packet.nbytes // DType.INT64.itemsize
        if count <= 0 or count > most:
            raise ValueError(f"Qwen4Exp MTP draft_n_max must be in 1..{most}")
        if policy is not None and not compact_output:
            raise ValueError("a depth policy needs compact output")
        if self.position + count > self.max_sequence_length:
            raise ValueError("Qwen4Exp MTP proposal exceeds capacity")
        results: list[Qwen4ExpMTPDraftResult] = []
        stage_totals: dict[str, float] = {}
        token = int(start_token)
        hidden = (
            None
            if target_hidden_seed is None
            else np.ascontiguousarray(target_hidden_seed, dtype=np.float32)
        )
        target_hidden_resident = bool(compact_output and target_hidden_seed_ptr)
        if target_hidden_resident:
            self.runtime.memcpy(
                self.last_hidden.ptr,
                int(target_hidden_seed_ptr),
                self.last_hidden.nbytes,
                HipMemcpyKind.DEVICE_TO_DEVICE,
            )
        elif hidden is None:
            raise ValueError("Qwen4Exp MTP target hidden seed or device pointer is required")
        chain = 1.0
        reach: list[float] = []
        for depth in range(count):
            result = self.forward(
                token,
                hidden,
                capture_logits=not compact_output,
                capture_hidden_seed=not compact_output,
                capture_token_id=not compact_output,
                token_id_resident=compact_output and depth > 0,
                hidden_seed_resident=compact_output
                and (depth > 0 or target_hidden_resident),
            )
            results.append(result)
            if compact_output:
                self.runtime.memcpy(
                    self.candidate_packet.ptr + depth * DType.INT64.itemsize,
                    self.token_id_buffer.ptr,
                    DType.INT64.itemsize,
                    HipMemcpyKind.DEVICE_TO_DEVICE,
                )
            for name, elapsed_ms in self.last_forward_stage_timings_ms.items():
                stage_totals[name] = stage_totals.get(name, 0.0) + elapsed_ms
            token = result.token_id
            hidden = None if compact_output else result.hidden_seed
            if policy is not None:
                chain *= self._draft_probability()
                reach.append(chain)
                if not policy.keeps(chain):
                    count = depth
                    # The layer read the token before the dropped draft, which nobody checks a draft after.
                    if depth:
                        self.trim(self.position - 1)
                    break
                if not policy.goes_on(chain, depth + 1):
                    count = depth + 1
                    break
        self.last_proposal_reach, self.last_proposal_runs = tuple(reach[:count]), len(results)
        if compact_output and count:
            packet = np.empty(count, dtype=np.int64)
            started = time.perf_counter()
            copy_device_to_host(
                host_array_ptr(packet),
                self.candidate_packet,
                packet.nbytes,
                runtime=self.runtime,
            )
            stage_totals["draft_candidate_packet_d2h"] = (
                time.perf_counter() - started
            ) * 1_000.0
            results = [
                Qwen4ExpMTPDraftResult(int(packet[index]), None, None)
                for index in range(count)
            ]
        self.last_proposal_stage_timings_ms = stage_totals
        return tuple(results[:count])

    def propose_likely(self, start_token: int, hidden: np.ndarray, most: int, *,
                       policy: ChainPolicy | None = None) -> tuple[tuple[int, ...], tuple[float, ...], float]:
        """Up to ``most`` drafts, the chance of each that it and all before it are right, and what they cost.

        Without a policy there are exactly ``most``, as sure as whoever asked for them.
        """

        if policy is not None:
            most = min(most, policy.max_drafts)
        drafts = self.propose_chain(
            start_token=start_token, target_hidden_seed=hidden, draft_n_max=most, compact_output=True, policy=policy)
        cost = self.last_proposal_runs * self.draft_cost
        return (tuple(draft.token_id for draft in drafts),
                self.last_proposal_reach if policy is not None else (1.0,) * len(drafts), cost)

    @staticmethod
    def propose_together(drafts, starts, hidden, mosts, policies):
        """``propose_likely`` for several requests, in passes for all of them where they share a table."""

        table = drafts[0].slots
        if table is not None and all(draft.slots is table for draft in drafts):
            return table.propose(drafts, starts, hidden, mosts, policies)
        return [draft.propose_likely(start, state, most, policy=policy) for draft, start, state, most, policy in zip(
            drafts, starts, hidden, mosts, policies, strict=True)]

    def pass_cost(self, rows: int) -> float:
        """The time of drafting one token for each of ``rows`` requests, in rows of the target."""

        return rows * self.draft_cost if self.slots is None else self.slots.pass_cost(rows)

    def _draft_probability(self) -> float:
        """The probability of the last draft, from its rivals: the next 15, or the best of every vocabulary block."""

        maxima = np.empty(self._best_scores, dtype=np.float32)
        copy_device_to_host(
            host_array_ptr(maxima), self.argmax_block_values, maxima.nbytes, runtime=self.runtime)
        return top_probability(maxima)

    def propose_lookup_chain(
        self, *, start_token: int, target_hidden_seed: np.ndarray,
        candidates: Sequence[int],
    ) -> tuple[Qwen4ExpMTPDraftResult, ...]:
        """Advance the predictor over copied tokens without unused head work.

        The input/hidden recurrence is the same as compact neural drafting;
        only candidate selection comes from committed request-local history.
        Verification, bonus catch-up and trimming remain the caller's job.
        """
        import operator

        tokens = tuple(operator.index(t) for t in candidates)
        root = operator.index(start_token)
        if not 1 <= len(tokens) <= 4:
            raise ValueError("Qwen4Exp lookup proposal must contain 1..4 tokens")
        if any(t < 0 or t >= self.config.vocab_size for t in (root, *tokens)):
            raise ValueError("Qwen4Exp lookup token is outside the vocabulary")
        if self.position + len(tokens) > self.max_sequence_length:
            raise ValueError("Qwen4Exp lookup proposal exceeds capacity")
        if target_hidden_seed is None:
            raise ValueError("Qwen4Exp lookup requires the target hidden seed")
        totals: dict[str, float] = {}
        for depth, token in enumerate((root, *tokens[:-1])):
            self.forward(
                token, target_hidden_seed if depth == 0 else None,
                capture_logits=False, capture_hidden_seed=False,
                capture_token_id=False, hidden_seed_resident=depth > 0,
                run_head=False,
            )
            for name, ms in self.last_forward_stage_timings_ms.items():
                totals[name] = totals.get(name, 0.0) + ms
        self.last_proposal_stage_timings_ms = totals
        return tuple(Qwen4ExpMTPDraftResult(t, None, None) for t in tokens)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        head = getattr(self, "_draft_head", None)
        if head is not None:
            head.close()
            self._draft_head = None
        workspace = getattr(self, "_prefill_workspace", None)
        if workspace is not None:
            if getattr(self, "_lender", None) is None:
                workspace.close()
            self._prefill_workspace = None
        for buffer in (*reversed(getattr(self, "_buffers", ())), *getattr(self, "_unpacked", ())):
            free(buffer, runtime=self.runtime)
        self._unpacked = []
        if hasattr(self, "_buffers"):
            self._buffers.clear()
        if hasattr(self, "head_scratch"):
            self.head_scratch.close()
        if hasattr(self, "layer_scratch"):
            self.layer_scratch.close()
        if hasattr(self, "index"):
            self.index.close()
        if hasattr(self, "attention"):
            self.attention.close()
        if getattr(self, "slots", None) is not None and self._lender is None:
            self.slots.close()

    def _require_open(self) -> None:
        if self.closed:
            raise RuntimeError("Qwen4Exp MTP draft runner is closed")


__all__ = [
    "follow_target_plan",
    "Qwen4ExpGGUFMTPDraftRunner",
    "Qwen4ExpMTPDraftResult",
    "Qwen4ExpMTPDraftSnapshot",
]
