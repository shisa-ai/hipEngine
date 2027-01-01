"""One draft of several requests in one pass of the Qwen4Exp MTP layer.

The requests of a server draft side by side, and a pass for all of them reads most of the layer's weights once.
Each request has its own draft runner, which reads its prompt and the accepted text. The keys and values of that
runner are one slot of the tables here, so a pass over several slots goes on from where the runners stand.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from hipengine.core.dtype import DType
from hipengine.core.memory import (
    DeviceBuffer, copy_device_to_host, enqueue_host_array_to_device, free, host_array_ptr, malloc,
)
from hipengine.kernels.hip_gfx1100.attention.qwen4_exp_qsa import split_qsa_fits
from hipengine.kernels.hip_gfx1100.fused.qwen4_exp_mtp_inputs import MTP_INPUTS_VARIANT
from hipengine.kernels.hip_gfx1100.fused.qwen4_exp_mtp_inputs import supports as mtp_inputs_supports
from hipengine.kernels.hip_gfx1100.quant import gguf_q8_0_wave_rows as wave_rows
from hipengine.kernels.hip_gfx1100.quant.gguf_screened_head import SHORTLIST, ScreenedHead
from hipengine.kernels.registry import KernelKey, is_registered, resolve
from hipengine.loading.materialize import float_array_to_bf16_bits
from hipengine.loading.qwen4_exp_materialize import LAYOUT_RAW_GGUF
from hipengine.runtime.gguf_few_rows import few_rows_enabled
from hipengine.runtime.gguf_linear import (
    GGUF_ACTIVATION_BF16, GGUF_OUTPUT_BF16, batch_rowtile_session, launch_gguf_linear,
)
from hipengine.runtime.qwen4_exp_batch_qsa import (
    Qwen4ExpBatchQsaSelectionScratch, _ordered_c1_key, _stage_selection,
)
from hipengine.runtime.qwen4_exp_batch_qsa_index import Qwen4ExpBatchQsaIndexState
from hipengine.runtime.qwen4_exp_batch_runner import run_qwen4_exp_batch_qsa_layer
from hipengine.runtime.qwen4_exp_batch_state import Qwen4ExpBatchAttentionState, Qwen4ExpBatchStepMetadata
from hipengine.runtime.qwen4_exp_embedding import resolve_qwen4_embedding_kernel
from hipengine.runtime.qwen4_exp_runner import (
    Qwen4ExpGRScratch, Qwen4ExpQSALayerScratch, run_qwen4_exp_gr_read, small_block_kernels,
)
from hipengine.runtime.qwen4_exp_step_replay import CannotRecord, create_step_replay, overlap_next
from hipengine.speculative.draft_policy import ChainPolicy, top_probability
from hipengine.speculative.draft_vocab import common_to_all


class _Chain:
    """The drafts of one request so far, and whether another one is worth it."""

    def __init__(self, position: int, most: int, policy: ChainPolicy | None) -> None:
        self.position = position  # Of the next token that the layer reads.
        self.most = most if policy is None else min(most, policy.max_drafts)
        self.policy, self.chance, self.cost = policy, 1.0, 0.0
        self.tokens: list[int] = []
        self.reach: list[float] = []

    def takes(self, token: int, scores: np.ndarray, cost: float) -> bool:
        """Add the draft that a pass found. Returns whether the chain goes on."""

        self.position += 1
        self.cost += cost
        if self.policy is not None:
            self.chance *= top_probability(scores)
            if not self.policy.keeps(self.chance):
                if self.tokens:
                    self.position -= 1  # The layer has read a draft that nobody checks another one after.
                return False
        self.tokens.append(token)
        self.reach.append(self.chance)
        return len(self.tokens) < self.most and (
            self.policy is None or self.policy.goes_on(self.chance, len(self.tokens)))


class MTPDraftSlots:
    """The attention state of the draft runners of ``slots`` requests, and the pass that they share."""

    ROWS = 16  # Most requests in a pass.

    @staticmethod
    def pass_cost(rows: int) -> float:
        """The time of a pass, in rows of the target, where one takes 2.1 ms.

        Radeon 8060S, Qwen4-35B-A3B with its Q8_0 head, looking at the common tokens: 0.78 ms for one request, 0.90 for
        two, 1.19 for four and 1.76 for eight. With the whole vocabulary it is 0.2 ms more.
        """
        return 0.30 + 0.068 * rows

    @staticmethod
    def supports(draft: Any) -> bool:
        config = draft.config
        return (draft._screen() is not None and config.residual_branch_count == 4
                and is_registered(KernelKey(draft.backend, "mtp_inputs", "bf16", MTP_INPUTS_VARIANT))
                and mtp_inputs_supports(config.hidden_size, config.residual_branch_count)
                and (config.indexer_head_count, config.indexer_key_length) == (4, 128))

    @staticmethod
    def state_bytes(draft: Any, slots: int) -> int:
        """The keys, values and index keys of ``slots`` requests as long as ``draft`` allows."""

        cfg = draft.config
        token = 2 * cfg.attention_kv_head_count * cfg.attention_key_length * DType.BF16.itemsize
        return slots * draft.max_sequence_length * (token + 2 * cfg.indexer_key_length * DType.FP32.itemsize)

    def __init__(self, first: Any, slots: int) -> None:
        config = first.config
        self.first, self.config, self.runtime, self.backend = first, config, first.runtime, first.backend
        self.slots, self.taken = int(slots), 0
        self.scored_tokens: int | None = None  # In this pass, for all of its requests.
        self._owned: list[Any] = []
        self._buffers: list[DeviceBuffer] = []
        self.replay = None
        self.closed = False
        try:
            self._allocate()
        except BaseException:
            self.close()
            raise

    def _allocate(self) -> None:
        cfg, runtime, rows = self.config, self.runtime, min(self.slots, self.ROWS)

        def own(owner):
            self._owned.append(owner)
            return owner

        def buffer(size):
            self._buffers.append(malloc(size, runtime=runtime))
            return self._buffers[-1]

        # As many rows as slots, as the states have it. A pass has at most ``ROWS``.
        self.metadata = own(Qwen4ExpBatchStepMetadata.allocate(layers=1, state_slots=self.slots, ple_width=0, runtime=runtime))
        views = self.metadata.views(0)
        self.attention = own(Qwen4ExpBatchAttentionState.allocate(
            state_slots=self.slots, max_positions=self.first.max_sequence_length, block_size=self.first.attention.block_size,
            kv_heads=cfg.attention_kv_head_count, head_dim=cfg.attention_key_length, runtime=runtime,
            position_view=views.position, context_view=views.context))
        self.index = own(Qwen4ExpBatchQsaIndexState.allocate(
            attention_state=self.attention, index_heads=cfg.indexer_head_count, index_dim=cfg.indexer_key_length,
            compression_ratio=cfg.qsa_compression_ratio, block_budget=cfg.qsa_block_budget, runtime=runtime,
            position_view=views.index_position))
        stride, heads = self.index.output_stride, cfg.attention_head_count
        shape = dict(block_size=self.attention.block_size, query_heads=heads, kv_heads=cfg.attention_kv_head_count,
                     head_dim=cfg.attention_key_length)
        ordered = _ordered_c1_key(backend=self.backend, rows=1, device_selection=True, selected_stride=stride,
                                  workspace_bytes=16 * stride * 12, **shape)
        self.selection = own(Qwen4ExpBatchQsaSelectionScratch.allocate(
            rows=self.slots, stride=stride, index_heads=cfg.indexer_head_count, index_dim=cfg.indexer_key_length,
            ordered_c1_backend=None if ordered is None else ordered.backend,
            split_heads=heads if split_qsa_fits(stride=stride, **shape) else 0, runtime=runtime))
        policy = getattr(self._plan, "qsa_flash_prefill_policy", None)
        self.selection.split_sparse = bool(getattr(policy, "split_sparse", False))
        width = dict(rows=rows, branches=cfg.residual_branch_count, hidden=cfg.hidden_size, low_rank=cfg.residual_low_rank,
                     runtime=runtime)
        self.scratch = own(Qwen4ExpQSALayerScratch.allocate(
            query_heads=heads, kv_heads=cfg.attention_kv_head_count, head_dim=cfg.attention_key_length,
            ffn=cfg.expert_feed_forward_length, experts=cfg.expert_count, top_k=cfg.expert_used_count,
            index_heads=cfg.indexer_head_count, index_dim=cfg.indexer_key_length, **width))
        self.scratch.moe.keep_risk_buffers(
            rows=rows, top_k=cfg.expert_used_count, hidden=cfg.hidden_size, ffn=cfg.expert_feed_forward_length)
        self.head_scratch = own(Qwen4ExpGRScratch.allocate(**width))
        self.screen = own(ScreenedHead(self.first._screen().sketch, rows))
        state = cfg.residual_width * DType.BF16.itemsize
        self.embedding, self.inputs, self.residual = map(buffer, (rows * cfg.hidden_size * 2, rows * 2 * state, rows * state))
        self.found = buffer(rows * SHORTLIST * 8)  # The ids of every row, then their scores.
        self._found_host = np.empty((2, rows, SHORTLIST), dtype=np.int32)
        # The states are where the layer leaves them, so the next pass finds them there and the first one gets them there.
        self.states = self.scratch.output
        self.gdn_bindings, self.qsa_bindings = {}, {0: self.first.binding}  # What a recording looks at.
        self.replay = create_step_replay(self)

    # -- the slots ---------------------------------------------------------

    def take(self) -> tuple[int, tuple[DeviceBuffer, DeviceBuffer], tuple[DeviceBuffer, DeviceBuffer]]:
        """A free slot, with its room for keys and values and for raw and pooled index keys."""

        if self.taken >= self.slots:
            raise ValueError(f"all {self.slots} draft slots are taken")
        slot, self.taken = self.taken, self.taken + 1

        def part(whole: DeviceBuffer) -> DeviceBuffer:
            size = whole.nbytes // self.slots
            return DeviceBuffer(whole.ptr + slot * size, size)

        return slot, (part(self.attention.key_cache), part(self.attention.value_cache)), (
            part(self.index.raw_keys), part(self.index.pooled_keys))

    # -- drafts ------------------------------------------------------------

    def propose(
        self, drafts: Sequence[Any], starts: Sequence[int], hidden: Sequence[np.ndarray], mosts: Sequence[int],
        policies: Sequence[ChainPolicy | None],
    ) -> list[tuple[tuple[int, ...], tuple[float, ...], float]]:
        """``propose_likely`` for several requests, in as few passes as the longest chain needs."""

        results = []
        for at in range(0, len(drafts), self.ROWS):
            part = slice(at, at + self.ROWS)
            results += self._propose(drafts[part], starts[part], hidden[part], mosts[part], policies[part])
        return results

    def _propose(self, drafts, starts, hidden, mosts, policies):
        chains = [_Chain(draft.position, most, policy) for draft, most, policy in zip(drafts, mosts, policies, strict=True)]
        for draft, chain in zip(drafts, chains, strict=True):
            draft._require_open()
            if chain.most < 1 or chain.position + chain.most > draft.max_sequence_length:
                raise ValueError("Qwen4Exp MTP proposal exceeds capacity")
            if draft.index.count != chain.position:
                raise RuntimeError(f"the draft's index has {draft.index.count} keys at position {chain.position}")
            self.index.cursor_host[draft.slot] = chain.position
            self.index.pooled_count_host[draft.slot] = draft.index.pooled_count
        states = float_array_to_bf16_bits(np.stack([np.asarray(row, dtype=np.float32).reshape(-1) for row in hidden]))
        if states.shape[1] != self.config.residual_width:
            raise ValueError(f"a hidden row has {self.config.residual_width} values")
        enqueue_host_array_to_device(self.states, np.ascontiguousarray(states), states.nbytes, runtime=self.runtime)
        self.scored_tokens = common_to_all(draft.scored_tokens for draft in drafts)
        going, tokens, places = list(range(len(drafts))), [int(token) for token in starts], list(range(len(drafts)))
        while going:
            ids, scores = self._pass([drafts[i].slot for i in going], [chains[i].position for i in going], tokens, places)
            cost = self.pass_cost(len(going)) / len(going)
            on = [row for row, i in enumerate(going) if chains[i].takes(int(ids[row, 0]), scores[row], cost)]
            going, tokens, places = [going[row] for row in on], [int(ids[row, 0]) for row in on], on
        for draft, chain in zip(drafts, chains, strict=True):
            draft.index.pooled_count = int(self.index.pooled_count_host[draft.slot])
            draft.adopt_prefix_position(chain.position)
        return [(tuple(chain.tokens), tuple(chain.reach), chain.cost) for chain in chains]

    def _pass(self, slots: list[int], positions: list[int], tokens: list[int], places: list[int]):
        """Read one token of each slot. Returns the likeliest next tokens of each, and their scores."""

        cfg, rows, metadata, index = self.config, len(slots), self.metadata, self.index
        attention_plan = self.attention.validate_rows(slots, np.array(positions, dtype=np.int64))
        index_plan = index.validate_rows(slots)
        metadata.stage(0, positions=attention_plan.positions, contexts=attention_plan.contexts,
                       index_positions=index_plan.positions)
        metadata.update_words_host[:rows], metadata.row_slots_host[:rows] = places, slots
        metadata.rope_rows_host[:rows] = positions
        metadata.upload(np.array(tokens, dtype=np.int64))
        views = metadata.views(0)
        self.attention.publish(attention_plan, packed=views)
        index.publish(index_plan, packed=views)
        scored = index.complete_blocks if max(positions) >= index.dense_equivalent_limit else 0
        before = index.cursor_host.copy(), index.pooled_count_host.copy()

        def execute(stream: int) -> int:
            self.selection.scored_blocks, self.selection.row_slots_ptr = scored, metadata.row_slots.ptr
            try:
                self._launch(rows, stream)
                return 0
            finally:
                self.selection.scored_blocks = 0

        with small_block_kernels(self._plan, rows), batch_rowtile_session(rows, wide=self._wide):
            recorded = None
            if self.replay is not None:
                if scored:
                    index.pool_backlog(
                        slots, key_norm_weight_ptr=self.first.binding.mixer.index_k_norm_weight_ptr,
                        rotary_dim=cfg.rope_dimension_count, theta=cfg.rope_freq_base)
                else:
                    _stage_selection(self.selection, rows=rows, contexts=self.attention.context_host, sparse_rows=(),
                                     sparse_counts=None, sparse_positions=None, runtime=self.runtime)
                try:
                    _, recorded = self.replay.run_rows((rows, scored, self.scored_tokens), execute, single=rows == 1)
                except CannotRecord:
                    index.cursor_host[:], index.pooled_count_host[:] = before
            if recorded is None:
                self._launch(rows, 0)
            elif not recorded:
                index.cursor_host[slots] += 1
                if scored:
                    index.note_pooled(slots)
        found = self._found_host
        copy_device_to_host(host_array_ptr(found), self.found, found.nbytes, runtime=self.runtime)
        return found[0, :rows], found[1, :rows].view(np.float32)

    @property
    def _plan(self) -> Any:
        return self.first.prompt_target

    @property
    def _wide(self) -> bool:
        return bool(getattr(self._plan, "verify_gr_decode_rows", False))

    def _launch(self, rows: int, stream: int) -> None:
        cfg, runtime, weight = self.config, self.runtime, self.first.resident.weight
        raw = lambda name: weight(name).allocation("raw").tensor.ptr
        table = weight("root.token_embedding")
        resolve_qwen4_embedding_kernel(self.backend, table, resolve_kernel=resolve)(
            self.metadata.token_ids.ptr, table.allocation("raw").tensor.ptr, self.embedding.ptr, rows, cfg.hidden_size,
            cfg.vocab_size, stream=stream, runtime=runtime)
        resolve(backend=self.backend, layer="mtp_inputs", quant="bf16", variant=MTP_INPUTS_VARIANT)(
            self.embedding.ptr, self.states.ptr, raw("nextn.enorm"), raw("nextn.hnorm"), self.inputs.ptr,
            hidden=cfg.hidden_size, eps=cfg.attention_rms_epsilon, rows=rows, places_ptr=self.metadata.update_words.ptr,
            stream=stream, runtime=runtime)
        self._input_product(rows * cfg.residual_branch_count, stream)
        output = run_qwen4_exp_batch_qsa_layer(
            self.residual.ptr, self.first.binding, attention_state=self.attention, index_state=self.index,
            selection=self.selection, scratch=self.scratch, rows=rows, branches=cfg.residual_branch_count,
            hidden=cfg.hidden_size, low_rank=cfg.residual_low_rank, query_heads=cfg.attention_head_count,
            kv_heads=cfg.attention_kv_head_count, head_dim=cfg.attention_key_length, rotary_dim=cfg.rope_dimension_count,
            theta=cfg.rope_freq_base, index_heads=cfg.indexer_head_count, index_dim=cfg.indexer_key_length,
            index_rotary_dim=cfg.rope_dimension_count, ffn=cfg.expert_feed_forward_length, experts=cfg.expert_count,
            top_k=cfg.expert_used_count, stream=stream, runtime=runtime)
        assert output.ptr == self.states.ptr
        head = run_qwen4_exp_gr_read(
            output.ptr, raw("root.head_hc_norm"), weight("root.head_hc_down"), weight("root.head_hc_up"), None,
            self.head_scratch, rows=rows, branches=cfg.residual_branch_count, hidden=cfg.hidden_size,
            low_rank=cfg.residual_low_rank, stream=stream, runtime=runtime)
        self.screen.shortlist(head.mixed.ptr, rows, self.found.ptr, self.found.ptr + self.found.nbytes // 2, stream=stream,
                              vocabulary=self.scored_tokens)

    def _input_product(self, rows: int, stream: int) -> None:
        """Every stream of every token times the layer's first matrix."""

        cfg, product = self.config, self.first.resident.weight("nextn.eh_proj")
        width, bytes_in, bytes_out = 2 * cfg.hidden_size, 4 * cfg.hidden_size, 2 * cfg.hidden_size
        key = KernelKey(self.backend, "linear", product.spec.quant_key, wave_rows.variant("bf16_bf16"))
        if few_rows_enabled() and is_registered(key) and product.spec.layout == LAYOUT_RAW_GGUF and wave_rows.supports(1, width):
            kernel = resolve(backend=key.backend, layer=key.layer, quant=key.quant, variant=key.variant)
            for at in range(0, rows, wave_rows.MOST_ROWS):
                if at:
                    overlap_next(self.runtime, stream)
                kernel(self.inputs.ptr + at * bytes_in, product.allocation("raw").tensor.ptr, self.residual.ptr + at * bytes_out,
                       min(wave_rows.MOST_ROWS, rows - at), width, cfg.hidden_size, stream=stream, runtime=self.runtime)
            return
        launch_gguf_linear(product, self.inputs.ptr, self.residual.ptr, rows, width, cfg.hidden_size,
                           activation_dtype=GGUF_ACTIVATION_BF16, output_dtype=GGUF_OUTPUT_BF16, stream=stream,
                           runtime=self.runtime)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self.replay is not None:
            self.replay.close()  # It refers to the buffers below.
            self.replay = None
        while self._owned:
            self._owned.pop().close()
        while self._buffers:
            free(self._buffers.pop(), runtime=self.runtime)


__all__ = ["MTPDraftSlots"]
