"""DFlash2 blocks of several requests in one pass over the weights they share.

A block has eight rows. The matrix kernels work on tiles of 16 rows and more, so the projections of four blocks
take little longer than those of one. Attention, rotation and the convolution see each block with the context of
its own request, as in ``DFlash2NativeDrafter``, whose weights and contexts this uses.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from hipengine.core.memory import (
    DeviceBuffer, copy_device_to_host, enqueue_host_array_to_device, free, host_array_ptr, malloc)
from hipengine.kernels.hip_gfx1100.convert.cast import bf16_copy_strided_rows
from hipengine.kernels.hip_gfx1100.quant.gguf_t16_selected_gemv import (
    gguf_q4_k_t16_dense_dual_rowtile_silu_bf16_bf16_out, gguf_q4_k_t16_dense_rowtile_col4_bf16_bf16_out)
from hipengine.kernels.hip_gfx1100.speculative.dflash2 import (
    dflash2_grouped_conv, dflash2_selector, dflash2_sliding_attention_f32_bf16, dflash2_window_attention)
from hipengine.kernels.hip_gfx1100.speculative.dflash_drafter import (
    dflash_add_bf16, dflash_dense_bf16_to_bf16, dflash_dense_bf16_to_bf16_wmma, dflash_dense_bf16_to_f32_wmma,
    dflash_head_rmsnorm_rotary_f32, dflash_rmsnorm_bf16, dflash_silu_mul_bf16)
from hipengine.kernels.registry import resolve
from hipengine.speculative.dflash2_native import WINDOW_ATTENTION_ROWS, DFlash2NativeDrafter


# Up to so many blocks, the feed-forward kernels for 8 rows are faster one after another. gate/up and down of
# 2,048 x 6,144 in Q4_K on a Radeon 8060S: 85 + 37 us for each block, and 198 + 94 us for 17 to 32 rows together.
MOST_SINGLE_BLOCKS = 2


class DFlash2BlockBatch:
    """Scratch for up to ``blocks`` blocks, and the pass that drafts them."""

    @staticmethod
    def supports(drafter: DFlash2NativeDrafter) -> bool:
        """Whether the weights are in a form whose kernels take any number of rows."""

        return not (drafter._lender or drafter)._raw_q8 and drafter.selector_top_k == 16

    def __init__(self, drafter: DFlash2NativeDrafter, blocks: int, *, backend: str) -> None:
        if blocks < 1:
            raise ValueError("a batch needs room for a block")
        owner = drafter._lender or drafter
        if not self.supports(owner):
            raise NotImplementedError("the kernels of this drafter's weights take one block at a time")
        self.owner, self.blocks, self.runtime = owner, int(blocks), owner.runtime
        self.rows = owner.block_size
        self._buffers: list[DeviceBuffer] = []
        if owner._q4_mlp:
            form = dict(backend=backend, quant="gguf_q4_k_t16_v1")
            self._gate_up = resolve(layer="linear_pair_silu", variant="dense_dual_wmma_prefill_row32_bf16_bf16_out", **form)
            self._down = {rows: resolve(layer="linear", variant=f"t16_wmma_prefill_shared_{name}_bf16_bf16_out", **form)
                          for rows, name in ((32, "b2r1"), (64, "b_row64"))}
        most, o = self.blocks * self.rows, owner
        try:
            wide = most * o.hidden_size * 2
            self.hidden, self.between, self.norm, self.conv, self.finish, self.attention, self.projected = (
                self._own(wide) for _ in range(7))
            self.conv_proj = self._own(most * o.conv_proj_features * 2)
            self.gate, self.up = self._own(most * o.intermediate_size * 2), self._own(most * o.intermediate_size * 2)
            self.q, self.q_turned = self._own(most * o.q_features * 4), self._own(most * o.q_features * 4)
            self.k, self.v = self._own(most * o.kv_features * 4), self._own(most * o.kv_features * 2)
            # A block's positions, then those of its attention window, for every block. Then the anchors.
            self._places = self.rows + o.attn_rows
            self.positions = self._own((self.blocks * self._places + self.blocks) * 4)
            drafted = self.blocks * (self.rows - 1)
            self.drafted = self._own(drafted * o.hidden_size * 2)
            self.ids, self.values = self._own(drafted * 64), self._own(drafted * 64)
            self.choice = self._own(drafted * o.selector_rank * 4)
            # The chosen tokens of all blocks, then their scores.
            self.chosen = self._own(self.blocks * (self.rows - 1) * 17 * 4)
        except BaseException:
            self.close()
            raise

    def _own(self, nbytes: int) -> DeviceBuffer:
        self._buffers.append(malloc(nbytes, runtime=self.runtime))
        return self._buffers[-1]

    def close(self) -> None:
        while self._buffers:
            free(self._buffers[-1], runtime=self.runtime)
            self._buffers.pop()

    def propose(
        self, drafters: Sequence[DFlash2NativeDrafter], anchors: Sequence[int], *,
        embed: Callable[[int, int], None], shortlist: Callable[[int, int, int, int], None],
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """The drafted tokens of each request, and the scores of the 16 candidates at each place.

        ``embed(out, blocks)`` writes the embedded rows of the blocks. ``shortlist(hidden, rows, ids, values)``
        writes the 16 likeliest tokens after each BF16 row and their logits.
        """

        o, n, bs = self.owner, len(drafters), self.rows
        if not 1 <= n <= self.blocks or len(anchors) != n:
            raise ValueError(f"this batch has room for {self.blocks} blocks, each with an anchor")
        if any((drafter._lender or drafter) is not o for drafter in drafters):
            raise ValueError("the requests of a batch have to share their weights")
        if len({id(drafter) for drafter in drafters}) != n:
            raise ValueError("a request appears twice in a batch")
        windows = self._stage_positions(drafters, anchors)
        embed(self.hidden.ptr, n)
        for layer in range(o.num_layers):
            self._layer(layer, drafters, windows)
        hidden = o.hidden_size * 2
        for b in range(n):
            dflash_rmsnorm_bf16(
                self.hidden.ptr + (b * bs + 1) * hidden, o._w("norm.weight"), self.drafted.ptr + b * (bs - 1) * hidden,
                bs - 1, o.hidden_size, eps=o.eps, library=o._lib1, runtime=self.runtime)
        shortlist(self.drafted.ptr, n * (bs - 1), self.ids.ptr, self.values.ptr)
        return self._choose(n)

    def _stage_positions(self, drafters, anchors) -> list[tuple[int, int]]:
        """Upload what differs between the blocks. Returns each one's first context row and their number."""

        staged = np.zeros(self.blocks * self._places + self.blocks, dtype=np.int32)
        windows = []
        for b, drafter in enumerate(drafters):
            end = drafter.ctx_len
            start = max(0, end - drafter.sliding_window)
            if start < drafter._kv_start:
                raise ValueError("DFlash2 draft attention window is outside resident KV rows")
            block = np.arange(end, end + self.rows, dtype=np.int32)
            place = b * self._places
            staged[place:place + self.rows] = block
            staged[place + self.rows:place + self.rows + end - start] = np.arange(start, end, dtype=np.int32)
            staged[place + self.rows + end - start:place + 2 * self.rows + end - start] = block
            windows.append((start - drafter._kv_start, end - start))
        staged[self.blocks * self._places:][:len(anchors)] = anchors
        enqueue_host_array_to_device(self.positions, staged, staged.nbytes, runtime=self.runtime)
        return windows

    def _convolve(self, n: int, x: int, base: int, out: int, *, finish: bool) -> None:
        o, bs = self.owner, self.rows
        wide, narrow = bs * o.hidden_size * 2, bs * o.conv_proj_features * 2
        for b in range(n):
            dflash2_grouped_conv(
                x + b * wide, self.conv_proj.ptr + b * narrow, base + (2 * o.hidden_size * 2 if finish else 0),
                out + b * wide, bs, o.hidden_size, o.group_size,
                dyn_offset=2 * (o.hidden_size // o.group_size) if finish else 0, dyn_stride=o.conv_proj_features,
                library=o._lib2, runtime=self.runtime)

    def _attend(self, layer: int, drafters, windows) -> None:
        """From ``conv`` to ``attention``. The keys and values of a block go behind its context."""

        o, bs, n = self.owner, self.rows, len(drafters)
        weight = lambda name: o._w(f"layers.{layer}.self_attn.{name}.weight")  # noqa: E731
        common = dict(library=o._lib1, runtime=self.runtime)
        dflash_dense_bf16_to_f32_wmma(
            self.conv.ptr, weight("q_proj"), self.q.ptr, n * bs, o.hidden_size, o.q_features, **common)
        dflash_dense_bf16_to_f32_wmma(
            self.conv.ptr, weight("k_proj"), self.k.ptr, n * bs, o.hidden_size, o.kv_features, **common)
        dflash_dense_bf16_to_bf16_wmma(
            self.conv.ptr, weight("v_proj"), self.v.ptr, n * bs, o.hidden_size, o.kv_features, **common)
        for b, (drafter, (first, context)) in enumerate(zip(drafters, windows, strict=True)):
            keys = drafter.ctx_k[layer].ptr + first * o.kv_features * 4
            values = drafter.ctx_v[layer].ptr + first * o.kv_features * 2
            at, rows = self.positions.ptr + b * self._places * 4, context + bs
            turned = self.q_turned.ptr + b * bs * o.q_features * 4
            bf16_copy_strided_rows(
                self.v.ptr + b * bs * o.kv_features * 2, values + context * o.kv_features * 2, bs, o.kv_features,
                o.kv_features, 0, runtime=self.runtime)
            dflash_head_rmsnorm_rotary_f32(
                self.q.ptr + b * bs * o.q_features * 4, self.k.ptr + b * bs * o.kv_features * 4, weight("q_norm"),
                weight("k_norm"), o.cos_table, o.sin_table, at, at, turned, keys + context * o.kv_features * 4,
                1, bs, bs, o.num_q_heads, o.num_kv_heads, o.head_dim, o.head_dim, o._rope_max, eps=o.eps, **common)
            out = self.attention.ptr + b * bs * o.q_features * 2
            settings = dict(sliding_window=o.sliding_window, is_causal=o._attention_is_causal,
                            library=o._lib2, runtime=self.runtime)
            if o.attn_parts is not None and rows >= WINDOW_ATTENTION_ROWS:
                dflash2_window_attention(turned, keys, values, at, at + bs * 4, out, o.attn_parts.ptr, rows,
                                         o.num_q_heads, o.num_kv_heads, **settings)
            else:
                dflash2_sliding_attention_f32_bf16(turned, keys, values, at, at + bs * 4, out, 1, bs, rows,
                                                   o.num_q_heads, o.num_kv_heads, o.head_dim, **settings)

    def _layer(self, layer: int, drafters, windows) -> None:
        o, n = self.owner, len(drafters)
        rows, hidden = n * self.rows, o.hidden_size
        name = f"layers.{layer}."
        common = dict(library=o._lib1, runtime=self.runtime)

        def convolved(source: DeviceBuffer, part: str, norm: str, inner: Callable[[], None], result: DeviceBuffer,
                      out: DeviceBuffer) -> None:
            """``source`` plus ``inner`` of it between the two sides of a convolution."""

            base = o._w(f"{name}{part}_conv.base_kernel")
            dflash_rmsnorm_bf16(source.ptr, o._w(f"{name}{norm}.weight"), self.norm.ptr, rows, hidden, eps=o.eps, **common)
            dflash_dense_bf16_to_bf16(self.norm.ptr, o._w(f"{name}{part}_conv.kernel_projection.weight"),
                                      self.conv_proj.ptr, rows, hidden, o.conv_proj_features, **common)
            self._convolve(n, self.norm.ptr, base, self.conv.ptr, finish=False)
            inner()
            self._convolve(n, result.ptr, base, self.finish.ptr, finish=True)
            dflash_add_bf16(self.finish.ptr, source.ptr, out.ptr, rows * hidden, **common)

        def attend() -> None:
            self._attend(layer, drafters, windows)
            o._dense_proj(self.attention.ptr, f"{name}self_attn.o_proj.weight", self.projected.ptr, rows,
                          o.q_features, hidden)

        def feed_forward() -> None:
            q4, inner_size = o._q4_mlp.get(layer), o.intermediate_size
            if q4 and n > MOST_SINGLE_BLOCKS:
                self._gate_up(self.conv.ptr, q4[0], q4[1], self.gate.ptr, rows, hidden, inner_size, runtime=self.runtime)
                self._down[32 if rows <= 32 else 64](
                    self.gate.ptr, q4[2], self.projected.ptr, rows, inner_size, hidden, runtime=self.runtime)
                return
            if q4:
                for first in range(0, rows, self.rows):
                    gate = self.gate.ptr + first * inner_size * 2
                    gguf_q4_k_t16_dense_dual_rowtile_silu_bf16_bf16_out(
                        self.conv.ptr + first * hidden * 2, q4[0], q4[1], gate, self.rows, hidden, inner_size,
                        runtime=self.runtime)
                    gguf_q4_k_t16_dense_rowtile_col4_bf16_bf16_out(
                        gate, q4[2], self.projected.ptr + first * hidden * 2, self.rows, inner_size, hidden,
                        runtime=self.runtime)
                return
            for part, out in (("gate", self.gate), ("up", self.up)):
                o._dense_proj(self.conv.ptr, f"{name}mlp.{part}_proj.weight", out.ptr, rows, hidden, o.intermediate_size)
            dflash_silu_mul_bf16(self.gate.ptr, self.up.ptr, self.gate.ptr, rows * o.intermediate_size, **common)
            o._dense_proj(self.gate.ptr, f"{name}mlp.down_proj.weight", self.projected.ptr, rows, o.intermediate_size,
                          hidden)

        convolved(self.hidden, "attention", "input_layernorm", attend, self.projected, self.between)
        convolved(self.between, "mlp", "post_attention_layernorm", feed_forward, self.projected, self.hidden)

    def _choose(self, n: int) -> list[tuple[np.ndarray, np.ndarray]]:
        o, drafted = self.owner, self.rows - 1
        scores = self.chosen.ptr + self.blocks * drafted * 4
        for b in range(n):
            first = b * drafted
            dflash2_selector(
                self.drafted.ptr + first * o.hidden_size * 2, o._w("candidate_selector.hidden_projection.weight"),
                self.ids.ptr + first * 64, self.values.ptr + first * 64,
                self.positions.ptr + (self.blocks * self._places + b) * 4,
                o._w("candidate_selector.predecessor_codebook"), o._w("candidate_selector.successor_codebook"),
                self.choice.ptr + first * o.selector_rank * 4, self.chosen.ptr + first * 4, scores + first * 64,
                drafted, o.hidden_size, o.selector_rank, 16, o.vocab_size, library=o._lib2, runtime=self.runtime)
        read = np.empty(self.blocks * drafted * 17, dtype=np.int32)
        copy_device_to_host(host_array_ptr(read), self.chosen, read.nbytes, runtime=self.runtime)
        paths = read[:self.blocks * drafted].reshape(self.blocks, drafted)
        logits = read[self.blocks * drafted:].view(np.float32).reshape(self.blocks, drafted, 16)
        return [(paths[b].copy(), logits[b].copy()) for b in range(n)]


__all__ = ["DFlash2BlockBatch"]
