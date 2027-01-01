"""Qwen4 DFlash2 proposals with target-owned acceptance and request-local taps."""
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from hipengine.core.hip import HipMemcpyKind
from hipengine.kernels.backends import hip_target_arch_for_backend
from hipengine.kernels.hip_gfx1100.convert.cast import bf16_to_f32
from hipengine.core.memory import free, malloc
from hipengine.generation.qwen4_exp_mtp import Qwen4ExpMTPTextProvider
from hipengine.generation.qwen4_exp_profiles import QWEN4_35B_A3B_QUANT
from hipengine.kernels.hip_gfx1100.quant.gguf_iq_expert_decode import WINDOW_DENSE_VARIANT
from hipengine.kernels.hip_gfx1100.quant import gguf_q8_0_wave_rows
from hipengine.kernels.hip_gfx1100.quant.gguf_screened_head import SCREENED_HEAD_ROWS, ScreenedHead
from hipengine.kernels.registry import KernelKey, is_registered, resolve
from hipengine.loading.qwen4_dflash2 import load_qwen4_dflash2
from hipengine.runtime.qwen4_exp_batch_check import CHAIN_ROWS
from hipengine.runtime.qwen4_exp_embedding import resolve_qwen4_embedding_kernel
from hipengine.runtime.qwen4_exp_head import head_sketch
from hipengine.speculative.dflash2_batch import DFlash2BlockBatch
from hipengine.speculative.registry import SpeculativeProviderKey, register_speculative_provider
from hipengine.speculative.draft_vocab import common_to_all, common_tokens


# What a cycle costs before its first verified row, in units of one more row.
# RX 7900 XTX, UD-IQ3_XXS: 12.0 to 17.8 ms for 2 to 8 rows, and 4 ms of drafting.
# Radeon 8060S, UD-Q4_K_XL: 24 to 40 ms and 7 ms; 5, 7, 10 and 14 were tried there.
FIXED_ROWS = {'gfx1100': 14.0, 'gfx1151': 7.0}


def chain_reach(scores):
    """The chance of every draft that it and all before it are right, from the selector's logits.

    The softmax of the winner predicts well how often the target agrees.
    """
    scores = np.asarray(scores, dtype=np.float64)
    return np.cumprod(1.0 / np.exp(scores - scores.max(axis=1, keepdims=True)).sum(axis=1))


def chain_length(scores, limit, fixed_rows=FIXED_ROWS['gfx1100']):
    """How many drafted tokens to verify for the most output per unit of time.

    ``scores`` holds the selector's logits, one row per position. The expected
    output of a chain is the sum of ``chain_reach``.
    """
    scores = np.asarray(scores[:limit], dtype=np.float64)
    if not len(scores) or not np.isfinite(scores).all():
        return limit
    reach = chain_reach(scores)
    lengths = np.arange(1, len(scores) + 1)
    return int(lengths[np.argmax((1.0 + np.cumsum(reach)) / (fixed_rows + lengths + 1.0))])


class MixedTaps(dict):
    """Stable destinations for one draft lifetime, including across resets."""

    def __init__(self, callbacks, captured):
        super().__init__(callbacks)
        self.captured = captured
        self.replay_key = object()

    def publish_replay(self, rows):
        self.captured.update(dict.fromkeys(self, rows))


def narrow_products(backend):
    """The products of up to eight rows for ``DFlash2NativeDrafter``, or None where the backend has none."""

    products = {}
    for form in ('bf16_f32', 'bf16_bf16'):
        key = KernelKey(backend, 'linear', 'gguf_q8_0', gguf_q8_0_wave_rows.variant(form))
        if not is_registered(key):
            return None
        products[form] = resolve(backend=key.backend, layer=key.layer, quant=key.quant, variant=key.variant)
    return products


class Qwen4DFlash2Draft:
    """KV is append-only: speculative rows stay in tap scratch until trim.

    ``lender`` is the draft of another request. This one then uses its weights and scratch, and has a
    context and tap scratch of its own. ``propose_together`` drafts for several of them in one pass.
    """

    _prefill_workspace = None
    BLOCKS = 8  # Most blocks in a pass.
    batch = screen = None
    reads_hidden = False  # Nothing of the target but the taps.

    @property
    def block_cost(self):
        """The time of a block alone, in rows of the target."""
        return self.cost_beside(1)

    def cost_beside(self, blocks):
        """The time of each of so many blocks that draft together, in rows of the target.

        Radeon 8060S, UD-Q4_K_XL, where a row takes 2.1 ms: by so much is a cycle with 2, 4 and 8 blocks longer than
        its check, 5.2, 8.6 and 16.2 ms. Of that the blocks' own pass takes 3.8, 5.9 and 10.7, and the rest goes to
        reading the tokens that were accepted. Where blocks run one after another, each takes 5.5 ms.
        """
        return 2.6 if self._first.batch is None else 0.85 + 0.8 / min(max(1, blocks), self.BLOCKS)

    def __init__(self, target, path, *, adaptive=False, lender=None):
        self.scored_tokens = None  # All of them.
        self.adaptive = adaptive  # Whether a chain may be shorter than asked for.
        arch = hip_target_arch_for_backend(target.backend)
        self.fixed_rows = FIXED_ROWS.get(arch, FIXED_ROWS['gfx1100'])
        from hipengine.speculative.dflash2_native import DFlash2NativeDrafter
        from hipengine.kernels.hip_gfx1100.quant.loom_q6 import draft_head_factory

        cfg, weights = (lender.model.config, None) if lender is not None else load_qwen4_dflash2(path, target.config)
        self.layers = cfg.target_layer_ids
        self.max_sequence_length = target.max_sequence_length
        self.capacity = max(CHAIN_ROWS, min(target.prefill_chunk_size, self.max_sequence_length))
        self.captured = {}
        self.held = 0  # Accepted rows at the start of the tap scratch that the context has not read yet.
        self.taps = MixedTaps({layer: partial(self.capture, layer) for layer in self.layers}, self.captured)
        self.positions = np.arange(self.max_sequence_length + 8, dtype=np.int32)
        self.tokens = np.full(8, cfg.mask_token_id, dtype=np.int64)
        rt = self.runtime = target.runtime
        embedding = target.resident.weight('root.token_embedding')
        head = target.resident.weight('root.lm_head')
        self.embedding = embedding.allocation('raw').tensor.ptr
        self.head = head.allocation('raw').tensor.ptr
        self.lookup = resolve_qwen4_embedding_kernel(target.backend, embedding, resolve_kernel=resolve)
        self.linear = resolve(backend=target.backend, layer='linear', quant=head.spec.quant_key,
                              variant='rowtile_bf16_f32_out')
        # The same scores, from whole-word reads of the weight that all rows share. FP32 rows only.
        self.wide_linear = resolve(backend=target.backend, layer='linear', quant=head.spec.quant_key,
                                   variant=WINDOW_DENSE_VARIANT, missing='none')
        self._first = self if lender is None else lender._first
        with ExitStack() as stack:
            def alloc(size):
                buf = malloc(size, runtime=rt)
                stack.callback(free, buf, runtime=rt)
                return buf

            if lender is None:
                sketch = head_sketch(target.resident, backend=target.backend, vocabulary=cfg.vocab_size,
                                     hidden=cfg.hidden_size, runtime=rt)
                self.model = stack.enter_context(DFlash2NativeDrafter(
                    cfg, weights, runtime=rt, max_context_len=self.max_sequence_length,
                    several_blocks=sketch is not None, narrow=narrow_products(target.backend)))
                self.model._attention_is_causal = cfg.causal
            else:
                self.model = stack.enter_context(lender.model.for_another_request())
            self.buffers = {i: alloc(self.capacity * 2048 * 4) for i in self.layers}
            self.loom_head = None
            if lender is None:
                self.concat = alloc(self.capacity * cfg.target_hidden_concat_size * 2)
                self.fc = alloc(self.capacity * 2048 * 2)
                if sketch is not None and DFlash2BlockBatch.supports(self.model):
                    self.batch = DFlash2BlockBatch(self.model, self.BLOCKS, backend=target.backend)
                    stack.callback(self.batch.close)
                    self.screen = ScreenedHead(sketch, SCREENED_HEAD_ROWS)
                    stack.callback(self.screen.close)
                blocks = 1 if self.batch is None else self.BLOCKS
                self.ids = alloc(blocks * self.tokens.nbytes)
                self.wide = alloc(blocks * 7 * 2048 * 4)
                factory = draft_head_factory(target.backend, head.spec.quant_key, cfg.vocab_size)
                if factory is not None:
                    self.loom_head = stack.enter_context(factory(
                        arch=arch, runtime=rt))
                    self.pad = alloc(16 * 2048 * 2)
                    rt.memset(self.pad.ptr, 0, self.pad.nbytes)
            else:
                for name in ('concat', 'fc', 'ids', 'wide', 'loom_head', 'pad'):
                    if hasattr(lender, name):
                        setattr(self, name, getattr(lender, name))
            self.resources = stack.pop_all()

    def for_another_request(self, target):
        return Qwen4DFlash2Draft(target, None, adaptive=self.adaptive, lender=self)

    @property
    def position(self):
        return self.model.ctx_len + self.held

    def reset(self):
        self.held = 0
        reset_context = getattr(self.model, "reset_context", None)
        if callable(reset_context):
            reset_context()
        else:
            self.model.ctx_len = 0
        self.captured.clear()

    def window_rows(self, end):
        """The context that a stored prompt keeps of this draft."""
        return self.model.window_rows(end)

    def adopt_prefix_position(self, position):
        """The rows of ``window_rows(position)`` are in place."""
        self.held = 0
        self.model.stand_at(position)
        self.captured.clear()

    def snapshot(self):
        return SimpleNamespace(position=self.position)

    def restore(self, snapshot):
        self.captured.clear()
        if snapshot.position >= self.model.ctx_len:
            self.held = snapshot.position - self.model.ctx_len
            return
        self.held = 0
        truncate = getattr(self.model, "truncate", None)
        if callable(truncate):
            truncate(snapshot.position)
        else:
            self.model.ctx_len = snapshot.position

    def capture(self, layer, ptr, rows, stream):
        if not 0 < rows <= self.capacity - self.held or layer in self.captured:
            raise RuntimeError('invalid or repeated DFlash2 mixed capture')
        to = self.buffers[layer].ptr + self.held * 2048 * 4
        from hipengine.runtime.qwen4_exp_step_replay import VERIFY_CAPTURE
        if VERIFY_CAPTURE.get():
            # Retained PM4 requires kernel nodes. Copy both 16-bit words of
            # each FP32 feature verbatim; no floating-point conversion.
            from hipengine.kernels.hip_gfx1100.convert.cast import bf16_copy_strided_rows
            bf16_copy_strided_rows(ptr, to, rows, 4096, 4096, 0,
                                   stream=stream, runtime=self.runtime)
        else:
            self.runtime.memcpy_async(to, ptr, rows * 2048 * 4,
                                      HipMemcpyKind.DEVICE_TO_DEVICE, stream)
        self.captured[layer] = rows

    def _append(self, rows, first=0):
        """Read ``rows`` rows of the tap scratch, from row ``first`` on."""
        from hipengine.kernels.hip_gfx1100.speculative.dspine import dspine_concat_taps
        from hipengine.kernels.hip_gfx1100.speculative.dflash_drafter import (
            dflash_rmsnorm_bf16,
        )
        m = self.model
        dspine_concat_taps([self.buffers[i].ptr + first * 2048 * 4 for i in self.layers], self.concat.ptr,
                           rows, 2048, runtime=self.runtime)
        m.product(self.concat.ptr, 'fc.weight', self.fc.ptr, rows, 2048 * len(self.layers), 2048)
        dflash_rmsnorm_bf16(self.fc.ptr, m._w('hidden_norm.weight'), self.concat.ptr, rows, 2048,
                             eps=m.eps, library=m._lib1, runtime=self.runtime)
        m.append_projected_rows_device(
            self.concat.ptr, self.positions[m.ctx_len:m.ctx_len + rows], rows)

    def hold(self, rows):
        """Keep the first ``rows`` captured rows. The context reads them before the next draft at the latest."""
        counts = {self.captured.get(layer, 0) for layer in self.layers}
        if len(counts) != 1 or not 0 < rows <= min(counts) or self.position + rows > self.max_sequence_length:
            raise RuntimeError('invalid DFlash2 capture for committed prefix')
        self.held += rows
        self.captured.clear()
        if self.held + CHAIN_ROWS > self.capacity:
            self.read_held()

    def read_held(self):
        rows, position = self.held, self.position
        if rows:
            self._append(rows)
            self.held, self.model.ctx_len = 0, position

    def trim(self, position):
        self.hold(position - self.position)
        self.read_held()

    def prime_prompt_device_chunk(
        self, tokens, buffer, *, previous_hidden, check_cancelled,
        stands_at: int | None = None,
    ):
        """Read a piece of the prompt, without the rows that the window does not reach from ``stands_at``.

        That is the next position where the context is used or stored: the end of the prompt, or of this piece.
        """
        check_cancelled()
        start, end = self.position, self.position + len(tokens)
        window = int(getattr(self.model, "sliding_window", 0) or 0)
        out = 0  # Rows at the beginning of the piece that are left out.
        if stands_at is not None and window > 0 and not self.held:
            out = min(len(tokens), max(0, int(stands_at) - window - start))
        if not out:
            self.trim(end)
        else:
            counts = {self.captured.get(layer, 0) for layer in self.layers}
            if counts != {len(tokens)} or end > self.max_sequence_length:
                raise RuntimeError('invalid DFlash2 capture for a piece of the prompt')
            self.captured.clear()
            self.model.skip_to(start + out)
            if end > start + out:
                self._append(end - start - out, out)
                self.model.ctx_len = end
        # The MTP adapter expects a non-null seed. This draft uses only mixed taps.
        return np.empty(0, np.float32)

    def begin_draft_vocabulary(self, special_ids):
        self.scored_tokens = None

    def prepare_draft_vocabulary(self, committed, *, anchor):
        self.scored_tokens = common_tokens(committed, self.model.vocab_size)

    def propose_chain(self, *, start_token, target_hidden_seed, draft_n_max, compact_output):
        path, scores = self._block(start_token)
        if self.adaptive:
            draft_n_max = chain_length(scores, draft_n_max, self.fixed_rows)
        return tuple(SimpleNamespace(token_id=int(token)) for token in path[:draft_n_max])

    def propose_likely(self, start_token, hidden, most, *, policy=None):
        """Up to ``most`` drafts, the chance of each that it and all before it are right, and what they cost.

        A block has all of them, so a policy only decides whether they may be left out.
        """
        return self.propose_together([self], [start_token], [hidden], [most], [policy])[0]

    @staticmethod
    def propose_together(drafts, starts, hidden, mosts, policies):
        """``propose_likely`` for several requests, in as few passes of the drafter as they fit into."""
        first, results = drafts[0]._first, []
        blocks = 1 if first.batch is None else first.BLOCKS
        for at in range(0, len(drafts), blocks):
            some = drafts[at:at + blocks]
            drawn = ([some[0]._block(starts[at])] if first.batch is None
                     else first._blocks(some, starts[at:at + blocks]))
            for (path, scores), most, policy in zip(drawn, mosts[at:], policies[at:]):
                reach = np.ones(most) if policy is None else chain_reach(scores[:most])
                # Scores that say nothing do not stop a chain: the target decides.
                likely = np.where(np.isfinite(reach), reach, 1.0).tolist()
                results.append((tuple(int(token) for token in path[:most]), tuple(likely),
                                first.cost_beside(len(some))))
        return results

    def _blocks(self, drafts, starts):
        for draft in drafts:
            draft.read_held()

        def embed(out, blocks):
            tokens = np.tile(self.tokens, (blocks, 1))
            tokens[:, 0] = starts
            self.model._enqueue(self.ids, tokens)
            self.lookup(self.ids.ptr, self.embedding, out, tokens.size, 2048, self.model.vocab_size,
                        runtime=self.runtime)

        def shortlist(hidden, rows, ids, values):
            bf16_to_f32(hidden, self.wide.ptr, rows * 2048, runtime=self.runtime)
            self.screen.shortlist(self.wide.ptr, rows, ids, values,
                                  vocabulary=common_to_all(draft.scored_tokens for draft in drafts))

        return self.batch.propose([draft.model for draft in drafts], starts, embed=embed, shortlist=shortlist)

    def _block(self, start_token):
        if self._first.batch is not None:
            return self._first._blocks([self], [start_token])[0]
        self.read_held()
        m = self.model
        self.tokens[0] = start_token
        m._enqueue(self.ids, self.tokens)
        self.lookup(self.ids.ptr, self.embedding, m.block_hidden_a.ptr, 8, 2048, m.vocab_size,
                    runtime=self.runtime)
        hidden = m.forward_device(self.positions)
        scored = None
        if self.loom_head is None and self.wide_linear is not None:
            bf16_to_f32(hidden, self.wide.ptr, 7 * 2048, runtime=self.runtime)
            scored = self.scored_tokens or m.vocab_size
            self.wide_linear(self.wide.ptr, self.head, m.logits.ptr, 7, 2048, scored, runtime=self.runtime)
        elif self.loom_head is None:
            self.linear(hidden, self.head, m.logits.ptr, 7, 2048, m.vocab_size, runtime=self.runtime)
        else:
            m._d2d(self.pad.ptr, hidden, 7 * 2048 * 2)
            self.loom_head.launch(self.pad.ptr, self.head, m.logits.ptr, 7)
        return m.select(hidden, None, m.logits.ptr, self.tokens[:1].astype(np.int32), scored=scored)

    def read_checked_tokens(self, tokens, target_hidden_rows, previous_hidden):
        """Nothing to do after copied drafts: ``trim`` reads what the target's check left in the taps."""

    def close(self):
        self.resources.close()


class Qwen4DFlash2Provider(Qwen4ExpMTPTextProvider):
    provider_name = 'qwen4_exp_dflash2'
    uses_mixed_taps = True
    max_candidate_budget = 7  # The draft writes a block of eight: the root and these.

    def __init__(self, *, target_generator, config):
        if not 1 <= config.candidate_budget <= self.max_candidate_budget:
            raise ValueError('DFlash2 candidate budget must be in 1..7')
        draft = Qwen4DFlash2Draft(target_generator.runner, Path(config.draft_model),
                                  adaptive=config.adaptive_depth)
        super().__init__(target_generator=target_generator, config=config, draft_runner=draft)
        self._owns_runner = True

    def new_draft(self):
        return self.draft.for_another_request(self.target_generator.runner)

    def record_widths(self, target, draft):
        """Record the replay of every width now: 0.09 s each, on first use otherwise."""
        widths = range(2, min(8, self.candidate_budget + 1) + 1)
        starts = [16]
        if target.index_states:
            starts.append(int(target.index_states[0].dense_equivalent_limit) + 16)
        previous = target.mixed_taps
        try:
            for start in starts:
                if start + 8 > target.max_sequence_length:
                    break
                target.mixed_taps = None
                target.reset()
                target.prefill([0] * start)
                target.mixed_taps = draft.taps
                for rows in widths:
                    target.verify_target_block_state_rows([0] * rows)
                    target.commit_target_block_rows(1)
                    draft.captured.clear()
        finally:
            target.mixed_taps = previous
            draft.captured.clear()
            target.reset()

    def capabilities(self):
        # Whoever loads this drafter wants it used: a request does not have to name it.
        return dict(super().capabilities(), transaction_mode='target_state_rows', policy='automatic')

    def iter_generate(self, *args, **kwargs):
        target = kwargs.get('target') or self.target_generator.runner
        draft = kwargs.get('draft') or self.draft
        previous = target.mixed_taps
        target.mixed_taps = draft.taps
        try:
            return (yield from super().iter_generate(*args, **kwargs))
        finally:
            target.mixed_taps = previous


for _backend in ('hip_gfx1100', 'hip_gfx1151'):
    register_speculative_provider(
        SpeculativeProviderKey(Qwen4DFlash2Provider.provider_name, 'qwen4_exp_gguf',
                               _backend, QWEN4_35B_A3B_QUANT),
        Qwen4DFlash2Provider, candidate_budget=7,
    )
