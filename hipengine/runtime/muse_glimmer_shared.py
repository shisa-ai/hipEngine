"""One pass over the next tokens of several Muse Glimmer conversations.

The passes that check drafts read most of the model's weights for a few rows. Rows of other conversations can go
with them: projections, norms and the output head work on all rows, and each conversation appends to its own
K/V rows and attends to them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from hipengine.core.memory import DeviceBuffer, copy_device_to_host, copy_host_array_to_device
from hipengine.runtime.muse_glimmer import MuseGlimmerResidentSession, _SessionScratch


@dataclass(frozen=True)
class Check:
    """Tokens that follow what a session holds. Their layer inputs go to ``taps``, BF16 rows of all ``tap_layers``.

    With ``draft``, a drafter and its block of an anchor and masks, the tokens that it proposes come after ``tokens``.
    """

    session: MuseGlimmerResidentSession
    tokens: Sequence[int]
    tap_layers: tuple[int, ...] = ()
    taps: DeviceBuffer | None = None
    greedy: bool = True  # Otherwise the logits of every row come to the host.
    remaining: int | None = None  # For one token without drafts: how many more this answer may have.
    draft: tuple[Any, np.ndarray] | None = None

    @property
    def rows(self) -> int:
        return len(self.tokens) + (0 if self.draft is None else len(self.draft[1]) - 1)

    def alone(self) -> tuple[np.ndarray, np.ndarray | None]:
        """What ``SharedChecks.run`` gives, from the session's own recordings, and the taps if they are on the host."""

        if self.remaining is not None:
            token, = self.tokens
            return self.session.decode_step(token, remaining_steps=self.remaining)[None], None
        verify = self.session.verify_greedy_with_taps if self.greedy else self.session.verify_with_taps
        return verify(self.tokens, self.tap_layers, tap_destination=self.taps)


def drafted(checks: Sequence[Check]) -> tuple[list[Check], list[list[int]]]:
    """Make the drafts that these checks ask for, as many of them in one pass as a block has rows."""

    checks, proposed = list(checks), [[] for _ in checks]
    groups: list[list[int]] = []
    for at, check in enumerate(checks):
        if check.draft is None:
            continue
        drafter, block = check.draft
        last, most = groups[-1] if groups else [], drafter.config.block_size
        if last and ((checks[last[0]].session._int8_verify is None) != (check.session._int8_verify is None)
                     or sum(len(checks[i].draft[1]) for i in last) + len(block) > most):
            last = []
        if not last:
            groups.append(last)
        last.append(at)
    for group in groups:
        verifier = checks[group[0]].session._int8_verify
        options = {} if verifier is None else {"verifier": verifier}
        drafts = [checks[at].draft for at in group]
        found = (drafts[0][0].draft_blocks(drafts, **options) if len(drafts) > 1
                 else [drafts[0][0].draft_block_ids(drafts[0][1], **options)])
        for at, ids in zip(group, found, strict=True):
            if len(ids) != len(checks[at].draft[1]) - 1:
                raise RuntimeError(f"drafter returned {len(ids)} ids for a {len(checks[at].draft[1]) - 1}-row draft")
            proposed[at] = [int(token) for token in ids]
            checks[at] = replace(checks[at], tokens=(*checks[at].tokens, *proposed[at]), draft=None)
    return checks, proposed


class SharedChecks:
    """Runs checks of siblings together, in the scratch that they share, up to ``MAX_ROWS`` rows at once."""

    MAX_ROWS = MuseGlimmerResidentSession._MAX_VERIFY_ROWS

    def __init__(self, owner: MuseGlimmerResidentSession, tap_layers: Sequence[int]) -> None:
        from hipengine.kernels.hip_gfx1100.linear.lm_head import lm_head_argmax_stage1_blocks

        self.owner, self.tap_layers = owner, tuple(map(int, tap_layers))
        self._scratch = _SessionScratch()
        rows, cfg, rt = self.MAX_ROWS, owner.config, owner.runtime
        try:
            self._taps = self._scratch.alloc(rows * max(1, len(self.tap_layers)) * cfg.n_embd * 4, rt)
            self._logits = self._scratch.alloc(rows * cfg.vocab_size * 4, rt)
            best = rows * lm_head_argmax_stage1_blocks(cfg.vocab_size) * 4
            self._argmax = [self._scratch.alloc(size, rt) for size in (best, best, rows * 4)]
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        self._scratch.close(self.owner.runtime)

    def run(self, checks: Sequence[Check]) -> list[np.ndarray]:
        """The likeliest token after each token of each check, or its logits. Every session then holds its tokens."""

        rows = [len(check.tokens) for check in checks]
        if not rows or min(rows) < 1 or sum(rows) > self.MAX_ROWS:
            raise ValueError(f"checks need 1 to {self.MAX_ROWS} rows together, got {rows}")
        sessions = [check.session for check in checks]
        if len(set(map(id, sessions))) != len(sessions):
            raise ValueError("a session can only have one check in a pass")
        verifier, cfg = sessions[0]._int8_verify, self.owner.config
        for check, count in zip(checks, rows, strict=True):
            session = check.session
            session._require_open()
            if session._scratch_of is not self.owner and session is not self.owner:
                raise ValueError("these sessions do not share their scratch")
            if (session._int8_verify is None) != (verifier is None):
                raise ValueError("checks of different arithmetic cannot share a pass")
            if session._images is not None or session._length + count > session.max_context:
                raise ValueError("a shared check takes text that fits the K/V rows")
            if check.taps is not None and (tuple(check.tap_layers) != self.tap_layers
                                           or check.taps.nbytes < count * len(self.tap_layers) * cfg.n_embd * 2):
                raise ValueError("the destination of the taps does not fit")
            session._cross_attn_split_threshold()
        owner, held = self.owner, (self.owner._int8_verify, getattr(self.owner, "_exact_multirow", False))
        owner._int8_verify, owner._exact_multirow = verifier, True
        try:
            with owner._dense_iq_context():
                self._forward(checks, rows)
            results = self._results(checks, rows)
        except BaseException:
            for session in sessions:  # Their last rows may be half written.
                session._decode_poisoned = True
            raise
        finally:
            owner._int8_verify, owner._exact_multirow = held
        for check, count in zip(checks, rows, strict=True):
            session = check.session
            session._record_history(np.asarray(check.tokens, dtype=np.int64), session._length)
            session._length += count
        return results

    def _forward(self, checks: Sequence[Check], rows: list[int]) -> None:
        from hipengine.kernels.hip_gfx1100.attention.muse_glimmer_decode_attention import (
            muse_glimmer_decode_attention_shared,
            muse_glimmer_qk_norm_rope_kv_append,
        )
        from hipengine.kernels.hip_gfx1100.convert.cast import bf16_to_f32
        from hipengine.kernels.hip_gfx1100.gemma4.gemma4_norm import (
            gemma4_rmsnorm_f32w_bf16,
            gemma4_rmsnorm_weightless_bf16,
        )

        own, cfg, rt, total = self.owner, self.owner.config, self.owner.runtime, sum(rows)
        hidden, kw = cfg.n_embd, {"runtime": rt}
        starts = [check.session._length for check in checks]
        own._ids_host[:total] = np.concatenate([np.asarray(check.tokens, dtype=np.int64) for check in checks])
        own._pos_host[:total] = np.concatenate([np.arange(at, at + count) for at, count in zip(starts, rows, strict=True)])
        copy_host_array_to_device(own.token_ids, own._ids_host[:total], runtime=rt)
        copy_host_array_to_device(own.positions, own._pos_host[:total], runtime=rt)
        own._embedding(own.loaded.weight("token_embd.weight"), own.token_ids.ptr, own.hidden_a.ptr, rows=total,
                       hidden_size=hidden, vocab_size=cfg.vocab_size, backend=own.backend, **kw)
        gemma4_rmsnorm_weightless_bf16(own.hidden_a.ptr, own.hidden_b.ptr, total, hidden, cfg.rms_eps, **kw)
        src, dst = own.hidden_b, own.hidden_a
        gemma4_rmsnorm_f32w_bf16(src.ptr, own.loaded.ptr("blk.0.attn_norm.weight"), own.normed.ptr, total, hidden,
                                 cfg.rms_eps, **kw)
        own._attention_linears("blk.0.", total, kw)
        slots = {layer: slot for slot, layer in enumerate(self.tap_layers)}
        for layer in range(cfg.n_layers):
            p, local = f"blk.{layer}.", cfg.swa_pattern[layer]
            if layer in slots:
                bf16_to_f32(src.ptr, self._taps.ptr + slots[layer] * total * hidden * 4, total * hidden, **kw)
            at = 0
            for check, start, count in zip(checks, starts, rows, strict=True):
                session, wide, narrow = check.session, at * cfg.qkv_dim * 2, at * cfg.kv_dim * 2
                (keys, values), (split_keys, blocks) = session._kv[layer], session._attn_split_config()
                muse_glimmer_qk_norm_rope_kv_append(
                    own.q_bf16.ptr + wide, own.k_bf16.ptr + narrow, own.v_bf16.ptr + narrow,
                    own.loaded.ptr(p + "attn_q_norm.weight"), own.loaded.ptr(p + "attn_k_norm.weight"),
                    (own.cos_table if local else own.identity_cos).ptr, (own.sin_table if local else own.identity_sin).ptr,
                    own.positions.ptr + at * 8, own.q_rot_f32.ptr + wide, keys.ptr, values.ptr, eps=cfg.rms_eps,
                    n_q_heads=cfg.n_heads, n_kv_heads=cfg.n_kv_heads, head_dim=cfg.head_dim,
                    max_positions=session.max_context, tokens=count, **kw)
                muse_glimmer_decode_attention_shared(
                    own.q_rot_f32.ptr + wide, keys.ptr, values.ptr, own.attn_out.ptr + wide, own.attn_partials.ptr,
                    n_q_heads=cfg.n_heads, n_kv_heads=cfg.n_kv_heads, key_begin=0, key_end=start + count,
                    split_keys=split_keys, n_blocks=blocks, tokens=count, window=cfg.sliding_window if local else 0,
                    scale=float(cfg.head_dim) ** -0.5, gate_ptr=own.gate_bf16.ptr + wide, **kw)
                at += count
            output, verifier = own.loaded.weight(p + "attn_output.weight"), own._int8_verify
            if verifier is not None and verifier.fits(output, total, cfg.qkv_dim, hidden):
                verifier.linear(output, own.attn_out.ptr, own.attn_proj.ptr, total, cfg.qkv_dim, hidden,
                                attention_output=True, **kw)
            else:
                own._linear(output, own.attn_out.ptr, own.attn_proj.ptr, total, cfg.qkv_dim, hidden, backend=own.backend, **kw)
            own._verify_ffn(layer, src, dst, total, kw)

    def _results(self, checks: Sequence[Check], rows: list[int]) -> list[np.ndarray]:
        from hipengine.kernels.hip_gfx1100.convert.cast import bf16_to_f32_logits
        from hipengine.kernels.hip_gfx1100.linear.lm_head import argmax_f32_rows_i32
        from hipengine.kernels.hip_gfx1100.speculative.dspine import dspine_concat_taps

        own, cfg, rt, total, hidden = self.owner, self.owner.config, self.owner.runtime, sum(rows), self.owner.config.n_embd
        bf16_to_f32_logits(own.logits_bf16.ptr, self._logits.ptr, total * cfg.vocab_size, float(cfg.logit_scale),
                           float(cfg.final_logit_softcapping or 0.0), runtime=rt)
        picks = None
        if any(check.greedy for check in checks):
            values, indices, best = self._argmax
            argmax_f32_rows_i32(self._logits.ptr, values.ptr, indices.ptr, best.ptr, None, total, cfg.vocab_size, runtime=rt)
            picks = np.empty(total, dtype=np.int32)
        at = 0
        for check, count in zip(checks, rows, strict=True):
            if check.taps is not None and self.tap_layers:
                dspine_concat_taps([self._taps.ptr + (slot * total + at) * hidden * 4 for slot in range(len(self.tap_layers))],
                                   check.taps.ptr, count, hidden, runtime=rt)
            at += count
        rt.stream_synchronize(0)
        if picks is not None:
            copy_device_to_host(picks.ctypes.data, DeviceBuffer(best.ptr, picks.nbytes), runtime=rt)
        results, at = [], 0
        for check, count in zip(checks, rows, strict=True):
            if check.greedy:
                found = picks[at:at + count].copy()
            else:
                found, size = np.empty((count, cfg.vocab_size), np.float32), cfg.vocab_size * 4
                copy_device_to_host(found.ctypes.data, DeviceBuffer(self._logits.ptr + at * size, found.nbytes), runtime=rt)
            results.append(found)
            at += count
        return results


__all__ = ["Check", "SharedChecks"]
