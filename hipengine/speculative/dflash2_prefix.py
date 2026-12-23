"""Prompt-prefix reuse for the DFlash2 cycle over one pooled target session.

Target attention K/V stays in the session between requests: rows are positional,
so every row before the first token that differs is still valid. The recurrent
(Conv/GDN) states and the drafter's window describe only the latest position, so
this cache copies both at chosen positions. A later prompt resumes at the
deepest copy its shared prefix reaches and prefills only the rest.

The cache belongs to one drafter, which is leased to one request at a time, and
is valid for one target session. It never holds K/V of its own, so a request
that diverges invalidates the copies past the divergence.
"""
from __future__ import annotations

from dataclasses import dataclass

from hipengine.core.hip import HipMemcpyKind
from hipengine.core.memory import DeviceBuffer, free, malloc

# Copies kept at once: a prompt end and a reply end for the current turn, plus a
# shared system prompt and one earlier turn.
MAX_SAVES = 4
# Leave this many prompt tokens after the prompt copy. A chat template ends the
# prompt with a generation header that the next turn may render differently, and
# a 32-row target pass is the cheapest one on gfx1151 (172 ms; 8 rows take 245).
TAIL_TOKENS = 32
# A copy inside a prompt splits its prefill, which costs that extra pass, or
# about 70 prompt tokens. Below this gain it is skipped.
MIN_GAIN_TOKENS = 128


@dataclass
class _Save:
    position: int
    draft_rows: int
    states: list  # (live state buffer, copy) pairs
    draft: list  # per drafter layer: (K copy, V copy)
    buffers: list

    def restore_target(self, session) -> None:
        session._restore_linear_state_snapshot(self.states, position=self.position)


def common_prefix(a, b) -> int:
    count = 0
    for x, y in zip(a, b):
        if x != y:
            break
        count += 1
    return count


class DFlash2PrefixCache:
    def __init__(self, native, runtime) -> None:
        self.native = native
        self.runtime = runtime
        self.session = None
        self.tokens: list[int] = []  # tokens whose target K/V the session holds
        self.saves: list[_Save] = []  # least recently used first

    def begin(self, session, prompt_ids, *, min_tail: int):
        """Match a prompt; return ``(resume save or None, positions to save at)``.

        Rows past the shared prefix are about to be overwritten, so their copies
        are dropped here, before any device work.
        """
        if session is not self.session:
            self.clear()
            self.session = session
        total = len(prompt_ids)
        shared = common_prefix(self.tokens, prompt_ids)
        for save in [s for s in self.saves if s.position > shared]:
            self._drop(save)
        self.tokens = self.tokens[:shared]
        limit = total - min_tail
        usable = [save for save in self.saves if save.position <= limit]
        resume = max(usable, key=lambda save: save.position, default=None)
        start = 0
        if resume is not None:
            start = resume.position
            self.saves.remove(resume)
            self.saves.append(resume)
        cuts = []
        # Two prompts diverged here once (a shared system prompt, usually), so
        # the next one probably will too.
        for position in (min(shared, limit), total - max(TAIL_TOKENS, min_tail)):
            if position - (cuts[-1] if cuts else start) >= MIN_GAIN_TOKENS:
                cuts.append(position)
        return resume, cuts

    def extend(self, tokens) -> None:
        """Record tokens the target has now processed, in order."""
        self.tokens.extend(int(token) for token in tokens)

    def restore_draft(self, save: _Save) -> None:
        native = self.native
        for layer, (k, v) in enumerate(save.draft):
            self._copy(native.ctx_k[layer].ptr, k.ptr, k.nbytes)
            self._copy(native.ctx_v[layer].ptr, v.ptr, v.nbytes)
        native.ctx_len = save.position
        native._kv_start = save.position - save.draft_rows

    def save(self) -> None:
        """Copy the live recurrent state and drafter window at the current position."""
        session, native = self.session, self.native
        position = int(session.position)
        if position != len(self.tokens) or position != int(native.ctx_len):
            raise RuntimeError(
                f"DFlash2 prefix copy at position {position} does not match the recorded "
                f"tokens ({len(self.tokens)}) or draft context ({native.ctx_len})")
        for save in self.saves:
            if save.position == position:
                self.saves.remove(save)
                self.saves.append(save)
                return
        while len(self.saves) >= MAX_SAVES:
            self._drop(self.saves[0])
        held = native.ctx_len - native._kv_start
        rows = min(held, native.sliding_window) if native.sliding_window > 0 else held
        buffers: list[DeviceBuffer] = []

        def copy(source_ptr: int, nbytes: int) -> DeviceBuffer:
            buffers.append(malloc(nbytes, runtime=self.runtime))
            self._copy(buffers[-1].ptr, source_ptr, nbytes)
            return buffers[-1]

        try:
            states = [(state, copy(state.ptr, state.nbytes))
                      for state in session._state_storage().canonical.linear().buffers]
            draft = []
            for k, v in zip(native.ctx_k, native.ctx_v, strict=True) if rows else ():
                k_row, v_row = native.kv_features * 4, native.kv_features * 2
                draft.append((copy(k.ptr + (held - rows) * k_row, rows * k_row),
                              copy(v.ptr + (held - rows) * v_row, rows * v_row)))
        except BaseException:
            self._release(buffers)
            raise
        self.saves.append(_Save(position, rows, states, draft, buffers))

    @property
    def nbytes(self) -> int:
        return sum(buffer.nbytes for save in self.saves for buffer in save.buffers)

    def clear(self) -> None:
        for save in tuple(self.saves):
            self._drop(save)
        self.tokens = []
        self.session = None

    def _copy(self, dst: int, src: int, nbytes: int) -> None:
        self.runtime.memcpy(dst, src, nbytes, HipMemcpyKind.DEVICE_TO_DEVICE)

    def _drop(self, save: _Save) -> None:
        self.saves.remove(save)
        self._release(save.buffers)

    def _release(self, buffers) -> None:
        if buffers:
            self.runtime.device_synchronize()  # a queued copy may still use them
        for buffer in buffers:
            free(buffer, runtime=self.runtime)
