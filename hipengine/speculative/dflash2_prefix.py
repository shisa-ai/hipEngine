"""Prompt-prefix reuse for the DFlash2 cycle over one pooled target session.

Target attention K/V stays in the session between requests: rows are positional,
so every row before the first token that differs is still valid. The recurrent
(Conv/GDN) states and the drafter's window describe only the latest position, so
this cache copies both at chosen positions. A later prompt resumes at the
deepest copy its shared prefix reaches and prefills only the rest.

This module decides which positions to keep and match. The target session and the
drafter each make, restore and release their own copies.

The cache belongs to one drafter, which is leased to one request at a time, and
is valid for one target session. It never holds K/V of its own, so a request
that diverges invalidates the copies past the divergence.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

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
    target: Any  # the session's recurrent states
    draft: Any  # the drafter's context window

    @property
    def position(self) -> int:
        return self.target.position


def common_prefix(a, b) -> int:
    count = 0
    for x, y in zip(a, b):
        if x != y:
            break
        count += 1
    return count


class DFlash2PrefixCache:
    def __init__(self, native) -> None:
        self.native = native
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
        target = session.capture_recurrent_state()
        try:
            draft = native.save_window()
        except BaseException:
            target.close()
            raise
        self.saves.append(_Save(target, draft))

    @property
    def nbytes(self) -> int:
        return sum(save.target.nbytes + save.draft.nbytes for save in self.saves)

    def clear(self) -> None:
        for save in tuple(self.saves):
            self._drop(save)
        self.tokens = []
        self.session = None

    def _drop(self, save: _Save) -> None:
        self.saves.remove(save)
        save.target.close()
        self.native.release_window(save.draft)
