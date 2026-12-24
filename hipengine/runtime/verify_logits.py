"""Target logits of one verified block, readable until the buffer is rewritten.

Every LM-head route of a session writes the same device buffer. Each writer calls
``invalidate_verify_logits`` first, so a block's rows can be told apart from a later
write even when both have the same winning tokens.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from hipengine.core.memory import DeviceBuffer, copy_device_to_host, host_array_ptr


def invalidate_verify_logits(session: Any) -> None:
    """Retire every view of the buffer, before writing, growing or freeing it."""

    session._verify_logits_writes = getattr(session, "_verify_logits_writes", 0) + 1


@dataclass(frozen=True)
class VerifiedLogits:
    """Rows of the block whose target decisions are ``token_ids``."""

    session: Any
    token_ids: tuple[int, ...]
    write: int

    @classmethod
    def of_latest_write(cls, session: Any, token_ids) -> "VerifiedLogits":
        return cls(session, tuple(int(token) for token in token_ids),
                   int(getattr(session, "_verify_logits_writes", 0)))

    def read(self, row: int, *, runtime: Any) -> np.ndarray:
        """Copy one FP32 row to the host."""

        session = self.session
        source = getattr(session, "_verify_logits_buf", None)
        if source is None or int(getattr(session, "_verify_logits_writes", 0)) != self.write:
            raise RuntimeError("target verify logits were overwritten after this block")
        if not 0 <= row < len(self.token_ids):
            raise IndexError(f"verified block has {len(self.token_ids)} logits rows, not row {row}")
        logits = np.empty(int(session.runner.vocab_size), dtype=np.float32)
        copy_device_to_host(
            host_array_ptr(logits),
            DeviceBuffer(int(source.ptr) + row * logits.nbytes, logits.nbytes),
            logits.nbytes, runtime=runtime)
        # Catches a writer that did not invalidate.
        if logits[self.token_ids[row]] != logits.max():
            raise RuntimeError("target verify logits do not match the verified block")
        return logits
