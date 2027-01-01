"""Target logits of one verified block, readable until the buffer is rewritten.

Every LM-head route of a session writes the same device buffer, which only
``VerifyHeadStorage.for_writing`` hands out. It counts the writes, so a block's rows can
be told apart from a later write even when both have the same winning tokens.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from hipengine.core.memory import DeviceBuffer, copy_device_to_host, host_array_ptr


@dataclass(frozen=True)
class VerifiedLogits:
    """Rows of the block whose target decisions are ``token_ids``."""

    session: Any
    token_ids: tuple[int, ...]
    write: int
    first: int = 0  # Where the block's rows begin, in a check of several requests.

    @classmethod
    def of_latest_write(cls, session: Any, token_ids, *, first: int = 0) -> "VerifiedLogits":
        return cls(session, tuple(int(token) for token in token_ids),
                   session._state_storage().head.writes, int(first))

    def read(self, row: int, *, runtime: Any) -> np.ndarray:
        """Copy one FP32 row to the host."""

        session = self.session
        head = session._state_storage().head
        if head.logits is None or head.writes != self.write:
            raise RuntimeError("target verify logits were overwritten after this block")
        if not 0 <= row < len(self.token_ids):
            raise IndexError(f"verified block has {len(self.token_ids)} logits rows, not row {row}")
        if head.source is not None:
            session.block_logits()
        logits = np.empty(int(session.runner.vocab_size), dtype=np.float32)
        copy_device_to_host(
            host_array_ptr(logits),
            DeviceBuffer(int(head.logits.ptr) + (self.first + row) * logits.nbytes, logits.nbytes),
            logits.nbytes, runtime=runtime)
        # Catches a writer that bypassed the storage. The token may come from products that are summed in another order.
        if logits.max() - logits[self.token_ids[row]] > 1e-5 * np.abs(logits).max():
            raise RuntimeError("target verify logits do not match the verified block")
        return logits
