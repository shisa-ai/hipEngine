"""Metadata that every buffered generation response reports about its batch."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from typing import Any

from hipengine.server.batcher import _GeneratedBatch
from hipengine.server.config import ServerConfig
from hipengine.server.error_payloads import _routing_response_metadata
from hipengine.server.schemas import ChatCompletionRequest, CompletionRequest
from hipengine.server.speculation_report import _mtp_response_summary
from hipengine.server.usage import _exact_generated_token_accounting


def batch_metadata(
    config: ServerConfig,
    request: CompletionRequest | ChatCompletionRequest,
    engine: Any | None,
    batch: _GeneratedBatch,
    visible_texts: Sequence[str],
) -> dict[str, Any]:
    """The ``hipengine`` block: routing, exact tokens and what really ran."""

    metadata: dict[str, Any] = {
        "routing": _routing_response_metadata(
            config, requested_model=request.model, engine=engine,
        ),
    }
    accounting = _exact_generated_token_accounting(engine, batch.details, visible_texts)
    if accounting is not None:
        metadata["token_accounting"] = accounting
    if batch.generation_shape is not None:
        metadata["generation_shape"] = deepcopy(batch.generation_shape)
    shape = batch.generation_shape or {}
    metadata["speculative_mtp"] = _mtp_response_summary(
        shape.get("route"),
        batch.details,
        route_decision=shape.get("route_decision"),
        mtp_dispatch=batch.mtp_dispatch,
    )
    return metadata
