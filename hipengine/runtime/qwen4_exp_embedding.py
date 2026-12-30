"""Token-embedding dispatch for Qwen4Exp GGUF runners.

Qwen4Exp runners resolve the embedding kernel once and call it with the raw
GGUF lookup ABI: ``(token_ids, weight, out, rows, hidden, vocab)``.  Raw quant
lookups already use that ABI, while a dense BF16 embedding keeps its weight
pointer in the same raw allocation and needs the runtime-state lookup, whose
argument order and row handling differ from the raw quant kernels.
"""

from __future__ import annotations

from hipengine.kernels.hip_gfx1100.runtime.state import (
    embedding_lookup_batch_bf16_i64,
    embedding_lookup_bf16_i64,
)
from hipengine.kernels.registry import resolve
from hipengine.loading.qwen35_gguf_materialize import LAYOUT_DENSE_BF16


def resolve_qwen4_embedding_kernel(
    backend: str, weight: object, *, resolve_kernel=resolve
) -> object:
    """Return a lookup callable with the Qwen4Exp runner embedding ABI."""

    if getattr(weight.spec, "layout", None) == LAYOUT_DENSE_BF16:
        return _dense_bf16_lookup
    return resolve_kernel(
        backend=backend,
        layer="embedding",
        quant=weight.spec.quant_key,
        variant="lookup_bf16_out",
    )


def _dense_bf16_lookup(
    token_ids_ptr: int,
    weight_ptr: int,
    out_ptr: int,
    rows: int,
    hidden_size: int,
    vocab_size: int,
    *,
    stream: int = 0,
    library=None,
    runtime=None,
) -> None:
    if rows == 1:
        embedding_lookup_bf16_i64(
            weight_ptr,
            token_ids_ptr,
            out_ptr,
            hidden_size,
            vocab_size,
            stream=stream,
            library=library,
            runtime=runtime,
        )
        return
    embedding_lookup_batch_bf16_i64(
        weight_ptr,
        token_ids_ptr,
        out_ptr,
        rows,
        hidden_size,
        vocab_size,
        stream=stream,
        library=library,
        runtime=runtime,
    )
