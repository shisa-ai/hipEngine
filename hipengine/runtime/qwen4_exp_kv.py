"""Storage of the Qwen4 K/V cache: its row width and the kernels that use it.

An attention state names what it holds in ``kv_storage``. Its ``KVLiveSpans``
carry the matching dtype, which every kernel wrapper checks.
"""

from __future__ import annotations

from hipengine.core.dtype import DType
from hipengine.kernels.registry import KernelKey, is_registered, resolve
from hipengine.loading.qwen4_exp_gguf import KV_STORAGES, kv_token_bytes

INT8_QUANT = "int8_kv"
INT8_ATTENTION_VARIANT = "h256_page256_rows_spans"
#: Rows that are few enough to split each head over several blocks.
INT8_SPLIT_MAX_ROWS = 8


def kv_storage_dtype(storage: str) -> DType:
    try:
        return {"bf16": DType.BF16, "int8_per_token_head": DType.INT8}[storage]
    except KeyError:
        raise ValueError(f"Qwen4Exp K/V storage must be one of {KV_STORAGES}, got {storage!r}") from None


def require_kv_storage(backend: str, storage: str) -> None:
    """Refuse a storage that ``backend`` has no kernels for."""

    if kv_storage_dtype(storage) == DType.INT8 and not is_registered(
        KernelKey(backend, "qsa_sparse_attention", INT8_QUANT, INT8_ATTENTION_VARIANT)
    ):
        raise NotImplementedError(f"{backend} has no INT8 K/V kernels for Qwen4Exp")


def holds_int8(attention_state) -> bool:
    return getattr(attention_state, "kv_storage", "bf16") == "int8_per_token_head"


def _backend(weights) -> str:
    return str(weights.projections["attn_q"].backend)


def int8_writer(weights):
    return resolve(backend=_backend(weights), layer="paged_kv_write", quant=INT8_QUANT, variant="f32_rows_spans")


def int8_gather(weights):
    return resolve(backend=_backend(weights), layer="paged_kv_gather", quant=INT8_QUANT, variant="rows_f16_spans")


def int8_attention(weights):
    return resolve(backend=_backend(weights), layer="qsa_sparse_attention", quant=INT8_QUANT,
                   variant=INT8_ATTENTION_VARIANT)


def int8_workspace(scratch, *, rows: int, query_heads: int, stride: int) -> tuple[int, ...]:
    """The ordered-attention planes of ``scratch`` as split storage, for few rows."""

    if rows > INT8_SPLIT_MAX_ROWS or stride < 128:
        return ()
    stats, partials = scratch.ordered_attention_scratch(
        query_heads=query_heads, selected_count=rows * stride)
    return stats.ptr, stats.nbytes, partials.ptr, partials.nbytes


__all__ = ["KV_STORAGES", "holds_int8", "int8_attention", "int8_gather", "int8_workspace", "int8_writer",
           "kv_storage_dtype", "kv_token_bytes", "require_kv_storage"]
