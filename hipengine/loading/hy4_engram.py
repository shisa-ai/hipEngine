"""Hy4 Flash n-gram row addresses and bounded SSD reads from the GGUF."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np

from hipengine.loading.gguf import GGUFFormatError, GGUFTensorInfo
from hipengine.quant.gguf import GGMLQuantizationType as QuantType, dequantize_gguf_data


ARCHITECTURE = "hy_v4_flash"
ENGRAM_TABLE = "per_layer_token_embd.weight"
_PREFIX = f"{ARCHITECTURE}."
_TABLE_TYPES = frozenset({QuantType.IQ4_NL, QuantType.Q8_0, QuantType.F16, QuantType.BF16, QuantType.F32})


@dataclass(frozen=True)
class EngramLayout:
    layers: tuple[int, ...]
    ngram_size: int
    heads_per_ngram: int
    width: int
    row_count: int
    pad_id: int  # Compressed token ID, not the tokenizer ID.
    token_map: np.ndarray
    multipliers: np.ndarray
    bucket_sizes: np.ndarray
    bucket_offsets: np.ndarray
    masked_tokens: tuple[int, ...] = ()  # Own no n-gram, but still hash as history.

    @property
    def columns(self) -> int:
        return (self.ngram_size - 1) * self.heads_per_ngram

    @classmethod
    def from_metadata(cls, metadata: Mapping[str, Any]) -> EngramLayout:
        if metadata.get("general.architecture") != ARCHITECTURE:
            raise GGUFFormatError(f"Engram metadata requires {ARCHITECTURE}")

        def integer(key: str, minimum: int, maximum: int = (1 << 31) - 1) -> int:
            value = metadata.get(_PREFIX + key)
            if type(value) is not int or not minimum <= value <= maximum:
                raise GGUFFormatError(f"{_PREFIX}{key} must be an integer in [{minimum}, {maximum}]")
            return value

        def array(key: str, minimum: int, maximum: int, length: int | None = None) -> tuple[int, ...]:
            value = metadata.get(_PREFIX + key)
            if (
                not isinstance(value, (list, tuple)) or not value
                or (length is not None and len(value) != length)
                or any(type(v) is not int or not minimum <= v <= maximum for v in value)
            ):
                raise GGUFFormatError(f"{_PREFIX}{key} has invalid length or integer values")
            return tuple(value)

        max_i32 = (1 << 31) - 1
        layers = array("ple.layers", 0, integer("block_count", 1) - 1)
        if tuple(sorted(set(layers))) != layers:
            raise GGUFFormatError(f"{_PREFIX}ple.layers must be strictly increasing")
        ngram = integer("ple.ngram_size", 2)
        heads = integer("ple.heads_per_ngram", 1)
        columns = (ngram - 1) * heads
        width = integer("embedding_length_per_layer_input", 1)
        vocab = integer("vocab_size", 1)
        pad_token = integer("engram.pad_token_id", 0, vocab - 1)
        token_map = array("engram.token_map", -1, max_i32, vocab)
        if token_map[pad_token] < 0:
            raise GGUFFormatError(f"{_PREFIX}engram.pad_token_id maps to an invalid token")
        multipliers = array("ple.layer_multipliers", 0, (1 << 64) - 1, len(layers) * ngram)
        sizes = array("ple.head_vocab_sizes", 2, max_i32, len(layers) * columns)
        offsets = array("ple.head_offsets", 0, max_i32, len(layers) * columns)
        intervals = sorted((offset, offset + size) for offset, size in zip(offsets, sizes, strict=True))
        if intervals[-1][1] > max_i32 or any(a[1] > b[0] for a, b in zip(intervals, intervals[1:])):
            raise GGUFFormatError(f"{_PREFIX}ple.head_offsets and bucket sizes overlap or exceed int32")

        def frozen(seq: tuple[int, ...], dtype: Any, shape: tuple[int, ...]) -> np.ndarray:
            out = np.array(seq, dtype=dtype).reshape(shape)
            out.setflags(write=False)
            return out

        return cls(
            layers, ngram, heads, width, intervals[-1][1], token_map[pad_token],
            frozen(token_map, np.int64, (vocab,)),
            frozen(multipliers, np.uint64, (len(layers), ngram)),
            frozen(sizes, np.uint64, (len(layers), ngram - 1, heads)),
            frozen(offsets, np.uint64, (len(layers), ngram - 1, heads)),
        )

    def hash_rows(
        self, layer: int, tokens: Sequence[int], *, history: Sequence[int] = (),
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return [token, head] row IDs and [token] validity for one layer.

        History is chronological and contains at most ``ngram_size - 1`` IDs.
        Missing or invalid history is padded; an invalid current token masks
        the whole lookup. Products wrap modulo 2**64 before XOR and bucketing,
        matching llama.cpp PR #32517's ``engram_hash``.
        """
        try:
            module = self.layers.index(layer)
        except ValueError:
            raise ValueError(f"layer {layer} has no Engram module") from None
        if len(history) >= self.ngram_size:
            raise ValueError("Engram history exceeds n-gram lookback")
        decoded = []
        for ids in (history, tokens):
            ids = np.asarray(ids)
            if ids.ndim != 1 or (ids.size and ids.dtype.kind not in "iu"):
                raise TypeError("Engram token IDs must be a one-dimensional integer sequence")
            valid = (ids >= 0) & (ids < self.token_map.size)
            compressed = np.full(ids.size, -1, dtype=np.int64)
            compressed[valid] = self.token_map[ids[valid].astype(np.intp)]
            decoded.append(compressed)
        previous, current = decoded
        valid = current >= 0
        if self.masked_tokens:
            valid &= ~np.isin(np.asarray(tokens), self.masked_tokens)
        window = np.concatenate((np.full(self.ngram_size - 1 - len(previous), -1), previous, current))
        window = np.where(window >= 0, window, self.pad_id).astype(np.uint64)
        mult = self.multipliers[module]
        rolling = window[self.ngram_size - 1:] * mult[0]
        ids = np.empty((len(current), self.ngram_size - 1, self.heads_per_ngram), dtype=np.int32)
        for order in range(1, self.ngram_size):
            start = self.ngram_size - 1 - order
            rolling ^= window[start:start + len(current)] * mult[order]
            ids[:, order - 1, :] = (
                rolling[:, None] % self.bucket_sizes[module, order - 1] + self.bucket_offsets[module, order - 1]
            )
        return ids.reshape(len(current), self.columns), valid


def engram_prefetch_tasks(
    layout: EngramLayout,
    reader: Any,
    layers: Sequence[int],
    tokens: Sequence[int],
    *,
    history: Sequence[int] = (),
) -> list[tuple[int, Any]]:
    """Build layer-ordered Engram row-gather tasks for one prefill chunk.

    Row IDs depend only on token IDs and history, so all layers' hashes are
    computed up front and one helper thread can read the rows in layer order.
    The returned callbacks yield ``(valid_mask, valid_rows)``; empty layers
    avoid touching the reader.
    """

    tasks: list[tuple[int, Any]] = []
    width, columns = layout.width, layout.columns
    for layer in layers:
        ids, valid = layout.hash_rows(layer, tokens, history=history)
        valid = np.asarray(valid, dtype=bool)

        def gather(ids: np.ndarray = ids, valid: np.ndarray = valid):
            if not valid.any():
                return valid, np.empty((0, columns, width), dtype=np.float32)
            return valid, reader.read_rows(ids, valid)[valid]

        tasks.append((int(layer), gather))
    return tasks


class EngramRowReader:
    """Read only the unique selected rows, without mapping or copying the table.

    Buffered ``pread`` lets the OS reclaim cached pages under memory pressure.
    This does not promise that every lookup hits the physical SSD; repeat reads
    can be satisfied by the OS page cache. Scratch scales with the input rows.
    """

    def __init__(self, path: Path, tensor: GGUFTensorInfo, layout: EngramLayout):
        if tensor.name != ENGRAM_TABLE or tensor.shape != (layout.row_count, layout.width):
            raise GGUFFormatError(f"{ENGRAM_TABLE} has incompatible name or shape: {tensor.name} {tensor.shape}")
        if tensor.ggml_type not in _TABLE_TYPES:
            raise GGUFFormatError(f"{ENGRAM_TABLE} has unsupported row codec {tensor.ggml_type_name}")
        self.path = path
        self.tensor = tensor
        self.layout = layout
        self.row_bytes = tensor.nbytes // layout.row_count
        self._lock = Lock()
        fd = os.open(path, os.O_RDONLY)
        try:
            if tensor.data_offset + tensor.nbytes > os.fstat(fd).st_size:
                raise GGUFFormatError(f"{path}: {ENGRAM_TABLE} payload is truncated")
        except BaseException:
            os.close(fd)
            raise
        self._fd: int | None = fd

    def read_rows(self, ids: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
        ids = np.asarray(ids)
        if ids.dtype.kind not in "iu":
            raise TypeError("Engram row IDs must be integers")
        if ids.ndim != 2 or ids.shape[1] != self.layout.columns:
            raise ValueError(f"expected Engram IDs shaped [tokens, {self.layout.columns}]")
        if np.any(ids < 0) or np.any(ids >= self.layout.row_count):
            raise IndexError(f"Engram row out of bounds for {self.layout.row_count} rows")
        if valid is None:
            valid = np.ones(len(ids), dtype=bool)
        else:
            valid = np.asarray(valid)
            if valid.dtype != np.bool_ or valid.shape != (len(ids),):
                raise ValueError("Engram validity must be a boolean mask of shape [tokens]")
        unique, inverse = np.unique(ids[valid], return_inverse=True)
        encoded = np.empty((len(unique), self.row_bytes), dtype=np.uint8)
        with self._lock:
            if self._fd is None:
                raise RuntimeError("Engram row reader is closed")
            for i, row in enumerate(unique):
                offset = self.tensor.data_offset + int(row) * self.row_bytes
                data = os.pread(self._fd, self.row_bytes, offset)
                if len(data) != self.row_bytes:
                    raise EOFError(f"{self.path}: short read for Engram row {row} at byte {offset}")
                encoded[i] = np.frombuffer(data, dtype=np.uint8)
        output = np.zeros((*ids.shape, self.layout.width), dtype=np.float32)
        if unique.size:
            dense_dtype = {QuantType.F16: "<f2", QuantType.BF16: "<u2", QuantType.F32: "<f4"}
            dtype = dense_dtype.get(self.tensor.ggml_type)
            rows = dequantize_gguf_data(encoded if dtype is None else encoded.view(dtype), self.tensor.ggml_type)
            output[valid] = rows[inverse].reshape(-1, self.layout.columns, self.layout.width)
        return output

    def close(self) -> None:
        with self._lock:
            if self._fd is not None:
                fd, self._fd = self._fd, None
                os.close(fd)

    def __enter__(self) -> EngramRowReader:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
