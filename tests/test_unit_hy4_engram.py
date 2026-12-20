from __future__ import annotations

import os
import struct
from pathlib import Path

import numpy as np
import pytest

from hipengine.loading.gguf import GGUFFormatError, scan_gguf
from hipengine.loading.hy4_engram import EngramLayout, EngramRowReader, engram_prefetch_tasks


PREFIX = "hy_v4_flash."


def metadata(**updates):
    values = {
        "block_count": 6,
        "vocab_size": 5,
        "ple.layers": [1, 4],
        "ple.ngram_size": 3,
        "ple.heads_per_ngram": 2,
        "embedding_length_per_layer_input": 32,
        "engram.pad_token_id": 0,
        "engram.token_map": [3, 4, 4, -1, 8],
        "ple.layer_multipliers": [2**64 - 1, 19, 97, 101, 23, 43],
        "ple.head_vocab_sizes": [2, 3, 2, 3] * 2,
        "ple.head_offsets": [0, 2, 5, 7, 10, 12, 15, 17],
    }
    values.update(updates)
    return {"general.architecture": "hy_v4_flash", **{PREFIX + k: v for k, v in values.items()}}


def test_engram_hash_uses_ordered_history_unsigned_wrap_and_distinct_module_buckets():
    cfg = EngramLayout.from_metadata(metadata())
    tokens = [1, 2, 4, 3, 1]
    layer1 = [[1, 4, 5, 8], [0, 4, 6, 9], [0, 2, 5, 9], [1, 4, 6, 9], [1, 4, 6, 8]]
    layer4 = [[11, 12, 15, 17], [10, 12, 16, 19], [10, 14, 15, 17], [11, 14, 16, 17], [11, 12, 16, 19]]
    for layer, expected in [(1, layer1), (4, layer4)]:
        ids, valid = cfg.hash_rows(layer, tokens)
        np.testing.assert_array_equal(ids, expected)
        np.testing.assert_array_equal(valid, [True, True, True, False, True])
        # The caller keeps only the n-gram history needed across chunks.
        chunk_ids, chunk_valid = cfg.hash_rows(layer, tokens[3:], history=tokens[1:3])
        np.testing.assert_array_equal(chunk_ids, ids[3:])
        np.testing.assert_array_equal(chunk_valid, valid[3:])
        assert ids.dtype == np.int32
    with pytest.raises(ValueError, match="layer 2"):
        cfg.hash_rows(2, [1])
    with pytest.raises(ValueError, match="history"):
        cfg.hash_rows(1, [1], history=[1, 2, 4])
    with pytest.raises(TypeError, match="integer"):
        cfg.hash_rows(1, [1.5])


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("ple.layers", [4, 1]), ("ple.layers", [1, 6]),
        ("ple.head_offsets", [0, 2, 5, 7, 10, 12, 15, 16]),
        ("ple.head_vocab_sizes", [1, 3, 2, 3] * 2),
        ("ple.layer_multipliers", [2**64, 19, 97, 101, 23, 43]),
        ("engram.pad_token_id", 3), ("engram.token_map", [3, 4, 4, -2, 8]),
        ("engram.token_map", [3, 4]),
    ],
)
def test_engram_rejects_inconsistent_metadata(key, value):
    with pytest.raises(GGUFFormatError, match=key):
        EngramLayout.from_metadata(metadata(**{key: value}))


def _gguf_row_fixture(path: Path, *, rows: int = 20) -> Path:
    # Write an actual aligned GGUF tensor with row-distinct half scales and
    # different low/high nibbles. No model weights or writer dependency.
    name = b"per_layer_token_embd.weight"
    header = struct.pack("<4sIQQQ", b"GGUF", 3, 1, 0, len(name)) + name
    header += struct.pack("<IQQIQ", 2, 32, rows, 20, 32)  # IQ4_NL, nonzero relative offset
    payload = b"".join(struct.pack("<e16B", row + 1, *([0xF0] * 16)) for row in range(rows))
    path.write_bytes(header + bytes((-len(header)) % 32 + 32) + payload)
    return path


def test_engram_pread_reads_only_distinct_valid_rows_and_keeps_order(tmp_path, monkeypatch):
    info = scan_gguf(_gguf_row_fixture(tmp_path / "table.gguf"))
    base = info.tensors[0].data_offset
    real_pread = os.pread
    reads = []

    def record(fd, length, offset):
        reads.append((length, offset))
        return real_pread(fd, length, offset)

    monkeypatch.setattr(os, "pread", record)
    cfg = EngramLayout.from_metadata(metadata())
    with EngramRowReader(info.path, info.tensors[0], cfg) as table:
        ids = np.array([[19, 1, 19, 7], [8, 0, 3, 15]], dtype=np.int32)
        values = table.read_rows(ids, np.array([True, False]))
        np.testing.assert_array_equal(values[0, :, 0], [-2540, -254, -2540, -1016])
        np.testing.assert_array_equal(values[0, :, 31], [2260, 226, 2260, 904])
        assert not values[1].any()
        assert values.dtype == np.float32
        assert sorted(reads) == [(18, base + i * 18) for i in [1, 7, 19]]
        with pytest.raises(IndexError, match="out of bounds"):
            table.read_rows(np.array([[20, 0, 1, 2]]))
        with pytest.raises(TypeError, match="integer"):
            table.read_rows(ids.astype(float))
        assert len(reads) == 3
        empty = table.read_rows(np.empty((0, 4), dtype=np.int32))
        assert empty.shape == (0, 4, 32)
    with pytest.raises(RuntimeError, match="closed"):
        table.read_rows(ids)


def test_engram_truncated_tensor_raises_without_zero_fill(tmp_path):
    info = scan_gguf(_gguf_row_fixture(tmp_path / "table.gguf"))
    cfg = EngramLayout.from_metadata(metadata())
    with EngramRowReader(info.path, info.tensors[0], cfg) as table:
        os.truncate(info.path, info.tensors[0].data_offset + 19 * 18 + 10)
        with pytest.raises(EOFError, match="row 19"):
            table.read_rows(np.array([[19, 2, 3, 4]]))
    with pytest.raises(GGUFFormatError, match="truncated"):
        EngramRowReader(info.path, info.tensors[0], cfg)


def test_engram_rejects_wrong_table_geometry_before_open(tmp_path):
    info = scan_gguf(_gguf_row_fixture(tmp_path / "table.gguf", rows=19))
    cfg = EngramLayout.from_metadata(metadata())
    with pytest.raises(GGUFFormatError, match="shape"):
        EngramRowReader(info.path, info.tensors[0], cfg)


def test_engram_prefetch_tasks_are_layer_ordered_and_skip_empty_layers(tmp_path):
    info = scan_gguf(_gguf_row_fixture(tmp_path / "table.gguf"))
    cfg = EngramLayout.from_metadata(metadata())
    with EngramRowReader(info.path, info.tensors[0], cfg) as table:
        tasks = engram_prefetch_tasks(cfg, table, cfg.layers, [1, 2, 4])
        assert [layer for layer, _ in tasks] == [1, 4]
        valid1, rows1 = tasks[0][1]()
        valid4, rows4 = tasks[1][1]()
        ids1, expected_valid1 = cfg.hash_rows(1, [1, 2, 4])
        ids4, expected_valid4 = cfg.hash_rows(4, [1, 2, 4])
        np.testing.assert_array_equal(valid1, expected_valid1)
        np.testing.assert_array_equal(valid4, expected_valid4)
        np.testing.assert_array_equal(
            rows1, table.read_rows(ids1, expected_valid1)[expected_valid1]
        )
        np.testing.assert_array_equal(
            rows4, table.read_rows(ids4, expected_valid4)[expected_valid4]
        )
        empty = engram_prefetch_tasks(cfg, table, cfg.layers, [3, 3, 3])
        for layer, gather in empty:
            valid, rows = gather()
            assert not valid.any()
            assert rows.shape == (0, cfg.columns, cfg.width)
