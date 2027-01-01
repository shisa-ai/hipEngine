"""The kernel gets to know all pages of random rows before the first one is read."""
import ctypes
import mmap
from types import SimpleNamespace as NS

import numpy as np
import pytest

from hipengine.loading import page_reads as module
from hipengine.loading import qwen4_exp_materialize as qwen4


def test_every_page_of_the_rows_is_asked_for_once(tmp_path, monkeypatch):
    page, size = mmap.PAGESIZE, 192
    path = tmp_path / "table"
    path.write_bytes(bytes(3000 * page))
    rows = np.memmap(path, dtype=f"V{size}", mode="r")
    ids = np.unique(np.concatenate(([0, len(rows) - 1], np.random.default_rng(5).integers(0, len(rows), 4000))))
    calls, real = [], module._system_call

    def record(number, *arguments):
        result = real(number, *arguments)
        if number == module._PROCESS_MADVISE:
            _, at, count, advice, _ = arguments
            spans = np.ctypeslib.as_array((ctypes.c_int64 * (2 * count)).from_address(at)).reshape(-1, 2).copy()
            calls.append((spans, advice, result))
        return result

    monkeypatch.setattr(module, "_system_call", record)
    module.read_ahead(rows.ctypes.data + ids * size, size)
    if not calls or calls[0][2] < 0:
        pytest.skip("this kernel takes no batched advice about its own process")
    spans = np.concatenate([c[0] for c in calls])
    want = {(rows.ctypes.data + int(i) * size + end) // page for i in ids for end in (0, size - 1)}
    assert len(calls) > 1 and all(len(c[0]) <= 1024 and c[1] == mmap.MADV_WILLNEED for c in calls)
    assert [c[2] for c in calls] == [len(c[0]) * page for c in calls]  # Accepted in full.
    assert spans[:, 0].tolist() == [n * page for n in sorted(want)] and (spans[:, 1] == page).all()


@pytest.mark.parametrize("mapped", (True, False))
def test_the_embedding_table_of_qwen4_reads_ahead_from_the_disk_only(tmp_path, monkeypatch, mapped):
    path, rng = tmp_path / "table", np.random.default_rng(3)
    stored = rng.integers(0, 256, (5_000, 34), dtype=np.uint8)  # A Q8_0 block per row: a half scale and 32 codes.
    stored[:, :2] = np.full(5_000, 0.5, np.float16)[:, None].view(np.uint8)
    values = stored[:, 2:].view(np.int8) * np.float32(0.5)
    path.write_bytes(stored.tobytes())
    raw = np.memmap(path, dtype=np.uint8, mode="r", shape=(5_000, 34)) if mapped else stored
    tensor = NS(name="per_layer_token_embd.weight", shape=(5_000, 32), ggml_type=8, ggml_type_name="Q8_0",
                byte_shape=(5_000, 34), nbytes=stored.nbytes, data_offset=0)
    table = qwen4.Qwen4ExpPLEMMapTable(NS(tensor_data=lambda name: raw), tensor, semantic_rows=5_000)
    asked = []
    monkeypatch.setattr(qwen4, "read_ahead", lambda addresses, size: asked.append((addresses - raw.ctypes.data, size)))
    for rows in ([4_999, 7, 7], list(range(0, 4_000, 100)) * 2):
        np.testing.assert_array_equal(table.gather_rows(rows), values[rows])
        if mapped:
            addresses, size = asked.pop()
            assert size == 34 and addresses.tolist() == [row * 34 for row in rows]
    assert not asked
