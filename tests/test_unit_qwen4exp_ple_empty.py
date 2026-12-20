"""Empty PLE lookups must not call block dequantizers with zero blocks."""

from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.loading.qwen4_exp_materialize import Qwen4ExpPLEMMapTable
from tests._qwen4_exp_ple_fixtures import _iq4_nl_rows, _ple_tensor


def test_gather_results_do_not_alias_table_or_subsequent_gathers():
    raw = _iq4_nl_rows((1., 2.))
    table = Qwen4ExpPLEMMapTable(
        SimpleNamespace(tensor_data=lambda _: raw), _ple_tensor(2), semantic_rows=2,
    )
    first = table.gather_rows([1, 0, 1])
    expected = first.copy()
    first.fill(0)
    assert not np.shares_memory(raw, first)
    np.testing.assert_array_equal(table.gather_rows([1, 0, 1]), expected)
    table.close()


def test_empty_gather_preserves_shape_counters_and_closed_guard():
    values = _iq4_nl_rows((1., 2.))
    table = Qwen4ExpPLEMMapTable(
        SimpleNamespace(tensor_data=lambda _: values), _ple_tensor(2), semantic_rows=2,
    )
    table.enable_telemetry()
    output = table.gather_rows([])
    assert output.shape == (0, 160)
    assert output.dtype == np.float32
    assert table.rows_gathered == 0
    assert table.telemetry()["calls"] == 0
    table.close()
    with pytest.raises(RuntimeError):
        table.gather_rows([])


def test_gather_dedups_large_duplicate_requests_without_changing_order():
    raw = _iq4_nl_rows(tuple(float(i + 1) for i in range(8)))
    accesses = []

    class CountingRaw:
        def __getitem__(self, item):
            accesses.append(np.asarray(item).copy())
            return raw[item]

    table = Qwen4ExpPLEMMapTable(
        SimpleNamespace(tensor_data=lambda _: CountingRaw()),
        _ple_tensor(8),
        semantic_rows=8,
    )
    table.enable_telemetry()
    indices = np.asarray([3, 1, 3, 2, 1, 3, 0, 2, 3, 1, 2, 0, 3, 1, 2, 3, 1, 2], dtype=np.int64)
    values = table.gather_rows(indices)
    assert len(accesses) == 1
    assert np.unique(accesses[0]).size == 4
    assert table.rows_gathered == int(indices.size)
    snapshot = table.telemetry()
    assert snapshot["requested_rows"] == int(indices.size)
    assert snapshot["unique_rows"] == 4
    reference = np.stack([table.gather_rows([int(row)])[0] for row in indices])
    assert values.tobytes() == reference.tobytes()
    table.close()
