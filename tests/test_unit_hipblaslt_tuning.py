from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from hipengine.core.hipblaslt_tuning import (
    TUNING_SCHEMA_VERSION,
    TUNING_TABLE_PATH,
    clear_table_cache,
    load_tuning_table,
    lookup_tuned_algorithm,
)


class _Owner:
    def __init__(self, identity):
        self._identity = identity

    def tuning_identity(self):
        return self._identity


class _Algo:
    def __init__(self, data: bytes, workspace_size: int = 0):
        self.algo = SimpleNamespace(data=data)
        self.workspace_size = workspace_size


class _Problem:
    def __init__(self, algos, *, identity=("gfx1151", 40, 100500), workspace_nbytes=0):
        self.owner = _Owner(identity)
        self.rows = 121
        self.in_features = 1536
        self.out_features = 8960
        self.ab_type = 2
        self.cd_type = 0
        self.workspace_nbytes = workspace_nbytes
        self.weight_layout = "tn"
        self._algos = algos
        self.maximum = None

    def algorithms(self, maximum: int):
        self.maximum = maximum
        return self._algos


def _write_table(path: Path, *, arch="gfx1151", cu=40, version=100500, entries=None):
    if entries is None:
        entries = [
            {
                "rows": 121,
                "in_features": 1536,
                "out_features": 8960,
                "ab_type": 2,
                "cd_type": 0,
                "workspace_nbytes": 0,
                "workspace_size": 0,
                "weight_layout": "tn",
                "algo_data": "aa" * 16,
            }
        ]
    path.write_text(
        json.dumps(
            {
                "schema": TUNING_SCHEMA_VERSION,
                "targets": [
                    {
                        "arch": arch,
                        "compute_units": cu,
                        "hipblaslt_version": version,
                        "entries": entries,
                    }
                ],
            }
        )
    )


def test_lookup_matches_exact_target_shape_dtype_and_workspace(tmp_path) -> None:
    table = tmp_path / "table.json"
    _write_table(table)
    clear_table_cache()
    matching = _Algo(b"\xaa" * 16, 0)
    other = _Algo(b"\xbb" * 16, 0)
    problem = _Problem([other, matching])
    assert lookup_tuned_algorithm(problem, table_path=table, maximum=32) is matching
    assert problem.maximum == 32


def test_lookup_rejects_target_mismatch_and_falls_back(tmp_path) -> None:
    table = tmp_path / "table.json"
    _write_table(table, arch="gfx1100")
    clear_table_cache()
    problem = _Problem([_Algo(b"\xaa" * 16)])
    assert lookup_tuned_algorithm(problem, table_path=table) is None


def test_lookup_rejects_shape_dtype_workspace_and_algo_data_mismatch(tmp_path) -> None:
    table = tmp_path / "table.json"
    _write_table(table)
    clear_table_cache()
    problem = _Problem([_Algo(b"\xaa" * 16)])
    problem.out_features = 8961
    assert lookup_tuned_algorithm(problem, table_path=table) is None
    problem.out_features = 8960
    problem.cd_type = 2
    assert lookup_tuned_algorithm(problem, table_path=table) is None
    problem.cd_type = 0
    problem.workspace_nbytes = 0
    # A table row that needs more workspace than the caller allows is rejected.
    entries = [
        {
            "rows": 121,
            "in_features": 1536,
            "out_features": 8960,
            "ab_type": 2,
            "cd_type": 0,
            "workspace_nbytes": 0,
            "workspace_size": 16,
            "weight_layout": "tn",
            "algo_data": "aa" * 16,
        }
    ]
    _write_table(table, entries=entries)
    clear_table_cache()
    assert lookup_tuned_algorithm(problem, table_path=table) is None
    # The library must return the same algorithm data, not just a same-length
    # or same-index candidate.
    _write_table(table)
    clear_table_cache()
    assert lookup_tuned_algorithm(_Problem([_Algo(b"\xbb" * 16)]), table_path=table) is None


def test_lookup_distinguishes_tn_and_nn_weight_layout(tmp_path) -> None:
    table = tmp_path / "table.json"
    _write_table(table)
    clear_table_cache()
    problem = _Problem([_Algo(b"\xaa" * 16)])
    assert lookup_tuned_algorithm(problem, table_path=table) is not None
    problem.weight_layout = "nn"
    assert lookup_tuned_algorithm(problem, table_path=table) is None
    entries = [
        {
            "rows": 121,
            "in_features": 1536,
            "out_features": 8960,
            "ab_type": 2,
            "cd_type": 0,
            "workspace_nbytes": 0,
            "workspace_size": 0,
            "weight_layout": "nn",
            "algo_data": "aa" * 16,
        }
    ]
    _write_table(table, entries=entries)
    clear_table_cache()
    assert lookup_tuned_algorithm(problem, table_path=table) is not None
    problem.weight_layout = "tn"
    assert lookup_tuned_algorithm(problem, table_path=table) is None


def test_malformed_or_missing_table_fails_closed(tmp_path) -> None:
    table = tmp_path / "table.json"
    table.write_text("{not json")
    clear_table_cache()
    assert load_tuning_table(table) == {}
    assert lookup_tuned_algorithm(_Problem([_Algo(b"\xaa" * 16)]), table_path=table) is None
    table.write_text(json.dumps({"schema": 999, "targets": []}))
    clear_table_cache()
    assert load_tuning_table(table) == {}
    table.write_text(
        json.dumps(
            {
                "schema": TUNING_SCHEMA_VERSION,
                "targets": [
                    {
                        "arch": "gfx1151",
                        "compute_units": 40,
                        "hipblaslt_version": 100500,
                        "entries": [
                            {
                                "rows": 121,
                                "in_features": 1536,
                                "out_features": 8960,
                                "ab_type": 2,
                                "cd_type": 0,
                                "workspace_size": 0,
                                "algo_data": "not-hex",
                            }
                        ],
                    }
                ],
            }
        )
    )
    clear_table_cache()
    assert load_tuning_table(table) == {}


def test_shipped_table_has_valid_target_and_entries() -> None:
    clear_table_cache()
    table = load_tuning_table(TUNING_TABLE_PATH)
    assert table, "shipped hipBLASLt tuning table should contain at least one target"
    for (arch, compute_units, version), entries in table.items():
        assert arch.startswith("gfx")
        assert compute_units > 0
        assert version > 0
        assert entries
        for key, entry in entries.items():
            weight_layout, rows, in_features, out_features, ab_type, cd_type, workspace_nbytes = key
            assert weight_layout in ("tn", "nn")
            assert min(rows, in_features, out_features) > 0
            assert ab_type >= 0 and cd_type >= 0 and workspace_nbytes >= 0
            assert len(entry["algo_data"]) == 16
            assert entry["workspace_size"] >= 0
