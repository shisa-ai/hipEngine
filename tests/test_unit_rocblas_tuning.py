from __future__ import annotations

import ctypes
import json

import pytest

from hipengine.core import rocblas_tuning
from hipengine.core.rocblas import (
    ROCBLAS_DATATYPE_F16_R,
    ROCBLAS_DATATYPE_F32_R,
    ROCBLAS_GEMM_ALGO_SOLUTION_INDEX,
    ROCBLAS_GEMM_ALGO_STANDARD,
    Rocblas,
)
from hipengine.core.rocblas_tuning import (
    ROWMAJOR_NT_OP,
    TUNING_SCHEMA_VERSION,
    TUNING_TABLE_PATH,
    clear_table_cache,
    load_tuning_table,
    lookup_tuned_solution,
)


class _Call:
    def __init__(self) -> None:
        self.args = None
        self.calls = 0

    def __call__(self, *args):
        self.args = args
        self.calls += 1
        return 0


class _VersionSize:
    def __call__(self, size_ptr):
        size_ptr._obj.value = len(b"5.2.0.test\0")
        return 0


class _VersionString:
    def __call__(self, buffer, _size):
        ctypes.memmove(buffer, b"5.2.0.test\0", len(b"5.2.0.test\0"))
        return 0


class _Library:
    def __init__(self) -> None:
        self.rocblas_get_version_string_size = _VersionSize()
        self.rocblas_get_version_string = _VersionString()
        self.rocblas_set_stream = _Call()
        self.rocblas_gemm_ex = _Call()


class _Solutions:
    def __init__(self, values):
        self.values = list(values)
        self.calls = 0
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        self.calls += 1
        count_ptr = args[-1]
        count_ptr._obj.value = len(self.values)
        sols_ptr = args[-2]
        if sols_ptr is not None:
            target = ctypes.cast(sols_ptr, ctypes.POINTER(ctypes.c_int))
            for index, value in enumerate(self.values):
                target[index] = value
        return 0


def _entry(
    *,
    rows=128,
    in_features=1280,
    out_features=3840,
    compute_datatype=ROCBLAS_DATATYPE_F32_R,
    output_datatype=ROCBLAS_DATATYPE_F16_R,
    solution_index=-1162086226,
    op=ROWMAJOR_NT_OP,
):
    return {
        "op": op,
        "rows": rows,
        "in_features": in_features,
        "out_features": out_features,
        "compute_datatype": compute_datatype,
        "output_datatype": output_datatype,
        "solution_index": solution_index,
    }


def _write_table(
    path,
    *,
    arch="gfx1151",
    compute_units=40,
    version="5.8.0.test",
    entries=None,
):
    if entries is None:
        entries = [_entry()]
    path.write_text(
        json.dumps(
            {
                "schema": TUNING_SCHEMA_VERSION,
                "targets": [
                    {
                        "arch": arch,
                        "compute_units": compute_units,
                        "rocblas_version": version,
                        "entries": entries,
                    }
                ],
            }
        )
    )


class _Blas:
    def __init__(self, identity=("gfx1151", 40, "5.8.0.test"), solutions=(-1162086226,)):
        self._identity = identity
        self._solutions = list(solutions)
        self.enumerated = 0

    def tuning_identity(self):
        return self._identity

    def gemm_ex_rowmajor_nt_fp16_solutions(self, **kwargs):
        self.enumerated += 1
        return list(self._solutions)


def test_lookup_matches_exact_identity_shape_and_dtypes(tmp_path) -> None:
    table = tmp_path / "table.json"
    _write_table(table)
    clear_table_cache()
    blas = _Blas()
    assert (
        lookup_tuned_solution(
            blas,
            rows=128,
            in_features=1280,
            out_features=3840,
            compute_datatype=ROCBLAS_DATATYPE_F32_R,
            output_datatype=ROCBLAS_DATATYPE_F16_R,
            table_path=table,
        )
        == -1162086226
    )
    assert blas.enumerated == 1


def test_lookup_rejects_target_shape_dtype_and_unenumerated_solution(tmp_path) -> None:
    table = tmp_path / "table.json"
    _write_table(table)
    clear_table_cache()
    kwargs = dict(
        rows=128,
        in_features=1280,
        out_features=3840,
        compute_datatype=ROCBLAS_DATATYPE_F32_R,
        output_datatype=ROCBLAS_DATATYPE_F16_R,
        table_path=table,
    )
    assert lookup_tuned_solution(_Blas(identity=("gfx1100", 40, "5.8.0.test")), **kwargs) is None
    assert lookup_tuned_solution(_Blas(identity=("gfx1151", 40, "5.6.0.test")), **kwargs) is None
    assert lookup_tuned_solution(_Blas(identity=("gfx1151", 96, "5.8.0.test")), **kwargs) is None
    assert lookup_tuned_solution(_Blas(solutions=(-1,)), **kwargs) is None
    assert lookup_tuned_solution(_Blas(solutions=()), **kwargs) is None
    assert (
        lookup_tuned_solution(
            _Blas(),
            rows=129,
            in_features=1280,
            out_features=3840,
            compute_datatype=ROCBLAS_DATATYPE_F32_R,
            output_datatype=ROCBLAS_DATATYPE_F16_R,
            table_path=table,
        )
        is None
    )
    assert (
        lookup_tuned_solution(
            _Blas(),
            rows=128,
            in_features=1280,
            out_features=3840,
            compute_datatype=ROCBLAS_DATATYPE_F16_R,
            output_datatype=ROCBLAS_DATATYPE_F16_R,
            table_path=table,
        )
        is None
    )


def test_malformed_or_missing_table_fails_closed(tmp_path) -> None:
    table = tmp_path / "table.json"
    table.write_text("{not json")
    clear_table_cache()
    assert load_tuning_table(table) == {}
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
                        "rocblas_version": "5.8.0.test",
                        "entries": [_entry(solution_index=1 << 40)],
                    }
                ],
            }
        )
    )
    clear_table_cache()
    assert load_tuning_table(table) == {}
    assert (
        lookup_tuned_solution(
            _Blas(),
            rows=128,
            in_features=1280,
            out_features=3840,
            compute_datatype=ROCBLAS_DATATYPE_F32_R,
            output_datatype=ROCBLAS_DATATYPE_F16_R,
            table_path=table,
        )
        is None
    )


def test_gemm_ex_applies_table_entry_and_explicit_index_bypasses_it(tmp_path, monkeypatch) -> None:
    table = tmp_path / "table.json"
    _write_table(table, version="5.2.0.test")
    clear_table_cache()
    monkeypatch.setattr(rocblas_tuning, "TUNING_TABLE_PATH", table)
    library = _Library()
    blas = Rocblas(library=library, handle=17)
    monkeypatch.setattr(blas, "tuning_identity", lambda: ("gfx1151", 40, "5.2.0.test"))
    monkeypatch.setattr(
        blas,
        "gemm_ex_rowmajor_nt_fp16_solutions",
        lambda **kwargs: [-1162086226],
    )

    blas.gemm_ex_rowmajor_nt_fp16_compute_f32(
        101,
        202,
        303,
        rows=128,
        in_features=1280,
        out_features=3840,
    )
    args = library.rocblas_gemm_ex.args
    assert args is not None
    assert args[21].value == ROCBLAS_GEMM_ALGO_SOLUTION_INDEX
    assert args[22].value == -1162086226

    # An explicit solution index is an intentional caller override.
    blas.gemm_ex_rowmajor_nt_fp16_compute_f32(
        101,
        202,
        303,
        rows=128,
        in_features=1280,
        out_features=3840,
        solution_index=-628,
    )
    args = library.rocblas_gemm_ex.args
    assert args is not None
    assert args[22].value == -628

    # Baseline tuning calls bypass the table.
    blas._gemm_ex_rowmajor_nt_fp16(
        101,
        202,
        303,
        rows=128,
        in_features=1280,
        out_features=3840,
        output_datatype=ROCBLAS_DATATYPE_F16_R,
        compute_datatype=ROCBLAS_DATATYPE_F32_R,
        stream=0,
        use_tuned=False,
    )
    args = library.rocblas_gemm_ex.args
    assert args is not None
    assert args[21].value == ROCBLAS_GEMM_ALGO_STANDARD
    assert args[22].value == 0


def test_solution_enumeration_forwards_compute_and_output_dtypes_and_caches() -> None:
    library = _Library()
    fn = _Solutions([-1162086226, -628])
    library.rocblas_gemm_ex_get_solutions = fn
    blas = Rocblas(library=library, handle=17)
    values = blas.gemm_ex_rowmajor_nt_fp16_solutions(
        rows=128,
        in_features=1280,
        out_features=3840,
        compute_datatype=ROCBLAS_DATATYPE_F16_R,
        output_datatype=ROCBLAS_DATATYPE_F16_R,
        max_solutions=8,
    )
    assert values == [-1162086226, -628]
    # One count query and one value query; repeated calls hit the handle cache.
    assert fn.calls == 2
    assert blas.gemm_ex_rowmajor_nt_fp16_solutions(
        rows=128,
        in_features=1280,
        out_features=3840,
        compute_datatype=ROCBLAS_DATATYPE_F16_R,
        output_datatype=ROCBLAS_DATATYPE_F16_R,
        max_solutions=8,
    ) == values
    assert fn.calls == 2


def test_shipped_table_is_schema_valid_and_nonempty() -> None:
    clear_table_cache()
    table = load_tuning_table(TUNING_TABLE_PATH)
    assert table
    for identity, entries in table.items():
        arch, compute_units, version = identity
        assert arch.startswith("gfx")
        assert compute_units > 0
        assert version
        assert entries
        for key, entry in entries.items():
            op, rows, in_features, out_features, compute, output = key
            assert op == ROWMAJOR_NT_OP
            assert min(rows, in_features, out_features) > 0
            assert compute in {ROCBLAS_DATATYPE_F16_R, ROCBLAS_DATATYPE_F32_R}
            assert output in {ROCBLAS_DATATYPE_F16_R, ROCBLAS_DATATYPE_F32_R}
            assert isinstance(entry["solution_index"], int)
