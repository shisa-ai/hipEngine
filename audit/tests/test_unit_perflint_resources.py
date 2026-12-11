"""Compiled observations use real ELF bytes; missing resource fields stay unknown."""
import copy

import pytest

from tests.test_unit_pm4_inspection import _elf_with_sections, _note, _pack_msgpack
from audit.hipaudit.perflint.resources import inspect_binary, resource_delta, parse_isa, bind_route


def image(tmp_path, name="kernel.hsaco", *, arch="gfx1151", resources=None):
    kernel = {".name": "test_kernel", ".symbol": "test_kernel.kd", ".wavefront_size": 32,
              ".vgpr_count": 24, ".sgpr_count": 8, ".group_segment_fixed_size": 0,
              ".private_segment_fixed_size": 0}
    if resources is not None:
        kernel.update(resources)
    root = {"amdhsa.target": "amdgcn-amd-amdhsa--" + arch, "amdhsa.version": [1, 2],
            "amdhsa.kernels": [kernel]}
    p = tmp_path / name
    p.write_bytes(_elf_with_sections([(".note", 7, _note(_pack_msgpack(root)))]))
    return p


def test_metadata_and_arch_specific_estimate(tmp_path):
    p = image(tmp_path)
    r = inspect_binary(p, "gfx1151")
    k = r["kernels"][0]
    assert r["status"] == "observed"
    assert len(r["code_object_sha256"]) == 64
    assert k["vgpr_count"] == 24
    assert k["register_limit"]["occupancy_kind"] == "wave32_register_only_upper_bound"
    assert k["measured_occupancy"] is None
    assert k["isa"] is None
    with pytest.raises(ValueError, match="architecture"):
        inspect_binary(p, "gfx1100")


def test_missing_metadata_and_unknown_arch_are_not_zero(tmp_path):
    p = image(tmp_path, arch="gfx1200", resources={".vgpr_count": None, ".private_segment_fixed_size": None})
    k = inspect_binary(p, "gfx1200")["kernels"][0]
    assert k["vgpr_count"] is None
    assert k["private_segment_fixed_size"] is None
    assert k["register_limit"] is None
    p.write_bytes(b"broken")
    with pytest.raises(ValueError):
        inspect_binary(p, "gfx1200")


def test_resource_bad_repaired_and_legitimate_control(tmp_path):
    base = inspect_binary(image(tmp_path), "gfx1151")
    bad = inspect_binary(image(tmp_path, "bad.hsaco", resources={".private_segment_fixed_size": 64}), "gfx1151")
    report = resource_delta(base, bad)
    assert report["findings"][0]["rule_id"] == "PERF013"
    assert "not proof" in report["findings"][0]["message"]
    assert not resource_delta(bad, base)["findings"]
    assert not resource_delta(base, base)["findings"]
    wave64 = inspect_binary(image(tmp_path, "wave64.hsaco", resources={".wavefront_size": 64}), "gfx1151")
    assert wave64["kernels"][0]["register_limit"] is None
    assert not resource_delta(base, wave64)["comparable"]
    other = copy.deepcopy(base); other["arch"] = "gfx1100"
    assert not resource_delta(base, other)["comparable"]


def test_isa_categories_are_static_counts_not_dynamic_cost():
    text = """0000000000000100 <test_kernel>:
\ts_load_b128 s[0:3], s[0:1], 0 // 000000000100: 00000000
\tglobal_load_b128 v[0:3], v[0:1], off // 000000000108: 00000000
\tv_wmma_f32_16x16x16_f16 v[0:7], v[0:7], v[8:15], v[0:7] // 000000000110: 00000000
\ts_waitcnt vmcnt(0) // 000000000118: 00000000
\ts_barrier // 00000000011c: 00000000
\ts_endpgm // 000000000120: 00000000
"""
    r = parse_isa(text)["test_kernel"]
    assert r["instruction_count"] == 6
    assert r["wmma"] == 1 and r["vector_load"] == 1 and r["scalar_load"] == 1
    assert r["barrier"] == 1 and r["wait"] == 1


def test_route_binding_rejects_stale_or_different_capture(tmp_path):
    report = inspect_binary(image(tmp_path), "gfx1151")
    capture = {"kind": "perflint_owner_capture", "run_id": "capture", "builds": [
        {"target_arch": "gfx1151", "output_sha256": {"kernel.hsaco": report["input_sha256"]}}]}
    run = {"run_id": "capture:decode", "builds": capture["builds"], "scenario": {"phase": "decode", "route_observed": True, "route": "native"},
           "trace": {"kernels": [{"name": "test_kernel", "dispatches": 2}]}, "correctness": {"status": "unknown"}}
    bound = bind_route(report, capture, run)
    assert bound["kernels"][0]["observed_dispatches"] == 2
    assert bound["route_evidence"]["correctness"]["status"] == "unknown"
    run["run_id"] = "other:decode"
    with pytest.raises(ValueError, match="identities"):
        bind_route(report, capture, run)
    run["run_id"] = "capture:decode"
    report["input_sha256"] = "stale"
    with pytest.raises(ValueError, match="binary hash"):
        bind_route(report, capture, run)


def test_retained_real_compiler_notes_replay_without_rocm(tmp_path):
    import json
    from pathlib import Path
    fixture = json.loads((Path(__file__).parents[1] / "fixtures/perflint/resources-gfx1151-20261129.json").read_text())
    reports = {}
    for arm, notes in fixture["notes"].items():
        p = tmp_path / (arm + ".hsaco")
        p.write_bytes(_elf_with_sections([(".note", 7, b"".join(_note(bytes.fromhex(n)) for n in notes))]))
        reports[arm] = inspect_binary(p, "gfx1151")
        actual = reports[arm]["kernels"][0]
        retained = fixture["comparison"]["base" if arm == "parent" else "candidate"]["kernels"][0]
        for key in ("vgpr_count", "sgpr_count", "wavefront_size", "private_segment_fixed_size"):
            assert actual[key] == retained[key]
    assert resource_delta(reports["parent"], reports["candidate"])["findings"]


def test_failed_disassembler_is_explicit_partial(tmp_path):
    tool = tmp_path / "failed-tool"
    tool.write_text("#!/bin/sh\necho unsupported >&2\nexit 1\n"); tool.chmod(0o755)
    result = inspect_binary(image(tmp_path), "gfx1151", objdump=tool)
    assert result["status"] == "partial"
    assert result["kernels"][0]["isa"] is None
    assert "unsupported" in result["unavailable"][0]
