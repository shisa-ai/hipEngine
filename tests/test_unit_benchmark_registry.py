from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts._bench_registry import load_registry

registry = load_registry()
FRESHNESS_BEGIN = registry.FRESHNESS_BEGIN
FRESHNESS_END = registry.FRESHNESS_END
RELEASE_BEGIN = registry.RELEASE_BEGIN
RELEASE_END = registry.RELEASE_END
Measurement = registry.Measurement
StatusRow = registry.StatusRow
check_generated_blocks = registry.check_generated_blocks
classify = registry.classify
freshness_block = registry.freshness_block
latest_rows = registry.latest_rows
load_catalog = registry.load_catalog
path_matches = registry.path_matches
release_rates_block = registry.release_rates_block
replace_generated_blocks = registry.replace_generated_blocks

REPO_ROOT = Path(__file__).resolve().parents[1]


def _record(**overrides):
    raw = {
        "id": "example",
        "model": "Example",
        "quant": "GGUF Q4_K_M",
        "family": "example",
        "benchmark": "release-rates",
        "host": "gfx1151",
        "measured_at": "2026-12-20",
        "commit": "a" * 40,
        "release": "v1.0.0",
        "artifact": "benchmarks/results/example.json",
        "artifact_key": "example",
        "workload": {"prompt_tokens": 512},
        "results": {
            "prefill_tok_s": {"median": 1000.0},
            "decode_tok_s": {"median": 50.0},
        },
        "refresh_paths": ["hipengine/generation/example*.py"],
        "review_paths": ["hipengine/core/**"],
    }
    raw.update(overrides)
    return Measurement.from_dict(raw)


def test_path_matches_double_star_and_single_star():
    assert path_matches("hipengine/generation/example_gguf.py", ["hipengine/generation/example*.py"])
    assert path_matches("hipengine/core/runtime.py", ["hipengine/core/**"])
    assert not path_matches("hipengine/corex/runtime.py", ["hipengine/core/**"])
    assert not path_matches("hipengine/generation/other.py", ["hipengine/generation/example*.py"])


def test_classify_measured_unchanged_review_refresh_and_dirty():
    record = _record()
    catalog = load_catalog(REPO_ROOT)
    measured = classify(
        record,
        target_commit="a" * 40,
        changed=(),
        catalog=catalog,
    )
    assert measured.status == "MEASURED"

    unchanged = classify(
        record,
        target_commit="b" * 40,
        changed=("docs/README.md",),
        catalog=catalog,
    )
    assert unchanged.status == "UNCHANGED"

    review = classify(
        record,
        target_commit="b" * 40,
        changed=("hipengine/core/runtime.py",),
        catalog=catalog,
    )
    assert review.status == "REVIEW"
    assert review.review_paths == ("hipengine/core/runtime.py",)

    refresh = classify(
        record,
        target_commit="b" * 40,
        changed=("hipengine/generation/example_gguf.py",),
        catalog=catalog,
    )
    assert refresh.status == "REFRESH"
    assert refresh.refresh_paths == ("hipengine/generation/example_gguf.py",)

    dirty = classify(
        record,
        target_commit="a" * 40,
        changed=(),
        dirty=("hipengine/generation/example_gguf.py",),
        catalog=catalog,
    )
    assert dirty.status == "REFRESH"
    assert dirty.dirty_refresh_paths == ("hipengine/generation/example_gguf.py",)


def test_classify_unknown_commit_and_historical():
    record = _record()
    unknown = classify(
        record,
        target_commit="b" * 40,
        changed=(),
        measured_commit_known=False,
    )
    assert unknown.status == "UNKNOWN"
    historical = classify(
        _record(historical=True),
        target_commit="b" * 40,
        changed=("hipengine/generation/example_gguf.py",),
    )
    assert historical.status == "HISTORICAL"


def test_latest_rows_keeps_newest_per_scope():
    older = StatusRow(
        _record(id="old", measured_at="2026-12-20", artifact="benchmarks/results/old.json"),
        classify(_record(), target_commit="a" * 40, changed=()),
    )
    newer = StatusRow(
        _record(id="new", measured_at="2026-12-21", artifact="benchmarks/results/new.json"),
        classify(_record(), target_commit="a" * 40, changed=()),
    )
    other_host = StatusRow(
        _record(id="other", host="gfx1100"),
        classify(_record(), target_commit="a" * 40, changed=()),
    )
    rows = latest_rows([older, newer, other_host])
    assert {row.measurement.id for row in rows} == {"new", "other"}


def test_generated_tables_render_and_check(tmp_path):
    record = _record()
    row = StatusRow(record, classify(record, target_commit="a" * 40, changed=()))
    fresh = freshness_block([row], target="a" * 40)
    rates = release_rates_block([row])
    text = (
        "# Benchmarks\n\n"
        f"{FRESHNESS_BEGIN}\nold\n{FRESHNESS_END}\n\n"
        f"{RELEASE_BEGIN}\nold\n{RELEASE_END}\n"
    )
    path = tmp_path / "README.md"
    path.write_text(text, encoding="utf-8")
    updated = replace_generated_blocks(
        text,
        {"FRESHNESS": fresh, "RELEASE_RATES": rates},
        path=path,
    )
    assert "old" not in updated
    assert "| Example | GGUF Q4_K_M | gfx1151 | release-rates | 2026-12-20 | v1.0.0 |" in updated
    assert "| gfx1151 | Example | GGUF Q4_K_M | release-rates | 1,000.0 | 50.0 |" in updated
    assert "results/example.json" in updated
    path.write_text(updated, encoding="utf-8")
    check_generated_blocks(
        updated,
        {"FRESHNESS": fresh, "RELEASE_RATES": rates},
        path=path,
    )
    with pytest.raises(ValueError, match="stale"):
        check_generated_blocks(
            updated.replace("1,000.0", "9,999.0"),
            {"FRESHNESS": fresh, "RELEASE_RATES": rates},
            path=path,
        )


def test_registry_records_are_valid_and_have_repo_artifacts():
    directory = REPO_ROOT / "benchmarks" / "registry" / "measurements"
    paths = sorted(directory.glob("*.json"))
    assert paths, "expected imported measurement records"
    for path in paths:
        raw = json.loads(path.read_text(encoding="utf-8"))
        record = Measurement.from_dict(raw, path)
        assert (REPO_ROOT / record.artifact).is_file(), record.artifact
        assert record.refresh_paths or record.family == "other"


def test_changed_paths_uses_persistent_lookup_cache(tmp_path):
    cache = {"version": 1, "commits": {"a": {"exists": True}}, "diffs": {"a..b": ["hipengine/example.py"]}}
    assert registry.changed_paths(tmp_path, "a", "b", cache) == ("hipengine/example.py",)


def test_scope_preserves_workload_and_runtime_and_excludes_history():
    records = [_record(), _record(id='long', workload={'prompt_tokens': 4096}),
               _record(id='other', runtime='other'), _record(id='past', historical=True)]
    rows = [StatusRow(r, classify(r, target_commit=r.commit, changed=())) for r in records]
    assert {r.measurement.id for r in latest_rows(rows)} == {'example', 'long', 'other'}


def test_no_persistent_commit_availability(tmp_path, monkeypatch):
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path))
    registry._save_cache({'version': 1, 'commits': {'abc': {'exists': False}}, 'diffs': {}})
    assert not registry._load_cache().get('commits')


def test_family_paths_do_not_force_unrelated_reruns():
    records = registry.load_measurements(REPO_ROOT)
    row = next(r for r in records if r.family == 'qwen35' and r.host == 'gfx1151' and not r.historical)
    path = 'hipengine/kernels/hip_gfx1100/linear_attn/qwen4_exp_gdn.hip'
    assert classify(row, target_commit='b'*40, changed=[path]).status == 'UNCHANGED'
    assert classify(row, target_commit='b'*40, changed=['hipengine/kernels/hip_gfx1100/qwen35.hip']).status == 'REVIEW'


def test_cli_defaults_to_summary_and_has_quant_detail():
    def run(*args):
        return subprocess.check_output([sys.executable, 'scripts/bench_status.py', *args], cwd=REPO_ROOT, text=True)
    assert len(run().splitlines()) < 10
    assert 'Q4_K_M' in run('--model', '0.8B')


def test_snapshot_ignores_worktree_and_tied_records_survive(monkeypatch):
    records = [_record(id=name, commit='1f38818ce') for name in ('a', 'b')]
    monkeypatch.setattr(registry, 'dirty_paths', lambda root: ('hipengine/core/test.py',))
    head = registry.resolve_commit(REPO_ROOT, 'HEAD')
    records = [registry.replace(r, commit=head) for r in records]
    _, snapshot = registry.evaluate(records, root=REPO_ROOT, include_dirty=False)
    _, live = registry.evaluate(records, root=REPO_ROOT)
    assert [r.result.status for r in latest_rows(snapshot)] == ['MEASURED', 'MEASURED']
    assert all(r.result.status == 'REVIEW' for r in live)


def test_snapshot_is_independent_of_local_side_branches(tmp_path, monkeypatch):
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path / 'cache'))
    root = tmp_path / 'repo'
    root.mkdir()

    def git(*args):
        return subprocess.check_output(
            ['git', '-c', 'user.name=Test', '-c', 'user.email=test@example.org', *args],
            cwd=root, text=True,
        ).strip()

    git('init', '-q')
    tree = git('write-tree')
    base = git('commit-tree', tree, '-m', 'base')
    target = git('commit-tree', tree, '-p', base, '-m', 'snapshot')
    git('update-ref', 'HEAD', target)
    side = git('commit-tree', tree, '-p', base, '-m', 'local measurement')
    git('update-ref', 'refs/heads/local-measurement', side)
    records = [_record(commit=commit) for commit in (base, target, side, 'f' * 40)]
    catalog = load_catalog(REPO_ROOT)
    _, live = registry.evaluate(records, root=root, catalog=catalog)
    _, snapshot = registry.evaluate(records, root=root, catalog=catalog, include_dirty=False)
    assert [row.result.status for row in live] == ['UNCHANGED', 'MEASURED', 'UNCHANGED', 'UNKNOWN']
    assert [row.result.status for row in snapshot] == ['UNCHANGED', 'MEASURED', 'UNKNOWN', 'UNKNOWN']


def test_bench_tables_check_committed_readme():
    result = subprocess.run(
        [sys.executable, "scripts/bench_tables.py", "--check"],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_nemochonk_checkpoints_get_their_own_labels():
    flash = "/models/gguf/TernaryNet-T-NemoChonk-Flash-422B"
    assert registry._infer_model_name(flash, "nemo-flash") == "NemoChonk Flash 422B-A24B"
    assert registry._infer_quant(flash, "nemo-flash") == "GGUF ternary (2.0 bpw)"
    assert registry._infer_quant("/m/NemoChonk-Nano-95B-A7B-Preview", "nemo") == "W8 + MXFP4"
    assert registry._infer_quant("/m/Qwen4-35B-A3B-GGUF/UD-IQ3_XXS", "q4") == "GGUF UD-IQ3_XXS"
    assert registry._infer_model_name("/models/NemoChonk-Nano-95B-A7B-Preview", "nemo") == "NemoChonk Nano 95B-A7B"
    paths = {
        family: registry.dependency_paths(registry.load_catalog(REPO_ROOT), "release-rates", family, "gfx1151")[0]
        for family in ("nemochonk", "nemochonk_ternary")
    }
    assert registry._infer_family("NemoChonk Flash 422B-A24B", "GGUF ternary (2.0 bpw)") == "nemochonk_ternary"
    assert registry._infer_family("NemoChonk Nano 95B-A7B", "W8 + MXFP4") == "nemochonk"
    assert set(paths["nemochonk_ternary"]) - set(paths["nemochonk"]) == {"hipengine/kernels/hip_gfx1151/ternary_g128*"}
