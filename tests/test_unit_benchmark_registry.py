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


def test_bench_tables_check_committed_readme():
    result = subprocess.run(
        [sys.executable, "scripts/bench_tables.py", "--check"],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
