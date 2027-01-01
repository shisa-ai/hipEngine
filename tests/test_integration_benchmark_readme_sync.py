from __future__ import annotations

import hashlib
import json
import re
import statistics
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

_TABLE_SEPARATOR_RE = re.compile(r"^\s*\|(?:\s*:?-{3,}:?\s*\|)+\s*$")
_LOCAL_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


def _assert_markdown_tables_are_rectangular(text: str) -> None:
    lines = text.splitlines()
    in_fence = False
    for index, line in enumerate(lines):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence or not _TABLE_SEPARATOR_RE.fullmatch(line):
            continue
        assert index > 0 and lines[index - 1].lstrip().startswith("|")
        expected_pipes = lines[index - 1].count("|")
        row = index
        while row < len(lines) and lines[row].lstrip().startswith("|"):
            assert lines[row].count("|") == expected_pipes, (
                f"malformed Markdown table at line {row + 1}: "
                f"expected {expected_pipes} pipes"
            )
            row += 1


def _strip_markdown_links(text: str) -> str:
    return re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)


def _heading_slug(heading: str) -> str:
    plain = re.sub(r"[`*_\[\]]", "", heading).strip().lower()
    plain = re.sub(r"[^\w\s-]", "", plain)
    return re.sub(r"\s+", "-", plain)


def _assert_no_duplicate_prose_sentences(text: str) -> None:
    """A fact stated twice on the product page is a defect (docs/HOWTO-README.md Rule 1).

    Tables, headings, fenced code, and HTML markers are excluded, so this only
    compares prose against prose.
    """
    body = re.sub(r"```.*?```", "", text, flags=re.S)
    body = re.sub(r"<!--.*?-->", "", body, flags=re.S)
    body = re.sub(r"^\|.*$", "", body, flags=re.M)
    body = re.sub(r"^#{1,6}.*$", "", body, flags=re.M)

    seen: dict[str, int] = {}
    for sentence in re.split(r"(?<=[.!?])\s+", body):
        normalized = re.sub(r"[^a-z0-9 ]", "", " ".join(sentence.split()).lower())
        if len(normalized.split()) < 6:
            continue
        seen[normalized] = seen.get(normalized, 0) + 1

    repeated = sorted(sentence for sentence, count in seen.items() if count > 1)
    assert not repeated, (
        "README states the same sentence more than once; say it once, in the "
        f"section that needs it (docs/HOWTO-README.md Rule 1): {repeated}"
    )


def _assert_local_markdown_links_exist(text: str, base_dir: Path) -> None:
    for target in _LOCAL_LINK_RE.findall(text):
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        local_path, _, anchor = target.partition("#")
        path = base_dir / local_path
        assert path.exists(), f"broken README link: {target}"
        if not anchor or not path.is_file():
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        anchors = {
            _heading_slug(match.group(1)) for line in lines if (match := re.match(r"^#{1,6}\s+(.+?)\s*$", line))
        } | {  # An earlier name of a section.
            match.group(1) for line in lines if (match := re.fullmatch(r'<a id="([^"]+)"></a>', line))
        }
        assert anchor in anchors, f"broken README anchor: {target}"


def _run_sync_check(
    tmp_path: Path,
    block_body: str,
    *,
    document_prefix: str = "# Benchmarks\n\n",
) -> subprocess.CompletedProcess[str]:
    source = tmp_path / "source.md"
    target = tmp_path / "target.md"
    document = (
        document_prefix
        + "<!-- BEGIN TOPLINE:README_HIGHLIGHTS -->\n"
        + f"{block_body.rstrip()}\n"
        + "<!-- END TOPLINE:README_HIGHLIGHTS -->\n"
    )
    source.write_text(document, encoding="utf-8")
    target.write_text(document, encoding="utf-8")
    repo_root = Path(__file__).resolve().parents[1]
    return subprocess.run(
        [
            sys.executable,
            "scripts/sync_benchmark_readme.py",
            "--check",
            "--source",
            str(source),
            "--target",
            str(target),
        ],
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
    )


def test_sync_accepts_compact_public_benchmark_summary(tmp_path: Path) -> None:
    result = _run_sync_check(
        tmp_path,
        "### GPU\n\n"
        "| Model | Throughput |\n"
        "| --- | ---: |\n"
        "| Example | **100 tok/s** |\n\n"
        "Compare rows only when their protocols match.",
    )
    assert result.returncode == 0, result.stderr or result.stdout


def test_sync_rejects_worklog_style_exported_prose(tmp_path: Path) -> None:
    diary = " ".join(["implementation-detail"] * 45)
    result = _run_sync_check(
        tmp_path,
        f"### GPU\n\n{diary}\n\n{diary}\n\n{diary}",
    )
    assert result.returncode == 2
    assert "public README prose budget" in result.stderr


def test_sync_rejects_oversized_exported_block(tmp_path: Path) -> None:
    rows = "\n".join(f"| model-{index} | {index} |" for index in range(160))
    result = _run_sync_check(
        tmp_path,
        "### GPU\n\n| Model | Throughput |\n| --- | ---: |\n" + rows,
    )
    assert result.returncode == 2
    assert "public README line budget" in result.stderr


def test_sync_accepts_500_line_public_readme(tmp_path: Path) -> None:
    result = _run_sync_check(
        tmp_path,
        "Brief user-visible note.",
        document_prefix="# Benchmarks\n" + "Project detail.\n" * 496,
    )
    assert result.returncode == 0, result.stderr


def test_sync_rejects_oversized_public_readme(tmp_path: Path) -> None:
    prefix = "# Benchmarks\n\n" + "\n".join(
        f"Public project detail {index}." for index in range(500)
    ) + "\n\n"
    result = _run_sync_check(
        tmp_path,
        "### GPU\n\nBrief user-visible note.",
        document_prefix=prefix,
    )
    assert result.returncode == 2
    assert "public README document budget" in result.stderr


def test_root_readme_is_compact_model_first_and_synced() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "scripts/sync_benchmark_readme.py", "--check"],
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr or result.stdout

    readme = (repo_root / "README.md").read_text(encoding="utf-8")
    assert len(readme.splitlines()) <= 500
    assert readme.index("## Supported models") < readme.index("## Performance highlights")
    assert readme.index("## Performance highlights") < readme.index("## Limits")
    models = (repo_root / "docs/MODELS.md").read_text(encoding="utf-8")
    assert "[model support reference](docs/MODELS.md)" in readme
    model_section = readme.split("## Supported models", 1)[1].split("## Performance highlights", 1)[0]
    assert [line for line in model_section.splitlines() if line.startswith("| Model |")] == [
        "| Model | Weight formats | Hardware |",
        "| Model | Task | Weight formats | Hardware |",
    ]
    _assert_markdown_tables_are_rectangular(model_section)
    for arch in ("gfx1100", "gfx1151", "sm_120a"):
        assert f"- `{arch}`:" in model_section
    assert readme.count("| KV configuration |") == 1
    for model_url in (
        "https://huggingface.co/shisa-ai/Qwen3.6-35B-A3B-PARO-packed",
        "https://huggingface.co/poolside/Laguna-S-2.1-GGUF",
        "https://huggingface.co/deepgrove/maple-preview-2bit-mlx",
    ):
        assert model_url in models
    _assert_markdown_tables_are_rectangular(models)
    _assert_local_markdown_links_exist(models, repo_root / "docs")
    assert readme.count("<!-- BEGIN TOPLINE:") == 1
    assert "<!-- BEGIN TOPLINE:README_HIGHLIGHTS -->" in readme
    assert "## Memory Usage" not in readme
    assert "## Speculative decode (DFlash / MTP)" not in readme
    assert "H8C-H8Q" not in readme
    assert "SH14-C1" not in readme
    # Retired from the product page: this detail belongs to the benchmark report,
    # and repeating it here made the performance summary unreadable.
    # See docs/HOWTO-README.md for the rules behind this list.
    for retired_phrase in (
        "AR measured",
        "In these tests,",
        "September 20: Framework Desktop",
        "one adapted transcript",
        "not a general agent-quality benchmark",
        "will not silently use PyTorch",
        "can still change before 1.0",
        "keep a conservative context limit",
    ):
        assert retired_phrase not in readme
    project = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    assert f"**Current release: v{project['project']['version']}.**" in readme
    assert "`sm_120a`: NVIDIA Blackwell" in model_section
    assert "[GGUF](docs/reference/GGUF.md) for the\nbroader model and quantization ecosystem" in readme
    for internal_phrase in ("source-pinned", "physical c8", "packet reaches"):
        assert internal_phrase not in readme
    _assert_markdown_tables_are_rectangular(readme)
    _assert_local_markdown_links_exist(readme, repo_root)
    _assert_no_duplicate_prose_sentences(readme)
    rules = repo_root / "docs/HOWTO-README.md"
    assert rules.is_file(), "the root README editing rules must exist"
    assert "docs/HOWTO-README.md" in (repo_root / "AGENTS.md").read_text(encoding="utf-8")


def _expected_public_row(artifact: dict, key: str, prefill_artifact: dict) -> str:
    quant = {'hy4': 'GGUF `Q4_K_M`', 'maple': '2-bit', 'nemo-flash': 'Ternary GGUF'}.get(key, artifact['quant'])
    expected = f"| {artifact['model']} | {quant} |"
    prefill = prefill_artifact['models'][key]
    prefill_rates = [
        4096 / row['prefill_s']
        for row in prefill['rows']
        if row['length'] == 4096 and row['visit'] >= 0
    ]
    prefill_summary = prefill['summary']['4096']['prefill_tok_s']
    assert (prefill_summary['min'], prefill_summary['median'], prefill_summary['max']) == (
        min(prefill_rates), statistics.median(prefill_rates), max(prefill_rates)
    )

    release_prefill_rates = [
        512 / row['prefill_s'] for row in artifact['rows'] if row['visit'] >= 0
    ]
    release_prefill_summary = artifact['summary']['prefill_tok_s']
    assert (
        release_prefill_summary['min'],
        release_prefill_summary['median'],
        release_prefill_summary['max'],
    ) == (
        min(release_prefill_rates),
        statistics.median(release_prefill_rates),
        max(release_prefill_rates),
    )
    # The table names these two as exceptions to its 4,096-token prompts.
    shown = release_prefill_summary if key in ('laguna', 'maple') else prefill_summary
    expected += f" **{shown['median']:.1f}** |"

    decode_rates = [128 / row['decode_s'] for row in artifact['rows'] if row['visit'] >= 0]
    decode_summary = artifact['summary']['decode_tok_s']
    assert (decode_summary['min'], decode_summary['median'], decode_summary['max']) == (
        min(decode_rates), statistics.median(decode_rates), max(decode_rates)
    )
    expected += f" **{decode_summary['median']:.1f}** |"
    return expected


@pytest.mark.parametrize('date, remeasured', [('2026-12-31', True), ('2026-12-28', False)])
def test_gfx1151_release_rates_match_repeated_public_requests(date: str, remeasured: bool) -> None:
    """The newest run has no Laguna and Maple, whose rows still show the one before."""
    root = Path(__file__).resolve().parents[1]
    results = root / f'benchmarks/results/{date}-gfx1151-release/rates.json'
    report = json.loads(results.read_text(encoding='utf-8'))
    assert report['output_tokens'] == report['decode_transitions'] + 1 == 129
    assert report['prompt_tokens'] == 512 and report['capacity'] == 1
    assert report['prefix_cache'] == 'off'
    checked = {'q4', 'moe', 'ud', 'paro', 'dense', 'flash', 'gemma', 'muse', 'ornith'}
    older = {'laguna', 'maple'}
    assert set(report['models']) == checked | {'nemo', 'nemo-flash', 'packed', 'hy4', 'hy41'} | (
        set() if remeasured else older
    )
    prefill_results = root / f'benchmarks/results/{date}-gfx1151-prefill-lengths.json'
    prefill_report = json.loads(prefill_results.read_text(encoding='utf-8'))
    assert set(prefill_report['models']) == set(report['models'])
    sweep_table = prefill_results.with_suffix('.md').read_text(encoding='utf-8')
    drafted = json.loads(
        (root / f'benchmarks/results/{date}-gfx1151-mtp/rates.json').read_text(encoding='utf-8')
    )
    drafts = {
        'gemma': 'gemma', 'hy41': 'hy41-dfly', 'packed': 'packed', 'muse': 'muse', 'ornith': 'ornith',
        'ud': 'ud', 'flash': 'flash', 'dense': 'dense-dflash2', 'q4': 'q4',
    }
    for key, model in report['models'].items():
        assert model['dirty'] is False
        values = ' | '.join(
            f"{prefill_report['models'][key]['summary'][str(length)]['prefill_tok_s']['median']:,.1f}"
            for length in (512, 1024, 4096)
        )
        assert f"| {model['model']} | " in sweep_table and f" | {values} |" in sweep_table
        if key in ('nemo', 'nemo-flash', 'paro', 'laguna', 'maple'):
            assert model['execution_profile'] is None and model['manifest'] is None
        else:
            assert model['execution_profile'] == 'production' and len(model['manifest']) == 64
        assert ('logits' in model) == (key in checked)
        if key in checked:
            assert model['logits']['finite'] and model['logits']['manifest'] == model['manifest']
        assert len(model['rows']) == 16
        for category in ('code', 'general_en', 'general_ja', 'mixed_ja_en'):
            rows = [r for r in model['rows'] if r['category'] == category]
            assert [r['visit'] for r in rows] == [-1, 0, 1, 2]
            assert len({(r['prompt'], r['output']) for r in rows}) == 1
            if category == 'code' and key in checked:
                assert rows[0]['prompt'] == model['logits']['prompt']
        if not remeasured and key not in older:
            continue  # The tables show the newer run.
        expected = _expected_public_row(model, key, prefill_report)
        if key in drafts:
            entry = drafted['models'][drafts[key]]
            decode = statistics.median(
                drafted['decode_steps'] / row['decode_s'] for row in entry['rows'] if row['visit'] >= 0
            )
            assert decode == entry['decode_tok_s']['median']
            expected += f' {decode:.1f}'
        for path in (root / 'README.md', root / 'benchmarks/README.md'):
            # The last column is bold for some models only.
            text = _strip_markdown_links(path.read_text(encoding='utf-8'))
            assert expected in text or f'{expected.rpartition(" ")[0]} **{expected.rpartition(" ")[2]}**' in text


def test_gfx1151_inkling2_december_artifacts_are_consistent() -> None:
    root = Path(__file__).resolve().parents[1]
    prefill = json.loads(
        (root / 'benchmarks/results/2026-12-23-gfx1151-inkling2-prefill-lengths.json').read_text(encoding='utf-8')
    )
    release = json.loads(
        (root / 'benchmarks/results/2026-12-23-gfx1151-inkling2-release.json').read_text(encoding='utf-8')
    )
    assert prefill['family'] == release['family'] == 'packed'
    assert prefill['dirty'] is release['dirty'] is False
    assert prefill['execution_profile'] == release['execution_profile'] == 'production'
    assert prefill['workload']['prompt_lengths'] == [512, 1024, 4096]
    assert release['workload']['prompt_lengths'] == [512]
    assert release['workload']['output_tokens'] == 129
    for length in (512, 1024, 4096):
        rates = [
            length / row['prefill_s']
            for row in prefill['rows']
            if row['length'] == length and row['visit'] >= 0
        ]
        summary = prefill['summary'][str(length)]['prefill_tok_s']
        assert (summary['min'], summary['median'], summary['max']) == (
            min(rates), statistics.median(rates), max(rates)
        )
    decode_rates = [128 / row['decode_s'] for row in release['rows'] if row['visit'] >= 0]
    decode = release['summary']['512']['decode_tok_s']
    assert (decode['min'], decode['median'], decode['max']) == (
        min(decode_rates), statistics.median(decode_rates), max(decode_rates)
    )
    values = ' | '.join(
        f"{prefill['summary'][str(length)]['prefill_tok_s']['median']:.1f}"
        for length in (512, 1024, 4096)
    )
    table = (root / 'benchmarks/results/2026-12-22-gfx1151-prefill-lengths.md').read_text(encoding='utf-8')
    assert f"| Inkling 2 Mini | GGUF `UD-Q4_K_M` | {values} |" in table


def test_flashnext_gfx1151_october_same_host_artifacts_and_release_mtp() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    results = repo_root / "benchmarks/results/2026-10-19-gfx1151-flashnext-topline"
    summary = json.loads((results / "summary.json").read_text(encoding="utf-8"))
    plain = json.loads((results / "canonical-ar.json").read_text(encoding="utf-8"))
    mtp = [
        json.loads((results / f"mtp-suite-{run}.json").read_text(encoding="utf-8"))
        for run in (1, 2)
    ]
    headline = summary["readme"]
    shape = plain["summary"]["shapes"]["512"]
    assert headline["prompt_processing_tok_s"] == round(shape["prefill_tok_s_weighted"], 1)
    assert headline["text_generation_tok_s"] == round(shape["decode_tok_s_weighted"], 1)
    assert headline["with_mtp_tok_s"] == round(
        sum(run["summary"]["full"]["mtp_tok_s"] for run in mtp) / 2, 1
    )
    for artifact in (plain, *mtp):
        assert artifact["host"]["machine_id"] == summary["host"]["machine_id"]
        assert artifact["provenance"]["hipengine_commit"] == summary["source_commit"]
        assert artifact["provenance"]["dirty"] is False
    assert plain["summary"]["all_cases_deterministic"] is True
    assert summary["correctness"]["numerical_passed"] is True
    assert summary["correctness"]["task_review"]["resolved"] is True
    gate = json.loads((results / "production-gate.json").read_text(encoding="utf-8"))
    reviewed_gate = json.loads(
        (repo_root / summary["correctness"]["task_review"]["comparison_gate"])
        .read_text(encoding="utf-8")
    )
    for key in ("candidate_ids_sha256", "strict_ids_sha256"):
        assert {row["id"]: row[key] for row in gate["task_gate"]["rows"]} == {
            row["id"]: row[key] for row in reviewed_gate["task_gate"]["rows"]
        }
    for key in ("numerical_passed", "state_passed", "lifecycle_passed"):
        assert gate["decision"][key] is True
    assert summary["correctness"]["public_api_plain_and_mtp_passed"] is True
    release = json.loads((repo_root / 'benchmarks/results/2026-12-31-gfx1151-release/rates.json').read_text())
    rates = release['models']['flash']['summary']
    prefill = json.loads(
        (repo_root / 'benchmarks/results/2026-12-31-gfx1151-prefill-lengths.json').read_text(encoding='utf-8')
    )
    prefill_4096 = prefill['models']['flash']['summary']['4096']['prefill_tok_s']
    speculative = json.loads(
        (results.parent / '2026-12-31-gfx1151-mtp/rates.json').read_text(encoding='utf-8')
    )
    flash = speculative['models']['flash']
    measured = [row for row in flash['rows'] if row['visit'] >= 0]
    assert len(measured) == 12
    assert all(row['generated_draft_tokens'] > 0 for row in measured)
    decode = statistics.median(speculative['decode_steps'] / row['decode_s'] for row in measured)
    assert decode == flash['decode_tok_s']['median']
    expected = (
        "| Qwen3.8 Flash-Next | GGUF `UD-Q4_K_XL` | "
        f"**{prefill_4096['median']:.1f}** | "
        f"**{rates['decode_tok_s']['median']:.1f}** | "
        f"**{decode:.1f}** |"
    )
    for path in (repo_root / "README.md", repo_root / "benchmarks/README.md"):
        assert expected in _strip_markdown_links(path.read_text(encoding="utf-8"))


def test_benchmark_readme_is_a_compact_current_scoreboard() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    scoreboard_path = repo_root / "benchmarks/README.md"
    scoreboard = scoreboard_path.read_text(encoding="utf-8")

    # Loose caps: they catch a log pasted into the page, not another model section.
    assert len(scoreboard.splitlines()) < 4000
    assert len(scoreboard.encode("utf-8")) < 280_000
    assert scoreboard.count("<!-- BEGIN TOPLINE:") == 1
    assert scoreboard.count("results/") < 400
    assert "## Platform Index" not in scoreboard
    assert "## Blocked and Diagnostic Benchmark Attempts" not in scoreboard
    assert "## README Sweep Test Procedure" not in scoreboard
    assert "## Maintenance contract" in scoreboard
    assert "It is not an optimization journal." in scoreboard
    assert "git show 6a8d38ae70b9e2c4244df10d8621db83da6c8112" in scoreboard

    artifact_path = (
        repo_root
        / "benchmarks/results/2026-08-06-gfx1151-gguf-sh14-c1-cumulative-completion-gate.json"
    )
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert artifact["source"]["tracked_source_clean"] is True
    assert artifact["topline_eligible"] is False
    assert "Current snapshot" in scoreboard
    assert artifact_path.name in scoreboard

    labels = {
        "32K/128": "32K/128",
        "64K/128": "64K/128",
    }
    for artifact_label, table_label in labels.items():
        row = artifact["rows"][artifact_label]["hipengine_current"]
        expected = (
            f"| {table_label} | **{row['prefill_tok_s_median']:.3f} tok/s** | "
            f"**{row['decode_tok_s_median']:.3f} tok/s** | "
            f"{row['tracked_peak_gib']:.3f} GiB | "
            f"{row['whole_gtt_peak_gib']:.3f} GiB |"
        )
        assert expected in scoreboard

    refresh = json.loads(
        (repo_root / "benchmarks/results/2026-09-20-gfx1151-v060-headline-refresh.json")
        .read_text(encoding="utf-8")
    )
    current = refresh["qwen36_ud_q4_k_m"]
    assert current["correctness"]["passed"] is True
    assert current["correctness"]["graph_eager_prompts"] == 18
    assert current["cross_batch_diagnostic"]["passed"] is False
    for label, row in current["measurements"].items():
        expected = (
            f"| {label} | **{row['prefill_tok_s']['median']:.3f} tok/s** | "
            f"**{row['decode_tok_s']['median']:.3f} tok/s** | "
            f"{row['tracked_peak_allocated_gib']['median']:.3f} GiB | Not sampled |"
        )
        assert expected in scoreboard
    assert "| 128K/128 | — | — | — | — |" in scoreboard

    _assert_markdown_tables_are_rectangular(scoreboard)
    _assert_local_markdown_links_exist(scoreboard, scoreboard_path.parent)


def test_qwen38_c1c8_final_recapture_matches_scoreboard() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    scoreboard = (repo_root / "benchmarks/README.md").read_text(encoding="utf-8")
    artifact = json.loads(
        (
            repo_root
            / "benchmarks/results/2026-09-04-w7900-q4km-k3-c8-p8-final-closure-matrix.json"
        ).read_text(encoding="utf-8")
    )

    headings = {
        "**True AR decode**": (
            "true_ar_d24",
            {
                "hipEngine": "he_ar",
                "llama.cpp current HIP": "current_ar",
                "llama.cpp Laurent HIP": "laurent_ar",
            },
        ),
        "**Explicit K3 MTP decode diagnostic**": (
            "explicit_k3_d24",
            {
                "hipEngine": "he_k3",
                "llama.cpp current HIP": "current_mtp",
                "llama.cpp Laurent HIP": "laurent_mtp",
            },
        ),
        "**Prefill**": (
            "prefill_d1",
            {
                "hipEngine": "he_d1",
                "llama.cpp current HIP": "current_prefill",
                "llama.cpp Laurent HIP": "laurent_prefill",
            },
        ),
    }
    markers = list(headings)
    for index, marker in enumerate(markers):
        artifact_axis, labels = headings[marker]
        begin = scoreboard.index(marker)
        end = (
            scoreboard.index(markers[index + 1], begin)
            if index + 1 < len(markers)
            else scoreboard.index("The ten-prompt suite", begin)
        )
        section = scoreboard[begin:end]
        for label, role in labels.items():
            line = next(
                row for row in section.splitlines() if row.startswith(f"| {label} |")
            )
            cells = [cell.strip().strip("*") for cell in line.strip("|").split("|")[1:]]
            assert [float(cell) for cell in cells] == artifact["rows_tok_s"][artifact_axis][role]

    assert artifact["performance_claim"] is True
    assert artifact["source"]["tracked_clean"] is True
    assert artifact["raw_sources"]
    assert all(
        re.fullmatch(r"[0-9a-f]{64}", digest)
        for digest in artifact["raw_sources"].values()
    )


def test_compact_mtp_scoreboard_uses_true_ar_artifacts() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    results = repo_root / "benchmarks/results"
    scoreboard = (repo_root / "benchmarks/README.md").read_text(encoding="utf-8")

    dense_path = results / "2026-08-23-w7900-qwen36-27b-current-default-publication.json"
    dense = json.loads(dense_path.read_text(encoding="utf-8"))
    assert dense["performance_claim"] is True
    assert dense["performance_claim_class"] == "current_snapshot"
    assert dense["correctness"]["passed"] is True
    dense_natural = dense["natural25"]
    assert dense_natural["correctness"]["all_exact_greedy"] is True
    assert dense_natural["correctness"]["all_gpu_accept_match_cpu"] is True
    dense_ar = dense_natural["summary"]["true_ar"]["full"]
    dense_b3 = dense_natural["summary"]["mtp"]["3"]["full"]
    expected_dense = (
        "| W7900 / Qwen3.6-27B Dense `Q4_K_M` | Exact/default natural25 B3 | "
        f"{dense_ar['decode_tok_s_weighted']:.3f} | "
        f"**{dense_b3['decode_tok_s_weighted']:.3f}** | "
        f"**{dense_b3['mtp_vs_true_ar']:.4f}x** |"
    )
    # The old artifact remains valid history, but is no longer a public row.
    assert expected_dense not in scoreboard

    w7900_path = results / "2026-07-19-w7900-llama-compat-reusable-native-cycle.json"
    w7900 = json.loads(w7900_path.read_text(encoding="utf-8"))
    w7900_full = w7900["results"]["conservative_r2"]["full"]
    expected_w7900 = (
        "| W7900 / Qwen3.6-35B-A3B `UD-Q4_K_M` | "
        "`llama-compat` MTP-2 natural suite | "
        f"{w7900_full['true_ar_tok_s']:.2f} | **{w7900_full['mtp_tok_s']:.2f}** | "
        f"**{w7900_full['mtp_vs_true_ar']:.4f}x** |"
    )
    assert expected_w7900 in scoreboard
    assert w7900["status"] == "retained"
    assert w7900["speed_claim_eligible"] is True
    assert w7900["correctness"]["full_suite_semantic_oracle"]["exact_output_ids"] is True
    assert w7900_path.name in scoreboard

    gfx1151_path = results / "2026-07-19-gfx1151-llama-compat-native-cycle-transfer.json"
    gfx1151 = json.loads(gfx1151_path.read_text(encoding="utf-8"))
    gfx1151_n3 = gfx1151["results"]["n3_complete_cycle"]
    expected_gfx1151 = (
        "| Radeon 8060S / Qwen3.6-35B-A3B `UD-Q4_K_M` | "
        "`llama-compat` MTP-2 natural suite | "
        f"{gfx1151_n3['true_ar_tok_s']:.2f} | **{gfx1151_n3['mtp_tok_s']:.2f}** | "
        f"**{gfx1151_n3['mtp_vs_true_ar']:.4f}x** |"
    )
    assert expected_gfx1151 in scoreboard
    assert gfx1151["status"] == "retained"
    assert gfx1151["performance_claim"] is True
    assert gfx1151["correctness_claim"] is True
    assert gfx1151["correctness"]["full_suite"]["output_ids_compared"] == 240
    assert gfx1151["correctness"]["full_suite"]["cycles_compared"] == 97
    assert gfx1151["correctness"]["full_suite"]["cycle_semantics_exact"] is True
    assert gfx1151["n3_splits"]["heldout"]["mtp_vs_true_ar"] > 1.0
    assert all(
        row["mtp_vs_true_ar"] > 1.0
        for row in gfx1151["n3_splits"]["categories"].values()
    )
    assert gfx1151_path.name in scoreboard

    assert "full-suite gate" not in scoreboard
    assert "2026-07-17-gfx1151-amd-iommu-off-mtp-refresh.json" not in scoreboard
    assert "Verifier\n`off`/`B0` diagnostics are not speedup denominators." in scoreboard


def test_llamacpp_benchmark_patchset_manifest_is_complete() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    patch_root = repo_root / "benchmarks/llama.cpp"
    manifest = json.loads((patch_root / "manifest.json").read_text(encoding="utf-8"))

    assert manifest["upstream"]["base_commit"] == (
        "6e9007ae61f4e994c27484759caac6ef2aa32b30"
    )
    assert manifest["instrumented_source"]["head_commit"] == (
        "1ebf790cda38d827559548f67b0469189690cc8c"
    )
    assert len(manifest["instrumented_source"]["local_commits"]) == 7
    assert manifest["validation"]["fresh_clone_git_apply_check"] is True
    assert manifest["validation"]["combined_diff_matches_captured_working_tree"] is True
    for patch in manifest["patches"]:
        path = patch_root / patch["path"]
        assert path.is_file()
        assert path.stat().st_size == patch["bytes"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == patch["sha256"]


def test_gfx1151_legacy_paro_diagnostic_is_not_published() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    artifact_path = (
        repo_root
        / "benchmarks/results/2026-07-10-gfx1151-paro-cn-current-diagnostic-summary.json"
    )
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    scoreboard = (repo_root / "benchmarks/README.md").read_text(encoding="utf-8")

    assert artifact["performance_claim"] is False
    assert artifact_path.name not in scoreboard
    assert "No eligible native-batch timing row" not in scoreboard
    assert "[`HISTORY.md`](HISTORY.md)" in scoreboard

    for rows in range(1, 9):
        result = artifact["rows"][str(rows)]
        expected = (
            f"| {rows} | {result['decode_tok_s_aggregate_median']:.3f} | "
            f"{result['decode_tok_s_per_request_median']:.3f} | "
            f"{result['decode_step_ms_median_of_run_medians']:.3f} |"
        )
        assert expected not in scoreboard
        assert result["status"].startswith("diagnostic_")
        if rows > 1:
            assert result["generated_token_equality"] is True
            assert result["primitive_correctness"] is True

    assert artifact["native_batch_width_profile"]["native_widths"] == list(range(2, 9))
    assert artifact["native_batch_width_profile"]["routing_eligible"] is False
    assert artifact["native_batch_width_profile"]["oracle_status"] == (
        "invalid_batch_shaped_c1_reference"
    )


def test_gfx1151_qwen4_prefix_cache_public_rows_match_artifacts() -> None:
    root = Path(__file__).resolve().parents[1]
    multiturn = json.loads(
        (root / 'benchmarks/results/2026-12-31-gfx1151-qwen4-prefix-cache-multiturn.json').read_text(encoding='utf-8')
    )
    session = json.loads(
        (root / 'benchmarks/results/2026-12-31-gfx1151-qwen4-prefix-cache-session-replay.json').read_text(encoding='utf-8')
    )
    assert multiturn['provenance']['dirty'] is False
    assert session['provenance']['dirty'] is False
    assert multiturn['model']['quant'] == session['model']['quant'] == 'gguf_qwen4_35b_a3b_ud_q4_k_xl'
    off = multiturn['modes']['off']['repetitions'][0]['summary']
    radix = multiturn['modes']['radix']['repetitions'][0]['summary']
    for label, kind in (
        ('Coding, transcript resent', 'code_cumulative'),
        ('Coding, transcript rebuilt', 'code_fixture'),
        ('Chat (ShareGPT)', 'sharegpt'),
    ):
        off_kind = off['by_kind'][kind]
        radix_kind = radix['by_kind'][kind]
        wall_delta = 100.0 * (radix_kind['wall_ms'] - off_kind['wall_ms']) / off_kind['wall_ms']
        if kind == 'sharegpt':
            row = (
                f"| {label} | {off_kind['output_tokens_per_second']:.2f} tok/s | "
                f"{radix_kind['output_tokens_per_second']:.2f} tok/s | {wall_delta:.1f}% |"
            )
        else:
            row = (
                f"| {label} | {off_kind['output_tokens_per_second']:.2f} tok/s | "
                f"**{radix_kind['output_tokens_per_second']:.2f}** tok/s | **{wall_delta:.1f}%** |"
            )
        for path in (root / 'README.md', root / 'benchmarks/README.md'):
            assert row in path.read_text(encoding='utf-8')
    all_wall_delta = 100.0 * (radix['wall_ms'] - off['wall_ms']) / off['wall_ms']
    all_row = (
        f"| All lanes | {off['output_tokens_per_second']:.2f} tok/s | "
        f"**{radix['output_tokens_per_second']:.2f}** tok/s | **{all_wall_delta:.1f}%** |"
    )
    for path in (root / 'README.md', root / 'benchmarks/README.md'):
        assert all_row in path.read_text(encoding='utf-8')

    session_off = session['modes']['off']['repetitions'][0]['summary']
    session_radix = session['modes']['radix']['repetitions'][0]['summary']
    readme = (root / 'README.md').read_text(encoding='utf-8')
    assert (
        f"| Off | {session_off['output_tokens_per_second']:.2f} tok/s | "
        f"{session_off['wall_ms'] / 1000.0 / session_off['turns']:.1f} s | 0/32 |"
    ) in readme
    assert (
        f"| Radix | **{session_radix['output_tokens_per_second']:.2f} tok/s** | "
        f"**{session_radix['wall_ms'] / 1000.0 / session_radix['turns']:.1f} s** | "
        f"**{session_radix['hits']}/{session_radix['lookups']}** |"
    ) in readme
    speedup = session_radix['output_tokens_per_second'] / session_off['output_tokens_per_second']
    assert f"**{speedup:.2f}x end-to-end throughput**" in readme
