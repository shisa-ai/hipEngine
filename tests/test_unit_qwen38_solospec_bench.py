"""Unit tests for the paired Qwen3.8-27B SoloSpec benchmark summary."""

from __future__ import annotations

from scripts.qwen38_solospec_bench import summarize_measurements


def _row(arm, prompt_id="p", rep=0, *, decode_ms=2000.0, tokens=25, **extra):
    row = {
        "arm": arm,
        "prompt_id": prompt_id,
        "rep": rep,
        "generated_tokens": tokens,
        "decode_ms": decode_ms,
        "prefill_ms": 100.0,
        "decode_tok_s": tokens / (decode_ms / 1000.0),
        "exact_vs_ar": True,
        "diagnostics": {},
        "timing": {},
    }
    row.update(extra)
    return row


def test_summary_computes_accepted_length_block_cost_and_split():
    rows = [
        _row("ar", decode_ms=2000.0, tokens=25),
        _row(
            "solospec",
            diagnostics={
                "draft_forwards": 1,
                "accepted_draft_tokens": 5,
                "proposed_draft_tokens": 7,
                "draft_s": 0.2,
                "verify_s": 0.5,
                "commit_s": 0.01,
            },
        ),
        _row(
            "mtp",
            diagnostics={
                "cycles": 1,
                "generated_draft_tokens": 3,
                "accepted_draft_tokens": 2,
            },
            timing={"draft_propose_ms": 100.0, "target_verify_ms": 200.0},
        ),
    ]
    summary = summarize_measurements(rows)
    assert summary["exact_all"] is True
    solospec = summary["arms"]["solospec"]
    assert solospec["accepted_length"]["median"] == 6.0
    assert solospec["accepted_per_draft"]["median"] == 5.0
    assert solospec["draft_ms_per_cycle"]["median"] == 200.0
    assert solospec["verify_ms_per_cycle"]["median"] == 500.0
    assert solospec["commit_ms_per_cycle"]["median"] == 10.0
    assert solospec["draft_fraction"]["median"] == 0.2 / 0.7
    # AR step = 2000 ms / 25 tokens = 80 ms; block = 700 ms / 80 ms.
    assert solospec["block_cost_ar_steps"]["median"] == 0.7 / 0.08
    assert solospec["ratio_vs_ar"] == 1.0
    mtp = summary["arms"]["mtp"]
    assert mtp["accepted_length"]["median"] == 3.0
    assert mtp["block_cost_ar_steps"]["median"] == 0.3 / 0.08


def test_summary_medians_ranges_and_exactness():
    rows = [
        _row("ar", rep=0, decode_ms=2000.0, tokens=25),
        _row("ar", rep=1, decode_ms=2500.0, tokens=25),
        _row("solospec", rep=0, decode_ms=4000.0, tokens=25, exact_vs_ar=False),
        _row("solospec", rep=1, decode_ms=5000.0, tokens=25, exact_vs_ar=True),
    ]
    summary = summarize_measurements(rows)
    assert summary["exact_all"] is False
    assert summary["required_exact_all"] is False
    solospec = summary["arms"]["solospec"]
    assert solospec["exact_all"] is False
    assert solospec["exact_mismatches"] == 1
    assert solospec["decode_tok_s"]["count"] == 2
    assert solospec["decode_tok_s"]["min"] == 5.0
    assert solospec["decode_tok_s"]["max"] == 6.25
    assert solospec["decode_tok_s"]["median"] == 5.625
    assert solospec["weighted_decode_tok_s"] == 50 / 9.0
    assert "mtp" not in summary["arms"]


def test_required_exactness_tracks_solospec_not_mtp_comparator():
    rows = [
        _row("ar", rep=0),
        _row("solospec", rep=0),
        _row("mtp", rep=0, exact_vs_ar=False),
    ]
    summary = summarize_measurements(rows)
    assert summary["required_exact_all"] is True
    assert summary["exact_all"] is False
    assert summary["arms"]["mtp"]["exact_mismatches"] == 1
