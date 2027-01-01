from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pytest

from scripts import laguna_chunk_prefill_bench as bench

from scripts.laguna_chunk_prefill_bench import (
    MODES,
    _aggregate,
    _mode_order,
    _paired_correctness,
    _promotion_gate,
)

HORIZONS = (16, 32)
CATEGORIES = ("code", "general_en", "general_ja", "mixed_ja_en")


def _rows():
    rows = []
    for prompt_index, category in enumerate(CATEGORIES):
        prompt_id = f"prompt_{prompt_index}"
        for repetition in range(2):
            generated = list(range(32))
            for mode in MODES:
                prefill = 2.0 if mode == "chunk_64" else 1.0
                rows.append(
                    {
                        "prompt_id": prompt_id,
                        "category": category,
                        "prompt_tokens": 96,
                        "mode": mode,
                        "repetition": repetition,
                        "prefill_seconds": prefill,
                        "ttft_seconds": prefill,
                        "checkpoints": {
                            str(horizon): {
                                "generated_token_ids": generated[:horizon],
                                "generated_ids_sha256": f"{prompt_id}-{horizon}",
                                "decode_forward_calls": horizon - 1,
                                "decode_seconds": float(horizon - 1),
                                "output_tokens": horizon,
                                "total_seconds": prefill + horizon - 1,
                                "decode_tok_s": 1.0,
                                "e2e_output_tok_s": horizon / (prefill + horizon - 1),
                            }
                            for horizon in HORIZONS
                        },
                    }
                )
    return rows


def test_lpf4_mode_order_balances_prompts_and_repetitions() -> None:
    for index in range(10):
        assert _mode_order(index, 1) == tuple(reversed(_mode_order(index, 0)))


def test_lpf4_chunk128_aggregate_passes_exact_category_gate() -> None:
    rows = _rows()
    correctness = _paired_correctness(rows, HORIZONS)
    aggregate = _aggregate(rows, HORIZONS)
    promotion = _promotion_gate(
        aggregate,
        correctness,
        {"capture_valid": True},
        horizons=HORIZONS,
        recovered=True,
    )

    assert correctness["pass"] is True
    assert aggregate["chunk128_vs_chunk64"]["prefill_speedup"] == 2.0
    assert all(
        value["prefill_speedup"] == 2.0
        for value in aggregate["chunk128_vs_chunk64"]["categories"].values()
    )
    assert promotion["pass"] is True
    assert promotion["failed_checks"] == []


@pytest.mark.parametrize('valid,kl', [(True, 54.0), (True, 0.0), (False, 0.0)])
def test_chunk_artifact_cannot_qualify_two_equally_wrong_arms(monkeypatch, tmp_path, valid, kl):
    model = tmp_path / 'model'
    model.touch()
    monkeypatch.setattr(bench.sys, 'argv', ['bench', str(model), '--prompts', str(model)])
    rows = _rows()
    prompts = [{'id': row['prompt_id'], 'prompt_tokens': 96} for row in rows[::4]]
    owner = SimpleNamespace(resident_nbytes=0, close=lambda: None)
    monkeypatch.setattr(bench, '_repo_state', lambda: {'tracked_clean': True})
    monkeypatch.setattr(bench, 'collect_artifact_provenance', lambda **kw: {'device_name': 'fake'})
    monkeypatch.setattr(bench, 'GGUFReader', lambda _: SimpleNamespace(info=None))
    monkeypatch.setattr(bench, 'LagunaGGUFTokenizer', SimpleNamespace(from_gguf_info=lambda _: None))
    monkeypatch.setattr(bench, '_load_prompts', lambda *args: prompts)
    monkeypatch.setattr(bench, 'get_hip_runtime', lambda: SimpleNamespace(mem_get_info=lambda: (1, 1)))
    monkeypatch.setattr(bench, 'memory_stats', lambda: dict(current_allocated_bytes=0, active_allocations=0))
    monkeypatch.setattr(bench, '_compiler_version', lambda _: 'fake')
    monkeypatch.setattr(bench, 'LagunaGGUFResidentSession', lambda *a, **kw: owner)
    monkeypatch.setattr(bench, '_oracle_gate', lambda *a: {
        'capture_valid': valid, 'kl_divergence': kl, 'top1_agreement': float(kl == 0),
    })

    def target(owner, prompt, *, args, repetition, **kw):
        if repetition < 0:
            return {}
        row = next(r for r in rows if r['prompt_id'] == prompt['id']
                   and r['mode'] == f'chunk_{args.chunk_size}' and r['repetition'] == repetition)
        return dict(row, prefill_tok_s=96 / row['prefill_seconds'])

    monkeypatch.setattr(bench, '_run_target', target)
    report = bench.run(bench._parse_args())
    assert report['pass'] is valid
    assert report['performance_claim'] is report['promotion_qualified'] is False
    assert report['diagnostic_only'] and report['status'] == ('timing_screen' if valid else 'failed_screen')
    assert report['timing_gate']['pass'] is valid
    assert report['aggregate']['chunk128_vs_chunk64']['prefill_speedup'] == 2.0


def test_lpf4_gate_fails_on_output_mismatch_or_decode_regression() -> None:
    rows = _rows()
    mismatch_rows = deepcopy(rows)
    candidate = next(row for row in mismatch_rows if row["mode"] == "chunk_128")
    candidate["checkpoints"]["32"]["generated_token_ids"][-1] = 999
    mismatch = _paired_correctness(mismatch_rows, HORIZONS)
    mismatch_gate = _promotion_gate(
        _aggregate(mismatch_rows, HORIZONS),
        mismatch,
        {"capture_valid": True},
        horizons=HORIZONS,
        recovered=True,
    )
    assert mismatch["pass"] is False
    assert "chunk_outputs_not_exact" in mismatch_gate["failed_checks"]

    decode_rows = deepcopy(rows)
    for row in decode_rows:
        if row["mode"] != "chunk_128":
            continue
        for horizon in HORIZONS:
            checkpoint = row["checkpoints"][str(horizon)]
            checkpoint["decode_seconds"] *= 1.1
            checkpoint["total_seconds"] = row["prefill_seconds"] + checkpoint["decode_seconds"]
            checkpoint["decode_tok_s"] = checkpoint["decode_forward_calls"] / checkpoint[
                "decode_seconds"
            ]
            checkpoint["e2e_output_tok_s"] = checkpoint["output_tokens"] / checkpoint[
                "total_seconds"
            ]
    decode_gate = _promotion_gate(
        _aggregate(decode_rows, HORIZONS),
        _paired_correctness(decode_rows, HORIZONS),
        {"capture_valid": True},
        horizons=HORIZONS,
        recovered=True,
    )
    assert decode_gate["pass"] is False
    assert "h32_decode_outside_2pct" in decode_gate["failed_checks"]
