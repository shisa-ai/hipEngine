from __future__ import annotations

from types import SimpleNamespace

import pytest

import scripts.laguna_target_ar_bench as benchmark
from scripts.laguna_target_ar_bench import (
    _aggregate,
    _laguna_f16_prefill_configuration,
    _paired_correctness,
    _promotion_gate,
)


@pytest.mark.parametrize("failure", [False, True])
def test_oracle_session_scope_covers_prefill_and_copy_then_restores(monkeypatch, tmp_path, failure):
    from contextlib import contextmanager
    import json
    import numpy as np

    template = tmp_path / "template.json"
    oracle = tmp_path / "oracle.json"
    distribution = tmp_path / "distribution.npy"
    template.write_text(json.dumps({"cases": [{"name": "test", "token_ids": [1]}]}))
    oracle.write_text(json.dumps({"prompt": {"case": "test"}, "first_token": {"id": 0}}))
    np.save(distribution, np.zeros(2, dtype=np.float32))
    events = []
    active = []

    @contextmanager
    def scope(session):
        active.append(True)
        try:
            yield
        finally:
            active.clear()
            events.append("restore")

    def prefill(tokens):
        assert active
        if failure:
            raise RuntimeError("prefill failed")
        return SimpleNamespace(logits=SimpleNamespace(ptr=1))

    def copy(*args):
        assert active
        import ctypes
        ctypes.memset(args[0], 0, args[2])
        events.append("copy")

    session = SimpleNamespace(config=SimpleNamespace(vocab_size=2), prefill=prefill,
                              close=lambda: events.append("close"))
    monkeypatch.setattr(benchmark, "_session", lambda *a, **kw: session)
    args = SimpleNamespace(template=template, oracle=oracle, oracle_logprobs=distribution)
    owner = SimpleNamespace(runtime=SimpleNamespace(memcpy=copy))
    if failure:
        with pytest.raises(RuntimeError, match="prefill failed"):
            benchmark._oracle_gate(owner, args, session_scope=scope)
    else:
        same = benchmark._oracle_gate(owner, args, session_scope=scope)
        assert same["capture_valid"] and not same["legacy_failures"] and "pass" not in same
        np.save(distribution, np.array([100., 0.]))
        drift = benchmark._oracle_gate(owner, args, session_scope=scope)
        assert drift["capture_valid"] and drift["legacy_failures"] == ["kl_divergence"]
        assert drift["diagnostic_only"] and not drift["promotion_qualified"]
        np.save(distribution, np.zeros(1))
        with pytest.raises(ValueError, match="shape"):
            benchmark._oracle_gate(owner, args, session_scope=scope)
    assert events[-2:] == ["restore", "close"]


def _row(
    *,
    prompt_id: str,
    category: str,
    mode: str,
    repetition: int,
    prompt_tokens: int,
    prefill_seconds: float,
    decode_seconds: float,
    generated: tuple[int, ...],
) -> dict[str, object]:
    return {
        "prompt_id": prompt_id,
        "category": category,
        "prompt_tokens": prompt_tokens,
        "prompt_token_ids_sha256": f"prompt-{prompt_id}",
        "mode": mode,
        "repetition": repetition,
        "prefill_seconds": prefill_seconds,
        "ttft_seconds": prefill_seconds,
        "prefill_tok_s": prompt_tokens / prefill_seconds,
        "checkpoints": {
            "4": {
                "output_tokens": 4,
                "generated_token_ids": list(generated[:4]),
                "generated_ids_sha256": f"{mode}-{prompt_id}-{repetition}-{generated[:4]}",
                "decode_forward_calls": 3,
                "decode_seconds": decode_seconds,
                "decode_tok_s": 3 / decode_seconds,
                "total_seconds": prefill_seconds + decode_seconds,
                "e2e_output_tok_s": 4 / (prefill_seconds + decode_seconds),
            }
        },
    }


def test_aggregate_uses_weighted_complete_timing_scopes() -> None:
    rows = [
        _row(
            prompt_id="a",
            category="code",
            mode="serial",
            repetition=0,
            prompt_tokens=10,
            prefill_seconds=2.0,
            decode_seconds=3.0,
            generated=(1, 2, 3, 4),
        ),
        _row(
            prompt_id="b",
            category="general_en",
            mode="serial",
            repetition=0,
            prompt_tokens=20,
            prefill_seconds=3.0,
            decode_seconds=3.0,
            generated=(5, 6, 7, 8),
        ),
        _row(
            prompt_id="a",
            category="code",
            mode="bulk",
            repetition=0,
            prompt_tokens=10,
            prefill_seconds=1.0,
            decode_seconds=3.0,
            generated=(1, 2, 3, 4),
        ),
        _row(
            prompt_id="b",
            category="general_en",
            mode="bulk",
            repetition=0,
            prompt_tokens=20,
            prefill_seconds=2.0,
            decode_seconds=3.0,
            generated=(5, 6, 7, 8),
        ),
    ]

    aggregate = _aggregate(rows, (4,))

    assert aggregate["serial"]["prefill_tok_s"] == pytest.approx(6.0)
    assert aggregate["bulk"]["prefill_tok_s"] == pytest.approx(10.0)
    assert aggregate["serial"]["horizons"]["4"]["decode_tok_s"] == pytest.approx(1.0)
    assert aggregate["bulk_vs_serial"]["4"]["prefill_speedup"] == pytest.approx(5 / 3)
    assert aggregate["bulk_vs_serial"]["4"]["decode_speedup"] == pytest.approx(1.0)
    assert aggregate["bulk_vs_serial"]["4"]["e2e_speedup"] > 1.0


def test_paired_correctness_requires_serial_bulk_and_repeat_determinism() -> None:
    rows = []
    for repetition in (0, 1):
        for mode in ("serial", "bulk"):
            rows.append(
                _row(
                    prompt_id="a",
                    category="code",
                    mode=mode,
                    repetition=repetition,
                    prompt_tokens=10,
                    prefill_seconds=1.0,
                    decode_seconds=1.0,
                    generated=(1, 2, 3, 4),
                )
            )
            rows[-1]["checkpoints"]["4"]["generated_ids_sha256"] = "stable"

    assert _paired_correctness(rows, (4,))["pass"] is True

    rows[-1]["checkpoints"]["4"]["generated_token_ids"] = [1, 2, 3, 9]
    rows[-1]["checkpoints"]["4"]["generated_ids_sha256"] = "changed"
    failed = _paired_correctness(rows, (4,))
    assert failed["pass"] is False
    assert failed["same_mode_repeat_deterministic"] is False


def test_session_forwards_explicit_swa_prefill_variant(monkeypatch) -> None:
    captured = {}

    def fake_session(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(benchmark, "LagunaGGUFResidentSession", fake_session)
    owner = SimpleNamespace(weights=object(), runtime=object())
    args = SimpleNamespace(
        context_length=4096,
        backend="hip_gfx1151",
        compiler_version_file=None,
        require_cached_build=True,
        chunk_size=128,
    )

    benchmark._session(
        owner,
        args,
        global_prefill_variant="global_context_rows_qrow2_online_spans",
        swa_prefill_variant="swa_context_rows_qrow2_m128_c128_exact_spans",
    )

    assert captured["global_prefill_variant"] == (
        "global_context_rows_qrow2_online_spans"
    )
    assert captured["swa_prefill_variant"] == (
        "swa_context_rows_qrow2_m128_c128_exact_spans"
    )
    assert captured["resident_weights"] is owner.weights
    assert captured["runtime"] is owner.runtime


@pytest.mark.parametrize(
    "disabled",
    (None, "q5_fixed_meta_output", "q5_fixed_meta_query_gate", "q5_shared_fixed_meta"),
)
def test_q5_metadata_comparisons_forward_independently(monkeypatch, disabled) -> None:
    captured = {}
    monkeypatch.setattr(
        benchmark, "LagunaGGUFResidentSession", lambda **kwargs: captured.update(kwargs)
    )
    args = SimpleNamespace(
        context_length=4096,
        backend="hip_gfx1100",
        compiler_version_file=None,
        require_cached_build=True,
        chunk_size=128,
    )
    if disabled is not None:
        setattr(args, f"disable_{disabled}", True)
    expected = {
        f"use_{name}": False if name == disabled else None
        for name in ("q5_fixed_meta_output", "q5_fixed_meta_query_gate", "q5_shared_fixed_meta")
    }
    assert benchmark._q5_metadata_session_options(args) == expected
    benchmark._session(SimpleNamespace(weights=object(), runtime=object()), args)
    assert {name: captured[name] for name in expected} == expected


def test_f16_prefill_configuration_records_requested_and_resolved_strategy(
    monkeypatch,
) -> None:
    capabilities = {
        "LAGUNA_F16_PREFILL_STRATEGY": "wmma_comp_swa",
        "LAGUNA_F16_PREFILL_MIN_ROWS": 16,
    }
    monkeypatch.setattr(
        benchmark,
        "backend_package_capability",
        lambda _backend, name, default=None: capabilities.get(name, default),
    )

    with benchmark.f16_prefill_strategy("auto"):
        automatic = _laguna_f16_prefill_configuration("hip_gfx1151")
    assert automatic == {
        "requested": "auto",
        "backend_strategy": "wmma_comp_swa",
        "backend_min_rows": 16,
        "effective_strategy": "wmma_comp_swa",
        "effective_min_rows": 16,
        "rows_one_always_gemv": True,
    }

    with benchmark.f16_prefill_strategy("tiled"):
        forced = _laguna_f16_prefill_configuration("hip_gfx1151")
    assert forced["effective_strategy"] == "tiled"
    assert forced["effective_min_rows"] == 2

    with benchmark.f16_prefill_strategy("wmma_comp_swa"):
        matrix = _laguna_f16_prefill_configuration("hip_gfx1151")
    assert matrix["effective_strategy"] == "wmma_comp_swa"
    assert matrix["effective_min_rows"] == 16

    with benchmark.f16_prefill_strategy("gemv"):
        disabled = _laguna_f16_prefill_configuration("hip_gfx1151")
    assert disabled["effective_strategy"] == "gemv"
    assert disabled["effective_min_rows"] is None


def test_target_ar_f16_strategy_cli_and_run_scope_restore_on_failure(monkeypatch):
    monkeypatch.setattr(benchmark.sys, "argv", ["laguna_target_ar_bench.py", "--f16-prefill-strategy", "gemv"])
    args = benchmark._parse_args()
    assert args.f16_prefill_strategy == "gemv"

    def fail_inside_scope(_args):
        assert benchmark.current_f16_prefill_strategy() == "gemv"
        raise RuntimeError("comparison failed")

    monkeypatch.setattr(benchmark, "_run", fail_inside_scope)
    with pytest.raises(RuntimeError, match="comparison failed"):
        benchmark.run(args)
    assert benchmark.current_f16_prefill_strategy() == "auto"


@pytest.mark.parametrize('passed', [True, False])
def test_timing_screen_never_grants_a_claim(passed):
    result = benchmark._timing_screen(passed)
    assert result['pass'] is passed and result['diagnostic_only']
    assert result['performance_claim'] is result['promotion_qualified'] is False
    assert result['status'] == ('timing_screen' if passed else 'failed_screen')


def test_promotion_gate_is_fail_closed_per_category() -> None:
    aggregate = {
        "bulk_vs_serial": {
            "16": {
                "prefill_speedup": 1.2,
                "decode_speedup": 1.0,
                "e2e_speedup": 1.1,
            },
            "32": {
                "prefill_speedup": 1.2,
                "decode_speedup": 0.99,
                "e2e_speedup": 1.1,
            },
        }
    }
    categories = {
        category: {
            "bulk_vs_serial": {
                "16": {
                    "prefill_speedup": 1.1,
                    "decode_speedup": 0.99,
                    "e2e_speedup": 1.05,
                },
                "32": {
                    "prefill_speedup": 1.1,
                    "decode_speedup": 1.01,
                    "e2e_speedup": 1.05,
                },
            }
        }
        for category in ("code", "general_en", "general_ja", "mixed_ja_en")
    }

    accepted = _promotion_gate(aggregate, categories, (16, 32))
    assert accepted["pass"] is True

    categories["general_ja"]["bulk_vs_serial"]["32"]["e2e_speedup"] = 0.97
    rejected = _promotion_gate(aggregate, categories, (16, 32))
    assert rejected["pass"] is False
    assert "general_ja:h32:e2e_speedup" in rejected["failed_checks"]


def test_iq3_signbit_schedule_cli_is_removed_after_clean_rejection(
    monkeypatch,
) -> None:
    monkeypatch.setattr(benchmark.sys, "argv", ["laguna_target_ar_bench.py"])
    assert benchmark._parse_args().iq3_c1_down_schedule is None

    monkeypatch.setattr(
        benchmark.sys,
        "argv",
        [
            "laguna_target_ar_bench.py",
            "--iq3-c1-down-schedule",
            "wave4_signbit_reduce",
        ],
    )
    with pytest.raises(SystemExit):
        benchmark._parse_args()


def test_iq3_wave10_fused_schedule_cli_keeps_explicit_wave4_rollback(
    monkeypatch,
) -> None:
    monkeypatch.setattr(benchmark.sys, "argv", ["laguna_target_ar_bench.py"])
    assert benchmark._parse_args().iq3_c1_down_schedule is None

    monkeypatch.setattr(
        benchmark.sys,
        "argv",
        [
            "laguna_target_ar_bench.py",
            "--iq3-c1-down-schedule",
            "wave4_reduce",
        ],
    )
    assert benchmark._parse_args().iq3_c1_down_schedule == "wave4_reduce"


def test_iq3_wave10_signbit_fused_schedule_cli_is_removed_after_clean_rejection(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        benchmark.sys,
        "argv",
        [
            "laguna_target_ar_bench.py",
            "--iq3-c1-down-schedule",
            "wave10_signbit_fused",
        ],
    )
    with pytest.raises(SystemExit):
        benchmark._parse_args()


def test_persistent_wave_top10_router_cli_is_removed_after_clean_rejection(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        benchmark.sys,
        "argv",
        ["laguna_target_ar_bench.py", "--enable-persistent-router-wave-top10"],
    )
    with pytest.raises(SystemExit):
        benchmark._parse_args()


def test_q6_local32_standalone_cli_is_removed_after_clean_rejection(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        benchmark.sys,
        "argv",
        ["laguna_target_ar_bench.py", "--enable-q6-local32-standalone"],
    )
    with pytest.raises(SystemExit):
        benchmark._parse_args()


def test_q4_lm_head_local32_fixed_metadata_cli_defaults_on_with_rollback(
    monkeypatch,
) -> None:
    monkeypatch.setattr(benchmark.sys, "argv", ["laguna_target_ar_bench.py"])
    assert not benchmark._parse_args().disable_q4_lm_head_local32_fixed_meta

    monkeypatch.setattr(
        benchmark.sys,
        "argv",
        ["laguna_target_ar_bench.py", "--disable-q4-lm-head-local32-fixed-meta"],
    )
    assert benchmark._parse_args().disable_q4_lm_head_local32_fixed_meta


def test_iq2_grid64_cli_is_defaults_on_with_explicit_disable(monkeypatch) -> None:
    monkeypatch.setattr(benchmark.sys, "argv", ["laguna_target_ar_bench.py"])
    assert not benchmark._parse_args().disable_iq2_grid64

    monkeypatch.setattr(
        benchmark.sys,
        "argv",
        ["laguna_target_ar_bench.py", "--disable-iq2-grid64"],
    )
    assert benchmark._parse_args().disable_iq2_grid64


def test_q5_fixed_metadata_cli_is_defaults_on_with_role_scoped_disable(
    monkeypatch,
) -> None:
    monkeypatch.setattr(benchmark.sys, "argv", ["laguna_target_ar_bench.py"])
    args = benchmark._parse_args()
    assert not args.disable_q5_fixed_meta_output
    assert not args.disable_q5_fixed_meta_query_gate

    monkeypatch.setattr(
        benchmark.sys,
        "argv",
        [
            "laguna_target_ar_bench.py",
            "--disable-q5-fixed-meta-output",
            "--disable-q5-fixed-meta-query-gate",
        ],
    )
    args = benchmark._parse_args()
    assert args.disable_q5_fixed_meta_output
    assert args.disable_q5_fixed_meta_query_gate


def test_q5_shared_fixed_metadata_cli_defaults_on_with_explicit_disable(
    monkeypatch,
) -> None:
    monkeypatch.setattr(benchmark.sys, "argv", ["laguna_target_ar_bench.py"])
    assert not benchmark._parse_args().disable_q5_shared_fixed_meta

    monkeypatch.setattr(
        benchmark.sys,
        "argv",
        ["laguna_target_ar_bench.py", "--disable-q5-shared-fixed-meta"],
    )
    assert benchmark._parse_args().disable_q5_shared_fixed_meta


def test_mixed_attention_projection_cli_defaults_on_with_explicit_disable(
    monkeypatch,
) -> None:
    monkeypatch.setattr(benchmark.sys, "argv", ["laguna_target_ar_bench.py"])
    assert not benchmark._parse_args().disable_mixed_q5_q6_attention

    monkeypatch.setattr(
        benchmark.sys,
        "argv",
        ["laguna_target_ar_bench.py", "--disable-mixed-q5-q6-attention"],
    )
    assert benchmark._parse_args().disable_mixed_q5_q6_attention


def test_mixed_local32_fixed_metadata_cli_defaults_on_with_explicit_disable(
    monkeypatch,
) -> None:
    monkeypatch.setattr(benchmark.sys, "argv", ["laguna_target_ar_bench.py"])
    assert not benchmark._parse_args().disable_mixed_local32_fixed_meta_attention

    monkeypatch.setattr(
        benchmark.sys,
        "argv",
        ["laguna_target_ar_bench.py", "--disable-mixed-local32-fixed-meta-attention"],
    )
    assert benchmark._parse_args().disable_mixed_local32_fixed_meta_attention


def test_mixed_q6_fixed_metadata_cli_defaults_on_with_explicit_disable(
    monkeypatch,
) -> None:
    monkeypatch.setattr(benchmark.sys, "argv", ["laguna_target_ar_bench.py"])
    assert not benchmark._parse_args().disable_mixed_q6_fixed_meta_attention

    monkeypatch.setattr(
        benchmark.sys,
        "argv",
        ["laguna_target_ar_bench.py", "--disable-mixed-q6-fixed-meta-attention"],
    )
    assert benchmark._parse_args().disable_mixed_q6_fixed_meta_attention


def test_no_laguna_bench_grants_a_speed_claim():
    import ast
    from pathlib import Path

    scripts = sorted(Path(benchmark.__file__).parent.glob("laguna_*.py"))
    claims, screens = [], set()
    for path in scripts:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Dict):
                claims += [f"{path.name}:{value.lineno}" for key, value in zip(node.keys, node.values, strict=True)
                           if isinstance(key, ast.Constant) and key.value == "performance_claim"
                           and not (isinstance(value, ast.Constant) and value.value is False)]
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "_timing_screen":
                screens.add(path.stem)
    assert not claims
    assert {"laguna_f16_prefill_bench", "laguna_swa_prefill_bench", "laguna_grouped_down_prefill_bench",
            "laguna_session_pool_bench", "laguna_q4_k_x8_exact_decode_bench"} <= screens
