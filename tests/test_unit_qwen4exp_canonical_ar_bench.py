from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "qwen4exp_canonical_ar_bench.py"
CATEGORIES = ("code", "general_en", "general_ja", "mixed_ja_en")


def test_host_metadata_uses_cached_compiler_without_spawning_hipcc(
    monkeypatch, tmp_path
) -> None:
    module = _load_script()
    version = tmp_path / "compiler.txt"
    version.write_text("HIP version: pinned\n")
    monkeypatch.setenv("HIPENGINE_COMPILER_VERSION_FILE", str(version))
    monkeypatch.setattr(module, "_rocm_platform_version", lambda: "test")

    def run(command, **kwargs):
        assert command[0] != "hipcc", "profiler must not spawn the compiler"
        return SimpleNamespace(stdout="active", stderr="")

    monkeypatch.setattr(module.subprocess, "run", run)
    read_text = Path.read_text
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda path, *args, **kwargs: "test-machine-id"
        if str(path) == "/etc/machine-id"
        else read_text(path, *args, **kwargs),
    )
    assert module._host_metadata()["hipcc_version"] == "HIP version: pinned"


def _load_script():
    spec = importlib.util.spec_from_file_location("qwen4exp_canonical_ar_bench", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _ByteTokenizer:
    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))


def _source_rows() -> list[dict[str, object]]:
    return [
        {
            "id": f"{category}_fixture",
            "category": category,
            "messages": [{"role": "user", "content": f"material for {category}"}],
        }
        for category in CATEGORIES
    ]


def test_build_fixture_covers_every_category_and_exact_shape() -> None:
    module = _load_script()
    fixture = module.build_fixture(
        tokenizer=_ByteTokenizer(),
        source_rows=_source_rows(),
        shapes=(64, 96),
        source_path=Path("suite.jsonl"),
        source_sha256="a" * 64,
        model_identity={"architecture": "qwen4exp"},
    )

    assert fixture["schema"] == 1
    assert fixture["shapes"] == [64, 96]
    assert len(fixture["cases"]) == 8
    assert {
        (row["category"], row["prompt_tokens"])
        for row in fixture["cases"]
    } == {(category, shape) for category in CATEGORIES for shape in (64, 96)}
    for row in fixture["cases"]:
        assert len(row["prompt_token_ids"]) == row["prompt_tokens"]
        assert row["prompt_token_ids_sha256"] == module.token_ids_sha256(
            row["prompt_token_ids"]
        )


def test_build_fixture_rejects_a_missing_category() -> None:
    module = _load_script()
    with pytest.raises(ValueError, match="missing canonical categories"):
        module.build_fixture(
            tokenizer=_ByteTokenizer(),
            source_rows=_source_rows()[:-1],
            shapes=(64,),
            source_path=Path("suite.jsonl"),
            source_sha256="b" * 64,
            model_identity={},
        )


def test_committed_fixture_is_pinned_and_valid() -> None:
    module = _load_script()
    fixture_path = (
        ROOT
        / "benchmarks"
        / "fixtures"
        / "qwen4exp_canonical_ar_p512_p1024_p4096.json"
    )
    fixture, digest = module.load_fixture(fixture_path)

    assert digest == "42b562bd8e9644bea5b8891c61633dce7f6e75daca64cf79e9cb45c432099da1"
    assert fixture["source"]["sha256"] == (
        "fac920be5e691fec2cb70fd8b7eedddab8926b89d6a1627f62ec4f441d86084a"
    )
    assert fixture["decode_transitions"] == 128
    assert fixture["shapes"] == [512, 1024, 4096]


def test_llamacpp_response_uses_128_transition_boundary() -> None:
    module = _load_script()
    case = {
        "id": "code-p512",
        "category": "code",
        "prompt_tokens": 512,
        "prompt_token_ids_sha256": "c" * 64,
    }
    response = {
        "tokens": list(range(129)),
        "tokens_evaluated": 512,
        "timings": {
            "prompt_n": 512,
            "prompt_ms": 1000.0,
            "predicted_n": 129,
            "predicted_ms": 2000.0,
        },
        "stop_type": "limit",
        "truncated": False,
    }

    row = module.llamacpp_response_sample(
        case=case,
        response=response,
        client_wall_s=3.1,
        repetition=2,
        expected_transitions=128,
    )

    assert row["prefill_tok_s"] == 512.0
    assert row["decode_transitions"] == 128
    assert row["decode_tok_s"] == 64.0
    assert row["output_token_count"] == 129
    assert row["output_token_ids_sha256"] == module.token_ids_sha256(range(129))


def test_llamacpp_response_rejects_missing_output_token() -> None:
    module = _load_script()
    with pytest.raises(ValueError, match="129 output token IDs"):
        module.llamacpp_response_sample(
            case={
                "id": "code-p512",
                "category": "code",
                "prompt_tokens": 512,
                "prompt_token_ids_sha256": "d" * 64,
            },
            response={
                "tokens": list(range(128)),
                "tokens_evaluated": 512,
                "timings": {
                    "prompt_n": 512,
                    "prompt_ms": 1000.0,
                    "predicted_n": 129,
                    "predicted_ms": 2000.0,
                },
            },
            client_wall_s=3.0,
            repetition=0,
            expected_transitions=128,
        )


def test_summarize_samples_reports_shape_rates_and_determinism() -> None:
    module = _load_script()
    samples = []
    for category_index, category in enumerate(CATEGORIES):
        digest = f"{category_index:064x}"
        for repetition in range(3):
            samples.append(
                {
                    "case_id": f"{category}-p512",
                    "category": category,
                    "prompt_tokens": 512,
                    "repetition": repetition,
                    "prefill_ms": 1000.0 + category_index,
                    "prefill_tok_s": 512000.0 / (1000.0 + category_index),
                    "decode_ms": 2000.0 + category_index,
                    "decode_transitions": 128,
                    "decode_tok_s": 128000.0 / (2000.0 + category_index),
                    "client_wall_s": 3.0,
                    "output_token_ids_sha256": digest,
                    "output_token_count": 129,
                }
            )

    summary = module.summarize_samples(samples)

    assert summary["all_cases_deterministic"] is True
    assert summary["shapes"]["512"]["sample_count"] == 12
    assert summary["shapes"]["512"]["case_count"] == 4
    assert summary["shapes"]["512"]["prefill_tok_s_weighted"] > 500
    assert summary["shapes"]["512"]["decode_tok_s_weighted"] > 60


def test_summarize_samples_reports_decode_host_device_split_when_present() -> None:
    """The split is reported only for rows that carry it, and it sums, not averages."""
    module = _load_script()
    samples = []
    for repetition in range(2):
        samples.append(
            {
                "case_id": "code-p512",
                "category": "code",
                "prompt_tokens": 512,
                "repetition": repetition,
                "prefill_ms": 1000.0,
                "prefill_tok_s": 512.0,
                "decode_ms": 1280.0,
                "decode_transitions": 128,
                "decode_tok_s": 100.0,
                "client_wall_s": 2.28,
                "output_token_ids_sha256": "0" * 64,
                "output_token_count": 129,
                "prefill_host_enqueue_ms": 900.0,
                "prefill_device_drain_ms": 100.0,
                "decode_host_enqueue_ms": 640.0,
                "decode_device_drain_ms": 640.0,
            }
        )

    summary = module.summarize_samples(samples)

    shape = summary["shapes"]["512"]
    assert shape["decode_host_enqueue_ms_per_step"] == pytest.approx(5.0)
    assert shape["decode_device_drain_ms_per_step"] == pytest.approx(5.0)
    assert shape["decode_host_enqueue_share"] == pytest.approx(0.5)
    assert shape["prefill_host_enqueue_share"] == pytest.approx(0.9)
    # Rows without the split (llama.cpp, older artifacts) must not grow the keys.
    without_split = dict(samples[0])
    for key in (
        "prefill_host_enqueue_ms",
        "prefill_device_drain_ms",
        "decode_host_enqueue_ms",
        "decode_device_drain_ms",
    ):
        without_split.pop(key)
    plain = module.summarize_samples([without_split])["shapes"]["512"]
    assert "decode_host_enqueue_ms_per_step" not in plain
    assert "prefill_host_enqueue_share" not in plain


def test_capture_kwargs_full_is_empty_and_compact_matches_the_generator() -> None:
    module = _load_script()
    from hipengine.generation.qwen4_exp_gguf import (
        _qwen4_exp_compact_prefill_kwargs,
        _qwen4_exp_compact_step_kwargs,
    )

    assert module._capture_kwargs("full") == ({}, {})
    prefill, step = module._capture_kwargs("compact")
    assert prefill == dict(_qwen4_exp_compact_prefill_kwargs())
    assert step == dict(_qwen4_exp_compact_step_kwargs())
    assert step["token_id_resident"] is True
    with pytest.raises(ValueError):
        module._capture_kwargs("other")


def test_hipengine_parser_accepts_capture_mode(tmp_path: Path) -> None:
    module = _load_script()
    parser = module.build_parser()
    default = parser.parse_args(
        ["hipengine", "--model-root", str(tmp_path), "--output", str(tmp_path / "o.json")]
    )
    assert default.capture_mode == "full"
    assert default.backend == "hip_gfx1151"
    compact = parser.parse_args(
        [
            "hipengine", "--model-root", str(tmp_path), "--output", str(tmp_path / "o.json"),
            "--capture-mode", "compact", "--backend", "hip_gfx1100",
        ]
    )
    assert compact.capture_mode == "compact"
    assert compact.backend == "hip_gfx1100"


def test_llamacpp_startup_default_covers_large_model_load(tmp_path: Path) -> None:
    module = _load_script()
    args = module.build_parser().parse_args(
        [
            "llamacpp",
            "--server-bin",
            str(tmp_path / "llama-server"),
            "--model",
            str(tmp_path / "model.gguf"),
            "--engine-label",
            "probe",
            "--output",
            str(tmp_path / "result.json"),
            "--server-log",
            str(tmp_path / "server.log"),
        ]
    )

    assert args.startup_timeout == 1800.0


def test_rocm_platform_falls_back_to_rocm_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_script()

    def missing_distribution(_name: str) -> str:
        raise module.importlib.metadata.PackageNotFoundError

    monkeypatch.setattr(module.importlib.metadata, "version", missing_distribution)
    monkeypatch.setattr(
        module.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(stdout="10.0.0\n", stderr=""),
    )

    assert module._rocm_platform_version() == "10.0.0"


def test_process_memory_snapshot_reports_required_fields() -> None:
    snapshot = _load_script()._process_memory_snapshot()

    assert set(snapshot) == {
        "rss_bytes", "rss_anon_bytes", "rss_file_bytes",
        "host_mem_available_bytes", "host_mem_free_bytes", "host_swap_free_bytes",
        "process_read_bytes", "minor_faults", "major_faults",
    }
    assert all(isinstance(value, int) and value >= 0 for value in snapshot.values())


def test_hipengine_parser_accepts_case_filter(tmp_path: Path) -> None:
    module = _load_script()
    args = module.build_parser().parse_args(
        [
            "hipengine", "--model-root", str(tmp_path / "model"),
            "--output", str(tmp_path / "out.json"),
            "--case-id", "code-p512", "code-p4096", "--ple-telemetry",
            "--ple-random-access", "auto", "--execution-profile", "strict",
        ]
    )
    assert args.case_id == ["code-p512", "code-p4096"]
    assert args.ple_cache_mode == "warm"
    assert args.ple_telemetry is True
    assert args.ple_random_access == "auto"
    assert args.execution_profile == "strict"


def test_compare_rejects_different_case_sets(tmp_path: Path) -> None:
    module = _load_script()
    paths = []
    for engine, case_id in (("one", "code-p512"), ("two", "general_en-p512")):
        path = tmp_path / f"{engine}.json"
        path.write_text(
            json.dumps(
                {
                    "status": "completed",
                    "engine": engine,
                    "fixture_sha256": "f" * 64,
                    "samples": [{"case_id": case_id}],
                    "summary": {},
                }
            )
        )
        paths.append(path)

    with pytest.raises(ValueError, match="identical non-empty case sets"):
        module.compare_engine_artifacts(paths)


def test_hipengine_parser_accepts_host_profile(tmp_path: Path) -> None:
    module = _load_script()
    parser = module.build_parser()
    default = parser.parse_args(
        ["hipengine", "--model-root", str(tmp_path), "--output", str(tmp_path / "o.json")]
    )
    assert default.host_profile is False
    enabled = parser.parse_args(
        [
            "hipengine", "--model-root", str(tmp_path), "--output", str(tmp_path / "o.json"),
            "--host-profile",
        ]
    )
    assert enabled.host_profile is True


class _HostProfileRunner:
    """Minimal runner stub: reset/prefill/step plus a device_synchronize no-op."""

    class _Runtime:
        @staticmethod
        def device_synchronize() -> None:
            return None

    def __init__(self) -> None:
        self.runtime = self._Runtime()
        self.calls = {"reset": 0, "prefill": 0, "step": 0}

    def reset(self) -> None:
        self.calls["reset"] += 1

    def prefill(self, token_ids: list[int], **_kwargs: Any) -> Any:
        self.calls["prefill"] += 1
        assert token_ids == [1, 2, 3]
        return type("R", (), {"token_id": 7})()

    def step(self, token_id: int, **_kwargs: Any) -> Any:
        self.calls["step"] += 1
        return type("R", (), {"token_id": token_id + 1})()


def test_host_profile_resets_first_and_attributes_the_decode_loop() -> None:
    module = _load_script()
    runner = _HostProfileRunner()
    profile = module._hipengine_host_profile(
        runner,
        case={"id": "code-p512", "prompt_token_ids": [1, 2, 3]},
        transitions=16,
        step_kwargs={"token_id_resident": True},
    )
    # The pass must not grow the measured sequence, so it resets first.
    assert runner.calls["reset"] == 1
    assert runner.calls["prefill"] == 1
    assert runner.calls["step"] == 16
    assert profile["case_id"] == "code-p512"
    assert profile["transitions"] == 16
    assert profile["total_s"] > 0.0
    assert profile["entries"], "a profiled pass must record at least one entry"
    shares = [entry["share"] for entry in profile["entries"]]
    assert shares == sorted(shares, reverse=True)
    # The loop itself has to appear; `step` is what the attribution is about.
    assert any("_loop" in entry["function"] for entry in profile["entries"])


class _StubTokenizer:
    """Deterministic stand-in for the GGUF tokenizer used by the openai adapter."""

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        return [ord(character) for character in text]

    def decode(self, token_ids: Any) -> str:
        return "".join(chr(int(token_id)) for token_id in token_ids)


def _openai_case() -> dict[str, Any]:
    return {
        "id": "code-p512",
        "category": "code",
        "prompt_tokens": 5,
        "prompt_token_ids": [104, 101, 108, 108, 111],  # decodes to "hello"
        "prompt_token_ids_sha256": "0" * 64,
    }


def _gufo_style_response() -> dict[str, Any]:
    return {
        "choices": [{"text": "ok!", "index": 0, "finish_reason": "length"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3},
        "timings": {
            "prompt_n": 5,
            "prompt_ms": 40.0,
            "predicted_n": 3,
            "predicted_ms": 60.0,
            "cache_n": 0,
            "predicted_per_second": 50.0,
        },
    }


def test_openai_completions_payload_per_adapter() -> None:
    module = _load_script()
    gufo = module.openai_completions_payload("gufo", "text", 128)
    assert gufo == {
        "prompt": "text", "max_tokens": 129, "temperature": 0.0,
        "ignore_eos": True, "cache_prompt": False,
    }
    kyojin = module.openai_completions_payload("kyojin", "text", 128)
    assert kyojin["cache_prompt"] is False
    assert kyojin["return_token_ids"] is True
    assert kyojin["max_tokens"] == 129
    assert kyojin["temperature"] == 0.0
    with pytest.raises(ValueError):
        module.openai_completions_payload("unknown", "text", 128)


def test_openai_rejected_controls_are_not_silently_removed(monkeypatch) -> None:
    import io
    import urllib.error

    module = _load_script()
    calls = []

    def post(*args):
        calls.append(args)
        raise urllib.error.HTTPError(
            "http://localhost", 400, "Bad Request", {},
            io.BytesIO(b"unsupported temperature"),
        )

    monkeypatch.setattr(module, "_post_json", post)
    with pytest.raises(urllib.error.HTTPError):
        module._post_openai_completion(
            "localhost", 8080,
            module.openai_completions_payload("gufo", "text", 128), 10,
        )
    assert len(calls) == 1


def test_openai_response_sample_retokenizes_text_output() -> None:
    module = _load_script()
    row = module.openai_response_sample(
        adapter="gufo",
        tokenizer=_StubTokenizer(),
        case=_openai_case(),
        response=_gufo_style_response(),
        client_wall_s=0.5,
        repetition=0,
        expected_transitions=128,
    )
    assert row["output_ids_source"] == "text_retokenized"
    assert row["output_token_ids"] == [111, 107, 33]
    assert row["prefill_tok_s"] == pytest.approx(1000.0 * 5 / 40.0)
    assert row["decode_transitions"] == 2
    assert row["decode_tok_s"] == pytest.approx(1000.0 * 2 / 60.0)
    assert row["decode_truncated"] is True
    assert row["cached_prompt_tokens"] == 0
    assert row["prompt_token_ids_sha256"] == "0" * 64


def test_openai_response_sample_prefers_returned_token_ids() -> None:
    module = _load_script()
    response = _gufo_style_response()
    response["token_ids"] = [10, 11, 12, 13]
    response["timings"]["predicted_n"] = 4
    response["usage"]["completion_tokens"] = 4
    row = module.openai_response_sample(
        adapter="kyojin",
        tokenizer=_StubTokenizer(),
        case=_openai_case(),
        response=response,
        client_wall_s=0.5,
        repetition=0,
        expected_transitions=3,
    )
    assert row["output_ids_source"] == "return_token_ids"
    assert row["output_token_ids"] == [10, 11, 12, 13]
    assert row["decode_transitions"] == 3
    assert row["decode_truncated"] is False


def test_openai_retokenized_count_does_not_change_timing_denominator() -> None:
    module = _load_script()
    response = _gufo_style_response()
    response["choices"][0]["text"] = "abcdef"
    row = module.openai_response_sample(
        adapter="gufo", tokenizer=_StubTokenizer(), case=_openai_case(),
        response=response, client_wall_s=0.5, repetition=0, expected_transitions=2,
    )
    assert row["output_token_count"] == 3
    assert row["output_id_count"] == 6
    assert row["output_ids_exact"] is False
    assert row["decode_transitions"] == 2
    assert row["decode_tok_s"] == pytest.approx(1000.0 * 2 / 60.0)


@pytest.mark.parametrize("change,match", [
    ({"predicted_n": 0}, "predicted_n"),
    ({"predicted_ms": 0}, "predicted_ms"),
    ({"predicted_ms": float("nan")}, "predicted_ms"),
    ({"prompt_ms": float("inf")}, "prompt_ms"),
    ({"cache_n": 1}, "cached"),
])
def test_openai_response_rejects_invalid_canonical_timing(change, match) -> None:
    module = _load_script()
    response = _gufo_style_response()
    response["timings"].update(change)
    with pytest.raises(ValueError, match=match):
        module.openai_response_sample(
            adapter="gufo", tokenizer=_StubTokenizer(), case=_openai_case(),
            response=response, client_wall_s=0.5, repetition=0, expected_transitions=2,
        )


@pytest.mark.parametrize("field", ["usage", "token_ids"])
def test_openai_response_rejects_inconsistent_output_counts(field) -> None:
    module = _load_script()
    response = _gufo_style_response()
    if field == "usage":
        response["usage"]["completion_tokens"] = 4
    else:
        response["token_ids"] = [10, 11, 12, 13]
    with pytest.raises(ValueError, match="count"):
        module.openai_response_sample(
            adapter="gufo", tokenizer=_StubTokenizer(), case=_openai_case(),
            response=response, client_wall_s=0.5, repetition=0, expected_transitions=2,
        )


def test_openai_response_sample_rejects_prompt_token_mismatch() -> None:
    module = _load_script()
    response = _gufo_style_response()
    response["timings"]["prompt_n"] = 6
    with pytest.raises(ValueError, match="evaluated 6 prompt tokens"):
        module.openai_response_sample(
            adapter="gufo",
            tokenizer=_StubTokenizer(),
            case=_openai_case(),
            response=response,
            client_wall_s=0.5,
            repetition=0,
            expected_transitions=128,
        )


def test_openai_response_sample_falls_back_to_usage_prompt_tokens() -> None:
    module = _load_script()
    response = _gufo_style_response()
    del response["timings"]["prompt_n"]
    row = module.openai_response_sample(
        adapter="gufo",
        tokenizer=_StubTokenizer(),
        case=_openai_case(),
        response=response,
        client_wall_s=0.5,
        repetition=0,
        expected_transitions=128,
    )
    assert row["prompt_tokens"] == 5


def test_openai_case_text_flags_round_trip_mismatch() -> None:
    module = _load_script()

    class _LossyTokenizer(_StubTokenizer):
        def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
            return [byte + 1 for byte in text.encode("utf-8")]  # different id space than decode

    exact_text, exact = module._openai_case_text(_StubTokenizer(), _openai_case())
    assert exact is True
    assert exact_text == "hello"
    _, mismatch = module._openai_case_text(_LossyTokenizer(), _openai_case())
    assert mismatch is False


def _comparison_artifact(tmp_path: Path, engine: str, samples: list[dict[str, Any]], **extra: Any) -> Path:
    path = tmp_path / f"{engine}.json"
    payload: dict[str, Any] = {
        "status": "completed",
        "engine": engine,
        "fixture_sha256": "f" * 64,
        "samples": samples,
        "summary": {},
    }
    payload.update(extra)
    path.write_text(json.dumps(payload))
    return path


def _comparison_sample(case_id: str, digest: str = "a" * 64) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "category": "code",
        "prompt_tokens": 512,
        "prompt_token_ids_sha256": "0" * 64,
        "repetition": 0,
        "prefill_ms": 100.0,
        "prefill_tok_s": 5120.0,
        "decode_ms": 1000.0,
        "decode_transitions": 128,
        "decode_tok_s": 128.0,
        "client_wall_s": 1.0,
        "output_token_ids_sha256": digest,
    }


def test_compare_retokenized_hashes_do_not_establish_exact_output(tmp_path: Path) -> None:
    module = _load_script()
    exact = _comparison_sample("code-p512")
    retokenized = {**exact, "output_ids_source": "text_retokenized"}
    result = module.compare_engine_artifacts([
        _comparison_artifact(tmp_path, "one", [exact]),
        _comparison_artifact(tmp_path, "two", [retokenized]),
    ])
    case = result["cross_engine_outputs"]["cases"]["code-p512"]
    assert case["output_hashes_equal"] is True
    assert case["all_engines_exact"] is None
    assert result["cross_engine_outputs"]["all_cases_exact"] is None
    assert result["cross_engine_outputs"]["exact_case_count"] == 0


def test_compare_intersection_requires_declared_disqualification(tmp_path: Path) -> None:
    module = _load_script()
    paths = [
        _comparison_artifact(
            tmp_path, "one", [_comparison_sample("code-p512"), _comparison_sample("general_en-p512")]
        ),
        _comparison_artifact(
            tmp_path,
            "two",
            [_comparison_sample("code-p512")],
            disqualified_cases=[{"case_id": "general_en-p512", "reason": "round-trip mismatch"}],
        ),
    ]
    with pytest.raises(ValueError, match="do not contain identical non-empty case sets"):
        module.compare_engine_artifacts(paths)
    with pytest.raises(ValueError, match="does not declare as disqualified"):
        module.compare_engine_artifacts(
            [
                paths[0],
                _comparison_artifact(tmp_path, "three", [_comparison_sample("code-p512")]),
            ],
            allow_case_intersection=True,
        )


def test_compare_intersection_excludes_declared_cases_with_reason(tmp_path: Path) -> None:
    module = _load_script()
    paths = [
        _comparison_artifact(
            tmp_path, "one", [_comparison_sample("code-p512"), _comparison_sample("general_en-p512")]
        ),
        _comparison_artifact(
            tmp_path,
            "two",
            [_comparison_sample("code-p512")],
            disqualified_cases=[{"case_id": "general_en-p512", "reason": "round-trip mismatch"}],
        ),
    ]
    result = module.compare_engine_artifacts(paths, allow_case_intersection=True)
    assert result["compared_case_ids"] == ["code-p512"]
    assert result["excluded_cases"] == {
        "two": [{"case_id": "general_en-p512", "reason": "round-trip mismatch"}]
    }
    assert result["cross_engine_outputs"]["case_count"] == 1
    assert result["cross_engine_outputs"]["all_cases_exact"] is True
    # "one" measured a case outside the intersection, so its aggregate is
    # recomputed; "two" measured exactly the intersection and reuses its own.
    assert result["engines"]["one"]["summary_basis"] == "compared_case_intersection"
    assert result["engines"]["two"]["summary_basis"] == "engine_artifact"


def test_compare_intersection_recomputes_summary_for_partial_engine(tmp_path: Path) -> None:
    module = _load_script()
    # The realistic pass-1 shape: "one" measures both cases, "two" measures
    # one and declares the other disqualified. The comparison runs over the
    # intersection and "one"'s aggregate is recomputed to that basis.
    paths = [
        _comparison_artifact(
            tmp_path, "one", [_comparison_sample("code-p512"), _comparison_sample("general_en-p512", "b" * 64)]
        ),
        _comparison_artifact(
            tmp_path,
            "two",
            [_comparison_sample("code-p512")],
            disqualified_cases=[{"case_id": "general_en-p512", "reason": "round-trip mismatch"}],
        ),
    ]
    result = module.compare_engine_artifacts(paths, allow_case_intersection=True)
    assert result["engines"]["one"]["summary_basis"] == "compared_case_intersection"
    assert result["engines"]["one"]["summary"]["sample_count"] == 1
    assert result["engines"]["two"]["summary_basis"] == "engine_artifact"
    # The excluded case never enters the correctness verdict.
    assert result["cross_engine_outputs"]["all_cases_exact"] is True
    assert result["cross_engine_outputs"]["case_count"] == 1
