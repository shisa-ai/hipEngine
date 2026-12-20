from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/qwen4exp_http_soak.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("qwen4exp_http_soak", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_post_validation_records_generated_ids_and_usable_stats() -> None:
    module = _load_module()
    validated = module._validated_output(
        status=200,
        generated_ids=[11, 12, 13],
        usage={"completion_tokens": 3},
    )
    assert validated["generated_token_ids"] == [11, 12, 13]
    assert validated["output_stats"]["damaged"] is False
    assert validated["output_stats"]["usable_length"] == 3
    assert validated["output_validation_error"] is None

    damaged = module._validated_output(
        status=200,
        generated_ids=[11, 12] + [200000] * 32,
        usage={"completion_tokens": 34},
    )
    assert damaged["output_stats"]["damaged"] is True
    assert damaged["output_stats"]["usable_length"] == 2

    missing = module._validated_output(
        status=200,
        generated_ids=None,
        usage={"completion_tokens": 3},
    )
    assert missing["output_validation_error"] is not None

    length_mismatch = module._validated_output(
        status=200,
        generated_ids=[11, 12],
        usage={"completion_tokens": 3},
    )
    assert "length" in length_mismatch["output_validation_error"]


def test_extract_generated_ids_reads_root_accounting_or_choice_payload() -> None:
    module = _load_module()
    body = {
        "hipengine": {"token_accounting": {"choice_generated_token_ids": [[7, 8]]}}
    }
    assert module._extract_generated_ids(body, {}) == [7, 8]
    assert module._extract_generated_ids(
        {},
        {"hipengine": {"generated_token_ids": [9, 10]}},
    ) == [9, 10]
    assert module._extract_generated_ids({}, {}) is None


def test_round_output_gate_skips_abandoned_and_refused_and_checks_successes() -> None:
    module = _load_module()
    good = {
        "ar_blocking": {
            "status": 200,
            "generated_token_ids": [1, 2, 3],
            "output_validation_error": None,
        },
        "mtp_blocking": {
            "status": 200,
            "generated_token_ids": [4, 5],
            "output_validation_error": None,
        },
        "stream_abandoned": {
            "status": 200,
            "abandoned": True,
            "generated_token_ids": None,
        },
        "refused_oversized": {"status": 400},
    }
    gate = module._round_output_gate(good)
    assert gate["passed"] is True
    assert gate["available"] is True
    assert gate["candidate"]["request_count"] == 2
    assert gate["checks"]["usable_length_ok"] is None

    damaged = dict(good)
    damaged["ar_blocking"] = {
        "status": 200,
        "generated_token_ids": [1, 2] + [200000] * 32,
        "output_validation_error": None,
    }
    assert module._round_output_gate(damaged)["passed"] is True

    single_damaged = {
        "ar_blocking": damaged["ar_blocking"],
    }
    assert module._round_output_gate(single_damaged)["passed"] is False

    missing_ids = dict(good)
    missing_ids["logprobs"] = {"status": 200}
    missing_gate = module._round_output_gate(missing_ids)
    assert missing_gate["passed"] is False
    assert missing_gate["checks"]["row_validation_ok"] is False
