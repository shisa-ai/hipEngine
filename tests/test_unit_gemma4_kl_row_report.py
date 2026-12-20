import json

import numpy as np

from scripts import gemma4_kl_row_report as report


def test_row_report_emits_position_buckets(tmp_path, monkeypatch, capsys):
    baseline = np.tile([2.0, 1.0, 0.0], (20, 1)).astype(np.float32)
    candidate = baseline.copy()
    candidate[17] = [0.0, 1.0, 2.0]
    base_path = tmp_path / "base.npz"
    cand_path = tmp_path / "cand.npz"
    np.savez(base_path, logits=baseline)
    np.savez(cand_path, logits=candidate)
    monkeypatch.setattr(
        "sys.argv", ["gemma4_kl_row_report.py", str(base_path), str(cand_path)]
    )
    assert report.main() == 0
    output = capsys.readouterr().out
    payload, _ = json.JSONDecoder().raw_decode(output.lstrip())
    assert payload["position_buckets"]["0-16"]["rows"] == 16
    assert payload["position_buckets"]["16-64"]["rows"] == 4
    assert payload["position_buckets"]["16-64"]["mean_kl"] > 0.0
    assert payload["position_buckets_definition"][-1]["label"] == "512+"
