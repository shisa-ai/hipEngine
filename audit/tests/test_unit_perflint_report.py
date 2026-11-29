"""Reports must bind trace process and window counts to observed workload."""
import unittest
from unittest.mock import patch

from audit.hipaudit.perflint.report import assemble


def capture():
    return {"kind": "perflint_owner_capture", "run_id": "r", "process_id": 12,
            "source": {"commit": "a"}, "builds": [], "environment": {"host": "fixture"},
            "samples": [{"work": {"decode": {"logical_steps": 1, "active_rows": 2}},
                         "manifests": [{"kind": "gguf_packed_ar_execution_manifest", "mode": "decode"}]}],
            "model": {"fingerprint": "fixture"}, "quant": "q4", "profile": "production",
            "shape": {"batch_width": 2}, "entry_point": "LLM.generate_detailed",
            "work_valid": True, "same_schedule_repeat_equal": True,
            "variant_manifest": {}, "route_snapshot": {"runner": {"routes": {"fallback_reasons": {}}}},
            "correctness": {"status": "unknown", "references": []}}


class ReportTest(unittest.TestCase):
    def trace(self):
        return {"windows": [{"Process_Id": "12"}], "kernels": [{"name": "k"}], "observations": []}

    def test_actual_route_requires_same_process_trace(self):
        trace = self.trace()
        with patch("audit.hipaudit.perflint.report.collect_trace", return_value=trace):
            report = assemble(capture(), "/tmp/fixture", "decode")
            self.assertTrue(report["scenario"]["route_observed"])
            self.assertEqual(report["work"]["useful_tokens"], 2)
            self.assertEqual(report["scenario"]["route"], "gguf_packed_ar_execution_manifest:decode")
            trace["windows"][0]["Process_Id"] = "13"
            with self.assertRaisesRegex(ValueError, "process"): assemble(capture(), "/tmp/fixture", "decode")

    def test_mismatched_work_window_count_is_rejected(self):
        trace = self.trace(); trace["windows"] *= 2
        with patch("audit.hipaudit.perflint.report.collect_trace", return_value=trace):
            with self.assertRaisesRegex(ValueError, "window count"): assemble(capture(), "/tmp/fixture", "decode")

    def test_disabled_capture_cannot_report_false_zero_work(self):
        c = capture(); c["collector_mode"] = "disabled"
        with self.assertRaisesRegex(ValueError, "no phase work"):
            assemble(c, "/tmp/fixture", "decode")

    def test_legacy_capture_is_not_claimed_observed(self):
        old = capture(); old.pop("process_id")
        with patch("audit.hipaudit.perflint.report.collect_trace", return_value=self.trace()):
            self.assertFalse(assemble(old, "/tmp/fixture", "decode")["scenario"]["route_observed"])
