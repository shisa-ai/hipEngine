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

    def test_build_attempts_preserve_missing_and_report_positive(self):
        c = capture()
        metric = 'build.library_load_attempts'
        with patch('audit.hipaudit.perflint.report.collect_trace', return_value=self.trace()):
            missing = assemble(c, '/tmp/fixture', 'decode')
            self.assertIsNone(next(o['value'] for o in missing['observations'] if o['metric'] == metric))
            c['samples'][0]['build_activity'] = {'decode': {metric: 2}}
            observed = assemble(c, '/tmp/fixture', 'decode')
            item = next(o for o in observed['observations'] if o['metric'] == metric)
            self.assertEqual(item['value'], 2)
            self.assertEqual(item['coverage'], 'partial')
            self.assertIn('PERF006', [f['rule_id'] for f in observed['findings']])

    def test_actual_route_requires_same_process_trace(self):
        trace = self.trace()
        with patch("audit.hipaudit.perflint.report.collect_trace", return_value=trace):
            report = assemble(capture(), "/tmp/fixture", "decode")
            self.assertTrue(report["scenario"]["route_observed"])
            self.assertEqual(report["work"]["useful_tokens"], 2)
            self.assertEqual(report["scenario"]["route"], "gguf_packed_ar_execution_manifest:decode")
            trace["windows"][0]["Process_Id"] = "13"
            with self.assertRaisesRegex(ValueError, "process"): assemble(capture(), "/tmp/fixture", "decode")

    def test_route_evidence_missing_repaired_and_untraced_control(self):
        from audit.hipaudit.perflint.records import measurement_validity
        c = capture()
        c['source_changed_during_capture'] = False
        trace = self.trace()
        trace['kernels'] = []
        with patch('audit.hipaudit.perflint.report.collect_trace', return_value=trace):
            missing = assemble(c, '/tmp/fixture', 'decode')
        self.assertFalse(missing['scenario']['route_observed'])
        self.assertIn('PERF014', {f['rule_id'] for f in missing['findings']})
        self.assertNotEqual(measurement_validity(missing), 'invalid')
        trace['kernels'] = [{'name': 'k'}]
        with patch('audit.hipaudit.perflint.report.collect_trace', return_value=trace):
            repaired = assemble(c, '/tmp/fixture', 'decode')
        self.assertTrue(repaired['scenario']['route_observed'])
        self.assertNotIn('PERF014', {f['rule_id'] for f in repaired['findings']})
        import tempfile
        with tempfile.TemporaryDirectory() as empty_trace:
            untraced = assemble(c, empty_trace, 'decode')
        self.assertFalse(untraced['scenario']['route_observed'])
        self.assertNotEqual(measurement_validity(untraced), 'invalid')
        self.assertTrue(untraced['work_valid'])

    def test_missing_source_stability_is_unknown_not_observed_change(self):
        from audit.hipaudit.perflint.records import measurement_validity
        c = capture()
        with patch('audit.hipaudit.perflint.report.collect_trace', return_value=self.trace()):
            unknown = assemble(c, '/tmp/fixture', 'decode')
            self.assertIsNone(unknown['source_changed_during_capture'])
            self.assertEqual(measurement_validity(unknown), 'unknown')
            c['source_changed_during_capture'] = True
            changed = assemble(c, '/tmp/fixture', 'decode')
            self.assertEqual(measurement_validity(changed), 'invalid')

    def test_mismatched_work_window_count_is_rejected(self):
        trace = self.trace(); trace["windows"] *= 2
        with patch("audit.hipaudit.perflint.report.collect_trace", return_value=trace):
            with self.assertRaisesRegex(ValueError, "window count"): assemble(capture(), "/tmp/fixture", "decode")

    def test_disabled_capture_cannot_report_false_zero_work(self):
        c = capture(); c["collector_mode"] = "disabled"
        with self.assertRaisesRegex(ValueError, "no phase work"):
            assemble(c, "/tmp/fixture", "decode")

    def test_schedule_identity_is_preserved_without_raw_prompt(self):
        c = capture()
        c.update(prompt_token_ids=[1, 2], decode_tokens=2, prefix_cache='off')
        c['samples'][0]['generated_token_ids'] = [[3, 4], [3, 4]]
        with patch('audit.hipaudit.perflint.report.collect_trace', return_value=self.trace()):
            first = assemble(c, '/tmp/fixture', 'decode')
            c['prompt_token_ids'] = [2, 1]
            second = assemble(c, '/tmp/fixture', 'decode')
        self.assertNotEqual(first['workload_identity'], second['workload_identity'])
        self.assertNotIn('prompt_token_ids', first['workload_identity'])
        self.assertEqual(first['capture_run_id'], 'r')

    def test_binding_rejects_same_shape_different_prompt(self):
        from audit.hipaudit.perflint.report import bind_quality_capture
        c = capture()
        c.update(prompt_token_ids=[1, 2], decode_tokens=2, prefix_cache='off',
                 source_changed_during_capture=False, diagnostic_mutation='none',
                 builds=[{'sha256': 'fixture'}], variant_manifest={'fixture': True})
        c['samples'][0]['generated_token_ids'] = [[3, 4], [3, 4]]
        with patch('audit.hipaudit.perflint.report.collect_trace', return_value=self.trace()):
            run = assemble(c, '/tmp/fixture', 'decode')
        c['collector_mode'] = 'quality'
        self.assertEqual(bind_quality_capture(run, c)['status'], 'observed')
        self.assertFalse(bind_quality_capture(run, c)['eligible_for_performance_claim'])
        c['prompt_token_ids'] = [2, 1]
        self.assertEqual(bind_quality_capture(run, c)['status'], 'unknown')

    def test_legacy_capture_is_not_claimed_observed(self):
        old = capture(); old.pop("process_id")
        with patch("audit.hipaudit.perflint.report.collect_trace", return_value=self.trace()):
            self.assertFalse(assemble(old, "/tmp/fixture", "decode")["scenario"]["route_observed"])
