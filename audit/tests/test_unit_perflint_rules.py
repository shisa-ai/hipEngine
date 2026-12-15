"""Bad, repaired and legitimate controls for warm structural advisories."""
import copy
import unittest
from types import SimpleNamespace

from audit.hipaudit.perflint.capture import PhaseWindows
from audit.hipaudit.perflint.records import observation
from audit.hipaudit.perflint.rules import evaluate, scaling
from audit.tests.test_unit_perflint_census import run_record


class MutationTest(unittest.TestCase):
    def test_clear_amplification_requires_scoped_scratch_accounting(self):
        r = run_record()
        item = observation('memory.cleared_bytes', 4096, 'bytes')
        item.update(role='discardable_scratch', correlation='scratch-update-1', required_clear_bytes=64)
        r['observations'] = [item]
        self.assertEqual([f['rule_id'] for f in evaluate(r)], ['PERF019'])
        item['value'] = 64
        self.assertEqual(evaluate(r), [])
        item['value'] = 4096
        for role in ('security_clear', 'required_initialization', 'diagnostics', None):
            item['role'] = role
            self.assertEqual(evaluate(r), [])
        item['role'] = 'discardable_scratch'
        for required in (None, -1, True, 4097):
            item['required_clear_bytes'] = required
            self.assertEqual(evaluate(r), [])
        item['required_clear_bytes'] = 64
        item.pop('correlation')
        self.assertEqual(evaluate(r), [])

    def test_intermediate_copy_requires_role_and_correlation(self):
        r = run_record()
        item = observation("copy.intermediate_roundtrip_bytes", 1024, "bytes")
        item.update(role="intermediate", correlation="tensor-7")
        r["observations"] = [item]
        self.assertEqual(evaluate(r)[0]["rule_id"], "PERF004")
        for role in ("required_output", "cpu_reference", "diagnostics", None):
            control = copy.deepcopy(r); control["observations"][0]["role"] = role
            self.assertEqual(evaluate(control), [])
        item["value"] = 0
        self.assertEqual(evaluate(r), [])

    def test_repeated_invariant_pack_requires_identity_and_reuse_contract(self):
        r = run_record()
        item = observation('packing.executions', 3, 'count')
        item.update(role='invariant', correlation='weights-generation-7')
        r['observations'] = [item]
        self.assertEqual([f['rule_id'] for f in evaluate(r)], ['PERF010'])
        for role in ('new_input', 'invalidation', 'memory_tradeoff', 'diagnostics', None):
            control = copy.deepcopy(r)
            control['observations'][0]['role'] = role
            self.assertEqual(evaluate(control), [])
        for value in (0, 1):
            control = copy.deepcopy(r)
            control['observations'][0]['value'] = value
            self.assertEqual(evaluate(control), [])
        item.pop('correlation')
        self.assertEqual(evaluate(r), [])

    def test_allocation_mutation_and_pool_growth_control(self):
        r = run_record(); r["observations"] = [observation("hip.allocations", 8, "count")]
        self.assertEqual(evaluate(r)[0]["rule_id"], "PERF006")
        r["observations"][0]["role"] = "pool_growth"
        self.assertEqual(evaluate(r), [])
        r["observations"][0].pop("role"); r["observations"][0]["value"] = 0
        self.assertEqual(evaluate(r), [])

    def test_warm_build_setup_bad_repaired_and_legitimate_controls(self):
        for metric in ('build.compilations', 'build.library_loads', 'build.symbol_bindings',
                       'build.compiler_process_attempts', 'build.library_load_attempts'):
            r = run_record()
            r['observations'] = [observation(metric, 2, 'count')]
            self.assertEqual([f['rule_id'] for f in evaluate(r)], ['PERF006'])
            for role in ('pool_growth', 'recovery', 'diagnostics'):
                control = copy.deepcopy(r)
                control['observations'][0]['role'] = role
                self.assertEqual(evaluate(control), [])
            warmup = copy.deepcopy(r)
            warmup['observations'][0]['region'] = 'warmup.decode'
            self.assertEqual(evaluate(warmup), [])
            r['observations'][0]['value'] = 0
            self.assertEqual(evaluate(r), [])
            r['observations'][0].update(value=None, coverage='unavailable')
            self.assertEqual(evaluate(r), [])

    def test_sync_mutation_repair_and_required_wait_controls(self):
        for metric in ("hip.device_sync", "hip.stream_sync", "hip.event_sync"):
            r = run_record()
            r["observations"] = [observation(metric, 4, "count")]
            self.assertEqual([f["rule_id"] for f in evaluate(r)], ["PERF007"])
            for role in ("required_output", "control_metadata", "diagnostics", "recovery"):
                control = copy.deepcopy(r)
                control["observations"][0]["role"] = role
                self.assertEqual(evaluate(control), [])
            warmup = copy.deepcopy(r)
            warmup["observations"][0]["region"] = "warmup.decode"
            self.assertEqual(evaluate(warmup), [])
            r["observations"][0]["value"] = 0
            self.assertEqual(evaluate(r), [])
            r["observations"][0].update(value=None, coverage="unavailable")
            self.assertEqual(evaluate(r), [])

    def test_graph_setup_mutation_repair_and_new_bucket_controls(self):
        for metric in ("hip.graph_captures", "hip.graph_instantiations"):
            r = run_record()
            r["observations"] = [observation(metric, 2, "count")]
            findings = evaluate(r)
            self.assertEqual([f['rule_id'] for f in findings], ['PERF022'])
            self.assertEqual(findings[0]['confidence'], 'heuristic')
            for role in ('pool_growth', 'recovery', 'diagnostics'):
                control = copy.deepcopy(r)
                control['observations'][0]['role'] = role
                self.assertEqual(evaluate(control), [])
            warm = copy.deepcopy(r)
            warm['observations'][0]['region'] = 'warmup.graph'
            self.assertEqual(evaluate(warm), [])
            r['observations'][0]['value'] = 0
            self.assertEqual(evaluate(r), [])
            r['observations'] = [observation('hip.graph_launches', 2, 'count')]
            self.assertEqual(evaluate(r), [])

    def test_invalid_capture_reports_validity_without_promoting_unknown(self):
        for key, value in (("work_valid", False), ("source_changed_during_capture", True),
                           ("correctness", {"status": "failed", "references": []})):
            r = run_record()
            r[key] = value
            self.assertIn('PERF026', {f['rule_id'] for f in evaluate(r)})
        for status in ('unknown', 'passed', 'requires_review'):
            r = run_record()
            r['work_valid'] = True
            r['source_changed_during_capture'] = False
            r['correctness']['status'] = status
            self.assertNotIn('PERF026', {f['rule_id'] for f in evaluate(r)})

    def test_serial_batch_and_batched_control(self):
        runs = []
        for width in (1, 2, 4):
            r = run_record(); r["run_id"] = f"c{width}"
            r["scenario"]["shape"]["batch_width"] = width
            r["observations"] = [observation("native.compute_entries", width * 2, "count")]
            runs.append(r)
        self.assertEqual(scaling(runs)["findings"][0]["rule_id"], "PERF003")
        self.assertEqual(scaling(runs)["findings"][0]["confidence"], "heuristic")
        for r in runs: r["observations"][0]["value"] = 2
        self.assertEqual(scaling(runs)["findings"], [])
        runs[-1]["scenario"]["route"] = "chunked"
        self.assertFalse(scaling(runs)["comparable"])

    def test_ragged_active_rows_are_not_nominal_width(self):
        runs = []
        for width, active_rows in ((2, 3), (4, 5)):
            r = run_record(); r["scenario"]["shape"]["batch_width"] = width
            r["work"]["active_rows"] = active_rows
            r["observations"] = [observation("native.compute_entries", 12, "count")]
            runs.append(r)
        self.assertEqual([p["per_active_row"] for p in scaling(runs)["points"]], [4, 2.4])
        runs[0]["work"].pop("active_rows")
        self.assertIsNone(scaling(runs)["points"][0]["per_active_row"])

    def test_coarse_window_restores_methods_on_failure_and_counts_success_only(self):
        class Runner:
            _last_execution_manifest = {"mode": "fixture"}
            def prefill_batch(self, work, **kwargs): return "prefill"
            def _step_native_rows(self, rows, **kwargs):
                if not rows: raise RuntimeError("injected")
                return "decode"
        calls = []
        marker = SimpleNamespace(push=lambda s: calls.append(s), pop=lambda: calls.append("pop"))
        runner = Runner()
        with self.assertRaisesRegex(RuntimeError, "injected"):
            with PhaseWindows(runner, marker) as windows:
                self.assertEqual(runner._step_native_rows([1, 2]), "decode")
                runner._step_native_rows([])
        self.assertEqual(windows.work["decode"]["logical_steps"], 1)
        self.assertEqual(windows.work["decode"]["active_rows"], 2)
        self.assertNotIn("_step_native_rows", vars(runner))
        self.assertEqual(calls, ["perflint.decode", "pop", "perflint.decode", "pop"])
