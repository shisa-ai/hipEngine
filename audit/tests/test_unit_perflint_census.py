"""CPU contracts for the performance census; synthetic events are not GPU evidence."""
from __future__ import annotations

import copy
import csv
import tempfile
import unittest
from pathlib import Path

from audit.hipaudit.perflint.records import compare_runs, observation, validate_run
from audit.hipaudit.perflint.trace import collect_trace


def run_record():
    return {
        "schema_version": 1, "run_id": "parent", "source": {"commit": "abc", "dirty_fingerprint": "abc"},
        "environment": {"host": "fixture", "arch": "gfx1151", "runtime": "fixture"},
        "scenario": {"model": "fixture", "quant": "q4", "profile": "strict", "phase": "decode",
                     "shape": {"batch_width": 1, "context_length": 32}, "graph_mode": "eager",
                     "sampling": "greedy", "entry_point": "LLM.generate_detailed", "route": "native",
                     "route_observed": True, "fallback_reasons": []},
        "work": {"logical_steps": 2, "useful_tokens": 2},
        "collector": {"name": "rocprofv3", "version": "fixture", "mode": "trace"},
        "correctness": {"status": "unknown", "references": []},
        "observations": [observation("hip.device_sync", 2, "count", coverage="observed")],
    }


class RecordsTest(unittest.TestCase):
    def test_unknown_is_not_zero_or_a_valid_win(self):
        b, c = run_record(), run_record()
        c["run_id"] = "candidate"
        c["observations"][0]["value"] = None
        c["observations"][0]["coverage"] = "unavailable"
        report = compare_runs(b, c)
        self.assertIsNone(report["deltas"][0]["delta"])
        self.assertFalse(report["eligible_for_performance_claim"])

    def test_compare_rejects_route_shape_profile_and_collector_changes(self):
        for field, value in (("route", "fallback"), ("shape", {"batch_width": 4}),
                             ("profile", "production"), ("graph_mode", "graph")):
            c = copy.deepcopy(run_record()); c["run_id"] = "candidate"
            c["scenario"][field] = value
            self.assertFalse(compare_runs(run_record(), c)["comparable"])
        c = run_record(); c["collector"]["mode"] = "uninstrumented"
        self.assertFalse(compare_runs(run_record(), c)["comparable"])

    def test_workload_identity_checks_inputs_not_generated_token_equality(self):
        b, c = run_record(), run_record()
        identity = dict(prompt_sha256='prompt', outputs_sha256='out', decode_tokens=4,
                        repetitions=2, prefix_cache='off')
        b['workload_identity'] = dict(identity)
        c['workload_identity'] = dict(identity, outputs_sha256='different-output')
        self.assertTrue(compare_runs(b, c)['comparable'])
        c['workload_identity']['prompt_sha256'] = 'different-prompt'
        self.assertFalse(compare_runs(b, c)['comparable'])
        c.pop('workload_identity')
        self.assertFalse(compare_runs(b, c)['comparable'])

    def test_comparison_requires_source_identity_but_allows_changed_revision(self):
        base, candidate = run_record(), run_record()
        candidate['source'] = {'commit': 'changed', 'dirty_fingerprint': 'changed'}
        self.assertTrue(compare_runs(base, candidate)['comparable'])
        for key in ('commit', 'dirty_fingerprint'):
            missing = copy.deepcopy(candidate)
            missing['source'].pop(key)
            result = compare_runs(base, missing)
            self.assertFalse(result['comparable'])
            self.assertIsNone(result['deltas'][0]['delta'])

    def test_invalid_values_and_duplicate_metrics_fail(self):
        for value in (-1, float("nan"), True):
            r = run_record(); r["observations"][0]["value"] = value
            with self.assertRaises(ValueError): validate_run(r)
        r = run_record(); r["observations"] *= 2
        with self.assertRaises(ValueError): validate_run(r)

    def test_invalid_or_changed_source_suppresses_comparison_deltas(self):
        for key in ("work_valid", "source_changed_during_capture"):
            candidate = run_record()
            candidate[key] = key != "work_valid"
            report = compare_runs(run_record(), candidate)
            self.assertFalse(report["comparable"])
            self.assertEqual(report["measurement_validity"], "invalid")
            self.assertTrue(all(d["delta"] is None for d in report["deltas"]))

    def test_compatible_structural_delta_does_not_certify_numerics(self):
        b, c = run_record(), run_record(); c["run_id"] = "candidate"
        c["observations"][0]["value"] = 6
        report = compare_runs(b, c)
        self.assertTrue(report["comparable"])
        self.assertEqual(report["deltas"][0]["delta"], 4)
        self.assertEqual(report["measurement_validity"], "unknown")


class TraceTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def csv(self, name, fields, rows):
        with (self.root / name).open("w", newline="") as f:
            w = csv.writer(f); w.writerow(fields); w.writerows(rows)

    def test_correlates_async_dispatch_excludes_warmup_and_counts_batch_once(self):
        self.csv("x_marker_api_trace.csv", ["Function", "Start_Timestamp", "End_Timestamp", "Thread_Id"],
                 [["warmup", 0, 10, 7], ["measured", 20, 30, 7]])
        self.csv("x_hip_api_trace.csv", ["Function", "Start_Timestamp", "End_Timestamp", "Thread_Id", "Correlation_Id"],
                 [["hipLaunchKernel", 2, 3, 7, 1], ["hipLaunchKernel", 22, 23, 7, 2],
                  ["hipDeviceSynchronize", 24, 25, 7, 3], ["hipLaunchKernel", 22, 23, 8, 4]])
        self.csv("x_kernel_trace.csv", ["Kernel_Name", "Start_Timestamp", "End_Timestamp", "Correlation_Id"],
                 [["warm", 4, 5, 1], ["async", 40, 50, 2], ["other_thread", 23, 24, 4]])
        result = collect_trace(self.root, "measured")
        metrics = {o["metric"]: o["value"] for o in result["observations"]}
        self.assertEqual(metrics["gpu.actual_dispatches"], 1)
        self.assertEqual(metrics["hip.kernel_launch_api_calls"], 1)
        self.assertEqual(metrics["hip.device_sync"], 1)
        self.assertIsNone(metrics["copy.d2h.bytes"])
        self.assertIsNone(metrics["build.compilations"])
        self.assertEqual(result["kernels"][0]["name"], "async")
        self.assertIsNone(result["kernels"][0]["launch_geometries"][0]["Grid_Size_X"])
        self.csv("x_kernel_trace.csv", ["Kernel_Name", "Start_Timestamp", "End_Timestamp", "Correlation_Id", "Grid_Size_X", "Workgroup_Size_X"],
                 [["async", 40, 50, 2, 512, 256]])
        geometry = collect_trace(self.root, "measured")["kernels"][0]["launch_geometries"][0]
        self.assertEqual(geometry["Grid_Size_X"], 512)
        self.assertEqual(geometry["Workgroup_Size_X"], 256)

    def test_multiple_streams_use_process_scoped_correlation(self):
        self.csv('x_marker_api_trace.csv', ['Function', 'Process_Id', 'Start_Timestamp', 'End_Timestamp'],
                 [['measured', 10, 0, 10]])
        self.csv('x_hip_api_trace.csv', ['Function', 'Process_Id', 'Start_Timestamp', 'End_Timestamp', 'Correlation_Id'],
                 [['hipLaunchKernel', 10, 1, 2, 7], ['hipLaunchKernel', 10, 3, 4, 8],
                  ['hipLaunchKernel', 20, 1, 2, 7]])
        self.csv('x_kernel_trace.csv', ['Kernel_Name', 'Process_Id', 'Stream_Id',
                                      'Start_Timestamp', 'End_Timestamp', 'Correlation_Id'],
                 [['first', 10, 1, 30, 40, 7], ['second', 10, 2, 35, 45, 8],
                  ['foreign', 20, 1, 30, 40, 7]])
        result = collect_trace(self.root, 'measured')
        self.assertEqual({k['name'] for k in result['kernels']}, {'first', 'second'})
        metrics = {o['metric']: o['value'] for o in result['observations']}
        self.assertEqual(metrics['gpu.actual_dispatches'], 2)
        self.assertEqual(metrics['hip.kernel_launch_api_calls'], 2)

    def test_large_timestamps_preserve_single_nanosecond_durations(self):
        start = 2 ** 63
        self.csv('x_marker_api_trace.csv', ['Function', 'Start_Timestamp', 'End_Timestamp'],
                 [['measured', start, start + 10]])
        self.csv('x_hip_api_trace.csv', ['Function', 'Start_Timestamp', 'End_Timestamp', 'Correlation_Id'],
                 [['hipLaunchKernel', start + 1, start + 2, 1]])
        self.csv('x_kernel_trace.csv', ['Kernel_Name', 'Start_Timestamp', 'End_Timestamp', 'Correlation_Id'],
                 [['kernel', start + 20, start + 21, 1]])
        result = collect_trace(self.root, 'measured')
        self.assertEqual(result['kernels'][0]['summed_duration_ns'], 1)
        metrics = {o['metric']: o['value'] for o in result['observations']}
        self.assertEqual(metrics['gpu.actual_dispatches'], 1)

    def test_overlapping_kernel_durations_are_activity_not_wall_time(self):
        self.csv('x_marker_api_trace.csv', ['Function', 'Start_Timestamp', 'End_Timestamp'],
                 [['measured', 0, 20]])
        self.csv('x_hip_api_trace.csv', ['Function', 'Start_Timestamp', 'End_Timestamp', 'Correlation_Id'],
                 [['hipLaunchKernel', 1, 2, 1], ['hipLaunchKernel', 3, 4, 2]])
        self.csv('x_kernel_trace.csv', ['Kernel_Name', 'Start_Timestamp', 'End_Timestamp', 'Correlation_Id'],
                 [['kernel', 30, 50, 1], ['kernel', 35, 55, 2]])
        result = collect_trace(self.root, 'measured')
        self.assertEqual(result['kernels'][0]['summed_duration_ns'], 40)
        self.assertIn('not wall time', result['kernel_timing_scope'])

    def test_installed_rocprof_pid_and_missing_copy_sizes(self):
        self.csv("123_marker_api_trace.csv", ["Function", "Process_Id", "Thread_Id", "Start_Timestamp", "End_Timestamp"],
                 [["measured", 123, 7, 10, 30]])
        self.csv("123_hip_api_trace.csv", ["Function", "Process_Id", "Thread_Id", "Correlation_Id", "Start_Timestamp", "End_Timestamp"],
                 [["hipLaunchKernel", 123, 7, 2, 12, 13], ["hipMemcpy", 123, 7, 3, 14, 15]])
        self.csv("123_kernel_trace.csv", ["Kernel_Name", "Correlation_Id", "Start_Timestamp", "End_Timestamp"],
                 [["async", 2, 40, 50]])
        self.csv("123_memory_copy_trace.csv", ["Direction", "Correlation_Id", "Start_Timestamp", "End_Timestamp"],
                 [["MEMORY_COPY_DEVICE_TO_HOST", 3, 14, 15]])
        result = collect_trace(self.root, "measured")
        metrics = {o["metric"]: o["value"] for o in result["observations"]}
        self.assertEqual(metrics["gpu.actual_dispatches"], 1)
        self.assertEqual(metrics["copy.d2h.count"], 1)
        self.assertIsNone(metrics["copy.d2h.bytes"])

    def test_tag_requires_copy_activity_and_required_output_is_not_intermediate(self):
        self.csv("123_marker_api_trace.csv", ["Function", "Start_Timestamp", "End_Timestamp", "Thread_Id"],
                 [["measured", 0, 100, 7], ["perflint.copy:intermediate:64", 10, 20, 7],
                  ["perflint.copy:required_output:4", 30, 40, 7], ["perflint.copy:intermediate:999", 50, 60, 7]])
        self.csv("123_hip_api_trace.csv", ["Function", "Start_Timestamp", "End_Timestamp", "Thread_Id", "Correlation_Id"],
                 [["hipMemcpy", 11, 12, 7, 1], ["hipMemcpy", 13, 14, 7, 2], ["hipMemcpy", 31, 32, 7, 3]])
        self.csv("123_memory_copy_trace.csv", ["Direction", "Start_Timestamp", "End_Timestamp", "Correlation_Id"],
                 [["MEMORY_COPY_DEVICE_TO_HOST", 11, 12, 1], ["MEMORY_COPY_HOST_TO_DEVICE", 13, 14, 2],
                  ["MEMORY_COPY_DEVICE_TO_HOST", 31, 32, 3]])
        result = collect_trace(self.root, "measured")
        item = next(o for o in result["observations"] if o["metric"] == "copy.intermediate_roundtrip_bytes")
        self.assertEqual(item["value"], 128)
        self.assertEqual(len(result["tagged_copies"]), 2)
        self.assertEqual(item["method"], "declared_buffer_bytes+traced_copy_calls")
        self.csv("123_memory_copy_trace.csv", ["Direction", "Start_Timestamp", "End_Timestamp", "Correlation_Id"],
                 [["MEMORY_COPY_DEVICE_TO_HOST", 11, 12, 1], ["MEMORY_COPY_DEVICE_TO_HOST", 13, 14, 2]])
        result = collect_trace(self.root, "measured")
        item = next(o for o in result["observations"] if o["metric"] == "copy.intermediate_roundtrip_bytes")
        self.assertIsNone(item["value"])

    def test_empty_trace_is_unavailable_not_zero(self):
        result = collect_trace(self.root, "measured")
        self.assertEqual(result["status"], "unavailable")
        self.assertTrue(all(o["value"] is None for o in result["observations"]))

    def test_missing_window_does_not_count_entire_trace(self):
        self.csv("x_marker_api_trace.csv", ["Function", "Start_Timestamp", "End_Timestamp"], [["warmup", 0, 10]])
        result = collect_trace(self.root, "measured")
        self.assertEqual(result["status"], "unavailable")

    def test_overlapping_windows_are_rejected(self):
        self.csv("x_marker_api_trace.csv", ["Function", "Start_Timestamp", "End_Timestamp"],
                 [["measured", 0, 10], ["measured", 5, 15]])
        with self.assertRaises(ValueError): collect_trace(self.root, "measured")

    def test_malformed_rows_are_not_silently_skipped(self):
        self.csv("x_marker_api_trace.csv", ["Function", "Start_Timestamp", "End_Timestamp"], [["measured", "bad", 10]])
        with self.assertRaises(ValueError): collect_trace(self.root, "measured")
