"""Read-only performance analysis under the existing audit command."""
from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

from .records import compare_runs
from .trace import collect_trace
from .rules import CATALOG, scaling
from .report import assemble


def emit(payload, args):
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    if args.format == "json":
        print(text, end="")
    else:
        print(f"PERFLINT {args.action} | {payload.get('status', payload.get('measurement_validity', 'analysis'))}")
        for reason in payload.get("reasons", []): print(f"  {reason}")
        if payload.get("reason"): print(f"  {payload['reason']}")
        for obs in payload.get("observations", []):
            value = "unknown" if obs["value"] is None else obs["value"]
            print(f"  {obs['metric']}: {value} {obs['unit']} [{obs['coverage']}]")
        for delta in payload.get("deltas", []):
            print(f"  {delta['metric']}: {delta['base']} -> {delta['candidate']} delta={delta['delta']} {delta['reason'] or ''}")
        if payload.get('target_activity'):
            print(f"  Target activity: {payload['target_activity']}")
        if payload.get("kernel_timing_scope"):
            print(f"  {payload['kernel_timing_scope']}")
        for kernel in payload.get("kernels", []):
            if "kernel" in kernel:
                print(f"  {kernel['kernel']}: VGPR={kernel['vgpr_count']} SGPR={kernel['sgpr_count']} LDS={kernel['group_segment_fixed_size']} private={kernel['private_segment_fixed_size']} wave={kernel['wavefront_size']}")
            else:
                duration = kernel.get('summed_duration_ns')
                suffix = f"; summed device activity {duration} ns" if duration is not None else ""
                print(f"  {kernel['name']}: {kernel['dispatches']} dispatches{suffix}")
        for level in ("semantic_work", "residency_capacity", "ideal_logical", "implementation_estimate", "observed"):
            if level in payload:
                summary = {k: v for k, v in payload[level].items() if k != "evidence"} if isinstance(payload[level], dict) else payload[level]
                print(f"  {level}: {json.dumps(summary, sort_keys=True)}")
        if payload.get("kind") in {"perflint_test_execution", "perflint_test_replay"}:
            print(f"  Tests: {payload['verdict']} {payload['summary']}")
            print(f"  Raw execution receipt: {payload['receipt']}")
        if payload.get("kind") == "perflint_fixture_replay":
            print(f"  {payload['scope']}")
            print(f"  Results: {payload['summary']}")
        if "tests" in payload:
            counts = {}
            for test in payload["tests"]: counts[test["tier"]] = counts.get(test["tier"], 0) + 1
            print(f"  Suggested test modules by tier: {counts}; not executed")
            for tier, commands in payload["commands"].items():
                for command in commands:
                    if len(command) <= 12: print(f"  {tier}: {shlex.join(command)}")
                    else: print(f"  {tier}: full command in JSON (--format json or --output)")
            for probe in payload.get("probes", []): print(f"  Probe: {probe['kind']} — {probe['requires']}")
            for item in payload.get("unresolved", []): print(f"  Unresolved: {item['path']}: {item['reason']}")
        for incident in payload.get("incidents", []):
            print(f"  {incident['id']}: {incident['status']} — {incident['detector_coverage']}")
        if "tracked_memory_returned" in payload:
            print(f"  Tracked memory returned: {payload['tracked_memory_returned']}")
            print(f"  Post-close growth bytes: {payload['post_close_growth_bytes']}")
            print(f"  Post-close growth allocations: {payload.get('post_close_growth_allocations')}")
        for check in payload.get("checks", []):
            print(f"  {check['name']}: {check['status']}")
            if check['name'] == 'evaluation_to_measurement_binding' and isinstance(check.get('evidence'), dict):
                for reason in check['evidence'].get('reasons', []):
                    print(f"    {reason}")
        if payload.get('kind') == 'perflint_trajectory_replay':
            print(f"  Numerical check: {'passed' if payload['numerical']['hard_gates_passed'] else 'failed'}")
            print(f"  Repeat logits/token IDs: {'passed' if payload['repeat_logits_and_tokens_exact'] else 'failed'}")
            for limitation in payload['limitations']:
                print(f"  {limitation}")
        elif payload.get("numerical"):
            print(f"  Numerical smoke: {'passed' if payload['numerical']['hard_gates_passed'] else 'failed'}; full profile contract remains {payload['full_profile_contract']}")
            print(f"  Host ownership: {payload['host_ownership']['status']}; state finiteness: {payload['state_finiteness']}")
        if payload.get('kind') == 'perflint_public_quality_comparison':
            print(f"  Repeat state: {payload.get('repeat_state_consistency', {}).get('status', 'unknown')}")
            print(f"  Sampler observations: {payload.get('sampling_consistency', {}).get('status', 'unknown')}")
        if payload.get("evaluation"):
            print(f"  Independent profile verdict on supplied inputs: {payload['evaluation']['decision']['status']}")
            provenance = payload.get("producer_provenance", {})
            coverage = provenance.get("coverage", {})
            print(f"  Producer capture association: {provenance.get('status', 'unknown')}")
            print("  Producer coverage: " + ", ".join(
                f"{key}={coverage.get(key, 'unknown')}"
                for key in ("controls", "task_quality", "full_profile_contract")))
            print(f"  Performance claim eligible: {payload.get('eligible_for_performance_claim', False)}")
        for action in payload.get("next_actions", []): print(f"  Next: {action}")
        for finding in payload.get("findings", []):
            if finding.get("disposition") == "reviewed_tradeoff":
                continue
            if finding.get("location"): print(f"  Location: {finding['location']}")
            print(f"  {finding['rule_id']} {finding['confidence']}: {finding['message']}")
            print(f"    Next: {finding['next_action']}")
        for item in payload.get("unavailable", []): print(f"  Unknown: {item}")
        if args.output: print(f"Evidence: {args.output}")
        print("Advisory analysis; does not restrict product execution.")


def main(argv=None):
    if argv and argv[0] == "capture":
        # Reuse the existing workload and options, not a second benchmark runner.
        from scripts.gguf_continuous_owner_profile_child import build_parser, run
        args = build_parser().parse_args(["--census", *argv[1:]])
        payload = run(args)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
        print(f"Capture: {args.out}")
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("capture", help="explicit GPU run using the existing GGUF public-owner workload; capture --help for options")
    diff = sub.add_parser("diff", help="read-only source clues for a base versus worktree or index; no GPU")
    diff.add_argument("--base", default="HEAD")
    diff.add_argument("--root", type=Path, default=Path.cwd())
    diff.add_argument("--staged", action="store_true")
    diff.add_argument("--merge-base", action="store_true")
    preflight = sub.add_parser("preflight", help="derive owning tests and probes from a diff; never execute them")
    preflight.add_argument("--base", default="HEAD")
    preflight.add_argument("--root", type=Path, default=Path.cwd())
    preflight.add_argument("--staged", action="store_true")
    preflight.add_argument("--merge-base", action="store_true")
    preflight.add_argument("--path", action="append", help="explicit changed path instead of Git discovery; repeatable")
    preflight.add_argument("--selected-test", action="append", help="module already selected by a loop; report omissions")
    checks = sub.add_parser("check", help="execute impact-selected pytest modules; unit tier by default, other tiers require explicit selection")
    checks.add_argument("--root", type=Path, default=Path.cwd())
    checks.add_argument("--base", default="HEAD")
    checks.add_argument("--merge-base", action="store_true")
    checks.add_argument("--path", action="append", help="explicit changed path instead of Git discovery; repeatable")
    from scripts.check_test_tiers import TIERS
    checks.add_argument("--tier", action="append", choices=TIERS, help="execute this tier; repeatable; default unit")
    checks.add_argument("--results-dir", type=Path, required=True, help="new raw-results directory outside the source repository")
    checks.add_argument("--timeout", type=float, default=300, help="seconds per pytest batch or explicit phase probe")
    checks.add_argument("--phase-model", type=Path, help="explicit local model for impact-selected public phase capture")
    checks.add_argument("--phase-backend", help="backend for explicit public phase capture; requires --phase-model")
    checks.add_argument("--fail-on-test-failure", action="store_true", help="CI mode: exit 1 for raw test failures, not advisory findings or coverage gaps")
    quality = sub.add_parser("quality", help="compare raw public-route diagnostic captures with the existing numerical scorer; not a full profile gate")
    quality.add_argument("--strict", type=Path, required=True)
    quality.add_argument("--candidate", type=Path, required=True)
    quality.add_argument("--root", type=Path, default=Path.cwd())
    quality.add_argument("--scorer-base", default="HEAD")
    quality.add_argument("--run", type=Path, help="optional census report to check diagnostic workload/provenance binding")
    trajectories = sub.add_parser("trajectory-replay", help="replay retained c1 numerical inputs with the base scorer; not full-profile qualification")
    trajectories.add_argument("--input", type=Path, required=True)
    trajectories.add_argument("--candidate", required=True)
    trajectories.add_argument("--root", type=Path, default=Path.cwd())
    trajectories.add_argument("--scorer-base", default="HEAD")
    evidence = sub.add_parser("evaluate", help="replay raw captures with the existing base-revision profile evaluator; CPU only")
    evidence.add_argument("--packet", type=Path, required=True)
    evidence.add_argument("--root", type=Path, default=Path.cwd())
    evidence.add_argument("--scorer-base", default="HEAD", help="committed independent scorer revision")
    closeout = sub.add_parser("closeout", help="generate checks and gaps from phase, impact and raw evaluator evidence")
    closeout.add_argument("--run", type=Path, required=True)
    closeout.add_argument("--base", type=Path, help="optional matching parent phase report")
    closeout.add_argument("--impact", type=Path, help="optional preflight report")
    closeout.add_argument("--test-results", type=Path, help="raw test execution receipt from perflint check")
    closeout.add_argument("--phase-results", type=Path, help="phase execution receipt from explicit perflint check capture")
    closeout.add_argument("--packet", type=Path, help="raw evaluator input packet; never a stored PASS")
    closeout.add_argument("--root", type=Path, default=Path.cwd())
    closeout.add_argument("--scorer-base", default="HEAD")
    closeout.add_argument("--quality-strict", type=Path, help="raw strict diagnostic capture; paired with --quality-candidate")
    closeout.add_argument("--quality-candidate", type=Path, help="raw candidate diagnostic capture, replayed rather than trusting a stored verdict")
    dataflow = sub.add_parser("dataflow", help="inspect declared operation dependencies for unused repeated work")
    dataflow.add_argument("--input", type=Path, required=True)
    experiments = sub.add_parser("experiments", help="advise on repeated invalid experiments; never block retesting")
    experiments.add_argument("--input", type=Path, required=True)
    route = sub.add_parser("route", help="replay a raw service-proof sampler arm with the existing route gate")
    route.add_argument("--input", type=Path, required=True)
    route.add_argument("--label", choices=("host", "native"), required=True)
    traffic = sub.add_parser("traffic", help="estimate declared operation traffic; never infer DRAM from logical bytes")
    traffic.add_argument("--input", type=Path, required=True, help="operation descriptor JSON")
    traffic.add_argument("--run", type=Path, help="optional retained phase observations shown separately")
    kernels = sub.add_parser("kernels", help="inspect an existing HIP library/code object; no compile or GPU")
    kernels.add_argument("--input", type=Path, required=True)
    kernels.add_argument("--arch", required=True)
    kernels.add_argument("--base", type=Path, help="optional parent binary for resource deltas")
    kernels.add_argument("--objdump", type=Path, help="optional installed LLVM objdump for static instruction counts")
    kernels.add_argument("--filter", help="kernel symbol substring")
    kernels.add_argument("--capture", type=Path, help="bind candidate hash to a retained loaded-build capture")
    kernels.add_argument("--run", type=Path, help="matching phase report for observed symbol counts")
    trace = sub.add_parser("trace", help="analyze existing rocprofv3 CSVs; never launch GPU work")
    trace.add_argument("--input", type=Path, required=True)
    trace.add_argument("--target-kernel", help="exact symbol for correlated activity share; not a speedup bound")
    trace.add_argument("--marker", required=True, help="exact measured ROCTx range label")
    report = sub.add_parser("report", help="join a public owner capture with its existing trace")
    report.add_argument("--capture", type=Path, required=True)
    report.add_argument("--trace-dir", type=Path, required=True)
    report.add_argument("--phase", choices=("prefill", "decode"), required=True)
    report.add_argument("--dispositions", type=Path, help="exact-scope reviewed tradeoffs; JSON retains findings")
    replay_parser = sub.add_parser("replay", help="score known source fixtures without executing them; not agent effectiveness")
    replay_parser.add_argument("--input", type=Path, required=True)
    history = sub.add_parser("history", help="verify curated historical source references from local Git; no checkout, fetch or code execution")
    history.add_argument("--root", type=Path, default=Path.cwd())
    history.add_argument("--catalog", type=Path, default=Path(__file__).resolve().parents[2] / "fixtures/perflint/history-seeds.json")
    lifecycle = sub.add_parser("lifecycle", help="analyze repeated public create/use/close captures; no GPU work")
    lifecycle.add_argument("--input", type=Path, required=True)
    scale = sub.add_parser("scaling", help="analyze existing observations; no implicit GPU sweep")
    scale.add_argument("--input", type=Path, nargs="+", required=True)
    scale.add_argument("--axis", default="batch_width")
    scale.add_argument("--metric", default="native.compute_entries")
    explain = sub.add_parser("explain", help="show applicability and legitimate controls for a rule")
    explain.add_argument("rule", choices=sorted(CATALOG))
    compare = sub.add_parser("compare", help="compare compatible observation envelopes")
    compare.add_argument("--base", type=Path, required=True)
    compare.add_argument("--candidate", type=Path, required=True)
    for child in (replay_parser, diff, preflight, checks, quality, trajectories, evidence, closeout, route, experiments, dataflow, traffic, kernels, trace, compare, report, history, lifecycle, scale, explain):
        child.add_argument("--format", choices=("text", "json"), default="text")
        child.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.action == "replay":
            from .replay import replay_corpus
            payload = replay_corpus(args.input)
        elif args.action == "diff":
            from .source import diff_report
            payload = diff_report(args.root, args.base, staged=args.staged, merge_base=args.merge_base)
        elif args.action == "preflight":
            from .impact import impact_report
            from .source import diff_report
            source = None if args.path else diff_report(args.root, args.base, staged=args.staged, merge_base=args.merge_base)
            paths = args.path if args.path else [c["path"] for c in source["changes"]]
            payload = impact_report(args.root, paths, selected_tests=args.selected_test)
            if source is not None:
                payload["source_diff"] = source
                payload["findings"].extend(source["findings"])
                if source["status"] != "observed": payload["status"] = "partial"
                if args.staged:
                    payload["status"] = "partial"
                    payload["unresolved"].append({"path": "<index>", "reason": "changed paths come from the index; dependency mapping reads the current worktree, not staged bytes"})
        elif args.action == "check":
            from .checks import execute_checks
            from .source import diff_report
            if bool(args.phase_model) != bool(args.phase_backend):
                raise ValueError('--phase-model and --phase-backend must be supplied together')
            source = None if args.path else diff_report(args.root, args.base, merge_base=args.merge_base)
            # Partial source linting (for example unresolved native macros) is
            # not a reason to skip owning tests. Git discovery errors raise.
            paths = args.path if args.path else sorted({c["path"] for c in [*source["changes"], *source["unavailable"]]})
            payload = execute_checks(args.root, paths, results_dir=args.results_dir,
                                     tiers=args.tier or ("unit",), timeout=args.timeout)
            if args.phase_model:
                from .phase_check import execute_phase
                payload['phase_execution'] = execute_phase(args.root, payload['impact'], args.results_dir,
                    model=args.phase_model, backend=args.phase_backend, timeout=args.timeout)
                (args.results_dir / 'phase-execution.json').write_text(json.dumps(payload['phase_execution'], indent=2) + '\n')
        elif args.action == "trajectory-replay":
            from .trajectory_replay import replay_trajectories
            payload = replay_trajectories(args.input, candidate=args.candidate, root=args.root, base=args.scorer_base)
        elif args.action == "quality":
            from .quality_report import compare_quality
            payload = compare_quality(args.strict, args.candidate, root=args.root, base=args.scorer_base)
            if args.run:
                from .quality_report import bind_scored_capture
                payload["census_binding"] = bind_scored_capture(
                    json.loads(args.run.read_text()), args.candidate, payload)
        elif args.action in {"evaluate", "closeout"}:
            from .evidence import replay_evaluator
            replay = replay_evaluator(args.packet, root=args.root, base=args.scorer_base) if args.packet else None
            if args.action == "evaluate":
                payload = replay
            else:
                from .closeout import closeout_report
                from .checks import replay_checks
                run = json.loads(args.run.read_text())
                quality = None
                if bool(args.quality_strict) != bool(args.quality_candidate):
                    raise ValueError("--quality-strict and --quality-candidate must be supplied together")
                if args.quality_candidate:
                    from .quality_report import compare_quality
                    from .quality_report import bind_scored_capture
                    quality = compare_quality(args.quality_strict, args.quality_candidate, root=args.root, base=args.scorer_base)
                    quality["census_binding"] = bind_scored_capture(run, args.quality_candidate, quality)
                impact = json.loads(args.impact.read_text()) if args.impact else None
                tests = replay_checks(args.test_results, root=args.root, source=run["source"], impact=impact) if args.test_results else None
                from .phase_check import replay_phase
                phase_execution = replay_phase(args.phase_results, run) if args.phase_results else None
                payload = closeout_report(run, replay=replay, phase_execution=phase_execution,
                    baseline=json.loads(args.base.read_text()) if args.base else None,
                    impact=impact, test_execution=tests, quality=quality)
        elif args.action == "traffic":
            from .traffic import traffic_report
            payload = traffic_report(json.loads(args.input.read_text()), json.loads(args.run.read_text()) if args.run else None)
        elif args.action == "kernels":
            from .resources import inspect_binary, resource_delta, bind_route
            payload = inspect_binary(args.input, args.arch, objdump=args.objdump, name_filter=args.filter)
            if bool(args.capture) != bool(args.run):
                raise ValueError("--capture and --run must be supplied together")
            if args.capture:
                bind_route(payload, json.loads(args.capture.read_text()), json.loads(args.run.read_text()))
            if args.base:
                payload = resource_delta(inspect_binary(args.base, args.arch, objdump=args.objdump, name_filter=args.filter), payload)
        elif args.action == "dataflow":
            from .dataflow import dataflow_report
            payload = dataflow_report(json.loads(args.input.read_text()))
        elif args.action == "experiments":
            from .experiments import experiment_history
            payload = experiment_history(json.loads(args.input.read_text()))
        elif args.action == "route":
            from .route import sampling_route
            payload = sampling_route(json.loads(args.input.read_text()), label=args.label)
        elif args.action == "trace":
            if not args.input.is_dir(): raise ValueError("--input must be a trace directory")
            payload = collect_trace(args.input, args.marker)
            if args.target_kernel:
                from .priority import target_activity
                payload['target_activity'] = target_activity(payload, args.target_kernel)
                payload['findings'] = payload['target_activity']['findings']
        elif args.action == "report":
            payload = assemble(json.loads(args.capture.read_text()), args.trace_dir, args.phase)
            from .dispositions import apply_dispositions
            payload = apply_dispositions(payload, json.loads(args.dispositions.read_text())
                                         if args.dispositions else {"schema_version": 1, "entries": []})
        elif args.action == "history":
            from .history import verify_history
            payload = verify_history(args.root, args.catalog)
        elif args.action == "lifecycle":
            from .lifecycle import lifecycle_report
            payload = lifecycle_report(json.loads(args.input.read_text()))
        elif args.action == "scaling":
            payload = scaling([json.loads(p.read_text()) for p in args.input], args.axis, args.metric)
        elif args.action == "explain":
            payload = {"rule_id": args.rule, "version": 1, **CATALOG[args.rule]}
            payload["reason"] = json.dumps(payload, sort_keys=True)
        else:
            payload = compare_runs(json.loads(args.base.read_text()), json.loads(args.candidate.read_text()))
        emit(payload, args)
        if args.action == "check":
            if payload["status"] == "error" or payload.get('phase_execution', {}).get('status') == 'failed':
                return 2
            if args.fail_on_test_failure and (payload["summary"]["failed"] or payload["summary"]["errors"]):
                return 1
        if args.action in {"evaluate", "closeout"} and replay and replay["status"] == "error":
            return 2
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f"perflint: {exc}", file=sys.stderr)
        return 2
    return 0
