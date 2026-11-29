"""Explicit analysis invocation of the existing production-owner workload.

Only the profiling script imports this module. Product modules have no hooks,
audit imports, flags or additional synchronization when analysis is disabled.
"""
from __future__ import annotations

import copy
import hashlib
import os
import socket
import subprocess
import sys
import time
from collections import defaultdict
from contextlib import AbstractContextManager, nullcontext
from datetime import datetime, timezone
from pathlib import Path
from types import MethodType
from uuid import uuid4


class PhaseWindows(AbstractContextManager):
    """Coarse owner-call ranges, not per-dispatch Python callbacks.

    Calls on each owner thread have independent ROCTx stacks. Counts describe
    submissions, not device retirement; the trace joins asynchronous work by ID.
    """
    def __init__(self, runner, marker=None, build_activity=None):
        self.runner, self.marker = runner, marker
        self.build_activity = build_activity
        self.originals = []
        self.work = defaultdict(lambda: {"logical_steps": 0, "active_rows": 0, "input_positions": 0})
        self.manifests = []

    def __enter__(self):
        try:
            for name, phase in (("prefill_batch", "prefill"), ("_step_native_rows", "decode")):
                original = getattr(self.runner, name)
                prior = vars(self.runner).get(name)
                had_attribute = name in vars(self.runner)
                def wrapped(owner, *args, _original=original, _phase=phase, **kwargs):
                    if self.marker: self.marker.push(f"perflint.{_phase}")
                    try:
                        with self.build_activity.window(_phase) if self.build_activity else nullcontext():
                            result = _original(*args, **kwargs)
                    finally:
                        if self.marker: self.marker.pop()
                    work = self.work[_phase]
                    work["logical_steps"] += 1
                    if _phase == "decode":
                        work["active_rows"] += len(args[0])
                        self.manifests.append(copy.deepcopy(owner._last_execution_manifest))
                    else:
                        work["active_rows"] += len(args[0].request_ids)
                        work["input_positions"] += sum(len(row) for row in args[0].token_rows)
                    return result
                self.originals.append((name, had_attribute, prior))
                setattr(self.runner, name, MethodType(wrapped, self.runner))
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc):
        for name, had, original in reversed(self.originals):
            if had: setattr(self.runner, name, original)
            else: delattr(self.runner, name)
        self.originals.clear()


def source_identity(root):
    from hipengine.benchmark.provenance import collect_repo_state
    state = collect_repo_state(root)
    diff = subprocess.run(["git", "diff", "HEAD", "--binary", "--no-ext-diff"], cwd=root, check=True, capture_output=True).stdout
    digest = hashlib.sha256(diff)
    # Untracked implementation must not disappear from the dirty fingerprint.
    paths = subprocess.run(["git", "ls-files", "--others", "--exclude-standard", "-z"], cwd=root, check=True, capture_output=True).stdout
    for raw in sorted(paths.split(b"\0")):
        if not raw: continue
        path = Path(root) / os.fsdecode(raw)
        digest.update(raw)
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""): digest.update(chunk)
    return {"commit": state["hipengine_commit"], "dirty_fingerprint": digest.hexdigest(), "repo_state": state}


def loaded_builds():
    """Identify loaded hipEngine code, not every unrelated cache on the host."""
    from hipengine.benchmark.rocprof_cache import cache_build_manifest_summary
    paths = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) == 6 and parts[5].endswith(".so"):
            path = Path(parts[5])
            if (path.parent / "manifest.txt").is_file(): paths.add(path.parent)
    return [entry for path in sorted(paths) for entry in cache_build_manifest_summary(path)]


def run_owner_lifecycle(args):
    """Repeat public create/use/close with scoped runtime handle accounting."""
    if args.census_lifecycle_cycles < 2:
        raise ValueError("lifecycle capture requires at least two cycles")
    if args.profile or args.census_quality_dir:
        raise ValueError("lifecycle capture is separate from trace/quality collection")
    if getattr(args, 'census_no_hooks', False):
        return {"schema_version": 1, "kind": "perflint_owner_lifecycle",
                "cycles": [run_owner_census(args) for _ in range(args.census_lifecycle_cycles)]}
    from hipengine.core.hip import HipRuntime
    from .native_lifecycle import observe_handles
    cycles = []
    with observe_handles(HipRuntime) as snapshot:
        for _ in range(args.census_lifecycle_cycles):
            before = snapshot()
            cycle = run_owner_census(args)
            cycle['native_handles_before_create'] = before
            cycle['native_handles_after_close'] = snapshot()
            cycles.append(cycle)
    return {"schema_version": 1, "kind": "perflint_owner_lifecycle", "cycles": cycles}


def run_owner_census(args):
    """Reuse the GGUF owner child's CLI and public LLM surface, with warm reset."""
    from hipengine import LLM, SamplingParams
    from hipengine.benchmark.provenance import collect_model_identity, detect_device_name
    from hipengine.core.memory import memory_stats
    from scripts.gguf_continuous_owner_profile_child import configure_build_environment
    from scripts.gguf_packed_ar_rocprof import _Roctx
    from .mutations import DiagnosticMutation

    no_hooks = getattr(args, "census_no_hooks", False)
    quality_dir = getattr(args, "census_quality_dir", None)
    mutation = getattr(args, "census_mutation", "none")
    if quality_dir and (no_hooks or args.profile or args.concurrency != 1):
        raise ValueError("quality readbacks require c1 owner mode, without --profile or --census-no-hooks")
    if no_hooks and (args.profile or mutation != "none"):
        raise ValueError("--census-no-hooks cannot be combined with profiling or mutations")
    if args.concurrency < 1 or args.prompt_length < 1 or args.decode_tokens < 2 or args.census_repetitions < 1:
        raise ValueError("census needs positive width/prompt/repetitions and at least two output tokens")
    configure_build_environment(args)
    model = Path(args.model).expanduser().resolve()
    if not model.is_file(): raise ValueError(f"model does not exist: {model}")
    root = Path(__file__).resolve().parents[3]
    source_before = source_identity(root)
    memory_before_create = memory_stats()
    params = SamplingParams(max_tokens=args.decode_tokens, ignore_eos=True, temperature=0)
    llm = LLM(str(model), backend=args.backend, quant=args.quant,
              max_active_requests=args.concurrency,
              max_sequence_length=args.prompt_length + args.decode_tokens + 8,
              prefix_cache="off", execution_profile=args.execution_profile)
    prompt = tuple([args.prompt_token_id] * args.prompt_length)
    prompts = tuple(prompt for _ in range(args.concurrency))
    samples = []
    try:
        adapter = llm._get_text_generator()
        llm.prepare(max_sequence_length=args.prompt_length + args.decode_tokens + 8, sampling_params=params)
        runner = adapter._runner
        # Same shape, independent request state. No prefix reuse disguises prefill.
        warm = llm.generate_detailed(prompts, params)
        expected = [list(o.generated_token_ids or ()) for o in warm]
        marker = _Roctx() if args.profile else None
        for index in range(args.census_repetitions):
            before = memory_stats()
            from hipengine.core import build
            from .build_activity import BuildActivity
            build_activity = BuildActivity(build)
            windows = PhaseWindows(runner, marker, build_activity)
            if quality_dir:
                from .quality import PublicQualityCapture
                quality = PublicQualityCapture(runner, scheduler=getattr(getattr(adapter, "_loop", None), "scheduler", None))
            else:
                quality = nullcontext()
            started = time.perf_counter_ns()
            with DiagnosticMutation(runner, mutation, marker), quality:
                with nullcontext() if no_hooks else build_activity:
                    with nullcontext() if no_hooks else windows:
                        outputs = llm.generate_detailed(prompts, params)
            elapsed = time.perf_counter_ns() - started
            ids = [list(o.generated_token_ids or ()) for o in outputs]
            samples.append({"index": index, "public_wall_ns": elapsed,
                            "generated_token_ids": ids, "repeat_equal": ids == expected,
                            "work": dict(windows.work), "manifests": windows.manifests,
                            "build_activity": {phase: dict(counts) for phase, counts in build_activity.counts.items()},
                            "memory_before": before, "memory_after": memory_stats()})
            if quality_dir:
                samples[-1]["quality"] = quality.save(quality_dir, index)
        snapshot = adapter.live_loop_snapshot()
        manifest = llm.execution_profile_manifest
        if callable(manifest): manifest = manifest()
        builds = loaded_builds()
        profile = llm.resolved_execution_profile
    finally:
        llm.close()
    complete = all(len(s["generated_token_ids"]) == args.concurrency
                   and all(len(row) == args.decode_tokens for row in s["generated_token_ids"])
                   for s in samples)
    source_after = source_identity(root)
    return {"kind": "perflint_owner_capture", "schema_version": 1, "run_id": str(uuid4()),
            "process_id": os.getpid(),
            "timestamp": datetime.now(timezone.utc).isoformat(), "command": sys.argv,
            "source": source_before, "source_after": source_after,
            "source_changed_during_capture": source_before != source_after, "builds": builds,
            "environment": {"host": socket.gethostname(), "arch": args.backend.removeprefix("hip_"),
                            "device": detect_device_name(), "compiler": args.compiler_version_file.read_text() if args.compiler_version_file else None,
                            "policy": {k: os.environ.get(k) for k in ("GPU_MAX_HW_QUEUES", "HSA_SCRATCH_SINGLE_LIMIT", "HIPENGINE_REQUIRE_CACHED_BUILD")}},
            "model": collect_model_identity(model), "quant": args.quant, "profile": profile,
            "variant_manifest": manifest, "entry_point": "LLM.generate_detailed",
            "shape": {"batch_width": args.concurrency, "context_length": args.prompt_length},
            "decode_tokens": args.decode_tokens, "prompt_token_ids": list(prompt), "warmup_runs": 1, "prefix_cache": "off",
            "timing_eligible": not bool(quality_dir),
            "instrumented": args.profile or not no_hooks,
            "collector_mode": "quality" if quality_dir else "disabled" if no_hooks else "trace" if args.profile else "owner",
            "diagnostic_mutation": mutation, "samples": samples, "work_valid": complete,
            "same_schedule_repeat_equal": all(s["repeat_equal"] for s in samples),
            "route_snapshot": snapshot, "memory_before_create": memory_before_create,
            "memory_after_close": memory_stats(),
            "correctness": {"status": "unknown", "references": [],
                            "reason": "work counts and same-schedule repeat checked; not a full numerical/ownership profile gate"}}
