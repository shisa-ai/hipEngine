"""Independent evaluator replay: raw inputs, committed scorer, no product admission."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager

# The existing gate's complete local import closure. Package initializers are
# intentionally empty: importing the candidate's product package is not scoring.
SCORER_FILES = (
    "scripts/execution_profile_gate.py",
    "hipengine/execution_profiles.py",
    "hipengine/benchmark/execution_profiles.py",
    "hipengine/benchmark/quant_quality_metrics.py",
)
REQUIRED = ("variant_manifest", "strict_manifest", "strict_capture", "candidate_capture",
            "expected_controls", "strict_expected_controls", "task_results")
REPEATED = ("comparison_controls", "repeat_capture", "isolation_capture", "batch_invariant_capture")
OPTIONAL = ("bf16_logits",)


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""): digest.update(block)
    return digest.hexdigest()


def _git(root, *args):
    result = subprocess.run(["git", *args], cwd=root, capture_output=True, check=False)
    if result.returncode:
        raise ValueError(result.stderr.decode(errors="replace").strip())
    return result.stdout


@contextmanager
def frozen_scorer(root, base):
    """Stage the existing scorer closure without importing candidate code."""
    root = Path(root).resolve()
    revision = _git(root, "rev-parse", "--verify", f"{base}^{{commit}}").decode().strip()
    blobs = {path: _git(root, "show", f"{revision}:{path}") for path in SCORER_FILES}
    hashes = {path: hashlib.sha256(data).hexdigest() for path, data in blobs.items()}
    metadata = {"revision": revision, "files": hashes, "worktree_differences": [
        path for path in SCORER_FILES if not (root / path).is_file() or file_digest(root / path) != hashes[path]]}
    with tempfile.TemporaryDirectory(prefix="perflint-scorer-") as directory:
        frozen = Path(directory)
        for path, data in blobs.items():
            target = frozen / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        for package in ("hipengine", "hipengine/benchmark"):
            (frozen / package / "__init__.py").write_text("")
        yield frozen, metadata


def replay_evaluator(packet_path, *, root, base="HEAD", timeout=120):
    """Run the existing base-revision gate; stored verdicts are never inputs.

    The packet names the same raw files as execution_profile_gate.py. Default
    thresholds are frozen with the scorer; threshold overrides are not accepted.
    A numerical pass is not a binding to a separate performance measurement.
    """
    started = time.perf_counter()
    root, packet_path = Path(root).resolve(), Path(packet_path).resolve()
    packet = json.loads(packet_path.read_text())
    fields = {"schema_version", "arithmetic_class", *REQUIRED, *REPEATED, *OPTIONAL}
    if not isinstance(packet, dict) or set(packet) - fields:
        raise ValueError("evaluation packet has unknown fields; verdicts/threshold overrides are not inputs")
    if packet.get("schema_version") != 1 or set(REQUIRED) - packet.keys():
        raise ValueError("evaluation packet missing required paths or unsupported schema")
    if packet.get("arithmetic_class") not in {"T0", "T1", "T2", "T3"}:
        raise ValueError("evaluation packet needs arithmetic_class T0/T1/T2/T3")
    paths, command_args = {packet_path}, []
    for key in (*REQUIRED, *REPEATED, *OPTIONAL):
        values = packet.get(key, [] if key in REPEATED else None)
        if key in REQUIRED and values is None: raise ValueError(f"{key} needs a nonempty path")
        if key not in REPEATED: values = [] if values is None else [values]
        if not isinstance(values, list): raise ValueError(f"{key} must be a list of paths")
        for value in values:
            if not isinstance(value, str) or not value: raise ValueError(f"{key} needs nonempty paths")
            path = (packet_path.parent / value).resolve()
            paths.add(path)
            command_args.extend(["--" + key.replace("_", "-"), str(path)])
            if key.endswith("capture") and path.is_file():
                capture = json.loads(path.read_text())
                if not isinstance(capture, dict): raise ValueError(f"{path}: capture must be an object")
                logits = capture.get("logits_path")
                if not isinstance(logits, str) or not logits: raise ValueError(f"{path}: missing logits_path")
                paths.add((path.parent / logits).resolve())
    missing = [str(p) for p in sorted(paths) if not p.is_file()]
    report = {"schema_version": 1, "kind": "perflint_evaluator_replay", "status": "unavailable",
              "scorer": None,
              "packet": str(packet_path), "inputs": [], "evaluation": None,
              "eligible_for_performance_claim": False,
              "limitations": ["Numerical/ownership result applies to supplied captures, not an unbound census.",
                              "Task verdicts and expected-control fixtures are supplied gate inputs; their provenance needs independent review.",
                              "Frozen scorer protects against candidate worktree edits, not a malicious base revision or Python environment."],
              "reasons": []}
    if missing:
        report["reasons"] = ["missing evaluator input: " + p for p in missing]
        report["elapsed_seconds"] = time.perf_counter() - started
        return report
    before = {str(p): file_digest(p) for p in sorted(paths)}
    with frozen_scorer(root, base) as (frozen, metadata):
        report["scorer"] = metadata
        output = frozen / "evaluation.json"
        command = [sys.executable, "-I", str(frozen / SCORER_FILES[0]), *command_args,
                   "--arithmetic-class", packet["arithmetic_class"], "--output", str(output)]
        environment = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
        try:
            result = subprocess.run(command, cwd=frozen, env=environment,
                                    capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            report["status"] = "error"
            report["reasons"].append("existing evaluator exceeded replay timeout")
        else:
            report["exit_code"] = result.returncode
            report["stderr_tail"] = result.stderr[-4000:]
            if result.returncode in (0, 1) and output.is_file():
                report["evaluation"] = json.loads(output.read_text())
                report["status"] = "observed"
            else:
                report["status"] = "error"
                report["reasons"].append("existing evaluator failed to produce a verdict")
    report["inputs"] = [{"path": path, "sha256": digest} for path, digest in before.items()]
    changed = [path for path, digest in before.items() if not Path(path).is_file() or file_digest(path) != digest]
    if changed:
        report["status"] = "error"
        report["evaluation"] = None
        report["reasons"].append("evaluator inputs changed during replay: " + ", ".join(changed))
    report["elapsed_seconds"] = time.perf_counter() - started
    return report
