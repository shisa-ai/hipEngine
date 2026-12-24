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
    "hipengine/benchmark/position_buckets.py",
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
    fields = {"schema_version", "arithmetic_class", "capture_provenance", *REQUIRED, *REPEATED, *OPTIONAL}
    if not isinstance(packet, dict) or set(packet) - fields:
        raise ValueError("evaluation packet has unknown fields; verdicts/threshold overrides are not inputs")
    if packet.get("schema_version") != 1 or set(REQUIRED) - packet.keys():
        raise ValueError("evaluation packet missing required paths or unsupported schema")
    if packet.get("arithmetic_class") not in {"T0", "T1", "T2", "T3"}:
        raise ValueError("evaluation packet needs arithmetic_class T0/T1/T2/T3")
    paths, command_args = {packet_path}, []
    receipt_path = None
    if 'capture_provenance' in packet:
        value = packet['capture_provenance']
        if not isinstance(value, str) or not value:
            raise ValueError('capture_provenance needs a nonempty path')
        receipt_path = (packet_path.parent / value).resolve()
        paths.add(receipt_path)
    capture_inputs = {}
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
                capture_bytes = path.read_bytes()
                capture = json.loads(capture_bytes)
                if not isinstance(capture, dict): raise ValueError(f"{path}: capture must be an object")
                logits = capture.get("logits_path")
                if not isinstance(logits, str) or not logits: raise ValueError(f"{path}: missing logits_path")
                logits_path = (path.parent / logits).resolve()
                paths.add(logits_path)
                capture_inputs.setdefault(key, []).append({
                    'path': str(path), 'run_id': capture.get('run_id'),
                    'sha256': hashlib.sha256(capture_bytes).hexdigest(),
                    'rows': capture.get('rows'),
                    'controls': capture.get('controls'),
                    'control_schedule': [{key: control.get(key) for key in
                        ('scenario_id', 'scenario_step', 'request_id', 'input_token_id',
                         'position', 'context_length', 'physical_slot', 'execution_row',
                         'physical_width', 'active')}
                        for control in capture.get('controls', [])],
                    'logits': {'path': str(logits_path)}})
    missing = [str(p) for p in sorted(paths) if not p.is_file()]
    report = {"schema_version": 1, "kind": "perflint_evaluator_replay", "status": "unavailable",
              "scorer": None,
              "producer_provenance": {"status": "unknown"},
              "packet": str(packet_path), "inputs": [], "capture_inputs": {}, "evaluation": None,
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
    if any(ref['sha256'] != before[ref['path']]
           for refs in capture_inputs.values() for ref in refs):
        raise ValueError('capture changed while resolving evaluator inputs')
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
    for references in capture_inputs.values():
        for ref in references:
            ref['sha256'] = before[ref['path']]
            ref['logits']['sha256'] = before[ref['logits']['path']]
    report['capture_inputs'] = capture_inputs
    if receipt_path is not None:
        receipt_bytes = receipt_path.read_bytes()
        receipt = json.loads(receipt_bytes)
        reasons = []
        if not isinstance(receipt, dict) or receipt.get('kind') != 'execution_profile_capture_provenance' or receipt.get('schema_version') != 1:
            reasons.append('unsupported producer receipt')
            receipt = {}
        declared = receipt.get('captures', [])
        if not isinstance(declared, list):
            declared = []
        for refs in capture_inputs.values():
            for ref in refs:
                matches = [item for item in declared if isinstance(item, dict)
                           and item.get('path') == ref['path']]
                if len(matches) != 1 or matches[0].get('sha256') != ref['sha256']:
                    reasons.append('missing, duplicate or mismatched capture: ' + ref['path'])
                elif matches[0].get('logits') != ref['logits']:
                    reasons.append('missing or mismatched capture logits: ' + ref['path'])
        if (receipt.get('source_changed_during_capture') is not False
                or not receipt.get('source')
                or receipt.get('source') != receipt.get('source_after')):
            reasons.append('producer source stability is not established')
        if hashlib.sha256(receipt_bytes).hexdigest() != before[str(receipt_path)]:
            reasons.append('producer receipt changed during replay')
        report['producer_provenance'] = {
            'status': 'invalid' if reasons else 'observed', 'reasons': reasons,
            'path': str(receipt_path), 'sha256': before[str(receipt_path)],
            'coverage': receipt.get('coverage', {}),
            'identity': {key: receipt.get(key) for key in
                         ('source', 'builds', 'model', 'backend', 'target_arch', 'entry_point')},
            'limitations': ['Association checks supplied capture hashes, not producer authenticity or census binding.'],
        }
    changed = [path for path, digest in before.items() if not Path(path).is_file() or file_digest(path) != digest]
    if changed:
        report["status"] = "error"
        report["evaluation"] = None
        report["reasons"].append("evaluator inputs changed during replay: " + ", ".join(changed))
    report["elapsed_seconds"] = time.perf_counter() - started
    return report
