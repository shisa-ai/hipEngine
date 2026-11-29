"""Explicit pytest execution and raw-result replay for impact-selected modules.

This is a local evidence adapter, not a sandbox or a new test runner. Source,
pytest plugins, configuration, and the receipt's producer must be trusted.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

from hipengine.benchmark.rocprof_cache import _run_monitored, RocprofCacheError
from scripts.check_test_tiers import TEST_NAME, TIERS
from .capture import source_identity
from .evidence import file_digest
from .impact import impact_report


def _identity(source):
    return tuple(source.get(key) for key in ("commit", "dirty_fingerprint"))


def _module(root, value):
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or not TEST_NAME.fullmatch(path.name):
        raise ValueError(f"not a repository-relative tiered test module: {value}")
    if not (root / path).resolve().is_relative_to(root):
        raise ValueError(f"test module escapes repository: {value}")
    return path.as_posix()


def _raw_file(directory, path):
    return {"path": path.relative_to(directory).as_posix(), "sha256": file_digest(path)}


def _open_raw(directory, ref):
    path = (directory / ref["path"]).resolve()
    if not path.is_relative_to(directory) or not path.is_file():
        raise ValueError(f"missing or external raw result: {ref['path']}")
    if file_digest(path) != ref["sha256"]:
        raise ValueError(f"raw result hash mismatch: {ref['path']}")
    return path


def _junit(path):
    tree = ET.parse(path)
    if tree.getroot().tag not in {"testsuites", "testsuite"}:
        raise ValueError("unexpected JUnit root")
    counts = dict.fromkeys(("passed", "failed", "errors", "skipped"), 0)
    modules, cases = set(), set()
    for case in tree.iter("testcase"):
        state = ("errors" if case.find("error") is not None else
                 "failed" if case.find("failure") is not None else
                 "skipped" if case.find("skipped") is not None else "passed")
        counts[state] += 1
        if case.get("file"):
            modules.add(case.get("file"))
            cases.add((case.get("file"), case.get("name")))
    return counts, modules, cases


def execute_checks(root, changed_paths, *, results_dir, tiers=("unit",), timeout=300):
    """Recompute selection, then execute only explicitly allowed test tiers.

    Results must be outside the repository and in a new directory so collection
    cannot change the source fingerprint or overwrite previous raw evidence.
    """
    root, directory = Path(root).resolve(), Path(results_dir).resolve()
    if directory.is_relative_to(root):
        raise ValueError("test results must be outside the source repository")
    if not tiers or set(tiers) - set(TIERS):
        raise ValueError("select at least one existing test tier")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    source = source_identity(root)
    impact = impact_report(root, changed_paths)
    selected = [_module(root, test["path"]) for test in impact["tests"] if test["tier"] in tiers]
    directory.mkdir(parents=True, exist_ok=False)
    environment = dict(os.environ)
    # Selection must not be silently narrowed by a caller's -k/-m/-x options.
    ignored = {k: environment.pop(k) for k in ("PYTEST_ADDOPTS", "PYTEST_CURRENT_TEST") if k in environment}
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    packet = {"schema_version": 1, "kind": "perflint_test_execution",
              "timestamp": datetime.now(timezone.utc).isoformat(),
              "source": source, "changed_paths": impact["changed_paths"],
              "tiers": list(tiers), "impact": impact, "runs": [],
              "python": sys.executable, "ignored_pytest_environment": ignored,
              "environment": {k: v for k, v in environment.items()
                              if k.startswith(("HIPENGINE_", "ROCR_", "HIP_", "PYTEST_"))},
              "limitations": ["Explicit dependencies establish relevance, not complete test adequacy.",
                              "Raw hashes detect accidental modification; this is not signed evidence or a sandbox.",
                              "Candidate tests, conftest and pytest plugins run normally; changed scoring requires independent review."]}
    for index, start in enumerate(range(0, len(selected), 40)):
        modules = selected[start:start+40]
        junit, stdout, stderr = [directory / f"{index}.{suffix}" for suffix in ("xml", "stdout", "stderr")]
        collection = directory / f"{index}.collection.json"
        # A passive pytest plugin records deselection/early termination; JUnit
        # alone cannot distinguish a whole module from a narrowed subset.
        command = [sys.executable, str(Path(__file__).with_name("pytest_capture.py")), str(collection),
                   "-o", "addopts=", "-o", "junit_family=xunit1",
                   f"--junitxml={junit}", "-q", *modules]
        row = {"command": command, "modules": modules, "returncode": None, "error": None}
        try:
            result = _run_monitored(command, cwd=root, environment=environment,
                                    stdout_path=stdout, stderr_path=stderr, timeout_seconds=timeout)
            row["returncode"] = result["returncode"]
        except (OSError, RocprofCacheError) as exc:
            row["error"] = str(exc)
        for key, path in (("junit", junit), ("collection", collection), ("stdout", stdout), ("stderr", stderr)):
            row[key] = _raw_file(directory, path) if path.is_file() else None
        packet["runs"].append(row)
        if row["error"]: break
    packet["source_after"] = source_identity(root)
    receipt = directory / "checks.json"
    receipt.write_text(json.dumps(packet, indent=2, sort_keys=True) + "\n")
    report = replay_checks(receipt, root=root)
    # Summaries are a convenience only; replay always recomputes from raw files.
    packet.update({key: report[key] for key in ("status", "verdict", "summary", "reasons", "omitted_tests")})
    receipt.write_text(json.dumps(packet, indent=2, sort_keys=True) + "\n")
    return {**packet, "receipt": str(receipt)}


def replay_checks(receipt, *, root, source=None, impact=None):
    """Reopen JUnit/logs, check source binding and rederive impact coverage."""
    root, receipt = Path(root).resolve(), Path(receipt).resolve()
    packet = json.loads(receipt.read_text())
    if packet.get("schema_version") != 1 or packet.get("kind") != "perflint_test_execution":
        raise ValueError("unsupported test execution receipt")
    current = source_identity(root)
    expected_source = current if source is None else source
    reasons, summary, executed, missing = [], dict.fromkeys(("passed", "failed", "errors", "skipped"), 0), set(), set()
    status, malformed = "observed", False
    identities = [_identity(s) for s in (packet["source"], packet["source_after"], current, expected_source)]
    if any(not all(value) for value in identities) or any(value != identities[0] for value in identities[1:]):
        reasons.append("source changed during execution, since execution, or differs from the measured source")
    derived = impact_report(root, packet["changed_paths"])
    if impact is not None and sorted(impact.get("changed_paths", [])) != derived["changed_paths"]:
        reasons.append("supplied preflight changed paths differ from executed impact")
    required = {test["path"] for test in derived["tests"]}
    allowed = {test["path"] for test in derived["tests"] if test["tier"] in packet["tiers"]}
    for row in packet["runs"]:
        modules = {_module(root, value) for value in row["modules"]}
        if not modules or modules - allowed or executed & modules:
            reasons.append("test execution modules are unexpected, duplicated or outside selected tiers")
            malformed = True
        executed.update(modules)
        if row.get("error"):
            reasons.append(row["error"])
            status = "error"
            continue
        if row["returncode"] not in (0, 1, 5):
            reasons.append(f"pytest collection/tool error: exit {row['returncode']}")
            status = "error"
        try:
            for key in ("stdout", "stderr"):
                _open_raw(receipt.parent, row[key])
            counts, observed_modules, observed_cases = _junit(_open_raw(receipt.parent, row["junit"]))
            collection = json.loads(_open_raw(receipt.parent, row["collection"]).read_text())
            if collection["exitstatus"] != row["returncode"]:
                raise ValueError("pytest exit status differs from collection receipt")
            if not collection["collection_complete"]:
                reasons.append("pytest did not finish collection")
            if collection["deselected"]:
                reasons.append("pytest deselected tests; selected modules are not fully exercised")
            nodes = collection["selected"]
            expected_cases = {(node.split("::")[0], node.rsplit("::", 1)[-1]) for node in nodes}
            if not expected_cases <= observed_cases or sum(counts.values()) < len(nodes):
                reasons.append("collected tests lack raw outcomes (early termination or incomplete JUnit)")
        except (OSError, ValueError, TypeError, KeyError, ET.ParseError) as exc:
            reasons.append(f"raw result unavailable: {exc}")
            malformed = True
            continue
        for key, value in counts.items(): summary[key] += value
        missing.update(modules - observed_modules)
        if row["returncode"] == 1 and not (counts["failed"] or counts["errors"]):
            reasons.append("pytest failed without a corresponding raw failure")
            malformed = True
    omitted = sorted(required - executed)
    if omitted: reasons.append("impacted modules were not executed; select their tiers explicitly")
    if missing: reasons.append("selected modules lack raw test-case coverage: " + ", ".join(sorted(missing)))
    if summary["skipped"]: reasons.append("skipped tests do not establish their contracts")
    if not sum(summary.values()): reasons.append("no test cases observed")
    if derived["unresolved"]: reasons.append("impact dependencies remain unresolved")
    if impact and (impact.get("unresolved") or impact.get("missing_selected_tests")):
        reasons.append("supplied preflight has unresolved or omitted coverage")
    if reasons and status == "observed": status = "partial"
    source_matches = all(value == identities[0] and all(value) for value in identities)
    if not malformed and source_matches and (summary["failed"] or summary["errors"]):
        verdict = "failed"
        if status != "error": status = "observed"
    else:
        verdict = "passed" if not reasons and summary["passed"] else "unknown"
    return {"schema_version": 1, "kind": "perflint_test_replay", "status": status,
            "verdict": verdict, "summary": summary, "reasons": reasons,
            "source": packet["source"], "impact": derived, "omitted_tests": omitted,
            "receipt": str(receipt), "receipt_sha256": file_digest(receipt),
            "limitations": packet.get("limitations", [])}
