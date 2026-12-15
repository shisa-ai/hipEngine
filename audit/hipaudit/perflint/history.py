"""Read-only verification of curated historical source references.

Blob identity proves which source was inspected, not GPU correctness, historical
cost, agent attribution, or the truth of every worklog claim.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess

from .source import analyze_source


def verify_history(root, catalog):
    root, catalog = Path(root).resolve(), Path(catalog).resolve()
    raw = catalog.read_bytes()
    payload = json.loads(raw)
    if not isinstance(payload, dict) or payload.get("schema_version") != 1 or payload.get("kind") != "perflint_history_seeds":
        raise ValueError("unsupported historical seed catalog")
    incidents = payload.get("incidents")
    if not isinstance(incidents, list) or not incidents:
        raise ValueError("historical incidents must be a nonempty list")
    results = []
    ids = set()
    for incident in incidents:
        if not isinstance(incident, dict) or not isinstance(incident.get("id"), str) or not incident["id"]:
            raise ValueError("historical incident requires an id")
        if incident["id"] in ids:
            raise ValueError("duplicate historical incident")
        ids.add(incident["id"])
        if not isinstance(incident.get("references"), list) or not incident["references"]:
            raise ValueError("historical references must be a nonempty list")
        references = []
        for ref in incident["references"]:
            if not isinstance(ref, dict):
                raise ValueError("historical reference must be an object")
            revision, path = ref.get("revision"), ref.get("path")
            if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
                raise ValueError("historical references require full commit hashes")
            if not isinstance(path, str) or not path or Path(path).is_absolute() or ".." in Path(path).parts:
                raise ValueError("historical source paths must be repository-relative")
            if not isinstance(ref.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", ref["sha256"]):
                raise ValueError("historical references require a SHA-256")
            fragments = ref.get("contains")
            if not isinstance(fragments, list) or not fragments or not all(isinstance(x, str) and x for x in fragments):
                raise ValueError("historical fragments must be nonempty strings")
            result = subprocess.run(["git", "show", f"{revision}:{path}"], cwd=root,
                                    capture_output=True, timeout=30)
            item = {**ref, "status": "unavailable", "source_findings": []}
            if result.returncode:
                item["reason"] = "Git object/path unavailable locally; no automatic fetch"
            else:
                data = result.stdout
                digest = hashlib.sha256(data).hexdigest()
                text = data.decode("utf-8")
                item["actual_sha256"] = digest
                item["fragments_match"] = all(fragment in text for fragment in ref["contains"])
                item["status"] = "observed" if digest == ref["sha256"] and item["fragments_match"] else "mismatch"
                analysis = analyze_source(text, path)
                item["source_analysis_status"] = analysis["status"]
                item["source_findings"] = analysis["findings"]
            references.append(item)
        results.append({"id": incident["id"], "references": references,
                        "status": "observed" if all(r["status"] == "observed" for r in references) else "partial",
                        "verification_scope": incident["verification_scope"],
                        "detector_coverage": incident["detector_coverage"],
                        "unknown": incident["unknown"]})
    return {"schema_version": 1, "kind": "perflint_history_verification", "incidents": results,
            "status": "observed" if results and all(r["status"] == "observed" for r in results) else "partial",
            "catalog": str(catalog), "catalog_sha256": hashlib.sha256(raw).hexdigest(),
            "eligible_for_performance_claim": False,
            "limitations": ["Curated source verification, not a representative incident-rate sample.",
                            "Source clues may miss the root cause; stored historical measurements are not rerun.",
                            "No model attribution, rework cost or GPU result is inferred from commit metadata."]}
