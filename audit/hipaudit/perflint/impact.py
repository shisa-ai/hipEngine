"""Read-only impact from explicit imports and native-source references.

Reuse test-tier names; never import tests or product modules to discover owners.
Dynamic registry/call dependencies not represented here remain a coverage gap.
"""
from __future__ import annotations

import ast
from collections import deque
from pathlib import Path
import re
import time

from scripts.check_test_tiers import TEST_NAME, TIERS
from .native_source import SUFFIXES
from .rules import finding

ROOTS = ("hipengine", "scripts", "tests", "audit/hipaudit", "audit/tests")


def _module(path):
    value = path[:-3].replace("/", ".")
    return value.removesuffix(".__init__")


def _dependencies(path, text, modules, native):
    tree = ast.parse(text, filename=path)
    dependencies = set()
    package = _module(path).split(".")
    if not path.endswith("/__init__.py"): package.pop()
    for node in ast.walk(tree):
        imports = []
        if isinstance(node, ast.Import):
            imports = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            prefix = ".".join(package[:len(package)-node.level+1]) if node.level else ""
            name = ".".join(p for p in (prefix, node.module) if p)
            imports = [name, *(name+"."+a.name for a in node.names)]
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            value = node.value
            if value in modules: imports = [value]  # explicit importlib module name
            if value in native: dependencies.add(value)
            candidate = str(Path(path).parent / value) if "\n" not in value and len(value) < 512 else ""
            if candidate in native: dependencies.add(candidate)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "with_suffix":
            if (isinstance(node.func.value, ast.Call) and isinstance(node.func.value.func, ast.Name)
                    and node.func.value.func.id == "Path" and len(node.func.value.args) == 1
                    and isinstance(node.func.value.args[0], ast.Name) and node.func.value.args[0].id == "__file__"
                    and node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value in SUFFIXES):
                sibling = str(Path(path).with_suffix(node.args[0].value))
                if sibling in native: dependencies.add(sibling)
        dependencies.update(modules[name] for name in imports if name in modules)
    dependencies.discard(path)
    return dependencies


def impact_report(root, changed_paths, *, selected_tests=None):
    started = time.perf_counter()
    root = Path(root).resolve()
    changed = sorted(set(changed_paths))
    if any(Path(p).is_absolute() or ".." in Path(p).parts for p in changed):
        raise ValueError("changed paths must be repository-relative")
    docs_only = bool(changed) and all(p.endswith(".md") or p.startswith("docs/") for p in changed)
    if docs_only or not changed:
        return {"schema_version": 1, "kind": "perflint_impact", "status": "observed", "changed_paths": changed,
                "tests": [], "probes": [], "unresolved": [], "findings": [], "scoring_changes": [],
                "missing_selected_tests": [], "fallback_commands": [],
                "commands": {"docs": [["python3", "scripts/docs/check_all.py"]]} if changed else {},
                "elapsed_seconds": time.perf_counter()-started}
    files = {}
    for directory in ROOTS:
        for p in (root / directory).rglob("*.py"):
            if not p.is_symlink() and "__pycache__" not in p.parts:
                files[p.relative_to(root).as_posix()] = p
    native = {p.relative_to(root).as_posix() for p in (root / "hipengine/kernels").rglob("*")
              if p.is_file() and p.suffix in SUFFIXES and not p.is_symlink()}
    # Deleted source may still be named by surviving owners/tests.
    native.update(p for p in changed if p.endswith(SUFFIXES))
    modules = {_module(p): p for p in files}
    modules.update({_module(p): p for p in changed if p.endswith(".py")})
    texts, parse_errors = {}, []
    for path, disk in files.items():
        try:
            texts[path] = disk.read_text()
        except (UnicodeError, OSError) as exc:
            parse_errors.append({"path": path, "reason": f"source unavailable: {exc}"})
    dependencies = {}
    import_text = {path: "\n".join(re.findall(r"\b(?:from\s+[\w.]+\s+import|import)\s+(?:\([^)]*\)|(?:\\\n|[^\n;])+)", text)) for path, text in texts.items()}
    def parents(current):
        # Only parse files that can spell this dependency. Relative imports and
        # aliases still contain the leaf name; sibling native owners may name
        # only __file__. This is a prefilter, never a positive dependency proof.
        leaf = _module(current).rsplit(".", 1)[-1] if current.endswith(".py") else Path(current).name
        for path, text in texts.items():
            sibling = Path(path).with_suffix(Path(current).suffix).as_posix() == current
            if leaf not in text and not sibling:
                continue
            if current.endswith(".py") and leaf not in import_text[path] and _module(current) not in text:
                continue
            if path not in dependencies:
                try:
                    dependencies[path] = _dependencies(path, text, modules, native)
                except (SyntaxError, ValueError) as exc:
                    dependencies[path] = set()
                    parse_errors.append({"path": path, "reason": f"dependency parse unavailable: {exc}"})
            if current in dependencies[path]:
                yield path
    tests, coverage, truncated = {}, {}, set()
    for path in changed:
        max_edges = 3 if path.endswith(SUFFIXES) else 1
        chain, queue = {path: [path]}, deque([path])
        while queue:
            current = queue.popleft()
            match = TEST_NAME.fullmatch(Path(current).name)
            if match:
                tests.setdefault(current, {"path": current, "tier": match[1], "dependency_chain": chain[current]})
                coverage.setdefault(path, []).append(current)
                continue
            if len(chain[current]) >= max_edges:
                # Native files may need wrapper/caller edges; Python owners use
                # direct tests. Report deeper callers rather than expand globally.
                for parent in parents(current):
                    match = TEST_NAME.fullmatch(Path(parent).name)
                    if match:
                        tests.setdefault(parent, {"path": parent, "tier": match[1], "dependency_chain": [parent, *chain[current]]})
                        coverage.setdefault(path, []).append(parent)
                    elif parent not in chain:
                        truncated.add(path)
                continue
            for parent in sorted(parents(current)):
                if parent not in chain:
                    chain[parent] = [parent, *chain[current]]
                    queue.append(parent)
    for path in changed:
        if path in texts and path not in dependencies:
            try:
                _dependencies(path, texts[path], modules, native)
            except (SyntaxError, ValueError) as exc:
                parse_errors.append({"path": path, "reason": f"changed owner parse unavailable: {exc}"})
    unresolved = list(parse_errors)
    unresolved.extend({"path": path, "reason": "dependency depth bound reached; deeper callers require review or broader tiers"} for path in sorted(truncated))
    for path in changed:
        if path.endswith(".md") or path.startswith("docs/"): continue
        if path not in coverage: unresolved.append({"path": path, "reason": "no explicit dependency reaches an existing tiered test; review registry/dynamic ownership and use broader tiers"})
        if not (root / path).is_file(): unresolved.append({"path": path, "reason": "deleted/missing owner; surviving references are not complete historical impact"})
    selected = set(selected_tests) if selected_tests is not None else None
    missing = sorted(set(tests)-selected) if selected is not None else []
    findings = []
    if missing: findings.append(finding("PERF027", "Selected tests omit impacted modules; node-only selection does not establish whole-module coverage.", missing, kind="measurement_issue"))
    scoring = sorted(p for p in changed if p.startswith(("tests/", "audit/tests/", "hipengine/benchmark/", "scripts/execution_profile")) or p in {"conftest.py", "pyproject.toml"})
    if scoring: findings.append(finding("PERF028", "Tests/evaluator inputs changed; review skips, tolerances and scoring scope independently before accepting a win. This is not proof of weakening.", scoring, confidence="heuristic", kind="measurement_issue"))
    commands = {}
    for tier in TIERS:
        paths = sorted(p for p in tests if tests[p]["tier"] == tier)
        if paths:
            commands[tier] = [["python3", "-m", "pytest", *paths[i:i+40], "-q"] for i in range(0, len(paths), 40)]
    probes = []
    if any(p.startswith("hipengine/kernels/") and p.endswith(SUFFIXES) for p in changed):
        probes.append({"kind": "compiled_resources", "command": ["python3", "audit/audit.py", "perflint", "kernels", "--arch", "<actual-arch>", "--input", "<existing-build>"], "requires": "actual compiled object and architecture; no implicit build"})
    if any(p.startswith(("hipengine/runtime/", "hipengine/generation/", "hipengine/kernels/", "hipengine/dispatch/", "hipengine/core/", "hipengine/models/", "hipengine/quant/")) for p in changed):
        probes.append({"kind": "public_route_census", "phases": ["prefill", "decode"], "axes": ["batch_width", "context_length"], "requires": "explicit local model/backend and existing numerical/ownership gate; preflight never launches GPU work"})
    return {"schema_version": 1, "kind": "perflint_impact", "status": "partial" if unresolved else "observed",
            "changed_paths": changed, "tests": [tests[p] for p in sorted(tests)], "commands": commands,
            "probes": probes, "unresolved": unresolved, "missing_selected_tests": missing,
            "scoring_changes": scoring, "findings": findings,
            "fallback_commands": [["python3", "-m", "pytest", "--suite", tier, "-q"] for tier in ("unit", "integration", "gpu")] if unresolved else [],
            "mapping_source": "current_worktree",
            "coverage": "Explicit dependencies: direct tests for Python, up to three edges for native source (owner, wrapper, caller, test). Dynamic registry edges, deeper callers and test adequacy require review; recommendations do not mean checks ran.",
            "elapsed_seconds": time.perf_counter()-started}
