"""Read-only changed-source clues, scoped to known product compute owners.

Patterns are heuristic leads. They never establish runtime cost or gate a route.
Git selects bytes from a commit, index or worktree; no checkout/reset is used.
"""
from __future__ import annotations

import ast
import difflib
import hashlib
import re
import subprocess
import time
from pathlib import Path

from ..checks import SourceIndex
from .rules import finding
from .native_source import SUFFIXES, analyze_native

PRODUCT = ("hipengine/runtime/", "hipengine/generation/", "hipengine/dispatch/", "hipengine/models/", "hipengine/kernels/")
HOT = re.compile(r"(?:^|_)(?:step|decode|prefill|forward|compute)(?:_|$)")
COLD = re.compile(r"(?:^|_)(?:init|prepare|load|close|publish|reference)(?:_|$)")
COPY = {"hipengine.core.memory.copy_device_to_host", "hipengine.core.memory.copy_host_array_to_device"}
SETUP = {"ctypes.CDLL", "ctypes.CFUNCTYPE", "hipengine.core.build.build_hip",
         "hipengine.core.build.build_cuda", "hipengine.core.memory.malloc",
         "hashlib.sha256", "subprocess.run", "subprocess.check_output"}
NATIVE = {"hipengine.runtime.gguf_linear.launch_gguf_linear",
          "hipengine.runtime.gguf_linear.launch_gguf_linear_exact_rows"}
MATH = {"numpy.matmul", "numpy.dot", "numpy.einsum", "numpy.exp", "numpy.sum"}
SYNC = {"device_synchronize", "stream_synchronize", "event_synchronize"}
MAX_SOURCE_BYTES = 8 << 20


def _name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return _name(node.value) + "." + node.attr
    return ""


def analyze_source(text, path):
    """Analyze known compute owners; source clues never prove dynamic cost."""
    if path.startswith("hipengine/kernels/") and path.endswith(SUFFIXES):
        return analyze_native(text, path)
    if not path.endswith(".py") or not path.startswith(PRODUCT):
        return {"status": "not_applicable", "findings": [], "reason": "not a supported Python compute owner"}
    try:
        tree = ast.parse(text, filename=path)
    except (SyntaxError, ValueError) as exc:
        return {"status": "error", "findings": [], "reason": str(exc)}
    aliases = {}
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    for node in tree.body:
        if isinstance(node, ast.Import):
            for a in node.names:
                aliases[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom) and not node.level:
            for a in node.names:
                aliases[a.asname or a.name] = (node.module or "") + "." + a.name
    index = SourceIndex(text)
    findings = []
    if not path.startswith('hipengine/kernels/'):
        for node in ast.walk(tree):
            if not isinstance(node, ast.Compare):
                continue
            literals = sorted({n.value for n in ast.walk(node)
                               if isinstance(n, ast.Constant) and isinstance(n.value, str)
                               and re.fullmatch(r'(?:hip_)?gfx[0-9a-f]+|(?:cuda_)?sm[0-9]+', n.value)})
            if not literals:
                continue
            item = finding('PERF023', 'Architecture literal comparison outside a backend owner; inspect capability/registry ownership.',
                           [{'architectures': literals, 'source_only': True}], confidence='heuristic',
                           location={'path': path, 'line': node.lineno, 'symbol': index.scope(node.lineno)})
            item['fingerprint'] = hashlib.sha256(repr(('PERF023', index.scope(node.lineno), ast.dump(node))).encode()).hexdigest()
            item['source_span'] = [node.lineno, node.end_lineno]
            findings.append(item)
    bodies = {}
    for fn in tree.body:
        if (not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
                or fn.decorator_list or not HOT.search(fn.name) or COLD.search(fn.name)
                or len(fn.body) < 3):
            continue
        signature = (type(fn).__name__, ast.dump(fn.args),
                     tuple(ast.dump(stmt) for stmt in fn.body),
                     ast.dump(fn.returns) if fn.returns else None)
        if signature in bodies:
            original = bodies[signature]
            item = finding('PERF011', 'Source-identical compute bodies in one module; inspect reuse and semantic contracts.',
                           [{'original': original.name, 'duplicate': fn.name, 'source_only': True}],
                           confidence='heuristic', location={'path': path, 'line': fn.lineno, 'symbol': fn.name})
            item['fingerprint'] = hashlib.sha256(repr(('PERF011', original.name, fn.name, signature)).encode()).hexdigest()
            item['source_span'] = [fn.lineno, fn.end_lineno]
            findings.append(item)
        else:
            bodies[signature] = fn
    function_bindings = {}
    for call in (n for n in ast.walk(tree) if isinstance(n, ast.Call)):
        ancestors = []
        node = call
        while node in parents:
            node = parents[node]; ancestors.append(node)
        fn = next((n for n in ancestors if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))), None)
        if fn is None or not HOT.search(fn.name) or COLD.search(fn.name):
            continue
        loops = [n for n in ancestors if isinstance(n, (ast.For, ast.AsyncFor, ast.While)) and n.lineno >= fn.lineno]
        name = _name(call.func)
        root, _, suffix = name.partition(".")
        if fn not in function_bindings:
            local_aliases = dict(aliases)
            # Do not mistake a shadowed imported name for the operation.
            for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs):
                local_aliases.pop(arg.arg, None)
            for n in ast.walk(fn):
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                    local_aliases.pop(n.id, None)
            function_bindings[fn] = local_aliases
        local_aliases = dict(function_bindings[fn])
        for n in fn.body:
            if isinstance(n, ast.Import) and n.lineno < call.lineno:
                for a in n.names:
                    local_aliases[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
            elif isinstance(n, ast.ImportFrom) and not n.level and n.lineno < call.lineno:
                for a in n.names:
                    local_aliases[a.asname or a.name] = (n.module or "") + "." + a.name
        resolved = local_aliases.get(root, root) + ("." + suffix if suffix else "")
        leaf = name.rsplit(".", 1)[-1]
        rules = []
        compute = resolved in NATIVE or (resolved.startswith("hipengine.kernels.") and not leaf.startswith("build"))
        if loops and resolved.startswith(("hipengine.quant.gguf_x8.repack_gguf_", "hipengine.quant.gguf_t16.repack_gguf_")):
            rules.append(("PERF010", "Weight repacking inside a compute loop; inspect input generations and invalidation before assuming redundant work."))
        if resolved in {'numpy.argmax', 'numpy.argsort', 'numpy.argpartition'} and call.args and isinstance(call.args[0], ast.Name):
            host = call.args[0].id
            copied = False
            def resolve_expr(expr):
                key, _, tail = _name(expr).partition('.')
                return local_aliases.get(key, key) + ('.' + tail if tail else '')
            # Only straight-line statements: branches and aliases need dataflow
            # analysis rather than an inferred buffer association.
            for stmt in fn.body:
                if stmt.lineno >= call.lineno:
                    break
                if any(isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id == host
                       for n in ast.walk(stmt)):
                    copied = False
                if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
                    continue
                copy_call = stmt.value
                if resolve_expr(copy_call.func) != 'hipengine.core.memory.copy_device_to_host' or len(copy_call.args) < 2:
                    continue
                pointer = copy_call.args[0]
                if (isinstance(pointer, ast.Call)
                        and resolve_expr(pointer.func) == 'hipengine.core.memory.host_array_ptr'
                        and len(pointer.args) == 1 and isinstance(pointer.args[0], ast.Name)
                        and pointer.args[0].id == host):
                    copied = True
            if copied:
                rules.append(('PERF020', 'Host selection follows device readback into the same named array; inspect sampling/routing semantics and existing device implementations.'))
        if loops and compute:
            rules.append(("PERF003", "Compute invocation inside a Python loop; check independent rows/tokens versus required sequencing."))
        if resolved in COPY or leaf in {"cpu", "numpy", "item"}:
            rules.append(("PERF004", "Host boundary inside compute; trace buffer role/bytes before judging whether it is avoidable."))
        if resolved in SETUP:
            rules.append(("PERF006", "Setup/allocation call in a compute owner; check warmed execution and existing caches."))
        if loops and leaf in SYNC:
            rules.append(("PERF007", "Host wait inside a compute loop; attribute required dependencies before removing it."))
        if loops and (resolved in MATH or leaf == "_step_native_rows"):
            rules.append(("PERF005", "Fine-grained Python data-plane work; measure coarse native submission and host cost."))
        for rule, message in rules:
            item = finding(rule, message, [{"symbol": resolved, "source_only": True}], confidence="heuristic",
                           location={"path": path, "line": call.lineno, "symbol": index.scope(call.lineno)})
            context = [ast.dump(n.test if isinstance(n, ast.While) else n.iter, include_attributes=False) for n in loops]
            signature = (rule, index.scope(call.lineno), ast.dump(call, include_attributes=False), context)
            item["fingerprint"] = hashlib.sha256(repr(signature).encode()).hexdigest()
            item["source_span"] = [min([call.lineno, *[n.lineno for n in loops]]), call.end_lineno]
            findings.append(item)
    return {"status": "observed", "findings": findings, "reason": "source clues only; dynamic coverage unknown"}


def _git(root, *args, allow_missing=False):
    result = subprocess.run(["git", *args], cwd=root, capture_output=True, timeout=30)
    if result.returncode:
        if allow_missing:
            return b""
        raise ValueError(result.stderr.decode(errors="replace").strip())
    return result.stdout


def _text(data, path):
    if len(data) > MAX_SOURCE_BYTES:
        raise ValueError(f"source exceeds {MAX_SOURCE_BYTES} byte bound: {path}")
    if b"\0" in data:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def diff_report(root, base="HEAD", *, staged=False, merge_base=False):
    started = time.perf_counter()
    root = Path(root).resolve()
    root = Path(_git(root, "rev-parse", "--show-toplevel").decode().strip())
    revision = _git(root, "rev-parse", "--verify", "--end-of-options", base + "^{commit}").decode().strip()
    if merge_base:
        revision = _git(root, "merge-base", revision, "HEAD").decode().strip()
    args = ["diff", "--no-ext-diff", "--no-renames", "--name-only", "-z"]
    if staged:
        args.append("--cached")
    paths = set(_git(root, *args, revision, "--").split(b"\0")) - {b""}
    if not staged:
        paths.update(set(_git(root, "ls-files", "--others", "--exclude-standard", "-z").split(b"\0")) - {b""})
    changes, introduced, existing, resolved, unavailable = [], [], [], [], []
    for raw in sorted(paths):
        path = raw.decode("utf-8")
        supported = (path.endswith(".py") and path.startswith(PRODUCT)) or (path.startswith("hipengine/kernels/") and path.endswith(SUFFIXES))
        if not supported:
            changes.append({"path": path, "status": "not_analyzed"})
            continue
        old = _text(_git(root, "show", f"{revision}:{path}", allow_missing=True), path)
        if staged:
            new = _text(_git(root, "show", f":{path}", allow_missing=True), path)
        else:
            disk = root / path
            if disk.is_symlink() or (disk.exists() and not disk.resolve().is_relative_to(root)):
                unavailable.append({"path": path, "reason": "symlink/external source not followed"}); continue
            new = _text(disk.read_bytes() if disk.is_file() else b"", path)
        change = {"path": path, "status": "deleted" if new == "" else "added" if old == "" else "modified"}
        changes.append(change)
        if new is None or old is None:
            unavailable.append({"path": path, "reason": "binary/non-UTF8 source"}); continue
        changed_lines = set()
        for tag, _, _, j1, j2 in difflib.SequenceMatcher(None, old.splitlines(), new.splitlines(), autojunk=False).get_opcodes():
            if tag != "equal":
                changed_lines.update(range(j1 + 1, j2 + 1))
        change["changed_lines"] = sorted(changed_lines)
        before, after = analyze_source(old, path), analyze_source(new, path)
        if after["status"] == "partial":
            change["coverage"] = after["reason"]
        if after["status"] == "error" or before["status"] == "error":
            unavailable.append({"path": path, "reason": f"before: {before['reason']}; after: {after['reason']}"})
            # A broken parse cannot prove old findings repaired.
            continue
        before_keys = {f["fingerprint"] for f in before["findings"]}
        after_keys = {f["fingerprint"] for f in after["findings"]}
        for f in after["findings"]:
            added = f["fingerprint"] not in before_keys
            f["introduced"] = added
            # Import/owner changes can introduce a resolved call finding even
            # when the call's own line is unchanged.
            if added:
                introduced.append(f)
            else:
                existing.append(f)
        resolved.extend(f for f in before["findings"] if f["fingerprint"] not in after_keys)
    return {"schema_version": 1, "status": "partial" if unavailable or any("coverage" in c for c in changes) else "observed", "base": revision,
            "mode": "staged" if staged else "worktree", "changes": changes, "findings": introduced,
            "preexisting_findings": existing, "resolved_findings": resolved, "unavailable": unavailable,
            "elapsed_seconds": time.perf_counter() - started,
            "coverage": "Changed Python compute owners and explicit native kernels; indirect calls, preprocessor expansion and whole-program behavior are not inferred."}
