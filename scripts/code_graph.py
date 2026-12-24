#!/usr/bin/env python3
"""Answer "what depends on this, and who writes it" from the source itself.

Nothing is imported or executed, and nothing is checked in, so the answers
cannot go stale. Run ``python3 scripts/code_graph.py COMMAND --help``.

Before and after a change:

  impact [RANGE]      what an edit to a function, field or constant reaches:
                      unchanged functions to read next, copies that may drop a
                      field, tests to look at. RANGE is
                      OLD..NEW, or OLD to compare with the working tree
                      (default HEAD)
  fields CLASS        where an object is built, copied or listed by hand, and
                      which fields each site leaves out; CLASS.FIELD for one
  state NAME          readers and writers of a class's attributes, a function's
                      closure variables, one CLASS.ATTRIBUTE with its storage
                      and related state, or an attribute across the package
  key NAME            who writes and who reads a string key of a payload dict
  symbol NAME         where a definition lives, what it uses, who uses it

To choose what to clean up:

  contracts [PREFIX]  data that can go missing between modules without an error:
                      objects rebuilt field by field that leave fields at their
                      defaults, keys and payloads that list fields by hand, and
                      getattr probes for names nothing defines
  hotspots            where the size, shared state and import cycles are
  modules [PREFIX]    modules under a prefix: size, fan-in, fan-out
  module NAME         what a module imports, who imports it, its definitions
  path A B            shortest import chain from module A to module B
  dot, json [PREFIX]  the module graph for Graphviz, or everything as JSON

Limits: dynamic access (``getattr``, registries, plugins) is invisible. An
attribute on anything but ``self`` is matched by name, not by type. Use the output to find what a change may reach, not to prove that nothing else does.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict, deque
from collections.abc import Iterator
from dataclasses import dataclass, field
import difflib
from functools import cached_property
import gc
import json
from pathlib import Path
import re
import subprocess
import symtable
import sys

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "hipengine"
_DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef)
_MUTATORS = frozenset(
    "add append appendleft clear discard extend extendleft insert pop popitem popleft "
    "remove setdefault update".split()
)


@dataclass
class Definition:
    module: str
    name: str
    node: ast.AST
    uses: set[tuple[str, str]] = field(default_factory=set)

    @property
    def lines(self) -> int:
        return self.node.end_lineno - self.node.lineno + 1

    @property
    def kind(self) -> str:
        if isinstance(self.node, ast.ClassDef):
            return "class"
        return "function" if isinstance(self.node, _FUNCS) else "value"


@dataclass
class Module:
    name: str
    path: Path
    source: str
    tree: ast.Module
    definitions: dict[str, Definition] = field(default_factory=dict)
    # Local name -> (module, symbol); symbol is "" for a module object.
    bindings: dict[str, tuple[str, str]] = field(default_factory=dict)
    # The same for imports inside functions, by the function that holds them.
    # Names a module-level ``__getattr__`` resolves -> (module, symbol).
    lazy: dict[str, tuple[str, str]] = field(default_factory=dict)
    local_bindings: list[tuple[ast.AST, str, tuple[str, str]]] = field(default_factory=list)
    # Imported module -> True when some import of it runs at module load.
    imports: dict[str, bool] = field(default_factory=dict)

    @property
    def lines(self) -> int:
        return self.source.count("\n")

    @cached_property
    def nodes(self) -> list[ast.AST]:
        return list(ast.walk(self.tree))

    def at(self, node: ast.AST) -> str:
        """``path:line function`` for the innermost function around a node."""

        inside = [n for n in self.nodes if isinstance(n, _FUNCS) and n.lineno <= node.lineno <= n.end_lineno]
        owner = min(inside, key=lambda n: n.end_lineno - n.lineno).name if inside else "<module>"
        return f"{self.path.relative_to(ROOT) if self.path.is_relative_to(ROOT) else self.path}:{node.lineno} {owner}"

    def binding(self, name: str, line: int) -> tuple[tuple[str, str] | None, bool]:
        """What an imported name means at ``line``, and whether a function imported it."""

        inside = [(f.end_lineno - f.lineno, target) for f, local, target in self.local_bindings
                  if local == name and f.lineno <= line <= f.end_lineno]
        if inside:
            return min(inside)[1], True
        return self.bindings.get(name), False

    @cached_property
    def scopes(self) -> symtable.SymbolTable:
        return symtable.symtable(self.source, str(self.path), "exec")

    @cached_property
    def function_scopes(self) -> dict[tuple[str, int], symtable.SymbolTable]:
        found = {}
        pending = [self.scopes]
        while pending:
            table = pending.pop()
            found.setdefault((table.get_name(), table.get_lineno()), table)
            pending.extend(table.get_children())
        return found


def _module_name(path: Path, root: Path) -> str:
    parts = path.relative_to(root).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _targets(node: ast.stmt) -> list[str]:
    if isinstance(node, _DEFS):
        return [node.name]
    targets = node.targets if isinstance(node, ast.Assign) else (
        [node.target] if isinstance(node, (ast.AnnAssign, ast.AugAssign)) else []
    )
    return [n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)]


def _top_level(body: list[ast.stmt]) -> Iterator[ast.stmt]:
    """Module statements, including those guarded by ``if`` or ``try``."""

    for node in body:
        yield node
        for block in ("body", "orelse", "finalbody", "handlers"):
            if isinstance(node, (ast.If, ast.Try, ast.With)):
                for child in getattr(node, block, []):
                    yield from _top_level(child.body if isinstance(child, ast.ExceptHandler) else [child])


def _git(*args: str, root: Path = ROOT, stdin: str | None = None) -> str:
    done = subprocess.run(["git", "-C", str(root), *args], input=stdin, capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(done.stderr.strip() or f"git {args[0]} failed")
    return done.stdout


def read_revision(revision: str, paths: list[str], root: Path = ROOT) -> dict[Path, str]:
    """Python sources below ``paths`` as committed in ``revision``."""

    names = [n for n in _git("ls-tree", "-r", "--name-only", revision, "--", *paths, root=root).splitlines()
             if n.endswith(".py")]
    done = subprocess.run(["git", "-C", str(root), "cat-file", "--batch"], capture_output=True, check=True,
                          input="".join(f"{revision}:{n}\n" for n in names).encode())
    found, data, at = {}, done.stdout, 0
    for name in names:
        start = data.index(b"\n", at) + 1
        at = start + int(data[at:start].split()[-1])
        found[root / name] = data[start:at].decode()
        at += 1
    return found


class Graph:
    def __init__(self, root: Path = ROOT, trees: tuple[str, ...] = (PACKAGE,),
                 sources: dict[Path, str] | None = None) -> None:
        self.root = root
        self.modules: dict[str, Module] = {}
        if sources is None:
            sources = {path: path.read_text(encoding="utf-8")
                       for tree in trees for path in sorted((root / tree).rglob("*.py"))}
        for path, source in sources.items():
            name = _module_name(path, root)
            self.modules[name] = Module(name, path, source, ast.parse(source, str(path)))
        for module in self.modules.values():
            self._collect(module)
        for module in self.modules.values():
            self._resolve(module)
        self.importers: dict[str, set[str]] = defaultdict(set)
        self.users: dict[tuple[str, str], set[tuple[str, str]]] = defaultdict(set)
        for module in self.modules.values():
            for target in module.imports:
                self.importers[target].add(module.name)
            for definition in module.definitions.values():
                for use in definition.uses:
                    self.users[use].add((module.name, definition.name))

    def _collect(self, module: Module) -> None:
        eager = set(map(id, _top_level(module.tree.body)))
        for node in _top_level(module.tree.body):
            for name in _targets(node):
                module.definitions.setdefault(name, Definition(module.name, name, node))
        # Outer functions are walked first, so the innermost holder stays.
        holders = {id(child): f for f in module.nodes if isinstance(f, _FUNCS) for child in ast.walk(f)
                   if isinstance(child, (ast.Import, ast.ImportFrom))}
        typing_only = {
            id(child) for node in module.nodes
            if isinstance(node, ast.If) and "TYPE_CHECKING" in ast.unparse(node.test)
            for child in ast.walk(node)
        }
        for node in module.nodes:
            if isinstance(node, ast.Import):
                found = [(a.asname or a.name.split(".")[0], a.name if a.asname else a.name.split(".")[0], "", a.name)
                         for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    package = module.name.split(".")
                    if module.path.name != "__init__.py":
                        package = package[:-1]
                    package = package[: len(package) - node.level + 1]
                    base = ".".join([*package, *([base] if base else [])])
                found = []
                for alias in node.names:
                    child = f"{base}.{alias.name}"
                    is_module = child in self.modules
                    found.append((alias.asname or alias.name, child if is_module else base,
                                  "" if is_module else alias.name, child if is_module else base))
            else:
                continue
            holder = holders.get(id(node))
            for local, target, symbol, imported in found:
                if imported not in self.modules:
                    continue
                if holder is None:
                    module.bindings[local] = (target, symbol)
                else:
                    module.local_bindings.append((holder, local, (target, symbol)))
                if imported != module.name:
                    load_time = id(node) in eager and id(node) not in typing_only
                    module.imports[imported] = module.imports.get(imported, False) or load_time

        if "__getattr__" in module.definitions:
            # Lazy exports: ``_LAZY = {"Name": "package.module"}``.
            for table in (n for n in module.tree.body if isinstance(n, ast.Assign) and isinstance(n.value, ast.Dict)):
                for key, value in zip(table.value.keys, table.value.values):
                    if _text(value) in self.modules:
                        module.lazy[_text(key)] = (_text(value), _text(key))

    def origin(self, module: str, symbol: str) -> tuple[str, str]:
        """Follow re-exports to the module that defines a symbol."""

        seen = set()
        while (module, symbol) not in seen and module in self.modules:
            seen.add((module, symbol))
            owner = self.modules[module]
            passed_on = owner.bindings.get(symbol) or owner.lazy.get(symbol)
            if symbol in owner.definitions or passed_on is None:
                break
            target, renamed = passed_on
            if not renamed:
                return target, ""
            module, symbol = target, renamed
        return module, symbol

    def lookup(self, module: Module, node: ast.AST) -> tuple[str, str] | None:
        """The top-level definition an expression in ``module`` names."""

        if isinstance(node, ast.Name):
            bound, local = module.binding(node.id, node.lineno)
            if node.id in module.definitions and not local:
                return module.name, node.id
            target, symbol = bound or ("", "")
            return self.origin(target, symbol) if symbol else None
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            target, symbol = module.binding(node.value.id, node.lineno)[0] or ("", "x")
            return None if symbol else self.origin(target, node.attr)
        return None

    def _resolve(self, module: Module) -> None:
        # symtable knows real scoping, so a local that shadows a global is not
        # a use of that global.
        global_names: dict[tuple[str, int], set[str]] = {}
        def names(scope: symtable.SymbolTable) -> set[str]:
            found = {s.get_name() for s in scope.get_symbols() if s.is_global() and s.is_referenced()}
            return found.union(*(names(child) for child in scope.get_children()))
        for scope in module.scopes.get_children():
            global_names.setdefault((scope.get_name(), scope.get_lineno()), set()).update(names(scope))
        module_names = {name for name, (_, symbol) in module.bindings.items() if not symbol}
        for definition in module.definitions.values():
            node = definition.node
            used: set[str] = set()
            if isinstance(node, _DEFS):
                # Decorated definitions start at different lines in ast and symtable.
                lines = {node.lineno, *(d.lineno for d in node.decorator_list)}
                for line in lines:
                    used |= global_names.get((node.name, line), set())
                outer = [*node.decorator_list, *getattr(node, "bases", [])]
                if isinstance(node, _FUNCS):
                    arguments = node.args
                    outer += [*arguments.defaults, *filter(None, arguments.kw_defaults), node.returns,
                              *(a.annotation for a in (*arguments.args, *arguments.kwonlyargs, *arguments.posonlyargs))]
                for part in filter(None, outer):
                    used |= {n.id for n in ast.walk(part) if isinstance(n, ast.Name)}
            else:
                used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
            used.discard(definition.name)
            for name in used:
                if name in module.definitions:
                    definition.uses.add((module.name, name))
                elif name in module.bindings:
                    target, symbol = module.bindings[name]
                    if symbol:
                        definition.uses.add(self.origin(target, symbol))
            local_modules = set()
            for holder, local, (target, symbol) in module.local_bindings:
                if node.lineno <= holder.lineno <= node.end_lineno:
                    if symbol:
                        definition.uses.add(self.origin(target, symbol))
                    else:
                        local_modules.add(local)
            candidates = (used & module_names) | local_modules
            if candidates:
                for child in ast.walk(node):
                    if (isinstance(child, ast.Attribute) and isinstance(child.value, ast.Name)
                            and child.value.id in candidates):
                        bound, local = module.binding(child.value.id, child.lineno)
                        if bound and not bound[1] and (local or child.value.id in used):
                            definition.uses.add(self.origin(bound[0], child.attr))

    def cycles(self, *, load_time: bool) -> list[list[str]]:
        """Strongly connected groups of modules (Tarjan, iterative)."""

        edges = {n: [t for t, eager in m.imports.items() if eager or not load_time]
                 for n, m in self.modules.items()}
        index: dict[str, int] = {}
        low: dict[str, int] = {}
        stack: list[str] = []
        active: set[str] = set()
        groups = []
        for start in edges:
            if start in index:
                continue
            work = [(start, iter(edges[start]))]
            index[start] = low[start] = len(index)
            stack.append(start)
            active.add(start)
            while work:
                node, targets = work[-1]
                target = next(targets, None)
                if target is None:
                    work.pop()
                    if work:
                        low[work[-1][0]] = min(low[work[-1][0]], low[node])
                    if low[node] == index[node]:
                        group = []
                        while not group or group[-1] != node:
                            group.append(stack.pop())
                            active.discard(group[-1])
                        if len(group) > 1:
                            groups.append(sorted(group))
                elif target not in index:
                    index[target] = low[target] = len(index)
                    stack.append(target)
                    active.add(target)
                    work.append((target, iter(edges[target])))
                elif target in active:
                    low[node] = min(low[node], index[target])
        return sorted(groups, key=len, reverse=True)

    def find_module(self, name: str) -> Module:
        name = name.removesuffix(".py").strip("/").replace("/", ".").removesuffix(".__init__")
        matches = [m for m in self.modules if m == name] or [
            m for m in self.modules if m.endswith("." + name)
        ]
        if len(matches) != 1:
            raise SystemExit(f"module {name!r}: " + (", ".join(matches) or "not found"))
        return self.modules[matches[0]]

    def find_definitions(self, name: str) -> list[Definition]:
        prefix, _, symbol = name.rpartition(".")
        found = [m.definitions[symbol] for m in self.modules.values()
                 if symbol in m.definitions and (not prefix or m.name == prefix or m.name.endswith("." + prefix))]
        if not found:
            raise SystemExit(f"no top-level definition named {name!r}")
        return found


def _access(root: ast.AST, match) -> Iterator[tuple[str, str, ast.AST]]:
    """Yield ``(name, "read" | "write" | "mutate", node)`` below ``root``.

    ``match`` returns the tracked name of an expression, or ``None``.
    """

    consumed: set[int] = set()
    for node in ast.walk(root):
        inner = None
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)):
            inner = node.value
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and node.func.attr in _MUTATORS):
            inner = node.func.value
        elif isinstance(node, ast.AugAssign):
            name = match(node.target)
            if name:
                consumed.add(id(node.target))
                yield name, "write", node
        if inner is not None and match(inner):
            consumed.add(id(inner))
            yield match(inner), "mutate", node
    for node in ast.walk(root):
        if isinstance(node, (ast.Name, ast.Attribute)) and id(node) not in consumed:
            name = match(node)
            if name:
                yield name, "read" if isinstance(node.ctx, ast.Load) else "write", node


def _self_attribute(node: ast.AST) -> str | None:
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
        return node.attr
    return None


def property_storage(node: ast.ClassDef) -> dict[str, str]:
    """Property -> the expression its getter returns, or "" when it computes one."""

    found: dict[str, str] = {}
    for child in node.body:
        if not isinstance(child, _FUNCS):
            continue
        decorators = {ast.unparse(d).rpartition(".")[2] for d in child.decorator_list}
        if decorators & {"property", "cached_property", "setter", "deleter", "getter"}:
            found.setdefault(child.name, "")
        if decorators & {"property", "cached_property"}:
            result = child.body[-1]
            if isinstance(result, ast.Return) and isinstance(result.value, ast.Attribute):
                found[child.name] = ast.unparse(result.value)
    return found


def class_state(node: ast.ClassDef) -> dict[str, dict[str, set[str]]]:
    """Attribute -> access kind -> methods.

    A property is state when some method changes it. Other method names are not.
    """

    methods = [child for child in node.body if isinstance(child, _FUNCS)]
    properties = property_storage(node)
    names = {method.name for method in methods} - set(properties)
    state: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for method in methods:
        for name, kind, _ in _access(method, _self_attribute):
            if name not in names:
                state[name][kind].add(method.name)
    for name in properties:
        if name in state and not (state[name]["write"] or state[name]["mutate"]):
            del state[name]
    return state


def read_alone(node: ast.ClassDef) -> dict[tuple[str, str], list[tuple[int, str]]]:
    """``(a, b)`` -> statements that read changing state ``a`` without ``b``.

    Only for pairs that at least two methods read together and at most two
    statements read apart: the exception may have missed one of them.
    """

    changing = {name for name, kinds in class_state(node).items()
                if (kinds["write"] | kinds["mutate"]) - {"__init__", "__post_init__"}}
    reads = []
    for method in (n for n in ast.walk(node) if isinstance(n, _FUNCS)):
        for statement in ast.walk(method):
            if isinstance(statement, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Return, ast.Expr)):
                names = {n for n, kind, _ in _access(statement, _self_attribute) if kind == "read"} & changing
                if names:
                    reads.append((names, statement.lineno, method.name))
    together = defaultdict(set)
    for names, _, method in reads:
        for pair in ((a, b) for a in names for b in names if a != b):
            together[pair].add(method)
    found = {}
    for (a, b), methods in together.items():
        alone = [(line, method) for names, line, method in reads if a in names and b not in names]
        if len(methods) > 1 and 0 < len(alone) <= 2:
            found[a, b] = alone
    return found


def closure_state(module: Module, node: ast.AST) -> dict[str, dict[str, set[str]]]:
    """Variable of a function -> access kind -> nested functions sharing it."""

    children = list(_own_functions(node))
    if not children:
        return {}
    lines = (node.lineno, *(d.lineno for d in node.decorator_list))
    outer = next(filter(None, (module.function_scopes.get((node.name, line)) for line in lines)))
    local = {s.get_name() for s in outer.get_symbols() if s.is_local()} - {c.name for c in children}
    tables = {}
    for table in outer.get_children():
        tables.setdefault(table.get_name(), []).append(table)
    state: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for child in children:
        def free(table: symtable.SymbolTable) -> set[str]:
            own = {s.get_name() for s in table.get_symbols() if s.is_free()}
            return own.union(*(free(t) for t in table.get_children()))
        shared = local.intersection(*[set().union(*(free(t) for t in tables.get(child.name, [])))])
        for name, kind, _ in _access(child, lambda n: n.id if isinstance(n, ast.Name) and n.id in shared else None):
            state[name][kind].add(child.name)
    return state


def _own_functions(node: ast.AST) -> Iterator[ast.AST]:
    """Functions nested directly in ``node``, not inside another function."""

    pending = deque(ast.iter_child_nodes(node))
    while pending:
        child = pending.popleft()
        if isinstance(child, _FUNCS):
            yield child
        elif not isinstance(child, (ast.ClassDef, ast.Lambda)):
            pending.extend(ast.iter_child_nodes(child))


def _text(node: ast.AST | None) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _call_name(node: ast.Call) -> str:
    return node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", "")


def dataclass_fields(node: ast.ClassDef) -> dict[str, bool] | None:
    """Constructor field -> has a default, or ``None`` when not a dataclass."""

    if not any("dataclass" in ast.unparse(d) for d in node.decorator_list):
        return None
    return {
        child.target.id: child.value is not None
        for child in node.body
        if isinstance(child, ast.AnnAssign) and isinstance(child.target, ast.Name)
        and "ClassVar" not in ast.unparse(child.annotation)
        and "init=False" not in (ast.unparse(child.value) if child.value else "")
    }


@dataclass(frozen=True)
class Declared:
    """A class field or module constant an edit changed, outside any function."""

    module: str
    owner: str  # The class, or "" for a module constant.
    name: str
    line: int
    changes: tuple[str, ...]  # "added", "removed", "default 1 -> 2", ...

    @property
    def label(self) -> str:
        return f"{self.owner}.{self.name}" if self.owner else self.name


def _declarations(tree: ast.Module) -> dict[tuple[str, str], tuple[int, dict[str, str]]]:
    """``(class, field)`` or ``("", constant)`` -> its line and what defines it."""

    found = {}
    for node in _top_level(tree.body):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            for name in _targets(node):
                value = ast.unparse(node.value) if node.value else "none"
                found["", name] = node.lineno, {"value": value}
        if not isinstance(node, ast.ClassDef):
            continue
        found[node.name, ""] = node.lineno, {}
        decorators = " ".join(ast.unparse(d) for d in node.decorator_list)
        built, keyword_only, position = "dataclass" in decorators, "kw_only=True" in decorators, 0
        for child in node.body:
            if isinstance(child, ast.Assign):  # A class constant.
                for name in _targets(child):
                    found[node.name, name] = child.lineno, {"value": ast.unparse(child.value)}
            if not isinstance(child, ast.AnnAssign) or not isinstance(child.target, ast.Name):
                continue
            kind, value = ast.unparse(child.annotation), ast.unparse(child.value) if child.value else "none"
            if built and kind.endswith("KW_ONLY"):
                keyword_only = True
                continue
            about = {"type": kind, "default": value}
            if built and "ClassVar" not in kind and "init=False" not in value:
                if (keyword_only or "kw_only=True" in value) and "kw_only=False" not in value:
                    about["position"] = "keyword only"
                else:
                    position += 1
                    about["position"] = str(position)
            found[node.name, child.target.id] = child.lineno, about
    return found


def changed_declarations(old: dict[str, ast.Module], new: dict[str, ast.Module]) -> list[Declared]:
    """Fields and constants that differ. A new constant or class has no users yet."""

    found, moved = [], Counter()
    trees = {name: (_declarations(old[name]) if name in old else {}, _declarations(new[name]) if name in new else {})
             for name in sorted({*old, *new})}
    for was, now in trees.values():
        moved.update((key, str(now[key][1])) for key in now.keys() - was.keys())
    for module, (was, now) in trees.items():
        for owner, name in [*now, *(key for key in was if key not in now)]:
            a, b, whole = was.get((owner, name)), now.get((owner, name)), (owner, "")
            if not name or (owner and (whole not in was or whole not in now)):
                continue  # A class that came or went whole.
            if a is None:
                changes = ["added"] if owner else []
            elif b is None:
                changes = [] if moved[(owner, name), str(a[1])] else ["removed"]
            else:
                changes = [f"{what} {a[1].get(what, 'none')} -> {b[1].get(what, 'none')}"
                           for what in sorted({*a[1], *b[1]}) if a[1].get(what) != b[1].get(what)]
            if changes:
                found.append(Declared(module, owner, name, (b or a)[0], tuple(changes)))
    return found


@dataclass(frozen=True)
class PartialCopy:
    module: str
    node: ast.expr
    target: str
    source: str
    copied: int
    omitted: tuple[str, ...]


def _dataclasses(graph: Graph) -> dict[tuple[str, str], dict[str, bool]]:
    return {
        (m.name, d.name): fields for m in graph.modules.values() for d in m.definitions.values()
        if isinstance(d.node, ast.ClassDef) and (fields := dataclass_fields(d.node))
    }


def partial_copies(graph: Graph, *, minimum: int = 4) -> Iterator[PartialCopy]:
    """Constructor calls that copy same-named fields and leave some at defaults.

    Nothing fails when a field added later is missing from such a call: the new
    object silently carries the default.
    """

    classes = _dataclasses(graph)
    for m in graph.modules.values():
        for node in m.nodes:
            if not isinstance(node, ast.Call) or any(k.arg is None for k in node.keywords):
                continue
            fields = classes.get(graph.lookup(m, node.func))
            if fields is None or any(isinstance(a, ast.Starred) for a in node.args):
                continue
            sources = Counter(
                ast.unparse(k.value.value) for k in node.keywords
                if isinstance(k.value, ast.Attribute) and k.value.attr == k.arg
            )
            if not sources:
                continue
            source, copied = sources.most_common(1)[0]
            given = {*list(fields)[: len(node.args)], *(k.arg for k in node.keywords)}
            omitted = tuple(f for f, default in fields.items()
                            if default and f not in given and not f.startswith("_"))
            if copied >= minimum and omitted:
                yield PartialCopy(m.name, node, _call_name(node), source, copied, omitted)


def partial_lists(graph: Graph, *, minimum: int = 5, complete: bool = False) -> Iterator[PartialCopy]:
    """Tuples, lists and dicts that spell out most fields of a typed argument.

    A cache key, a comparison or a payload written this way ignores a field
    added later, as a constructor call does. ``complete`` also yields the ones
    that name every field today.
    """

    classes = _dataclasses(graph)
    for m in graph.modules.values():
        for function in (n for n in m.nodes if isinstance(n, _FUNCS)):
            typed = {}
            for argument in (*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs):
                for part in ast.walk(argument.annotation) if argument.annotation else ():
                    key = graph.lookup(m, part)
                    if key in classes:
                        typed[argument.arg] = key
            if not typed:
                continue
            pending = list(function.body)
            while pending:
                node = pending.pop()
                if isinstance(node, _DEFS):
                    continue
                if isinstance(node, (ast.Tuple, ast.List, ast.Dict)):
                    named = defaultdict(set)
                    for child in ast.walk(node):
                        if (isinstance(child, ast.Attribute) and isinstance(child.value, ast.Name)
                                and child.value.id in typed):
                            named[child.value.id].add(child.attr)
                    found = False
                    for argument, attributes in named.items():
                        fields = classes[typed[argument]]
                        listed = attributes & set(fields)
                        omitted = tuple(f for f in fields if f not in listed and not f.startswith("_"))
                        if len(listed) >= max(minimum, len(fields) / 2) and (omitted or complete):
                            found = True
                            yield PartialCopy(m.name, node, typed[argument][1], argument, len(listed), omitted)
                    if found:
                        continue
                pending.extend(ast.iter_child_nodes(node))


def class_named(graph: Graph, name: str) -> Definition:
    found = [d for d in graph.find_definitions(name) if isinstance(d.node, ast.ClassDef)]
    if len(found) != 1:
        raise SystemExit(f"{name!r}: " + (", ".join(f"{d.module}.{d.name}" for d in found) or "not a class"))
    return found[0]


_COPIERS = {"replace", "fields", "asdict", "astuple"}


@dataclass(frozen=True)
class FieldSite:
    module: Module
    node: ast.expr
    how: str  # "build", "build with **", "replace", "replace?", "list" or "all"
    fields: frozenset[str]  # The fields it names. "all" names none by hand.


def construction_sites(graph: Graph, owner: Definition, defaults: dict[str, bool]) -> Iterator[FieldSite]:
    """Calls that build ``owner``, and which fields they set."""

    key = (owner.module, owner.name)
    for m in graph.modules.values():
        # A lazy or renamed import still needs the name once in the module.
        for node in m.nodes if owner.name in m.source else ():
            if isinstance(node, ast.Call) and graph.lookup(m, node.func) == key:
                given = frozenset(k.arg for k in node.keywords if k.arg)
                if any(k.arg is None for k in node.keywords):
                    yield FieldSite(m, node, "build with **", given)
                else:
                    yield FieldSite(m, node, "build", given | frozenset(list(defaults)[:len(node.args)]))


def field_sites(graph: Graph, owner: Definition, defaults: dict[str, bool]) -> Iterator[FieldSite]:
    """Expressions that carry an object's fields, and which ones they name."""

    yield from construction_sites(graph, owner, defaults)

    key, names = (owner.module, owner.name), set(defaults)
    classes = set(_dataclasses(graph))
    for m in graph.modules.values():
        # Call -> the dataclasses each local name may be, from annotations and
        # from assigning a constructor call. Inner functions come later and win.
        known: dict[int, dict[str, set[tuple[str, str]]]] = {}
        copying = {id(n) for n in m.nodes if isinstance(n, ast.Call) and n.args and _call_name(n) in _COPIERS}
        for f in m.nodes if copying else ():
            if isinstance(f, (*_FUNCS, ast.ClassDef)):
                holds = [n for n in ast.walk(f) if id(n) in copying]
                if not holds:
                    continue
                local: dict[str, set[tuple[str, str]]] = {}
                if isinstance(f, ast.ClassDef):
                    if (m.name, f.name) in classes:
                        local["self"] = {(m.name, f.name)}
                else:
                    for a in (*f.args.posonlyargs, *f.args.args, *f.args.kwonlyargs):
                        if a.arg != "self":
                            local[a.arg] = {found for part in (ast.walk(a.annotation) if a.annotation else ())
                                            if (found := graph.lookup(m, part)) in classes}
                    for n in ast.walk(f):
                        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call):
                            made = graph.lookup(m, n.value.func)
                            for target in n.targets:
                                if made in classes and isinstance(target, ast.Name):
                                    local.setdefault(target.id, set()).add(made)
                for child in holds:
                    known[id(child)] = {**known.get(id(child), {}), **local}
        for node in m.nodes:
            if not isinstance(node, ast.Call):
                continue
            given = frozenset(k.arg for k in node.keywords if k.arg)
            called = _call_name(node)
            subject = ast.unparse(node.args[0]) if node.args and called in _COPIERS else ""
            types = known.get(id(node), {}).get(subject, set())
            if called == "replace" and given and given <= names and (key in types or not types):
                yield FieldSite(m, node, "replace" if key in types else "replace?", given)
            elif called in {"fields", "asdict", "astuple"} and (key in types or subject == owner.name):
                yield FieldSite(m, node, "all", frozenset())
    for copy in partial_lists(graph, complete=True):
        if copy.target == owner.name:
            yield FieldSite(graph.modules[copy.module], copy.node, "list", frozenset(names - set(copy.omitted)))


def undefined_probes(graph: Graph) -> dict[str, list[tuple[Module, ast.Call]]]:
    """``getattr(x, "name", default)`` where nothing in the tree defines it.

    Such a probe always takes its default, unless the object comes from outside
    the package (a library, a test double or a plugin).
    """

    defined: set[str] = set()
    dict_modules: list[Module] = []
    probes: dict[str, list[tuple[Module, ast.Call]]] = defaultdict(list)
    for m in graph.modules.values():
        for node in m.nodes:
            if isinstance(node, _DEFS):
                defined.add(node.name)
            if isinstance(node, ast.ClassDef):
                for child in node.body:
                    defined.update(_targets(child))
            elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
                defined.add(node.attr)
            elif isinstance(node, ast.Attribute) and node.attr == "__dict__":
                dict_modules.append(m)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) > 1:
                name = _text(node.args[1])
                if name and node.func.id == "setattr":
                    defined.add(name)
                elif name and node.func.id == "getattr" and len(node.args) == 3:
                    probes[name].append((m, node))
        defined.update(m.definitions)
    for m in {m.name: m for m in dict_modules}.values():
        # ``self.__dict__.setdefault("name", ...)`` and ``self.__dict__["name"] = ...``.
        for node in m.nodes:
            if isinstance(node, ast.Call) and node.args and ast.unparse(node.func).endswith("__dict__.setdefault"):
                defined.add(_text(node.args[0]) or "")
            elif (isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store)
                  and ast.unparse(node.value).endswith("__dict__")):
                defined.add(_text(node.slice) or "")
    return {name: sites for name, sites in probes.items()
            if name not in defined and not name.startswith("__")}


def key_access(module: Module, name: str) -> Iterator[tuple[str, ast.AST]]:
    """Reads and writes of one string key: literals, subscripts, get and keywords."""

    for node in module.nodes:
        if isinstance(node, ast.Dict) and any(_text(k) == name for k in node.keys):
            yield "write", next(k for k in node.keys if _text(k) == name)
        elif isinstance(node, ast.Subscript) and _text(node.slice) == name:
            yield "read" if isinstance(node.ctx, ast.Load) else "write", node
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.args and _text(node.args[0]) == name:
                kinds = {"get": ("read",), "pop": ("read", "write"), "setdefault": ("read", "write")}
                for kind in kinds.get(node.func.attr, ()):
                    yield kind, node
            if _call_name(node) in {"dict", "update"} and any(k.arg == name for k in node.keywords):
                yield "write", node
        elif isinstance(node, ast.Compare) and _text(node.left) == name and isinstance(node.ops[0], (ast.In, ast.NotIn)):
            yield "read", node


@dataclass
class Function:
    """One function, method or nested function, and the names it touches."""

    module: Module
    name: str  # Qualified inside the module: ``Class.method`` or ``outer.inner``.
    node: ast.AST
    # What it touches -> the lines that do. Calls, attributes, payload keys and
    # exceptions share one namespace: they are matched by name.
    items: dict[str, list[int]] = field(default_factory=lambda: defaultdict(list))
    calls: dict[str, list[int]] = field(default_factory=lambda: defaultdict(list))
    raises: set[str] = field(default_factory=set)
    # Exception types it tells apart, by ``except`` or ``isinstance``.
    sorts: dict[str, int] = field(default_factory=dict)

    @property
    def short(self) -> str:
        return self.name.rpartition(".")[2]

    @property
    def where(self) -> str:
        return f"{self.module.path.relative_to(ROOT) if self.module.path.is_relative_to(ROOT) else self.module.path}"

    @cached_property
    def body(self) -> str:
        """Source without the docstring, comments or nested functions."""

        return "\n".join(ast.unparse(n) for n in self.node.body
                         if not isinstance(n, _DEFS) and not (isinstance(n, ast.Expr) and _text(n.value)))

    def line(self, number: int) -> str:
        return self.module.source.splitlines()[number - 1].strip()


def functions(module: Module) -> dict[str, Function]:
    found: dict[str, Function] = {}

    def visit(node: ast.AST, scope: str, owner: Function | None) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, _DEFS):
                name = f"{scope}.{child.name}" if scope else child.name
                inner = None
                if isinstance(child, _FUNCS):
                    inner = Function(module, name, child)
                    # Overloads and property accessors share a name; keep all.
                    while name in found:
                        name += "'"
                    found[name] = inner
                visit(child, name.rstrip("'"), inner)
                continue
            if owner is not None:
                touched = None
                if isinstance(child, ast.Call):
                    owner.calls[_call_name(child)].append(child.lineno)
                    if _call_name(child) == "isinstance" and len(child.args) == 2:
                        for part in ast.walk(child.args[1]):
                            if isinstance(part, (ast.Name, ast.Attribute)):
                                name = getattr(part, "id", None) or part.attr
                                if name.endswith(("Error", "Exception", "Fault")):
                                    owner.sorts.setdefault(name, child.lineno)
                elif isinstance(child, ast.Raise) and isinstance(child.exc, ast.Call):
                    owner.raises.add(_call_name(child.exc))
                if isinstance(child, ast.Attribute):
                    touched = child.attr
                elif isinstance(child, ast.Call) and isinstance(child.func, ast.Name):
                    touched = child.func.id
                elif isinstance(child, ast.keyword) or isinstance(child, ast.arg):
                    touched = child.arg
                elif isinstance(child, ast.Constant) and isinstance(child.value, str) and child.value.isidentifier():
                    touched = child.value
                elif isinstance(child, ast.Name) and child.id in module.bindings:
                    touched = child.id
                if touched and touched not in {"self", "cls"}:
                    owner.items[touched].append(getattr(child, "lineno", owner.node.lineno))
            visit(child, scope, owner)

    visit(module.tree, "", None)
    return found


@dataclass
class Change:
    function: Function
    kind: str  # "added", "removed" or "changed"
    near: dict[str, float]  # Name -> 1.0 on an edited line, less beside one.
    calls: dict[str, float]  # The same, for calls only.
    raises: set[str]  # Exception types it newly raises, or stopped raising.


@dataclass
class Lead:
    """An unchanged function worth reading because of a change."""

    function: Function
    score: float = 0.0
    reasons: dict[str, int] = field(default_factory=dict)


_BESIDE = 6  # Lines around an edit whose names still say what it is about.


def _edited_lines(a: Function | None, b: Function | None) -> tuple[set[int], set[int]]:
    """Line numbers an edit touches in the old and the new function."""

    def code(f: Function | None) -> tuple[int, list[str]]:
        if f is None:
            return 1, []
        lines = f.module.source.splitlines()[f.node.lineno - 1:f.node.end_lineno]
        return f.node.lineno, ["" if line.strip().startswith("#") else line.strip() for line in lines]

    (start_a, lines_a), (start_b, lines_b) = code(a), code(b)
    old, new = set(), set()
    for tag, i, j, k, m in difflib.SequenceMatcher(None, lines_a, lines_b, autojunk=False).get_opcodes():
        if tag != "equal":
            old.update(range(start_a + i, start_a + j))
            new.update(range(start_b + k, start_b + m))
            if k == m:  # A pure deletion: its surroundings are what changed.
                new.update((start_b + k - 1, start_b + k))
    return old, new


def _near(items: dict[str, list[int]], edited: set[int]) -> dict[str, float]:
    found = {}
    for name, lines in items.items():
        distance = min((abs(line - e) for line in set(lines) for e in edited), default=_BESIDE + 1)
        if distance <= _BESIDE:
            found[name] = 1.0 if distance == 0 else 0.4
    return found


def changed_functions(old: dict[str, dict[str, Function]], new: dict[str, dict[str, Function]]) -> list[Change]:
    changes = []
    for module in sorted({*old, *new}):
        before, after = old.get(module, {}), new.get(module, {})
        if before is after:
            continue  # The file did not change.
        for name in sorted({*before, *after}):
            a, b = before.get(name), after.get(name)
            if a and b and a.body == b.body:
                continue
            was, now = _edited_lines(a, b)
            near, calls = ({}, {}) if b is None else (_near(b.items, now), _near(b.calls, now))
            for removed, target in ((_near(a.items, was), near), (_near(a.calls, was), calls)) if a else ():
                for item, weight in removed.items():
                    target[item] = max(target.get(item, 0), weight)
            changes.append(Change(b or a, "changed" if a and b else "added" if b else "removed", near, calls,
                                  (a.raises if a else set()) ^ (b.raises if b else set())))
    # Code moved to another module unedited is not a change to read.
    ends = {kind: Counter((c.function.name, c.function.body) for c in changes if c.kind == kind)
            for kind in ("added", "removed")}
    moved = ends["added"].keys() & ends["removed"].keys()
    return [c for c in changes if c.kind == "changed" or (c.function.name, c.function.body) not in moved]


def leads(changes: list[Change], index: dict[str, dict[str, Function]], *, common: int = 25,
          declared: list[Declared] = [], builders: list[tuple[str, FieldSite]] = []) -> list[Lead]:
    """Rank unchanged functions by how specifically a change relates to them.

    A name few functions touch says more than one that many do, so each shared
    name counts by its rarity. Callers, callees and same-named implementations
    count too, and so does code that sorts exceptions when a raise changes. For
    a declared field, code that also names its class counts most, however common
    the field's name is. ``builders`` construct a class, with a reason to look.
    """

    every = [f for module in index.values() for f in module.values()]
    touching: dict[str, list[Function]] = defaultdict(list)
    named: dict[str, list[Function]] = defaultdict(list)
    for f in every:
        named[f.short].append(f)
        for item in f.items:
            touching[item].append(f)
    changed = {(c.function.module.name, c.function.name) for c in changes}
    found: dict[int, Lead] = {}

    def note(f: Function, weight: float, reason: str, line: int) -> None:
        if (f.module.name, f.name) not in changed:
            lead = found.setdefault(id(f), Lead(f))
            if reason not in lead.reasons:
                lead.score += weight
                lead.reasons[reason] = line

    for item in declared:
        if set(item.changes) and all(c.startswith("position") for c in item.changes):
            continue  # Its position moved: only a constructor call can notice.
        users = touching.get(item.name, []) if item.owner else [
            f for f in every if item.name in f.module.source and any(isinstance(n, (ast.Name, ast.Attribute)) and
                                    getattr(n, "id", getattr(n, "attr", "")) == item.name for n in ast.walk(f.node))]
        knows = [f for f in users if not item.owner or f.name.startswith(f"{item.owner}.") or any(
            isinstance(n, ast.Name) and n.id == item.owner or isinstance(n, ast.Attribute) and n.attr == item.owner
            or isinstance(n, ast.Constant) and isinstance(n.value, str) and item.owner in n.value and n.value != item.name
            for n in ast.walk(f.node))]
        for f in users:
            line = min(f.items.get(item.name, [f.node.lineno]))
            if any(f is k for k in knows):
                note(f, 1.0 + 1.0 / len(knows), f"uses {item.label}", line)
            elif len(users) <= common:
                note(f, 1.0 / len(users), f"uses the name {item.name}", line)
    for reason, site in builders:
        inside = [f for f in index.get(site.module.name, {}).values()
                  if f.node.lineno <= site.node.lineno <= f.node.end_lineno]
        if inside:
            note(max(inside, key=lambda f: f.node.lineno), 0.5, reason, site.node.lineno)
    for change in changes:
        name = change.function.short
        callers = touching.get(name, [])
        if not name.startswith("__") and len(callers) <= common:
            for f in callers:
                note(f, 1.0 / max(1, len(callers)) + 0.5, f"calls {name}", f.items[name][0])
        twins = named[name]
        if not name.startswith("__") and 1 < len(twins) <= common:
            for f in twins:
                note(f, 1.0, f"also implements {name}", f.node.lineno)
        # What the edit calls, and what that does in turn.
        for call, weight in change.calls.items():
            targets = [f for f in named[call] if f is not change.function]
            # ``items.append()`` is a list far more often than a method here.
            if call.startswith("__") or call in _MUTATORS or not 0 < len(targets) <= 6:
                continue
            for f in targets:
                note(f, weight / len(targets), f"is called by {name}", f.node.lineno)
                for inner in f.calls:
                    if 0 < len(named[inner]) <= 2:
                        for g in named[inner]:
                            note(g, 0.4 * weight / len(named[inner]), f"is reached through {call}", g.node.lineno)
        if change.raises:
            for f in every:
                if f.sorts:
                    note(f, 0.5, f"sorts exceptions ({name} changed what it raises)", min(f.sorts.values()))
        for item, weight in change.near.items():
            users = touching.get(item, [])
            if len(users) <= common and item != name:
                for f in users:
                    note(f, weight / max(1, len(users)), f"uses {item}", f.items[item][0])
    return sorted(found.values(), key=lambda lead: (-lead.score, lead.function.where, lead.function.node.lineno))


def _print_state(
    state: dict[str, dict[str, set[str]]], *, limit: int, storage: dict[str, str] | None = None,
) -> None:
    def show(values: set[str]) -> str:
        names = sorted(values)
        return ", ".join(names[:limit]) + (f" (+{len(names) - limit})" if len(names) > limit else "")
    def rank(item):
        kinds = item[1]
        return (-len(kinds["write"] | kinds["mutate"]), -len(kinds["read"]), item[0])
    for name, kinds in sorted(state.items(), key=rank):
        stored = (storage or {}).get(name)
        print(name if stored is None else f"{name}  (property{f' of {stored}' if stored else ''})")
        for kind in ("write", "mutate", "read"):
            if kinds[kind]:
                print(f"  {kind:6} {len(kinds[kind]):3}  {show(kinds[kind])}")


def cmd_contracts(graph: Graph, args: argparse.Namespace) -> None:
    print("Objects rebuilt field by field that leave fields at their defaults")
    print("Several sites for one class means each new field must be added at every one.")
    _print_copies(graph, partial_copies(graph), args)
    print("\nKeys, comparisons and payloads that list most fields of an object by hand")
    _print_copies(graph, partial_lists(graph), args)
    print("\ngetattr probes for names nothing in the scanned tree defines (--tests also scans test doubles)")
    for name, sites in sorted(undefined_probes(graph).items()):
        shown = [m.at(node) for m, node in sites if m.name.startswith(args.prefix)]
        if shown:
            print(f"  {name}: {'; '.join(shown[:3])}{f' (+{len(shown) - 3})' if len(shown) > 3 else ''}")


def _print_copies(graph: Graph, found: Iterator[PartialCopy], args: argparse.Namespace) -> None:
    groups = defaultdict(list)
    for copy in found:
        groups[copy.target].append(copy)
    for target, copies in sorted(groups.items(), key=lambda g: (-len(g[1]), g[0])):
        copies = [c for c in copies if c.module.startswith(args.prefix)]
        if copies:
            print(f"\n{target}: {len(copies)} site(s)")
        for copy in copies:
            shown = ", ".join(copy.omitted[:args.limit])
            more = f" (+{len(copy.omitted) - args.limit})" if len(copy.omitted) > args.limit else ""
            print(f"  {graph.modules[copy.module].at(copy.node)}: {copy.copied} from {copy.source}; omits {shown}{more}")


def cmd_fields(graph: Graph, args: argparse.Namespace) -> None:
    try:
        owner, one = class_named(graph, args.name), ""
    except SystemExit:
        if "." not in args.name:
            raise
        name, _, one = args.name.rpartition(".")
        owner = class_named(graph, name)
    defaults = dataclass_fields(owner.node)
    if defaults is None:
        raise SystemExit(f"{owner.name} is not a dataclass")
    if one and one not in defaults:
        raise SystemExit(f"{owner.name} has no field {one!r}")
    print(f"{owner.module}.{owner.name}: {len(defaults)} fields")
    grouped: dict[tuple[str, frozenset[str]], list[str]] = defaultdict(list)
    for site in field_sites(graph, owner, defaults):
        grouped[site.how, site.fields].append(site.module.at(site.node))
    titles = {"build": "Built here", "build with **": "Built with ** (its other fields are unknown)",
              "list": "Listed by hand: a key, comparison or payload", "replace": "Copied with replace, which keeps every other field",
              "replace?": "Possible copies: replace() with these field names on an object of unknown type",
              "all": "Every field, whatever they are"}
    for how, title in titles.items():
        groups = [(names, sites) for (kind, names), sites in grouped.items() if kind == how]
        if groups:
            print(f"\n{title}: {sum(len(sites) for _, sites in groups)}")
        for names, sites in sorted(groups, key=lambda g: (-len(g[0]), g[1])):
            left = [f for f in defaults if f not in names]
            if one:
                note = "" if how == "all" else "names it" if one in names else "keeps it" if how.startswith("replace") else "LEAVES IT OUT"
            elif how == "all":
                note = ""
            elif how.startswith("replace") or len(names) <= len(left):
                note = "names " + ", ".join(sorted(names)[:args.limit]) + (" ..." if len(names) > args.limit else "")
            else:
                note = "leaves out " + (", ".join(left[:args.limit]) + (" ..." if len(left) > args.limit else "") or "nothing")
            if note:
                print(f"  {len(names)} of {len(defaults)}, {note}")
            for site in sorted(sites):
                print(f"    {site}")
    if one:
        print("\nRead as an attribute")
        for m in graph.modules.values():
            if one in m.source:
                for _, kind, node in _access(m.tree, lambda n: one if isinstance(n, ast.Attribute) and n.attr == one else None):
                    print(f"  {kind:6} {m.at(node)}")


def _test_files(names: dict[str, float], fields: list[tuple[str, str]],
                texts: dict[str, str]) -> list[tuple[float, str, list[str], int]]:
    """Tests that mention edited names: score, file, names, asserting lines.

    A field counts where its class is named too, however common the name is.
    """

    if not names and not fields:
        return []
    word = re.compile(r"[A-Za-z_]\w*")
    wanted = {*names, *(part for pair in fields for part in pair)}
    mentions = {path: set(word.findall(text)) & wanted for path, text in texts.items()}
    words = {path: found & set(names) for path, found in mentions.items()}
    spread = Counter(name for found in words.values() for name in found)
    pairs = {path: [(owner, name) for owner, name in fields if {owner, name} <= found]
             for path, found in mentions.items()}
    paired = Counter(pair for found in pairs.values() for pair in found)
    rows = []
    for path, found in words.items():
        found = {name for name in found if spread[name] <= 20}
        if found or pairs[path]:
            told = found | {name for _, name in pairs[path]}
            asserting = sum("assert" in line and bool(told.intersection(word.findall(line)))
                            for line in texts[path].splitlines())
            score = sum(names[name] / spread[name] for name in found)
            score += sum(2.0 / paired[pair] for pair in pairs[path])
            shown = [f"{owner}.{name}" for owner, name in pairs[path]] + sorted(found, key=lambda n: (spread[n], n))
            rows.append((score + min(asserting, 5) * 0.05, path, shown, asserting))
    return sorted(rows, key=lambda row: (-row[0], row[1]))


def _declared_at(graph: Graph, d: Declared) -> str:
    module = graph.modules.get(d.module)
    return f"{module.path.relative_to(graph.root) if module else d.module}:{d.line}"


def _builders_affected(graph: Graph, declared: list[Declared]) -> list[tuple[str, FieldSite]]:
    """Constructor calls that take a changed default, or a moved position."""

    by_class = defaultdict(list)
    for d in declared:
        if d.owner and d.module in graph.modules:
            by_class[d.module, d.owner].append(d)
    found = []
    for (module, owner), items in by_class.items():
        definition = graph.modules[module].definitions[owner]
        defaults = dataclass_fields(definition.node)
        if defaults is None:
            continue
        defaulted = {d.name for d in items if any(c.startswith("default") for c in d.changes)} & set(defaults)
        moved = [int(position) for d in items for c in d.changes if c.startswith("position ")
                 for position in c.split() if position.isdigit()]
        for site in construction_sites(graph, definition, defaults) if defaulted or moved else ():
            if site.how == "build":
                left = sorted(defaulted - site.fields)
                if left:
                    found.append((f"builds {owner} with the default {', '.join(left[:4])}", site))
                if moved and len(site.node.args) >= min(moved):
                    found.append((f"passes {owner} fields by position", site))
    return found


def compare(graph: Graph, before: str, paths: set[str]) -> tuple[list[Change], list[Declared], list[Lead]]:
    """What differs between ``graph`` and revision ``before``, and what to read next."""

    names = sorted(name for name in paths if name.endswith(".py"))
    previous = read_revision(before, names, graph.root) if names else {}
    new = {name: functions(m) for name, m in graph.modules.items()}
    old, trees_old, trees_new = dict(new), {}, {}
    for path in (graph.root / name for name in names):
        name = _module_name(path, graph.root)
        old.pop(name, None)
        if path in previous:
            trees_old[name] = ast.parse(previous[path], str(path))
            old[name] = functions(Module(name, path, previous[path], trees_old[name]))
        if name in graph.modules:
            trees_new[name] = graph.modules[name].tree
    changes = changed_functions(old, new)
    declared = changed_declarations(trees_old, trees_new)
    return changes, declared, leads(changes, new, declared=declared, builders=_builders_affected(graph, declared))


def cmd_impact(graph: Graph, args: argparse.Namespace) -> None:
    before, dots, after = args.range.partition("..")
    if "..." in args.range:
        raise SystemExit("use OLD..NEW; for a merge base, name it: $(git merge-base A B)..B")
    paths = set(_git("diff", "--name-only", "--no-renames", args.range, "--", PACKAGE, root=graph.root).split())
    if not dots:
        paths |= set(_git("ls-files", "--others", "--exclude-standard", "--", PACKAGE, root=graph.root).split())
    changes, declared, found = compare(graph, before, paths)

    edited = defaultdict(list)
    for change in changes:
        if change.kind != "removed":
            edited[change.function.module.name].append(change.function.node)
    added = defaultdict(set)
    for item in declared:
        if item.owner and "added" in item.changes:
            added[item.owner].add(item.name)
    copies = [c for c in (*partial_copies(graph), *partial_lists(graph))
              if set(c.omitted) & added.get(c.target, set())
              or any(f.lineno <= c.node.lineno <= f.end_lineno for f in edited[c.module])]
    names: dict[str, float] = {}
    for change in changes:
        names[change.function.short] = 2.0
        for name, weight in change.near.items():
            names[name] = max(names.get(name, 0), weight)
    fields = [(d.owner, d.name) for d in declared if d.owner and not all(c.startswith("position") for c in d.changes)]
    names.update((d.name, 2.0) for d in declared if not d.owner)
    # A range is judged by the tests it had, unless today's are asked for.
    source = (after or "HEAD") if dots and not args.current_tests else ""
    texts = ({str(p.relative_to(graph.root)): text for p, text in read_revision(source, ["tests"], graph.root).items()}
             if source else {str(p.relative_to(graph.root)): p.read_text(encoding="utf-8")
                             for p in sorted((graph.root / "tests").glob("test_*.py"))})
    tests = _test_files(names, fields, {p: text for p, text in texts.items() if re.fullmatch(r"tests/test_\w+\.py", p)})

    def place(f: Function, line: int | None = None) -> str:
        return f"{f.module.path.relative_to(graph.root)}:{line or f.node.lineno}"

    if args.json:
        print(json.dumps({
            "changed": [{"function": c.function.name, "at": place(c.function), "kind": c.kind} for c in changes],
            "declared": [{"name": d.label, "at": _declared_at(graph, d), "changes": d.changes} for d in declared],
            "copies": [{"class": c.target, "at": graph.modules[c.module].at(c.node), "omits": c.omitted} for c in copies],
            "read_next": [{"function": lead.function.name, "at": place(lead.function), "score": round(lead.score, 2),
                           "reasons": [{"why": why, "at": place(lead.function, line), "source": lead.function.line(line)}
                                       for why, line in lead.reasons.items()]} for lead in found[:args.top]],
            "tests_from": source or "working tree",
            "tests": [{"file": file, "names": names, "asserting_lines": n} for _, file, names, n in tests[:args.top]],
        }, indent=1))
        return
    print(f"Changed: {len(changes)} function(s)")
    for change in changes[:args.top]:
        print(f"  {change.kind:8} {place(change.function)} {change.function.name}")
    if len(changes) > args.top:
        print(f"  ... {len(changes) - args.top} more")
    if declared:
        print(f"\nChanged fields and constants: {len(declared)}")
        shifted = [d for d in declared if all(c.startswith("position") for c in d.changes)]
        rest = [d for d in declared if d not in shifted]
        for d in rest[:args.top]:
            print(f"  {_declared_at(graph, d)} {d.label}: {'; '.join(c[:120] for c in d.changes)}")
        if len(rest) > args.top:
            print(f"  ... {len(rest) - args.top} more")
        for owner, count in Counter(d.owner for d in shifted).items():
            print(f"  {owner}: {count} field(s) moved to another positional argument")
    if copies:
        print("\nCopies and keys that leave fields out, in the edited code or missing an added field")
        for c in copies:
            omitted = ", ".join(c.omitted[:args.limit]) + (" ..." if len(c.omitted) > args.limit else "")
            print(f"  {graph.modules[c.module].at(c.node)}: {c.target}, omits {omitted}")
    print(f"\nRead next: unchanged code most specifically related to the edit ({min(args.top, len(found))} of {len(found)})")
    for lead in found[:args.top]:
        print(f"  {place(lead.function)} {lead.function.name}")
        for why, line in list(lead.reasons.items())[:3]:
            shown = "" if line == lead.function.node.lineno else f"  {line}: {lead.function.line(line)[:90]}"
            print(f"      {why}{shown}")
    print(f"\nTests that mention the edited names (asserting lines), from {source or 'the working tree'}")
    for _, file, mentioned, asserting in tests[:args.top]:
        print(f"  {asserting:3}  {file}: {', '.join(mentioned[:5])}")


def cmd_key(graph: Graph, args: argparse.Namespace) -> None:
    rows = defaultdict(set)
    for m in graph.modules.values():
        if args.name in m.source:
            for kind, node in key_access(m, args.name):
                rows[kind].add(m.at(node))
    if not rows:
        raise SystemExit(f"no payload key named {args.name!r}")
    for kind in ("write", "read"):
        print(f"{kind}: {len(rows[kind])}")
        for row in sorted(rows[kind]):
            print(f"  {row}")


def cmd_hotspots(graph: Graph, args: argparse.Namespace) -> None:
    prefix = args.prefix
    modules = [m for m in graph.modules.values() if m.name.startswith(prefix)]
    top = args.top
    print("Largest modules (lines, imported by, imports)")
    for m in sorted(modules, key=lambda m: -m.lines)[:top]:
        print(f"  {m.lines:6} {len(graph.importers[m.name]):4} {len(m.imports):4}  {m.name}")
    print("\nLargest functions (lines, nested functions, shared closure variables)")
    functions = [(n.end_lineno - n.lineno + 1, m, n) for m in modules for n in m.nodes if isinstance(n, _FUNCS)]
    for lines, m, n in sorted(functions, key=lambda f: -f[0])[:top]:
        print(f"  {lines:6} {len(list(_own_functions(n))):4} {len(closure_state(m, n)):4}  {m.name}.{n.name}")
    print("\nClasses with the most attributes written by several methods (shared writes, attributes, lines)")
    classes = []
    for m in modules:
        for n in m.nodes:
            if isinstance(n, ast.ClassDef):
                state = class_state(n)
                shared = sum(len((k["write"] | k["mutate"]) - {"__init__"}) > 1 for k in state.values())
                classes.append((shared, len(state), n.end_lineno - n.lineno + 1, f"{m.name}.{n.name}"))
    for shared, count, lines, name in sorted(classes, reverse=True)[:top]:
        print(f"  {shared:6} {count:4} {lines:6}  {name}")
    print("\nPrivate names used from other modules (users, name)")
    private = Counter({key: len({u[0] for u in users} - {key[0]}) for key, users in graph.users.items()
                       if key[1].startswith("_") and key[0].startswith(prefix)})
    for (module, name), count in private.most_common(top):
        if count:
            print(f"  {count:6}  {module}.{name}")
    for load_time, title in ((True, "Import cycles at load time"), (False, "Cycles counting deferred imports")):
        groups = [g for g in graph.cycles(load_time=load_time) if any(n.startswith(prefix) for n in g)]
        print(f"\n{title}: {len(groups)}")
        for group in groups[:top]:
            print(f"  {len(group):4}  {', '.join(group[:8])}{' ...' if len(group) > 8 else ''}")


def cmd_modules(graph: Graph, args: argparse.Namespace) -> None:
    print(" lines  in out  module")
    for m in graph.modules.values():
        if m.name.startswith(args.prefix):
            print(f"{m.lines:6} {len(graph.importers[m.name]):3} {len(m.imports):3}  {m.name}")


def cmd_module(graph: Graph, args: argparse.Namespace) -> None:
    m = graph.find_module(args.name)
    print(f"{m.name}  {m.path.relative_to(graph.root)}  {m.lines} lines")
    names = defaultdict(set)
    for definition in m.definitions.values():
        for target, symbol in definition.uses:
            names[target].add(symbol or "(module)")
    for title, targets in (("imports", sorted(m.imports)), ("imported by", sorted(graph.importers[m.name]))):
        print(f"\n{title}: {len(targets)}")
        for target in targets:
            if title == "imports":
                used, lazy = names[target], not m.imports[target]
            else:
                used = {s for d in graph.modules[target].definitions.values() for t, s in d.uses if t == m.name}
                lazy = not graph.modules[target].imports[m.name]
            print(f"  {target}{' (deferred)' if lazy else ''}: {', '.join(sorted(used)[:args.limit]) or '-'}")
    print("\ndefinitions (line, lines, used here, used elsewhere)")
    for d in sorted(m.definitions.values(), key=lambda d: d.node.lineno):
        users = graph.users[(m.name, d.name)]
        here = sum(u[0] == m.name for u in users)
        print(f"  {d.node.lineno:6} {d.lines:5} {here:4} {len(users) - here:4}  {d.name}")


def cmd_symbol(graph: Graph, args: argparse.Namespace) -> None:
    for d in graph.find_definitions(args.name):
        path = graph.modules[d.module].path.relative_to(graph.root)
        print(f"{d.kind} {d.module}.{d.name}  {path}:{d.node.lineno}  {d.lines} lines")
        for title, items in (("uses", d.uses), ("used by", graph.users[(d.module, d.name)])):
            grouped = defaultdict(list)
            for module, symbol in sorted(items):
                grouped[module].append(symbol or "(module)")
            print(f"  {title}: {len(items)}")
            for module, symbols in grouped.items():
                more = f" (+{len(symbols) - args.limit})" if len(symbols) > args.limit else ""
                print(f"    {module}: {', '.join(symbols[:args.limit])}{more}")


def _state_of(graph: Graph, m: Module, node: ast.ClassDef, name: str) -> None:
    """One attribute of one class: who changes it, where it lives, what goes with it."""

    state, stored = class_state(node), property_storage(node).get(name)
    where = m.path.relative_to(graph.root)
    print(f"## {m.name}.{node.name}.{name}" + ("" if stored is None else f"  (property of {stored or 'a computed value'})"))
    for method in (n for n in node.body if isinstance(n, _FUNCS)):
        if method.name != name:
            for found, kind, at in _access(method, _self_attribute):
                if found == name:
                    print(f"  {kind:6} {where}:{at.lineno} {method.name}: {m.source.splitlines()[at.lineno - 1].strip()}")
    if stored:
        attribute = stored.rpartition(".")[2]
        print(f"\nother access to its storage, by the name {attribute}")
        for other in graph.modules.values():
            if attribute in other.source:
                for _, kind, at in _access(other.tree, lambda n: attribute if isinstance(n, ast.Attribute) and n.attr == attribute else None):
                    row = other.at(at)
                    if not row.endswith(f" {name}"):
                        print(f"  {kind:6} {row}")
    writers = (state[name]["write"] | state[name]["mutate"]) - {"__init__"}
    related = {other: writers & (kinds["write"] | kinds["mutate"]) for other, kinds in state.items() if other != name}
    related = {other: shared for other, shared in related.items() if len(shared) > 1 and len(shared) * 2 >= len(writers)}
    if related:
        print(f"\nusually changed with it (methods in common, of {len(writers)})")
        for other, shared in sorted(related.items(), key=lambda r: (-len(r[1]), r[0]))[:12]:
            missing = writers - shared
            print(f"  {len(shared):3}  {other}{f'; not in {chr(44).join(sorted(missing))}' if missing else ''}")


def cmd_state(graph: Graph, args: argparse.Namespace) -> None:
    prefix, _, name = args.name.rpartition(".")
    found = False
    for m in graph.modules.values():
        for node in m.nodes:
            if isinstance(node, ast.ClassDef) and prefix and f"{m.name}.{node.name}".endswith(f".{prefix}"):
                if name in class_state(node):
                    found = True
                    _state_of(graph, m, node, name)
            elif isinstance(node, _DEFS) and node.name == name and (not prefix or f".{m.name}".endswith(f".{prefix}")):
                state = class_state(node) if isinstance(node, ast.ClassDef) else closure_state(m, node)
                if state:
                    found = True
                    print(f"## {m.name}.{name} ({m.path.relative_to(graph.root)}:{node.lineno})")
                    storage = property_storage(node) if isinstance(node, ast.ClassDef) else None
                    _print_state(state, limit=args.limit, storage=storage)
                    alone = read_alone(node) if isinstance(node, ast.ClassDef) else {}
                    if alone:
                        print("\nread together by several methods, but alone here")
                    for (a, b), sites in sorted(alone.items())[:args.top]:
                        print(f"  {a} without {b}: " + ", ".join(f"line {line} {method}" for line, method in sites))
    if found:
        return
    if prefix:
        raise SystemExit(f"{prefix!r} holds no state named {name!r}")
    # Not a class or function with shared state: an attribute name.
    rows = defaultdict(list)
    for m in graph.modules.values():
        if name not in m.source:
            continue
        for _, kind, node in _access(m.tree, lambda n: n.attr if isinstance(n, ast.Attribute) and n.attr == name else None):
            rows[kind].append(m.at(node))
    if not rows:
        raise SystemExit(f"nothing named {name!r} holds or is shared state")
    for kind in ("write", "mutate", "read"):
        if rows[kind]:
            print(f"{kind}: {len(rows[kind])}")
            for row in sorted(set(rows[kind])):
                print(f"  {row}")


def cmd_path(graph: Graph, args: argparse.Namespace) -> None:
    start, goal = graph.find_module(args.start).name, graph.find_module(args.goal).name
    previous = {start: ""}
    pending = deque([start])
    while pending and goal not in previous:
        node = pending.popleft()
        for target in graph.modules[node].imports:
            if target not in previous:
                previous[target] = node
                pending.append(target)
    if goal not in previous:
        raise SystemExit(f"{start} does not reach {goal}")
    chain = [goal]
    while previous[chain[-1]]:
        chain.append(previous[chain[-1]])
    print(" -> ".join(reversed(chain)))


def cmd_dot(graph: Graph, args: argparse.Namespace) -> None:
    print("digraph hipengine {\n  rankdir=LR; node [shape=box];")
    for m in graph.modules.values():
        for target, eager in sorted(m.imports.items()):
            if m.name.startswith(args.prefix) and target.startswith(args.prefix):
                print(f'  "{m.name}" -> "{target}"{"" if eager else " [style=dashed]"};')
    print("}")


def cmd_json(graph: Graph, args: argparse.Namespace) -> None:
    print(json.dumps({
        m.name: {
            "path": str(m.path.relative_to(graph.root)), "lines": m.lines, "imports": m.imports,
            "definitions": {d.name: {"kind": d.kind, "line": d.node.lineno, "lines": d.lines,
                                     "uses": sorted(".".join(filter(None, u)) for u in d.uses)}
                            for d in m.definitions.values()},
        } for m in graph.modules.values() if m.name.startswith(args.prefix)
    }, indent=1))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tests", action="store_true", help="include tests and scripts as users")
    commands = parser.add_subparsers(dest="command", required=True)
    def command(name, handler, *arguments, prefix=None):
        sub = commands.add_parser(name)
        sub.set_defaults(handler=handler)
        for argument in arguments:
            sub.add_argument(argument)
        if prefix:
            sub.add_argument("prefix", nargs="?", default=prefix)
        sub.add_argument("--limit", type=int, default=12, help="names shown per line")
        sub.add_argument("--top", type=int, default=12, help="rows per section")
        return sub
    impact = command("impact", cmd_impact)
    impact.add_argument("range", nargs="?", default="HEAD", help="OLD..NEW, or OLD for the working tree")
    impact.add_argument("--json", action="store_true")
    impact.add_argument("--current-tests", action="store_true",
                        help="for a range, look in this checkout's tests instead of the tests of NEW")
    command("fields", cmd_fields, "name")
    command("contracts", cmd_contracts, prefix=PACKAGE)
    command("key", cmd_key, "name")
    command("hotspots", cmd_hotspots, prefix=PACKAGE)
    command("modules", cmd_modules, prefix=PACKAGE)
    command("module", cmd_module, "name")
    command("symbol", cmd_symbol, "name")
    command("state", cmd_state, "name")
    command("path", cmd_path, "start", "goal")
    command("dot", cmd_dot, prefix=PACKAGE)
    command("json", cmd_json, prefix=PACKAGE)
    args = parser.parse_args(argv)
    if hasattr(args, "prefix"):
        args.prefix = args.prefix.removesuffix(".py").strip("/").replace("/", ".")
    trees = (PACKAGE, "tests", "scripts") if args.tests else (PACKAGE,)
    gc.disable()  # Syntax trees are large, live to the end, and hold no garbage.
    try:
        newer = getattr(args, "range", "").partition("..")
        if newer[1]:  # Describe the edit in the tree it was made to.
            graph = Graph(sources=read_revision(newer[2] or "HEAD", [PACKAGE], ROOT))
        else:
            graph = Graph(trees=trees)
        args.handler(graph, args)
    except BrokenPipeError:
        sys.stderr.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
