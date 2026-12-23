#!/usr/bin/env python3
"""Answer "what depends on this, and who writes it" from the source itself.

Nothing is imported or executed, and nothing is checked in, so the answers
cannot go stale. Run ``python3 scripts/code_graph.py COMMAND --help``.

  contracts [PREFIX]  data that can go missing between modules without an error:
                      objects rebuilt field by field that leave fields at their
                      defaults, keys and payloads that list fields by hand, and
                      getattr probes for names nothing defines
  key NAME            who writes and who reads a string key of a payload dict
  hotspots            where the size, shared state and import cycles are
  modules [PREFIX]    modules under a prefix: size, fan-in, fan-out
  module NAME         what a module imports, who imports it, its definitions
  symbol NAME         where a definition lives, what it uses, who uses it
  state NAME          readers and writers of a class's attributes, a function's
                      closure variables, or one attribute across the package
  path A B            shortest import chain from module A to module B
  dot [PREFIX]        module graph for Graphviz

Limits: dynamic access (``getattr``, registries, plugins) is invisible. An
attribute on anything but ``self`` is matched by name, not by type. Use the
output to find what a change may reach, not to prove that nothing else does.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict, deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import cached_property
import gc
import json
from pathlib import Path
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


class Graph:
    def __init__(self, root: Path = ROOT, trees: tuple[str, ...] = (PACKAGE,)) -> None:
        self.root = root
        self.modules: dict[str, Module] = {}
        for tree in trees:
            for path in sorted((root / tree).rglob("*.py")):
                source = path.read_text(encoding="utf-8")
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

    def origin(self, module: str, symbol: str) -> tuple[str, str]:
        """Follow re-exports to the module that defines a symbol."""

        seen = set()
        while (module, symbol) not in seen and module in self.modules:
            seen.add((module, symbol))
            owner = self.modules[module]
            if symbol in owner.definitions or symbol not in owner.bindings:
                break
            target, renamed = owner.bindings[symbol]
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


def partial_lists(graph: Graph, *, minimum: int = 5) -> Iterator[PartialCopy]:
    """Tuples, lists and dicts that spell out most fields of a typed argument.

    A cache key, a comparison or a payload written this way ignores a field
    added later, as a constructor call does.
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
                        if len(listed) >= max(minimum, len(fields) / 2) and omitted:
                            found = True
                            yield PartialCopy(m.name, node, typed[argument][1], argument, len(listed), omitted)
                    if found:
                        continue
                pending.extend(ast.iter_child_nodes(node))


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


def cmd_state(graph: Graph, args: argparse.Namespace) -> None:
    name = args.name.rpartition(".")[2]
    found = False
    for m in graph.modules.values():
        for node in m.nodes:
            if isinstance(node, _DEFS) and node.name == name:
                state = class_state(node) if isinstance(node, ast.ClassDef) else closure_state(m, node)
                if state:
                    found = True
                    print(f"## {m.name}.{name} ({m.path.relative_to(graph.root)}:{node.lineno})")
                    storage = property_storage(node) if isinstance(node, ast.ClassDef) else None
                    _print_state(state, limit=args.limit, storage=storage)
    if found:
        return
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
        args.handler(Graph(trees=trees), args)
    except BrokenPipeError:
        sys.stderr.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
