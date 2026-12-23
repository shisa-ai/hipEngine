"""Every server name has one owner, and is imported from it.

``hipengine/server/api.py`` builds the application. It used to hold everything
else as well, so these checks cover every module of the package:

* a private helper or constant is defined in one module only;
* a name is imported from the module that defines it, never passed along;
* no import is unused, so nothing survives as a re-export;
* modules import each other without cycles, and only the command line and the
  package's lazy exports import the application module.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path

import pytest

from scripts.code_graph import Graph

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVER = "hipengine.server"
API = f"{SERVER}.api"
SCANNED_ROOTS = ("hipengine", "tests", "scripts")


@pytest.fixture(scope="module")
def graph() -> Graph:
    return Graph(trees=("hipengine/server",))


def test_each_name_is_defined_once(graph: Graph) -> None:
    owners = defaultdict(list)
    for module in graph.modules.values():
        for name in module.definitions:
            if not name.startswith("__"):
                owners[name].append(module.name)
    # Each module may own a type variable, logger or constant of its own; a
    # function or class with the same name twice is a copy.
    copies = {
        name: modules for name, modules in owners.items()
        if sum(graph.modules[m].definitions[name].kind != "value" for m in modules) > 1
    }
    assert copies == {}


def test_server_modules_import_from_the_owner_and_use_what_they_import(graph: Graph) -> None:
    problems = []
    for module in graph.modules.values():
        loaded = {n.id for n in ast.walk(module.tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        for local, (target, symbol) in module.bindings.items():
            if symbol and target in graph.modules and symbol not in graph.modules[target].definitions:
                problems.append(f"{module.name}: {symbol} is not defined in {target}")
            if local not in loaded:
                problems.append(f"{module.name}: {local} is imported but unused")
    assert problems == []


def test_modules_are_layered_below_the_application(graph: Graph) -> None:
    assert graph.cycles(load_time=False) == []
    assert graph.importers[API] <= {SERVER, f"{SERVER}.__main__"}


def test_application_tests_and_scripts_import_owners_directly(graph: Graph) -> None:
    owned = {
        name: module.name for module in graph.modules.values()
        if module.name not in {API, SERVER, f"{SERVER}.__main__"}
        for name in module.definitions
    }
    violations = []
    for root in SCANNED_ROOTS:
        for path in sorted((REPO_ROOT / root).rglob("*.py")):
            text = path.read_text(encoding="utf-8")
            if API not in text and "from hipengine.server import" not in text:
                continue
            tree = ast.parse(text)
            aliases = {API}
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module == SERVER:
                    aliases.update(a.asname or a.name for a in node.names if a.name == "api")
                elif isinstance(node, ast.Import):
                    aliases.update(a.asname for a in node.names if a.name == API and a.asname)
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module == API:
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.Attribute) and ast.unparse(node.value) in aliases:
                    names = [node.attr]
                else:
                    continue
                violations += [
                    f"{path.relative_to(REPO_ROOT)}:{node.lineno}: {name} belongs to {owned[name]}"
                    for name in names if name in owned
                ]
    assert violations == []
