"""``scripts/code_graph.py`` reports who uses, writes and rebuilds what."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import code_graph
from scripts.code_graph import Graph

FILES = {
    "__init__.py": "from pkg.shape import Shape\n",
    "shape.py": '''
from dataclasses import dataclass, field

@dataclass
class Shape:
    a: int
    b: int
    c: int = 0
    d: int = 0
    extra: int = 0
    hidden: int = field(default=0, init=False)

def helper():
    return 1
''',
    "user.py": '''
from pkg import Shape
from pkg import shape as shapes

LIMIT = 3

def copy(src):
    return Shape(a=src.a, b=src.b, c=src.c, d=src.d)

def full(src):
    return Shape(a=src.a, b=src.b, c=src.c, d=src.d, extra=0)

def shadow(LIMIT):
    return LIMIT + shapes.helper()

def late():
    from pkg import cycle
    return cycle.go()

def probe(x):
    x.__dict__.setdefault("stored", 1)
    return getattr(x, "never_set", None), getattr(x, "stored", None), getattr(x, "a", None)

def key(shape: Shape):
    return (shape.a, shape.b, shape.c, shape.d, shape.extra)

def short_key(shape: Shape | None):
    return (shape.a, (shape.b, shape.c), shape.d)

def renamed():
    from pkg import cycle as shapes
    return shapes.go()

def app(items):
    seen = []
    count = 0
    def add(item):
        nonlocal count
        count += 1
        seen.append(item)
    def report():
        return {"seen": len(seen), "count": count}
    return add, report
''',
    "cycle.py": '''
from pkg.user import LIMIT

class Box:
    def __init__(self):
        self.items = []
        self.size = 0
    def push(self, item):
        self.items.append(item)
        self.size += 1
    def report(self):
        return self.size, self.push

class Gauge:
    @property
    def level(self):
        return self.tank.level
    @level.setter
    def level(self, value):
        self.tank.level = value
    @property
    def full(self):
        return self.level > 9
    def fill(self):
        self.level = 10
    def drain(self):
        self.level = 0
    def report(self):
        return self.level, self.full

def go():
    return Box().report(), {"seen": 1}.get("seen"), LIMIT
''',
}


@pytest.fixture(scope="module")
def graph(tmp_path_factory) -> Graph:
    root = tmp_path_factory.mktemp("tree")
    (root / "pkg").mkdir()
    for name, text in FILES.items():
        (root / "pkg" / name).write_text(text)
    return Graph(root, ("pkg",))


def test_uses_follow_reexports_and_real_scoping(graph) -> None:
    uses = {name: d.uses for name, d in graph.modules["pkg.user"].definitions.items()}
    assert ("pkg.shape", "Shape") in uses["copy"]  # Imported through the package.
    assert uses["shadow"] == {("pkg.shape", "helper")}  # The argument is not the constant.
    assert ("pkg.cycle", "go") in uses["late"]
    # A function's own import does not change the name for the rest of the module.
    assert uses["renamed"] == {("pkg.cycle", "go")}
    assert graph.users[("pkg.user", "LIMIT")] == {("pkg.cycle", "go")}


def test_cycles_separate_load_time_from_deferred_imports(graph) -> None:
    assert graph.cycles(load_time=True) == []
    assert graph.cycles(load_time=False) == [["pkg.cycle", "pkg.user"]]


def test_partial_copies_name_the_fields_left_at_defaults(graph) -> None:
    (copy,) = code_graph.partial_copies(graph)
    assert (copy.target, copy.source, copy.copied, copy.omitted) == ("Shape", "src", 4, ("extra",))


def test_partial_lists_name_the_fields_a_key_ignores(graph) -> None:
    found = {graph.modules[c.module].at(c.node).split()[-1]: c.omitted
             for c in code_graph.partial_lists(graph, minimum=4)}
    assert found == {"short_key": ("extra",)}


def test_a_property_methods_assign_is_state(graph) -> None:
    gauge = graph.modules["pkg.cycle"].definitions["Gauge"].node
    state = code_graph.class_state(gauge)
    assert state["level"] == {"write": {"fill", "drain"}, "read": {"report", "full"}}
    assert "full" not in state and "fill" not in state
    assert code_graph.property_storage(gauge) == {"level": "self.tank.level", "full": ""}


def test_undefined_probes_skip_names_something_sets(graph) -> None:
    assert set(code_graph.undefined_probes(graph)) == {"never_set"}


def test_state_separates_rebinding_mutation_and_reads(graph) -> None:
    module = graph.modules["pkg.cycle"]
    box = code_graph.class_state(module.definitions["Box"].node)
    assert box["items"] == {"write": {"__init__"}, "mutate": {"push"}}
    assert box["size"] == {"write": {"__init__", "push"}, "read": {"report"}}
    assert "push" not in box
    user = graph.modules["pkg.user"]
    closure = code_graph.closure_state(user, user.definitions["app"].node)
    assert closure == {
        "seen": {"mutate": {"add"}, "read": {"report"}},
        "count": {"write": {"add"}, "read": {"report"}},
    }


def test_key_access_finds_payload_writers_and_readers(graph) -> None:
    kinds = {m.name: [kind for kind, _ in code_graph.key_access(m, "seen")] for m in graph.modules.values()}
    assert kinds["pkg.user"] == ["write"]
    assert sorted(kinds["pkg.cycle"]) == ["read", "write"]
    module = graph.modules["pkg.user"]
    assert [kind for kind, _ in code_graph.key_access(module, "stored")] == ["read", "write"]


@pytest.mark.parametrize("argv", [
    ["contracts", "hipengine/server"], ["modules", "hipengine.server"], ["module", "server/api.py"],
    ["symbol", "ServerConfig"], ["state", "_GenerationBatcher"], ["state", "create_app"], ["state", "retire_ids"],
    ["key", "static_intent_allowed"], ["path", "server.api", "server.errors"], ["dot", "hipengine.server"],
    ["json", "hipengine.server.errors"], ["hotspots", "hipengine.server"],
])
def test_commands_run_on_this_repository(argv, capsys, monkeypatch) -> None:
    shared = _repository_graph()
    monkeypatch.setattr(code_graph, "Graph", lambda **_: shared)
    assert code_graph.main(argv) == 0
    assert len(capsys.readouterr().out.splitlines()) > 0


def _repository_graph(cache: list[Graph] = []) -> Graph:
    if not cache:
        trees = ("hipengine/server", "hipengine/generation")
        assert all((Path(code_graph.ROOT) / tree).is_dir() for tree in trees)
        cache.append(Graph(trees=trees))
    return cache[0]
