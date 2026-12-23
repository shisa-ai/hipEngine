"""``scripts/code_graph.py`` reports who uses, writes and rebuilds what."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess

import pytest

from scripts import code_graph
from scripts.code_graph import Graph

FILES = {
    "__init__.py": """from pkg.shape import Shape
_LAZY = {"Lazy": "pkg.lazy"}
def __getattr__(name): ...
""",
    "lazy.py": "from pkg.cycle import Box as Lazy\n",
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
from dataclasses import fields, replace
from pkg import Lazy, Shape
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

def every(shape: Shape):
    return tuple(getattr(shape, f.name) for f in fields(shape))

def moved(shape):
    return replace(shape, extra=1)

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


def test_field_sites_say_which_fields_each_place_names(graph) -> None:
    owner = code_graph.class_named(graph, "Shape")
    defaults = code_graph.dataclass_fields(owner.node)
    found = {site.module.at(site.node).split()[-1]: (site.how, len(site.fields))
             for site in code_graph.field_sites(graph, owner, defaults)}
    # ``pkg`` exports Lazy by name table; ``every`` cannot miss a field.
    assert found == {"copy": ("build", 4), "full": ("build", 5), "moved": ("replace", 1),
                     "key": ("list", 5), "every": ("all", 0)}
    assert graph.lookup(graph.modules["pkg.user"], ast.parse("Lazy", mode="eval").body) == ("pkg.cycle", "Box")


def test_state_read_apart_from_its_partner_is_listed() -> None:
    source = """
class Pool:
    def __init__(self): self.a, self.b, self.fixed = set(), set(), 1
    def start(self, x): self.a.add(x); self.b.add(x)
    def busy(self): return self.a, self.b, self.fixed
    def tasks(self): return [*self.a, *self.b, self.fixed]
    def wait(self): return tuple(self.a)
"""
    assert code_graph.read_alone(ast.parse(source).body[0]) == {("a", "b"): [(7, "wait")]}


BEFORE = """
class Batcher:
    def run(self, group):
        self.serve(group)
    def queue(self, item):
        if cancelled(item):
            return
        self.run([item])
    def serve(self, group):
        return plan(group)
    def far(self):
        return unrelated()
def cancelled(item):
    return item.gone
def plan(group):
    return check_width(group)
def check_width(group):
    if len(group) > 2:
        raise ValueError("too wide")
def triage(error):
    return isinstance(error, ValueError)
def unrelated():
    return 0
"""
AFTER = BEFORE.replace("        self.serve(group)\n", """        for half in (group[:1], group[1:]):
            self.serve([item for item in half if not cancelled(item)])
""")


def _functions(source: str, root: Path = Path("/tree")) -> dict:
    path = root / "pkg/batcher.py"
    return {"pkg.batcher": code_graph.functions(code_graph.Module("pkg.batcher", path, source, ast.parse(source)))}


def _leads(before: str, after: str) -> dict[str, dict[str, int]]:
    changes = code_graph.changed_functions(_functions(before), _functions(after))
    return {lead.function.short: lead.reasons for lead in code_graph.leads(changes, _functions(after))}


def test_an_edit_leads_to_callers_callees_and_code_sharing_its_names() -> None:
    found = _leads(BEFORE, AFTER)
    assert "calls run" in found["queue"] and "uses cancelled" in found["queue"]
    assert "is called by run" in found["serve"] and "is called by run" in found["cancelled"]
    assert "is reached through serve" in found["plan"]
    assert "far" not in found and "unrelated" not in found and "triage" not in found


def test_a_comment_or_docstring_is_not_an_edit() -> None:
    noted = BEFORE.replace("        self.serve(group)\n", '        """Runs."""\n        # Now.\n        self.serve(group)\n')
    assert code_graph.changed_functions(_functions(BEFORE), _functions(noted)) == []


def test_a_new_exception_type_leads_to_code_that_sorts_exceptions() -> None:
    found = _leads(BEFORE, BEFORE.replace('raise ValueError("too', 'raise WidthError("too'))
    assert found["triage"] == {"sorts exceptions (check_width changed what it raises)": 21}


def test_moving_a_function_to_another_module_is_not_an_edit() -> None:
    before, after = _functions(BEFORE), _functions(BEFORE)
    after["pkg.new"] = {"unrelated": after["pkg.batcher"].pop("unrelated")}
    assert code_graph.changed_functions(before, after) == []


def test_removed_code_still_leads_to_its_users() -> None:
    gone = BEFORE.replace("def cancelled(item):\n    return item.gone\n", "")
    assert "calls cancelled" in _leads(BEFORE, gone)["queue"]


def test_impact_reads_both_revisions(tmp_path, capsys, monkeypatch) -> None:
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                       check=True, capture_output=True)
    (tmp_path / "hipengine").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_x.py").write_text("def test():\n    assert cancelled(1)\n")
    file = tmp_path / "hipengine/batcher.py"
    shape = "from dataclasses import dataclass\n@dataclass\nclass S:\n    a: int = 0\n    b: int = 0\n    c: int = 0\n    d: int = 0\n"
    copy = "def again(s):\n    return S(a=s.a, b=s.b, c=s.c, d=s.d)\n"
    file.write_text(BEFORE + shape + copy)
    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "one")
    file.write_text(AFTER + shape + "    added: int = 0\n" + copy)
    monkeypatch.setattr(code_graph, "ROOT", tmp_path)
    monkeypatch.setattr(code_graph, "Graph", lambda trees=("hipengine",), sources=None: Graph(tmp_path, trees, sources))

    def impact(*argv):
        assert code_graph.main(["impact", "--json", *argv]) == 0
        return json.loads(capsys.readouterr().out)

    working = impact()
    assert [c["function"] for c in working["changed"]] == ["Batcher.run"]
    assert working["fields"] == {"S": {"added": ["added"], "removed": []}}
    assert [c["omits"] for c in working["copies"]] == [["added"]]
    assert "Batcher.queue" in [lead["function"] for lead in working["read_next"]]
    assert working["tests"] == [{"file": "tests/test_x.py", "names": ["cancelled"], "asserting_lines": 1}]
    git("commit", "-qam", "two")
    file.write_text("broken = 1\n")  # A range describes its own trees, not this one.
    assert impact("HEAD^..HEAD") == working


@pytest.mark.parametrize("argv", [
    ["fields", "SamplingParams"], ["fields", "SamplingParams.tool_call_constraint"], ["impact"],
    ["state", "_GenerationBatcher._queue"],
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
        cache.append(Graph())
    return cache[0]
