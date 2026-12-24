"""The AST fingerprint must not depend on the Python version, and must see code changes."""

from __future__ import annotations

import ast

import pytest

from tests._ast_fingerprint import ast_fingerprint, stable_dump

SOURCE = "def f(a, b=None):\n    return [a, b.c(1, key='x')]\n"
PYTHON_3_12_DUMP = (
    "FunctionDef(name='f', args=arguments(posonlyargs=[], args=[arg(arg='a'), arg(arg='b')], "
    "kwonlyargs=[], kw_defaults=[], defaults=[Constant(value=None)]), "
    "body=[Return(value=List(elts=[Name(id='a', ctx=Load()), Call(func=Attribute(value=Name(id='b', "
    "ctx=Load()), attr='c', ctx=Load()), args=[Constant(value=1)], keywords=[keyword(arg='key', "
    "value=Constant(value='x'))])], ctx=Load()))], decorator_list=[], type_params=[])"
)


def _function(source: str) -> ast.AST:
    return ast.parse(source).body[0]


def test_dump_is_the_python_3_12_text() -> None:
    assert stable_dump(_function(SOURCE)) == PYTHON_3_12_DUMP


def test_python_3_11_definitions_get_the_missing_field(monkeypatch) -> None:
    fields = tuple(name for name in ast.FunctionDef._fields if name != "type_params")
    monkeypatch.setattr(ast.FunctionDef, "_fields", fields)
    assert stable_dump(_function(SOURCE)) == PYTHON_3_12_DUMP


@pytest.mark.parametrize("old, new", [("1", "2"), ("b=None", "b=0"), ("'x'", "'y'"), ("[a, ", "[b, ")])
def test_a_code_change_changes_the_fingerprint(old: str, new: str) -> None:
    assert ast_fingerprint(_function(SOURCE.replace(old, new))) != ast_fingerprint(_function(SOURCE))


def test_formatting_and_comments_do_not_change_the_fingerprint() -> None:
    reformatted = SOURCE.replace("(a, b=None)", "(\n    a,\n    b=None,\n)").replace("return", "# note\n    return")
    assert ast_fingerprint(_function(reformatted)) == ast_fingerprint(_function(SOURCE))
