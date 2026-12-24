"""Hash an AST node the same way on every supported Python version.

``ast.dump`` is not stable across versions: 3.12 added ``type_params`` to
definitions, and 3.13 stopped printing empty lists. The stored fingerprints
were taken on 3.12, so ``stable_dump`` writes the 3.12 text on all versions.
"""

from __future__ import annotations

import ast
import hashlib

_DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def stable_dump(node: object) -> str:
    """Return Python 3.12's ``ast.dump(node, include_attributes=False)`` text."""

    if isinstance(node, list):
        return "[" + ", ".join(stable_dump(item) for item in node) + "]"
    if not isinstance(node, ast.AST):
        return repr(node)
    fields = []
    for name in node._fields:
        value = getattr(node, name, None)
        if value is None and getattr(type(node), name, ...) is None:
            continue  # an optional field that is not set
        fields.append(f"{name}={stable_dump(value)}")
    if isinstance(node, _DEFINITIONS) and "type_params" not in node._fields:
        fields.append("type_params=[]")
    return f"{type(node).__name__}({', '.join(fields)})"


def ast_fingerprint(node: ast.AST) -> str:
    return hashlib.sha256(stable_dump(node).encode()).hexdigest()
