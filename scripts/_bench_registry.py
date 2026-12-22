"""Load the stdlib-only benchmark registry without importing hipengine runtime."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[1]
_MODULE_NAME = "_hipengine_benchmark_registry"
_MODULE: ModuleType | None = None


def load_registry() -> ModuleType:
    global _MODULE
    if _MODULE is not None:
        return _MODULE
    path = REPO_ROOT / "hipengine" / "benchmark" / "registry.py"
    spec = importlib.util.spec_from_file_location(_MODULE_NAME, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load benchmark registry from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[_MODULE_NAME] = module
    spec.loader.exec_module(module)
    _MODULE = module
    return module
