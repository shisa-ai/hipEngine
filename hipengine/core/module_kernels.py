"""Registry of module-loaded kernel functions for PM4 graph inspection.

``hipModuleLaunchKernel`` graph nodes carry a ``hipFunction_t`` rather than a
host stub, so the PM4 inspector cannot recover the kernel name or its HSACO
through ``dladdr``.  Loom kernels register their function handle and artifact
path here so graph capture can inspect the same executable bytes HIP runs.
"""
from __future__ import annotations

from pathlib import Path

_MODULE_KERNELS: dict[int, tuple[str, Path]] = {}


def register_module_kernel(function: int, root: str, path: str | Path) -> None:
    _MODULE_KERNELS[int(function)] = (str(root), Path(path))


def unregister_module_kernel(function: int) -> None:
    _MODULE_KERNELS.pop(int(function), None)


def module_kernel(function: int) -> tuple[str, Path] | None:
    return _MODULE_KERNELS.get(int(function))
