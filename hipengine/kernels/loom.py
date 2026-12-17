"""Backend-neutral preparation of typed Loom kernels, outside graph capture."""
from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from hipengine.core.hip import HipRuntime
from hipengine.core.loom import LoomKernel, compile_loom
from hipengine.kernels.backends import HIP_BACKEND_TARGET_ARCH


@dataclass(frozen=True)
class LoomSpec:
    """One kernel's host contract. Each owner prepares its own device module."""

    source: Path
    root: str
    arguments: type[ct.Structure]
    block: tuple[int, int, int]

    def prepare(self, backend: str, *, runtime: HipRuntime | None = None,
                config: Mapping[str, int] | None = None) -> LoomKernel:
        try:
            arch = HIP_BACKEND_TARGET_ARCH[backend]
        except KeyError:
            raise ValueError(f'Loom AMDGPU requires a HIP backend, got {backend!r}') from None
        path = compile_loom(self.source.read_text(), root=self.root, arch=arch, config=config)
        return LoomKernel(path, self.root, runtime=runtime)

    def launch(self, module: LoomKernel, args: ct.Structure, *, grid: tuple[int, int, int],
               stream: int = 0) -> None:
        if not isinstance(module, LoomKernel) or module.root != self.root:
            raise ValueError(f'prepare {self.root} before launch')
        if not isinstance(args, self.arguments):
            raise TypeError(f'{self.root} expects {self.arguments.__name__}')
        module.launch(args, grid=grid, block=self.block, stream=stream)
