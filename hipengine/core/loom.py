"""Build a self-contained Loom kernel and launch its code object on a HIP stream.

The caller owns the argument ABI, allocations and graph lifetime. No compiler
or HIP library is loaded at import time. Only compile trusted program source.
"""
from __future__ import annotations

import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sysconfig
from tempfile import TemporaryDirectory
from typing import Mapping

from hipengine.core.build import _environment_requires_cached_build, _resolve_cache_root
from hipengine.core.hip import HipRuntime, capture_stream, get_hip_runtime
from hipengine.core.module_kernels import register_module_kernel, unregister_module_kernel


def find_loom_compiler(compiler: str | Path = 'loom-compile') -> str | None:
    """Honor PATH overrides, then check this interpreter's installed tools."""
    tool = shutil.which(str(compiler))
    if tool or str(compiler) != 'loom-compile':
        return tool
    return shutil.which('loom-compile', path=sysconfig.get_path('scripts'))


def compile_loom(
    source: str, *, arch: str, root: str, config: Mapping[str, int] | None = None,
    compiler: str | Path = 'loom-compile', cache_root: str | Path | None = None,
) -> Path:
    """Compile one AMDGPU root. Source must include its helper definitions."""
    tool = find_loom_compiler(compiler)
    if not tool:
        raise FileNotFoundError(f'{compiler} not found; install hrx-loom or supply a compiler path')
    executable = Path(tool).resolve()
    flags = [f'--target=amdgpu:{arch}', '--format=amdgpu-hsaco', f'--root={root}']
    flags.extend(f'--config={k}={v}' for k, v in sorted((config or {}).items()))
    # The PyPI compiler is a small driver. Its code generator lives in these DSOs.
    digest = hashlib.sha256(json.dumps([source, flags]).encode())
    for path in (executable, executable.with_name('libloomc.so'), executable.with_name('libiree.so')):
        if path.is_file():
            with path.open('rb') as f:
                digest.update(hashlib.file_digest(f, 'sha256').digest())
    directory = _resolve_cache_root(cache_root) / 'loom'
    output = directory / (digest.hexdigest() + '.hsaco')
    if output.is_file():
        return output
    if _environment_requires_cached_build():
        raise FileNotFoundError(f'cached Loom kernel missing for {root} on {arch}: {output}')
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as tmp:
        src = Path(tmp) / 'kernel.loom'
        src.write_text(source, encoding='utf-8')
        artifact = Path(tmp) / 'kernel.hsaco'
        subprocess.run([str(executable), str(src), *flags, f'--output={artifact}'], check=True)
        # Never expose a partial artifact to another process or a graph owner.
        artifact.replace(output)
    return output


class LoomKernel:
    """One loaded entry point. Destroy all graphs and drain users before close."""

    def __init__(self, path: str | Path, root: str, *, runtime: HipRuntime | None = None):
        self.root = root
        self.runtime = runtime or get_hip_runtime()
        self._module = ct.c_void_p()
        self._function = ct.c_void_p()
        self._registered_function = None
        lib = self.runtime.library
        self.runtime.check(lib.hipModuleLoad(ct.byref(self._module), os.fsencode(path)))
        self._closed = False
        try:
            self.runtime.check(lib.hipModuleGetFunction(
                ct.byref(self._function), self._module, root.encode('utf-8'),
            ))
        except BaseException:
            self.close()
            raise
        if self._function.value is not None:
            self._registered_function = self._function.value
            register_module_kernel(self._registered_function, root, path)

    def launch(self, args: ct.Structure, *, grid: tuple[int, int, int],
               block: tuple[int, int, int], stream: int = 0) -> None:
        """Pass the packed kernarg buffer, not an array of device pointers."""
        if self._closed:
            raise RuntimeError('Loom kernel is closed')
        if len(grid) != 3 or len(block) != 3 or any(not 0 < d < 2**32 for d in (*grid, *block)):
            raise ValueError('HIP grid and block require three positive uint32 dimensions')
        size = ct.c_size_t(ct.sizeof(args))
        # HIP_LAUNCH_PARAM_BUFFER_POINTER, BUFFER_SIZE, END (hip_runtime_api.h).
        extra = (ct.c_void_p * 5)(1, ct.addressof(args), 2, ct.addressof(size), 3)
        with self.runtime.stall_guard:
            self.runtime.check(self.runtime.library.hipModuleLaunchKernel(
                self._function, *grid, *block, 0, ct.c_void_p(stream or capture_stream()), None, extra,
            ))

    def close(self) -> None:
        if not self._closed:
            if self._registered_function is not None:
                unregister_module_kernel(self._registered_function)
                self._registered_function = None
            self.runtime.check(self.runtime.library.hipModuleUnload(self._module))
            self._closed = True

    def __enter__(self) -> LoomKernel:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
