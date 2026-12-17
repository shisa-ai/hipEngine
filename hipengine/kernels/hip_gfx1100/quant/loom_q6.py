"""Qwen4 raw Q6_K vocabulary projection from bundled or external Loom source.

The gfx11 kernel uses a 16-row BF16 activation tile even for one live row.
Callers must provide that storage; a normal unpadded linear input is unsafe.
"""
from __future__ import annotations

from contextlib import ExitStack
import ctypes as ct
from pathlib import Path
import re

from hipengine.core.hip import HipRuntime, get_hip_runtime
from hipengine.core.loom import LoomKernel, compile_loom, find_loom_compiler
from hipengine.kernels.registry import KernelKey, register, resolve
from hipengine.core.memory import copy_host_to_device, free, malloc


class _Args(ct.Structure):
    _fields_ = [('expanded', ct.c_uint8), ('xr', ct.c_uint32), ('epoch', ct.c_void_p),
                ('x', ct.c_void_p), ('weight', ct.c_void_p), ('output', ct.c_void_p)]


def _source(package: Path) -> str:
    """Materialize the three dependencies of the two roots, not the server."""
    directory = package / 'program/kernel'
    source = (directory / 'head_q6_k.loom').read_text()
    work = (directory / 'work.loom').read_text()
    q8 = (directory / 'q8.loom').read_text()
    for key in ('span_capacity', 'verification_width'):
        declaration = next(line for line in work.splitlines()
                           if line.startswith(f'config.decl @flash_next.{key} '))
        source = declaration + '\n' + source
    for name, module in (('output_capacity', work), ('token_count', work), ('store_logit', q8)):
        symbol = f'@flash_next_{name}'
        body = re.search(r'^func\.def [^\n]*' + symbol + r'\(.*?^}', module, re.M | re.S)
        if not body:
            raise ValueError(f'missing Loom definition: {symbol}')
        definition = body.group()
        if name == 'store_logit':
            # Keep the accumulator in FP32 rather than re-expanding a rounded logit.
            old = '    %score = scalar.extf %packed : bf16 to f32\n    view.store %score,'
            if definition.count(old) != 1:
                raise ValueError('unexpected Loom logit store')
            definition = definition.replace(old, '    view.store %sum,')
        source, count = re.subn(r'^func\.decl [^\n]*' + symbol + r'\(.*$',
                                lambda _: definition, source, flags=re.M)
        if count != 1:
            raise ValueError(f'expected one Loom declaration: {symbol}')
    return source


class LoomQ6Head:
    """Prepared head. Its modules and epoch table must outlive captured graphs."""

    def __init__(self, package: Path | None = None, *, arch: str, runtime: HipRuntime | None = None):
        rt = runtime or get_hip_runtime()
        source = (_source(package) if package is not None else
                  Path(__file__).with_name('loom_src').joinpath('head_q6_k.loom').read_text())
        with ExitStack() as stack:
            self._kernels = []
            for root, width in (('head_q6_k_m1', 0), ('head_q6_k_wmma_m16', 16)):
                path = compile_loom(source, arch=arch, root=root, config={
                    'flash_next.span_capacity': 1, 'flash_next.token_count': 16,
                    'flash_next.verification_width': width,
                })
                self._kernels.append(stack.enter_context(LoomKernel(path, root, runtime=rt)))
            # Immutable records: changing widths never mutates state used by another stream.
            epochs = (ct.c_int32 * 48)(*(v for i in range(1, 17) for v in (i, 1, i)))
            self._epochs = malloc(ct.sizeof(epochs), runtime=rt)
            stack.callback(free, self._epochs, runtime=rt)
            copy_host_to_device(self._epochs, ct.addressof(epochs), ct.sizeof(epochs), runtime=rt)
            self._resources = stack.pop_all()

    def launch(self, x: int, weight: int, output: int, rows: int, *, stream: int = 0) -> None:
        """BF16 [16,2048] × raw Q6_K [248320,1680 bytes] → FP32 [rows,248320]."""
        if not 1 <= rows <= 16 or not (x and weight and output):
            raise ValueError('Loom Q6 head requires 1..16 rows and non-null device buffers')
        args = _Args(1, 16, self._epochs.ptr + (rows - 1) * 12, x, weight, output)
        kernel = self._kernels[0 if rows == 1 else 1]
        kernel.launch(args, grid=(7760, 1, 1), block=(64, 1, 1), stream=stream)

    def close(self) -> None:
        self._resources.close()

    def __enter__(self) -> LoomQ6Head:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


_DRAFT_VARIANT = 'loom_padded_bf16_m16'
register(KernelKey('hip_gfx1100', 'draft_head', 'gguf_q6_k', _DRAFT_VARIANT), LoomQ6Head)


def draft_head_factory(backend, quant, vocab_size):
    """The linked grid covers exactly this vocabulary, without a column mask."""
    if vocab_size != 248320 or not find_loom_compiler():
        return None
    return resolve(backend=backend, layer='draft_head', quant=quant,
                   variant=_DRAFT_VARIANT, missing='none')
