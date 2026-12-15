"""Compare two fixed six-block loops against the registered scalar decode kernel."""
import ctypes

from hipengine.core.build import build_hip
from wavecol_decode_header_screen import SOURCE, STEM, main

ARMS = ('dynamic', 'unroll2', 'unroll6')
ENTRY = f'hipengine_{STEM}_uniform_gemv_f32_f32_out'


def fixed_source(parent, factor):
    assert factor in (2, 6)
    stem = f'{STEM}_f32_kernel'
    begin = parent.index(f'__global__ void {stem}(')
    end = parent.index('// H7C-style', begin)
    kernel = parent[begin:end]
    blocks = '  const int blocks = in_features / QK_K;'
    loop = '  for (int b = 0; b < blocks; ++b) {'
    assert kernel.count(blocks) == kernel.count(loop) == 1
    kernel = kernel.replace(blocks, '  constexpr int blocks = 6;')
    kernel = kernel.replace(loop, f'#pragma unroll {factor}\n{loop}')
    source = parent[:begin] + kernel + parent[end:]
    begin = source.index(f'extern "C" int {ENTRY}(')
    end = source.index('\ntemplate', begin)
    entry = source[begin:end]
    anchor = '  return launch_gguf_q4_k_selected_wavecol<true>'
    assert entry.count(anchor) == 1
    guard = '''  if (in_features != 6 * QK_K || reinterpret_cast<uintptr_t>(qweight) % 16) {
    return static_cast<int>(hipErrorInvalidValue);
  }
'''
    source = source[:begin] + entry.replace(anchor, guard + anchor) + source[end:]
    return source.replace(stem, f'{STEM}_unroll{factor}_f32_kernel').replace(ENTRY, f'{ENTRY}_unroll{factor}')


def bind(lib, suffix=''):
    fn = getattr(lib, ENTRY + suffix)
    fn.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int64] * 6 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


def build(directory, *, factors=(2, 6)):
    candidates = {}
    parent = SOURCE.read_text()
    for factor in factors:
        arm = f'unroll{factor}'
        path = directory / f'q4_k_decode_{arm}.hip'
        source = fixed_source(parent, factor)
        if not path.exists():
            path.write_text(source)
        assert path.read_text() == source
        lib = build_hip(sources=[path], family=f'hy4_q4_k_decode_{arm}_diagnostic', profile='decode',
                        target_arch='gfx1151', output_name=f'hy4_q4_k_decode_{arm}.so')
        candidates[arm] = bind(lib, f'_{arm}')
    return candidates


def kernels(library, candidates):
    return {'dynamic': bind(library), **candidates}


if __name__ == '__main__':
    main(build_candidate=build, make_kernels=kernels)
