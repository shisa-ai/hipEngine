"""Replay single-route Hy4 decode with wave-uniform Q4_K header addresses."""
from pathlib import Path

from hipengine.core.build import build_hip
from wavecol_decode_header_screen import SOURCE, STEM, bind, main


def uniform_source(parent):
    name = f'{STEM}_f32_kernel'
    begin = parent.index(f'__global__ void {name}(')
    end = parent.index('// Each map entry', begin)
    kernel = parent[begin:end]
    old = '      __builtin_memcpy(header, __builtin_assume_aligned(block, 16), sizeof(header));'
    new = '''      // Every active lane in a wave32 addresses the same header.
      const auto address = reinterpret_cast<uintptr_t>(block);
      const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(address));
      const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(address >> 32));
      const auto* uniform = reinterpret_cast<const uint8_t*>((static_cast<uintptr_t>(hi) << 32) | lo);
      __builtin_memcpy(header, __builtin_assume_aligned(uniform, 16), sizeof(header));'''
    assert kernel.count(old) == 1
    source = parent[:begin] + kernel.replace(old, new) + parent[end:]
    entry = f'hipengine_{STEM}_aligned_gemv_f32_f32_out'
    return source.replace(name, f'{STEM}_uniform_decode_f32_kernel').replace(entry, entry + '_uniform')


def build(directory: Path):
    generated = directory / 'q4_k_uniform_decode.hip'
    source = uniform_source(SOURCE.read_text())
    if not generated.exists():
        generated.write_text(source)
    assert generated.read_text() == source
    library = build_hip(sources=[generated], family='hy4_q4_k_uniform_decode_diagnostic',
                        profile='decode', target_arch='gfx1151', output_name='hy4_q4_k_uniform_decode.so')
    return bind(library, '_uniform', aligned=True)


if __name__ == '__main__':
    main(build_candidate=build)
