"""Check that retained packet pointers describe each node, not the last launch."""
import ctypes

import numpy as np
import pytest


def test_retained_dispatch_geometry(hip_test_target_arch, tmp_path):
    if hip_test_target_arch != 'gfx1100':
        pytest.skip('requires gfx1100 and ROCr')
    from hipengine.core.build import build_hip
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.pm4 import NativePm4Context, inspect_hip_graph

    source = tmp_path / 'read_dispatch.hip'
    source.write_text('''
#include <hip/hip_runtime.h>
__global__ void read_dispatch(unsigned* out) {
  auto packet = __builtin_amdgcn_dispatch_ptr();
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    out[0] = ((const volatile unsigned short*)packet)[2];
    out[1] = ((const volatile unsigned*)packet)[3];
  }
}
extern "C" int launch(unsigned* out, hipStream_t stream) {
  read_dispatch<<<2, 64, 0, stream>>>(out);
  read_dispatch<<<3, 128, 0, stream>>>(out + 2);
  return hipGetLastError();
}
''')
    lib = build_hip(sources=[source], family='test_pm4_dispatch', profile='decode')
    lib.launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    rt = get_hip_runtime()
    stream = rt.stream_create()
    result = np.empty(4, np.uint32)
    ptr = rt.malloc(result.nbytes)
    graph = None
    try:
        rt.stream_begin_capture(stream)
        try:
            rt.check(lib.launch(ptr, stream))
        finally:
            graph = rt.stream_end_capture(stream)
        manifest = inspect_hip_graph(rt, graph, gfx_arch='gfx1100', stream=stream)
        with NativePm4Context.create(pci_bdf=rt.device_pci_bus_id(), gfx_arch='gfx1100') as ctx:
            with ctx.instantiate(manifest, stateful_registers=True) as executable:
                for mode in ('aql', 'pm4', 'pm4'):
                    rt.memset(ptr, 0, result.nbytes)
                    rt.device_synchronize()
                    executable.launch(mode)
                    rt.memcpy(result.ctypes.data, ptr, result.nbytes, 2)
                    np.testing.assert_array_equal(result, [64, 128, 128, 384])
    finally:
        if graph:
            rt.graph_destroy(graph)
        rt.free(ptr)
        rt.stream_destroy(stream)
