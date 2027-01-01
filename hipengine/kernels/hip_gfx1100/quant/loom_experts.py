"""Route raw GGUF experts as a unit: BF16 or FP16 input, private FP16 hidden, BF16 output.

There are two sets of the same kernels. Those for an FP16 input take and write rows with ``ROW_PAD`` more values than
they are wide, which keeps the scattered rows of a tile out of each other's way in the caches.
"""
from contextlib import ExitStack
import ctypes as ct
from functools import partial
from pathlib import Path

from hipengine.core.loom import LoomKernel, compile_loom
from hipengine.core.memory import copy_host_to_device, free, malloc
from hipengine.kernels import launch_census
from hipengine.kernels.backends import hip_target_arch_for_backend
from hipengine.kernels.registry import KernelKey, register
from ..convert.cast import bf16_to_fp16
from ..linear.f16_mirror import ROW_PAD

VARIANT = 'loom_routed_f16'
# Each expert may contribute a partial tile in addition to full 128-route tiles.
_RECORDS = 256 + 4096 * 8 // 128
# Below that the experts of a small block are read once each by ``qwen4_exp_shared_experts``. From here on this is
# the fastest: checks of 8 requests with 32 / 64 rows take 88 / 113 ms, and 93 / 121 with the routed HIP kernels.
LEAST_ROWS = 17
TASK_BYTES = (1 + _RECORDS * 130) * 4
_CONFIG = {'flash_next.moe.hidden_size': 2048, 'flash_next.moe.ffn_size': 512,
           'flash_next.moe.expert_count': 256, 'flash_next.moe.top_k': 8,
           'flash_next.token_count': 4096, 'flash_next.wide_stage': 0}


PADDED_HIDDEN, PADDED_FFN = 2048 + ROW_PAD, 512 + ROW_PAD
assert ROW_PAD == 64, "the source adds 64"


class LoomExperts:
    def __init__(self, *, backend, runtime, padded=False):
        self.padded = padded
        self.runtime = runtime
        self.backend = backend
        source = Path(__file__).with_name('loom_src').joinpath('qwen4_experts.loom').read_text()
        arch = hip_target_arch_for_backend(backend)
        with ExitStack() as stack:
            def load(root):
                path = compile_loom(source, arch=arch, root=root, config={**_CONFIG, 'flash_next.wide_stage': int(padded)})
                return stack.enter_context(LoomKernel(path, root, runtime=runtime))

            self.route = load('q4_expert_routes')
            self.gates = {q: load(f'q4_moe_gate_f16_q{q}k') for q in (4, 5)}
            self.downs = {q: load(f'q4_moe_down_q{q}k_prefill') for q in (5, 6)}
            spans = (ct.c_int32 * (4096 * 3))(*(v for i in range(1, 4097) for v in (i, 1, i)))
            self.spans = malloc(ct.sizeof(spans), runtime=runtime)
            stack.callback(free, self.spans, runtime=runtime)
            copy_host_to_device(self.spans, ct.addressof(spans), ct.sizeof(spans), runtime=runtime)
            self.resources = stack.pop_all()

    def close(self):
        self.resources.close()


def _run(g, d, x, ids, tasks, gate, up, down, intermediate, output, rows, *, library, stream=0):
    """``x`` has the BF16 rows, or for a ``padded`` library the FP16 ones."""
    if not LEAST_ROWS <= rows <= 4096 or not all((x, ids, tasks, gate, up, down, intermediate, output)):
        raise ValueError('invalid Loom expert rows or buffers')

    def launch(kernel, groups, threads, *args):
        launch_census.record_launch(f'q{g}_q{d}', kernel.root, rows, 2048, 512)
        kernel.launch((ct.c_void_p * len(args))(*args), grid=(groups, 1, 1),
                      block=(threads, 1, 1), stream=stream)

    launch(library.route, 1, 1024, library.spans.ptr + (rows - 1) * 12, ids, tasks)
    if not library.padded:
        # Convert once per token, not once per expert and column tile. The down
        # output has top_k times the required space and is idle until gate finishes.
        bf16_to_fp16(x, output, rows * 2048, stream=stream, runtime=library.runtime)
        x = output
    launch(library.gates[g], _RECORDS * 8, 256, x, tasks, gate, up, intermediate)
    launch(library.downs[d], _RECORDS * 16, 256, intermediate, tasks, down, output)


for _gate in (4, 5):
    for _down in (5, 6):
        register(KernelKey('hip_gfx1100', 'moe_routed', f'gguf_q{_gate}_k+gguf_q{_down}_k', VARIANT),
                 partial(_run, _gate, _down))
