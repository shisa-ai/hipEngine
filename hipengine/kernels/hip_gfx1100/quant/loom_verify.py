"""Loom small-row Qwen4 routed-expert verification kernels (2..4 rows)."""
from contextlib import ExitStack
import ctypes as ct
from functools import partial
from pathlib import Path

from hipengine.core.loom import LoomKernel, compile_loom
from hipengine.kernels import launch_census
from hipengine.kernels.backends import hip_target_arch_for_backend
from hipengine.kernels.registry import KernelKey, register

GATE_VARIANT = 'loom_small_verify_gate_up_bf16_bf16_out'
GATE_ROUNDED_VARIANT = 'loom_small_verify_gate_up_rounded_bf16_bf16_out'
LINEAR_VARIANT = 'loom_small_verify_linear_bf16_bf16_out'
_CONFIG = {
    'flash_next.token_count': 8,
    'flash_next.moe.hidden_size': 2048,
    'flash_next.moe.ffn_size': 512,
    'flash_next.moe.expert_count': 256,
    'flash_next.moe.top_k': 8,
}
_GATE_ROOT = {
    ('gguf_q4_k', False): 'q4_gate_0ulp_le15_q4k',
    ('gguf_q5_k', False): 'q4_gate_0ulp_le15_q5k',
    ('gguf_q5_k', True): 'q4_gate_0ulp_le15_q5k_round',
}
_DOWN_ROOT = {
    'gguf_q5_k': 'q4_down_0ulp_le15_q5k',
    'gguf_q6_k': 'q4_down_0ulp_le15_q6k',
}


class LoomVerify:
    def __init__(self, *, backend, runtime):
        self.runtime = runtime
        self.backend = backend
        source = Path(__file__).with_name('loom_src').joinpath('qwen4_experts_verify.loom').read_text()
        arch = hip_target_arch_for_backend(backend)
        with ExitStack() as stack:
            def load(root):
                path = compile_loom(source, arch=arch, root=root, config=_CONFIG)
                return stack.enter_context(LoomKernel(path, root, runtime=runtime))

            self.gates = {key: load(root) for key, root in _GATE_ROOT.items()}
            self.downs = {quant: load(root) for quant, root in _DOWN_ROOT.items()}
            self.resources = stack.pop_all()

    def close(self):
        self.resources.close()


def _run_gate(quant, rounded, x, selected, lanes, gate, up, out, rows, *, library, stream=0):
    if not 2 <= rows <= 4 or not all((x, selected, lanes, gate, up, out)):
        raise ValueError('invalid Loom verify gate rows or buffers')
    kernel = library.gates[(quant, rounded)]
    launch_census.record_launch(f'verify_gate_{quant}', kernel.root, rows, 2048, 512, 256)
    kernel.launch(
        (ct.c_void_p * 6)(x, selected, lanes, gate, up, out),
        grid=(16, rows, 8), block=(64, 1, 1), stream=stream,
    )


def _run_down(quant, mid, selected, lanes, weight, out, rows, *, library, stream=0):
    if not 2 <= rows <= 4 or not all((mid, selected, lanes, weight, out)):
        raise ValueError('invalid Loom verify down rows or buffers')
    kernel = library.downs[quant]
    launch_census.record_launch(f'verify_down_{quant}', kernel.root, rows, 512, 2048, 256)
    kernel.launch(
        (ct.c_void_p * 5)(mid, selected, lanes, weight, out),
        grid=(32, rows, 8), block=(64, 1, 1), stream=stream,
    )


def register_loom_verify_kernels(*, replace: bool = False) -> None:
    for quant, rounded, variant in (
        ('gguf_q4_k', False, GATE_VARIANT),
        ('gguf_q5_k', False, GATE_VARIANT),
        ('gguf_q5_k', True, GATE_ROUNDED_VARIANT),
    ):
        register(
            KernelKey('hip_gfx1100', 'moe_linear', quant, variant),
            partial(_run_gate, quant, rounded),
            replace=replace,
        )
    for quant in ('gguf_q5_k', 'gguf_q6_k'):
        register(
            KernelKey('hip_gfx1100', 'moe_linear', quant, LINEAR_VARIANT),
            partial(_run_down, quant),
            replace=replace,
        )


register_loom_verify_kernels()

__all__ = [
    'GATE_ROUNDED_VARIANT',
    'GATE_VARIANT',
    'LINEAR_VARIANT',
    'LoomVerify',
    'register_loom_verify_kernels',
]
