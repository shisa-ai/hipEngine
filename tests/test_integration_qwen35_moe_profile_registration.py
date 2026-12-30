"""Profile resolution must work before the runtime imports the Q8 kernels."""

import subprocess
import sys


def test_moe_profiles_resolve_in_a_fresh_interpreter():
    # The pytest registry fixture imports all kernel modules before tests run.
    subprocess.run([sys.executable, "-c", """
from hipengine.execution_profiles import resolve_runtime_profile
from hipengine.generation.qwen35_moe_gfx1151_profiles import register_qwen36_gguf_gfx1151_profiles

register_qwen36_gguf_gfx1151_profiles()
for profile in ('strict', 'production'):
    plan = resolve_runtime_profile(model='qwen3_5_moe_gguf', backend='hip_gfx1151',
                                   quant='gguf_q4_k_m', profile=profile)
    assert not plan.fell_back_to_strict
"""], check=True)
