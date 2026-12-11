"""Separate Hy4 prefill attention wall and calling-thread CPU time."""
import ctypes as ct
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter_ns, thread_time_ns
from unittest.mock import patch

import native_activation_profile as profile
from hipengine.runtime import hy4_runner as runner

ab = profile.ab
base_native = profile.original_native


def read_int(path):
    try:
        return int(path.read_text())
    except (OSError, ValueError):
        return None


@contextmanager
def clock_native(args):
    get_cpu = ct.CDLL(None).sched_getcpu
    get_cpu.argtypes = []
    get_cpu.restype = ct.c_int
    device = ab.bench.select_card().sysfs_path
    gpu_clock, = device.glob('hwmon/hwmon*/freq1_input')
    cpu_root = Path('/sys/devices/system/cpu')

    with base_native(args) as generate:
        def call(tokens, outputs, arm):
            step = runner.Hy4Session.step
            chunk = runner.Hy4Session.prefill_chunk
            attend = runner.mla_attend
            active = True
            wall = cpu = calls = 0
            samples = []

            def phase_step(s, token, *, logits=True):
                nonlocal active
                if s.position == len(tokens):
                    active = False
                return step(s, token, logits=logits)

            def query(*operands):
                nonlocal wall, cpu, calls
                if not active:
                    return attend(*operands)
                w0, c0 = perf_counter_ns(), thread_time_ns()
                result = attend(*operands)
                c1, w1 = thread_time_ns(), perf_counter_ns()
                wall += w1 - w0
                cpu += c1 - c0
                calls += 1
                return result

            def sampled_chunk(s, ids, **kw):
                result = chunk(s, ids, **kw)
                if len(ids) > 1:
                    cpu_before = get_cpu()
                    assert cpu_before >= 0
                    freq = cpu_root / f'cpu{cpu_before}' / 'cpufreq'
                    avg = read_int(freq / 'cpuinfo_avg_freq')
                    current = read_int(freq / 'scaling_cur_freq')
                    cpu_after = get_cpu()
                    assert cpu_after >= 0
                    samples.append(dict(position=s.position, cpu_before=cpu_before, cpu_after=cpu_after,
                                        cpu_avg_khz=avg, cpu_scaling_khz=current,
                                        gpu_hz=read_int(gpu_clock)))
                return result

            with patch.object(runner, 'mla_attend', query), \
                 patch.object(runner.Hy4Session, 'prefill_chunk', sampled_chunk), \
                 patch.object(runner.Hy4Session, 'step', phase_step):
                row = generate(tokens, outputs, arm)
            assert not active and calls == len(tokens) * 42 and wall >= cpu > 0
            return dict(row, attention_clock=dict(calls=calls, wall_ns=wall, thread_cpu_ns=cpu,
                                                 gpu_clock_path=str(gpu_clock), samples=samples))
        yield call


if __name__ == '__main__':
    with patch.object(profile, 'original_native', clock_native), \
         patch.object(ab.bench, 'native', profile.attributed_native):
        ab.main()
