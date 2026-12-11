"""Screen three-way Hy4 FFN staging using real activations and unchanged generation."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from hipengine import LLM, SamplingParams
from hipengine.core.runtime import MemcpyKind
from hipengine.quant.gguf import GGMLQuantizationType as Q
from hipengine.runtime.hy4_runner import Hy4Session


def measure(w, i, x):
    prefix = f'blk.{i}.'
    names = tuple(prefix + n + '.weight' for n in ('ffn_routed_down', 'ffn_gate_shexp', 'ffn_up_shexp'))
    assert x.dtype == np.float32 and x.flags.c_contiguous and x.shape[-1] == 3072
    rows = x.size // x.shape[-1]
    assert rows in (1, 32)
    assert all(w._device[n][1:3] == ((1536, 3072), Q.Q8_0) for n in names)

    def current():
        return (w.linear(names[0], x), *w.dense_group(names[1:], x))

    def grouped():
        return w.dense_group(names, x)

    arms = {'current': current, 'grouped': grouped}
    memcpy = w.runtime.memcpy
    outputs, traffic = {}, {}
    for arm, stage in arms.items():
        counts, sizes = Counter(), Counter()

        def copy(dst, src, size, kind):
            direction = MemcpyKind(kind).name
            counts[direction] += 1
            sizes[direction] += size
            return memcpy(dst, src, size, kind)

        with patch.object(w.runtime, 'memcpy', copy):
            outputs[arm] = stage()
        expected = 2 if arm == 'current' else 1
        assert counts == {'HOST_TO_DEVICE': expected, 'DEVICE_TO_HOST': expected}
        assert sizes == {'HOST_TO_DEVICE': expected * x.nbytes, 'DEVICE_TO_HOST': rows * 3 * 1536 * 4}
        traffic[arm] = dict(counts=dict(counts), bytes=dict(sizes))
    samples = {arm: [] for arm in arms}
    for rep in range(10):
        for arm in arms if rep % 2 == 0 else reversed(arms):
            start = perf_counter_ns()
            actual = arms[arm]()
            samples[arm].append(perf_counter_ns() - start)
            for a, b in zip(actual, outputs['current'], strict=True):
                assert a.shape == b.shape == (*x.shape[:-1], 1536) and np.isfinite(a).all()
                np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))
    digests = {arm: sha256(b''.join(v.tobytes() for v in out)).hexdigest() for arm, out in outputs.items()}
    assert len(set(digests.values())) == 1
    return dict(width=rows, input_sha256=sha256(x.tobytes()).hexdigest(), output_sha256=digests['current'],
                traffic=traffic, samples_ns=samples, speedup=median(samples['current']) / median(samples['grouped']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('model', 'reference', 'out'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    reference = json.loads(args.reference.read_bytes())
    cases = [case for case in reference['cases'] if len(case['tokens']) == 577]
    assert len(cases) == 2
    layers, positions = {1, 21, 41}, {0, 256, 544, 577}
    rows, controls = [], {}
    original = Hy4Session._feedforward
    llm = LLM(args.model, backend='hip_gfx1151', max_sequence_length=1024)
    try:
        llm.prepare()
        for case in cases:
            seen = set()

            def feedforward(session, i, x):
                key = session.position, i
                if key[0] in positions and i in layers:
                    assert key not in seen and x.ndim == (1 if session.position == 577 else 2)
                    stats = measure(session.weights, i, x)
                    rows.append(dict(case=case['id'], position=key[0], layer=i, **stats))
                    seen.add(key)
                    print(case['id'], *key, stats['speedup'], flush=True)
                return original(session, i, x)

            with patch.object(Hy4Session, '_feedforward', feedforward):
                result, = llm.generate_detailed(case['tokens'], SamplingParams(max_tokens=2, temperature=0, ignore_eos=True))
            expected, = {tuple(row['output_ids'][:2]) for row in reference['rows'] if row['case'] == case['id']}
            assert result.generated_token_ids == expected and result.finish_details.sampler_mode == 'greedy_fast'
            assert seen == {(p, i) for p in positions for i in layers}
            controls[case['id']] = expected
    finally:
        llm.close()
    args.out.write_text(json.dumps(dict(rows=rows, controls=controls), indent=2) + '\n')


if __name__ == '__main__':
    main()
