"""Phase and linear-role attribution of one public Hy4 request; not a rate benchmark."""
import argparse
from collections import defaultdict
import ctypes
import json
from pathlib import Path
import time

from hipengine import LLM, SamplingParams
from hipengine.quant.gguf import GGMLQuantizationType as Q
from hipengine.runtime.hy4_runner import Hy4Session
from hipengine.runtime.hy4_weights import Hy4Weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('fixture', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--case', default='general_en_plan-p512')
    parser.add_argument('--transitions', type=int, default=8)
    parser.add_argument('--dense-markers', action='store_true', help='mark each Q8_0 prefill dense launch')
    args = parser.parse_args()
    fixture = json.loads(args.fixture.read_text())
    case, = [c for c in fixture['cases'] if c['id'] == args.case]
    tokens = case['tokens']
    expected, = {tuple(r['output_ids'][:args.transitions + 1]) for run in fixture['runs']
                 for r in run['rows'] if r['case'] == case['id']}
    lib = ctypes.CDLL('librocprofiler-sdk-roctx.so.1')
    lib.roctxRangePushA.argtypes = [ctypes.c_char_p]
    lib.roctxRangePushA.restype = ctypes.c_int
    lib.roctxRangePop.argtypes = []
    lib.roctxRangePop.restype = ctypes.c_int
    phase = None
    begin = 0
    walls = {}
    roles = defaultdict(lambda: defaultdict(lambda: dict(calls=0, wall_ns=0, selected_rows=0)))

    def switch(next_phase):
        nonlocal phase, begin
        if phase is not None:
            walls[phase] = time.perf_counter_ns() - begin
            assert lib.roctxRangePop() == 0
        phase = next_phase
        if phase is not None:
            assert lib.roctxRangePushA(phase.encode()) == 0
            begin = time.perf_counter_ns()

    original_step, original_linear = Hy4Session.step, Hy4Weights.linear
    original_heads = Hy4Weights.project_heads
    original_dense = Hy4Weights._dense_launch
    dense_names = {}

    def dense(self, qtype, rows, k, n):
        launch = original_dense(self, qtype, rows, k, n)
        if phase != 'prefill' or qtype != Q.Q8_0 or rows <= 1:
            return launch

        def marked(x, weight, out, *shape, **kwargs):
            name, geometry = dense_names[weight]
            assert geometry == (n, k) and shape == (rows, k, n)
            role = name.split('.', 2)[-1] if name.startswith('blk.') else name
            label = f'hy4:dense:{role}:{rows}:{k}:{n}'.encode()
            assert lib.roctxRangePushA(label) >= 0
            try:
                return launch(x, weight, out, *shape, **kwargs)
            finally:
                assert lib.roctxRangePop() >= 0

        return marked

    def step(self, token, *, logits=True):
        if phase == 'prefill' and self.position == len(tokens):
            switch('decode')
        return original_step(self, token, logits=logits)

    def record(name, elapsed, selected_rows):
        if phase is not None:
            role = name.split('.', 2)[-1] if name.startswith('blk.') else name
            stats = roles[phase][role]
            stats['calls'] += 1
            stats['wall_ns'] += elapsed
            stats['selected_rows'] += selected_rows

    def linear(self, name, x, indices=None):
        start = time.perf_counter_ns()
        result = original_linear(self, name, x, indices)
        record(name, time.perf_counter_ns() - start, indices.size if indices is not None else 0)
        return result

    def heads(self, name, x):
        start = time.perf_counter_ns()
        result = original_heads(self, name, x)
        # This p512 default uses the paired head kernel for every prompt chunk.
        record(name, time.perf_counter_ns() - start, x.shape[0] * x.shape[1])
        return result

    llm = LLM(args.model, backend='hip_gfx1151', max_sequence_length=1024, max_active_requests=1)
    try:
        llm.prepare()
        # Warm a full chunk and singleton decode outside the measured ranges.
        llm.generate_detailed(tokens[:32], SamplingParams(max_tokens=2, temperature=0, ignore_eos=True))
        Hy4Session.step, Hy4Weights.linear, Hy4Weights.project_heads = step, linear, heads
        if args.dense_markers:
            weights = llm._get_text_generator().weights
            devices = [(ptr, (name, shape)) for name, (ptr, shape, qtype, _) in weights._device.items()
                       if qtype == Q.Q8_0 and len(shape) == 2]
            dense_names = dict(devices)
            assert dense_names and len(dense_names) == len(devices)
            Hy4Weights._dense_launch = dense
        switch('prefill')
        result, = llm.generate_detailed(tokens, SamplingParams(
            max_tokens=args.transitions + 1, temperature=0, seed=12345, ignore_eos=True,
        ))
    finally:
        switch(None)
        Hy4Session.step, Hy4Weights.linear, Hy4Weights.project_heads = original_step, original_linear, original_heads
        Hy4Weights._dense_launch = original_dense
        llm.close()
    assert walls.keys() == roles.keys() == {'prefill', 'decode'}
    assert result.prompt_tokens == len(tokens) and result.finish_details.sampler_mode == 'greedy_fast'
    assert tuple(result.generated_token_ids) == expected
    args.output.write_text(json.dumps(dict(case=case['id'], prompt_tokens=len(tokens),
                                           decode_transitions=args.transitions, output_ids=expected,
                                           wall_ns=walls, linear_roles=roles), indent=2) + '\n')


if __name__ == '__main__':
    main()
