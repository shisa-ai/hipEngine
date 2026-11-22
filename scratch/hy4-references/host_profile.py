"""Attribute non-overlapping CPU operator time in a public Hy4 request."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from functools import wraps
import json
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

from hipengine import LLM, SamplingParams
from hipengine.runtime import hy4_runner as runner
from hipengine.runtime.hy4_weights import Hy4Weights
from hipengine.loading.hy4_engram import EngramRowReader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('fixture', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    fixture = json.loads(args.fixture.read_text())
    case, = (c for c in fixture['cases'] if c['id'] == 'general_en_plan-p512')
    tokens = case['tokens']
    expected, = {tuple(r['output_ids'][:9]) for run in fixture['runs']
                 for r in run['rows'] if r['case'] == case['id']}
    phases = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    wall = {}
    phase, start = None, 0

    def switch(label):
        nonlocal phase, start
        now = perf_counter_ns()
        if phase is not None:
            wall[phase] = now - start
        phase, start = label, now

    step = runner.Hy4Session.step

    def phase_step(self, token, *, logits=True):
        if phase == 'prefill' and self.position == len(tokens):
            switch('decode')
        return step(self, token, logits=logits)

    wrapper_depth = 0

    def wrap(owner, method, role=None):
        original = getattr(owner, method)

        @wraps(original)
        def timed(*args, **kwargs):
            nonlocal wrapper_depth
            if wrapper_depth:
                return original(*args, **kwargs)
            before = perf_counter_ns()
            wrapper_depth += 1
            try:
                value = original(*args, **kwargs)
            finally:
                wrapper_depth -= 1
            dt = perf_counter_ns() - before
            if phase is not None:
                name = role(*args) if role else method
                row = phases[phase][name]
                row[0] += 1
                row[1] += dt
            return value

        return patch.object(owner, method, timed)

    def linear_role(self, name, *_):
        suffix = name.split('.', 2)[-1] if name.startswith('blk.') else name
        return ('gpu/' if name in self._device else 'cpu/') + suffix

    llm = LLM(args.model, backend='hip_gfx1151', max_sequence_length=1024, max_active_requests=1)
    try:
        llm.prepare()
        llm.generate_detailed(tokens[:32], SamplingParams(max_tokens=2, temperature=0, ignore_eos=True))
        with ExitStack() as patches:
            patches.enter_context(patch.object(runner.Hy4Session, 'step', phase_step))
            patches.enter_context(wrap(Hy4Weights, 'linear', linear_role))
            patches.enter_context(wrap(Hy4Weights, 'dense_group', lambda _w, names, _x:
                                       'gpu/group/' + names[0].split('.', 2)[-1]))
            patches.enter_context(wrap(Hy4Weights, 'project_heads', linear_role))
            patches.enter_context(wrap(Hy4Weights, 'selected_pair', lambda *_: 'gpu/expert_gate_up'))
            patches.enter_context(wrap(Hy4Weights, 'routed_tail', lambda *_: 'gpu/expert_tail'))
            patches.enter_context(wrap(Hy4Weights, 'decode_routed_experts', lambda *_: 'expert_decode_chain'))
            patches.enter_context(wrap(runner.Hy4Session, '_prefill_expert_activation', lambda *_: 'expert_activation'))
            patches.enter_context(wrap(Hy4Weights, 'embedding'))
            patches.enter_context(wrap(EngramRowReader, 'read_rows'))
            for operator in ('mla_attend', 'select_experts', 'rms', 'rope', 'pool_key',
                             'selected_positions', 'sigmoid', 'engram_delta'):
                patches.enter_context(wrap(runner, operator))
            if hasattr(runner, '_select_experts_chunk'):
                patches.enter_context(wrap(runner, '_select_experts_chunk', lambda *_: 'select_experts_chunk'))
            switch('prefill')
            result, = llm.generate_detailed(tokens, SamplingParams(max_tokens=9, temperature=0, seed=12345, ignore_eos=True))
            switch(None)
    finally:
        llm.close()
    assert result.prompt_tokens == len(tokens) and result.finish_details.sampler_mode == 'greedy_fast'
    assert result.generated_token_ids == expected
    assert phases.keys() == wall.keys() == {'decode', 'prefill'}
    report = {}
    for p, ops in phases.items():
        residual = wall[p] - sum(ns for _, ns in ops.values())
        assert residual >= 0
        report[p] = dict(wall_ns=wall[p], unsampled_ns=residual,
                         ops={k: dict(calls=count, ns=ns) for k, (count, ns) in ops.items()})
    args.output.write_text(json.dumps(dict(case=case['id'], ids=expected, phases=report), indent=2) + '\n')


if __name__ == '__main__':
    main()
