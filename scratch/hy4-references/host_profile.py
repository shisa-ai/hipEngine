"""Attribute non-overlapping CPU operator time in a public Hy4 request."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from functools import wraps
import json
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from hipengine import LLM, SamplingParams
from hipengine.core.hip import HipRuntime
from hipengine.core.runtime import MemcpyKind
from hipengine.runtime import hy4_runner as runner
from hipengine.runtime.hy4_weights import Hy4Weights
from hipengine.loading.hy4_engram import EngramRowReader


def mla_timed(query, keys, latent, sinks, scale, samples):
    """Mirror the reference expression order while timing its host stages."""
    start = perf_counter_ns()
    scores = (query @ keys.T) * scale
    score_end = perf_counter_ns()
    maximum = np.maximum(scores.max(axis=1), sinks)
    p = np.exp(scores - maximum[:, None])
    probability_end = perf_counter_ns()
    value = p @ latent
    value_end = perf_counter_ns()
    result = value / (p.sum(axis=1) + np.exp(sinks - maximum))[:, None]
    end = perf_counter_ns()
    for stage, elapsed in (
        ('scores_and_scale', score_end - start),
        ('probabilities', probability_end - score_end),
        ('value_projection', value_end - probability_end),
        ('normalization', end - value_end),
    ):
        count = samples[stage]
        count[0] += 1
        count[1] += elapsed
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('fixture', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--copies', action='store_true', help='include blocking copy counts and bytes by caller')
    parser.add_argument('--mla-stages', action='store_true', help='split host attention time by operation')
    args = parser.parse_args()
    fixture = json.loads(args.fixture.read_text())
    case, = (c for c in fixture['cases'] if c['id'] == 'general_en_plan-p512')
    tokens = case['tokens']
    expected, = {tuple(r['output_ids'][:9]) for run in fixture['runs']
                 for r in run['rows'] if r['case'] == case['id']}
    phases = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    mla_stages = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    original_attend = runner.mla_attend

    def observe_attend(query, keys, latent, sinks, scale):
        if phase is None:
            return original_attend(query, keys, latent, sinks, scale)
        return mla_timed(query, keys, latent, sinks, scale, mla_stages[phase])

    wall = {}
    phase, start = None, 0
    transfers = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0, 0])))
    active_role = None
    weights = None
    memcpy = HipRuntime.memcpy

    def observe_copy(rt, dst, src, nbytes, kind):
        result = memcpy(rt, dst, src, nbytes, kind)
        if phase is not None and rt is weights.runtime:
            direction = MemcpyKind(kind)
            if direction == MemcpyKind.HOST_TO_DEVICE:
                payload = ('indices' if dst == weights._indices else
                           'route_weights' if dst == weights._route_weights else
                           'attn_factor' if dst == getattr(weights, '_attn_factor', None) else 'activation')
                assert payload != 'activation' or dst == weights._input
            elif direction == MemcpyKind.DEVICE_TO_HOST:
                payload = 'result'
                assert src == weights._output
            else:
                raise AssertionError(f'Unexpected Hy4 copy direction: {direction}')
            assert active_role is not None and nbytes > 0
            entry = transfers[phase][active_role][payload]
            entry[0] += 1
            entry[1] += nbytes
        return result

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
        def timed(*operands, **kwargs):
            nonlocal wrapper_depth, active_role
            if wrapper_depth:
                return original(*operands, **kwargs)
            name = (role(*operands) if role else method) if phase is not None else None
            if args.copies:
                active_role = name
            before = perf_counter_ns()
            wrapper_depth += 1
            try:
                value = original(*operands, **kwargs)
            finally:
                wrapper_depth -= 1
                active_role = None
            dt = perf_counter_ns() - before
            if name is not None:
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
            if args.copies:
                weights = llm._get_text_generator().weights
                patches.enter_context(patch.object(HipRuntime, 'memcpy', observe_copy))
            patches.enter_context(patch.object(runner.Hy4Session, 'step', phase_step))
            patches.enter_context(wrap(Hy4Weights, 'linear', linear_role))
            patches.enter_context(wrap(Hy4Weights, 'dense_group', lambda _w, names, _x:
                                       'gpu/group/' + names[0].split('.', 2)[-1]))
            patches.enter_context(wrap(Hy4Weights, 'project_heads', linear_role))
            if hasattr(Hy4Weights, 'prefill_attention_output'):
                patches.enter_context(wrap(Hy4Weights, 'prefill_attention_output', lambda *_: 'gpu/attn_value_to_output'))
            patches.enter_context(wrap(Hy4Weights, 'selected_pair', lambda *_: 'gpu/expert_gate_up'))
            patches.enter_context(wrap(Hy4Weights, 'routed_tail', lambda *_: 'gpu/expert_tail'))
            patches.enter_context(wrap(Hy4Weights, 'decode_routed_experts', lambda *_: 'expert_decode_chain'))
            patches.enter_context(wrap(runner.Hy4Session, '_prefill_expert_activation', lambda *_: 'expert_activation'))
            patches.enter_context(wrap(Hy4Weights, 'embedding'))
            patches.enter_context(wrap(EngramRowReader, 'read_rows'))
            if args.mla_stages:
                patches.enter_context(patch.object(runner, 'mla_attend', observe_attend))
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
    if args.mla_stages:
        assert mla_stages.keys() == phases.keys()
        for p, stages in mla_stages.items():
            count, total = phases[p]['mla_attend']
            assert all(n == count and ns > 0 for n, ns in stages.values())
            residual = total - sum(ns for _, ns in stages.values())
            assert residual >= 0
            report[p]['mla_stages'] = {stage: dict(calls=n, ns=ns) for stage, (n, ns) in stages.items()}
            report[p]['mla_unattributed_ns'] = residual
    if args.copies:
        assert transfers.keys() == phases.keys()
        for phase_name, roles in transfers.items():
            assert roles.keys() <= report[phase_name]['ops'].keys()
            report[phase_name]['copies'] = {
                role: {payload: dict(calls=count, bytes=size) for payload, (count, size) in stats.items()}
                for role, stats in roles.items()
            }
    args.output.write_text(json.dumps(dict(case=case['id'], ids=expected, phases=report), indent=2) + '\n')


if __name__ == '__main__':
    main()
