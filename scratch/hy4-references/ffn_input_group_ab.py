"""Measure shared staging for three independent Hy4 feed-forward projections."""
from collections import Counter
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from hipengine.kernels.cpu_reference.hy4 import rms, select_experts, sigmoid
from hipengine.quant.gguf import GGMLQuantizationType as Q
from hipengine.runtime.hy4_runner import Hy4Session
from hipengine.runtime.hy4_weights import Hy4Weights
from scripts import hy4_ar_bench as bench

ENGINE = 'hy4-ffn-input-group-ab'
PRODUCTION_ENGINE = 'hy4-ffn-input-production-ab'
DECODE_ENGINE = 'hy4-ffn-input-decode-ab'
DECODE_PRODUCTION_ENGINE = 'hy4-ffn-input-decode-production-ab'
ARMS = ('current', 'grouped')


def diagnostic_ffn(session, layer, x, *, grouped):
    c, w = session.cfg, session.weights
    p = f'blk.{layer}.'
    logits = w.linear(p + 'ffn_gate_inp.weight', x)
    bias = w.optional_host(p + 'exp_probs_b.bias', 0)
    if x.ndim == 1:
        ids, weights = select_experts(logits, bias, c.top_k, c.expert_scale)
    else:
        ids, weights = map(np.stack, zip(*(select_experts(row, bias, c.top_k, c.expert_scale) for row in logits)))
    shared_names = (p + 'ffn_gate_shexp.weight', p + 'ffn_up_shexp.weight')
    if grouped:
        z, shared_gate, shared_up = w.dense_group((p + 'ffn_routed_down.weight', *shared_names), x)
    else:
        z = w.linear(p + 'ffn_routed_down.weight', x)
    limit = c.clamps[layer]
    gate, up = w.selected_pair(p + 'ffn_gate_exps.weight', p + 'ffn_up_exps.weight', z, ids)
    gate = np.minimum(gate, limit)
    up = np.clip(up, -limit, limit)
    routed = w.routed_tail(p + 'ffn_down_exps.weight', p + 'ffn_routed_up.weight',
                           gate * sigmoid(gate) * up, ids, weights)
    if not grouped:
        shared_gate, shared_up = w.dense_group(shared_names, x)
    shared = w.linear(p + 'ffn_down_shexp.weight', shared_gate * sigmoid(shared_gate) * shared_up)
    return rms(routed + shared, c.eps, w.host(p + 'post_ffw_norm.weight'))


def main():
    native, original = bench.native, Hy4Session._feedforward

    @contextmanager
    def native_ab(args):
        production = args.engine in (PRODUCTION_ENGINE, DECODE_PRODUCTION_ENGINE)
        decode_only = args.engine in (DECODE_ENGINE, DECODE_PRODUCTION_ENGINE)
        native_args = SimpleNamespace(**{**vars(args), 'engine': 'hipengine'})
        with native(native_args) as generate:
            def call(tokens, outputs, arm):
                assert arm in ARMS
                paths, groups, geometry = Counter(), Counter(), set()
                projections, digest = 0, sha256()
                prefill_digest = None
                logits = Hy4Session._logits
                grouped = arm == ARMS[1]
                in_decode = False
                init = Hy4Session.__init__

                def make_session(s, cfg, weights, engram, capacity, *, prompt_length):
                    assert prompt_length == len(tokens)
                    init(s, cfg, weights, engram, capacity,
                         prompt_length=prompt_length if grouped else capacity)

                def observe(session, x):
                    nonlocal projections, prefill_digest
                    out = logits(session, x)
                    assert np.isfinite(out).all()
                    digest.update(memoryview(out).cast('B'))
                    if projections == 0:
                        prefill_digest = digest.hexdigest()
                    projections += 1
                    return out

                def feedforward(session, layer, x):
                    nonlocal in_decode
                    in_decode = session.position >= len(tokens)
                    if layer < session.cfg.dense_layers:
                        return original(session, layer, x)
                    w = session.weights
                    rows = 1 if x.ndim == 1 else len(x)
                    if layer not in geometry:
                        p = f'blk.{layer}.'
                        mats = [w._device[p + name] for name in (
                            'ffn_routed_down.weight', 'ffn_gate_shexp.weight', 'ffn_up_shexp.weight')]
                        assert all(qtype == Q.Q8_0 and shape == (1536, 3072) for _, shape, qtype, _ in mats)
                        assert w.prefill_rows * 3072 <= w._max_input
                        assert w.prefill_rows * 3 * 1536 <= w._max_output
                        geometry.add(layer)
                    paths[rows] += 1
                    if args.engine == DECODE_PRODUCTION_ENGINE:
                        return original(session, layer, x)
                    if decode_only:
                        if not in_decode or grouped == production:
                            return original(session, layer, x)
                        assert x.ndim == 1
                    elif grouped == production:
                        return original(session, layer, x)
                    return diagnostic_ffn(session, layer, x, grouped=grouped)

                def group(w, names, x):
                    if names[0].endswith('.ffn_routed_down.weight'):
                        assert len(names) == 3 and names[1].endswith('.ffn_gate_shexp.weight')
                        assert names[2].endswith('.ffn_up_shexp.weight')
                        assert not decode_only or (in_decode and x.ndim == 1)
                        groups[1 if x.ndim == 1 else len(x)] += 1
                    return dense_group(w, names, x)

                dense_group = Hy4Weights.dense_group
                with ExitStack() as stack:
                    if args.engine == DECODE_PRODUCTION_ENGINE:
                        stack.enter_context(patch.object(Hy4Session, '__init__', make_session))
                    stack.enter_context(patch.object(Hy4Session, '_feedforward', feedforward))
                    stack.enter_context(patch.object(Hy4Session, '_logits', observe))
                    stack.enter_context(patch.object(Hy4Weights, 'dense_group', group))
                    row = generate(tokens, outputs, arm)
                width = row['prefill_rows']
                full, tail = divmod(len(tokens), width)
                expected = Counter({width: 41 * full, 1: 41 * (outputs - 1)})
                if tail:
                    expected[tail] += 41
                assert len(geometry) == 41 and width == 32
                assert paths == +expected and projections == outputs
                expected_groups = {1: 41 * (outputs - 1)} if decode_only else paths
                assert groups == (expected_groups if grouped else {})
                return dict(row, ffn_by_width=dict(paths), grouped_by_width=dict(groups),
                            production_arm=ARMS[int(production)], logits_sha256=digest.hexdigest(),
                            prefill_logits_sha256=prefill_digest)

            yield call

    engines = dict.fromkeys((ENGINE, PRODUCTION_ENGINE, DECODE_ENGINE, DECODE_PRODUCTION_ENGINE), ARMS)
    with patch.dict(bench.AB_ARMS, engines), patch.object(bench, 'native', native_ab):
        bench.main()


if __name__ == '__main__':
    main()
