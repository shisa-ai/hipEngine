"""Attribute Hy4 native-vs-NumPy prefill latency without overlapping timers."""
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from functools import wraps
from time import perf_counter_ns
from unittest.mock import patch

import native_activation_ab as ab
from hipengine.loading.hy4_engram import EngramRowReader
from hipengine.runtime import hy4_runner as runner
from hipengine.runtime.hy4_weights import Hy4Weights


@contextmanager
def attributed_native(args):
    with original_native(args) as generate:
        def call(tokens, outputs, arm):
            ops = defaultdict(lambda: [0, 0])
            active, nested = True, False
            step = runner.Hy4Session.step

            def phase_step(s, token, *, logits=True):
                nonlocal active
                if s.position == len(tokens):
                    active = False
                return step(s, token, logits=logits)

            def timed(owner, method, label=None):
                fn = getattr(owner, method)

                @wraps(fn)
                def record(*a, **kw):
                    nonlocal nested
                    if not active or nested:
                        return fn(*a, **kw)
                    start = perf_counter_ns()
                    nested = True
                    try:
                        value = fn(*a, **kw)
                    finally:
                        nested = False
                    ns = perf_counter_ns() - start
                    key = label(*a) if callable(label) else label or method
                    row = ops[key]
                    row[0] += 1
                    row[1] += ns
                    return value

                return patch.object(owner, method, record)

            def weight_role(w, name, *_):
                domain = 'gpu' if name in w._device else 'cpu'
                return domain + '/' + (name.split('.', 2)[-1] if name.startswith('blk.') else name)

            with ExitStack() as stack:
                stack.enter_context(patch.object(runner.Hy4Session, 'step', phase_step))
                for owner, method, label in (
                    (Hy4Weights, 'linear', weight_role),
                    (Hy4Weights, 'dense_group', lambda w, names, x: 'group/' + weight_role(w, names[0], x)),
                    (Hy4Weights, 'project_heads', weight_role),
                    (Hy4Weights, 'selected_pair', 'gpu/expert_gate_up'),
                    (Hy4Weights, 'routed_tail', 'gpu/expert_tail'),
                    (Hy4Weights, 'embedding', None),
                    (EngramRowReader, 'read_rows', 'engram_read'),
                    (runner.Hy4Session, '_prefill_expert_activation', 'expert_activation'),
                    *((runner, name, None) for name in (
                        'mla_attend', 'select_experts', 'rms', 'rope', 'pool_key',
                        'selected_positions', 'sigmoid', 'engram_delta')),
                ):
                    stack.enter_context(timed(owner, method, label))
                row = generate(tokens, outputs, arm)
            assert not active and not nested
            # This wrapper runs inside the A/B driver, so it observes the
            # installed activation method and only sees the base request row.
            assert ops['expert_activation'][0] > 0
            total = round(row['prefill_s'] * 1e9)
            other = total - sum(ns for _, ns in ops.values())
            assert other > 0
            return dict(row, prefill_attribution=dict(total_ns=total, unattributed_ns=other,
                        ops={key: dict(calls=n, ns=ns) for key, (n, ns) in sorted(ops.items())}))

        yield call


original_native = ab.bench.native

if __name__ == '__main__':
    with patch.object(ab.bench, 'native', attributed_native):
        ab.main()
