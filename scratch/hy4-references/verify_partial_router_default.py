"""Check default Hy4 prompt routing for full, partial, and singleton chunks."""
import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from hipengine import LLM, SamplingParams
from hipengine.runtime import hy4_runner as runner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('model', 'reference', 'output'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    reference = json.loads(args.reference.read_bytes())
    assert args.model.resolve() == Path(reference['model_shards'][0]['path']).resolve()
    case = next(c for c in reference['cases'] if c['id'] == 'general_ja_plan-p321')
    partition, scalar = np.argpartition, runner.select_experts
    original_logits = runner.Hy4Session._logits
    results = []
    with closing(LLM(args.model, backend='hip_gfx1151', max_sequence_length=1024, max_active_requests=1)) as llm:
        llm.prepare()
        for length in (65, 71):
            tokens = case['tokens'][:length]
            outputs = []
            for arm in ('scalar', 'default'):
                widths, singleton = Counter(), Counter()
                digest = sha256()

                def logits(session, x):
                    result = original_logits(session, x)
                    assert np.isfinite(result).all()
                    digest.update(memoryview(result).cast('B'))
                    return result

                def observe_partition(scores, kth, *, axis):
                    assert scores.shape[1] == 512 and kth == 16 and axis == 1
                    widths[scores.shape[0]] += 1
                    return partition(scores, kth, axis=axis)

                def observe_scalar(*operands):
                    singleton['calls'] += 1
                    return scalar(*operands)

                with (patch.object(runner.Hy4Session, '_logits', logits),
                      patch.object(np, 'argpartition', observe_partition),
                      patch.object(runner, 'select_experts', observe_scalar)):
                    params = SamplingParams(max_tokens=3, temperature=0, ignore_eos=True)
                    if arm == 'scalar':
                        with patch.object(runner, '_select_experts_chunk', runner._select_experts_chunk_scalar):
                            out, = llm.generate_detailed(tokens, params)
                    else:
                        out, = llm.generate_detailed(tokens, params)
                assert out.prompt_tokens == length and out.finish_details.sampler_mode == 'greedy_fast'
                assert len(out.generated_token_ids) == 3
                if arm == 'default':
                    expected = {32: 82, **({7: 41} if length == 71 else {})}
                    assert widths == expected and singleton['calls'] == 41 * (2 + (length == 65))
                else:
                    assert not widths and singleton['calls'] == 41 * (length + 2)
                row = dict(arm=arm, prompt_tokens=length, partition_widths=dict(widths),
                           scalar_calls=singleton['calls'], logits_sha256=digest.hexdigest(),
                           output_ids=out.generated_token_ids)
                outputs.append(row)
            for field in ('logits_sha256', 'output_ids'):
                assert outputs[0][field] == outputs[1][field]
            results.extend(outputs)
    with args.output.open('x') as f:
        json.dump(results, f, indent=2, allow_nan=False)
    print('Default dispatch and scalar parity verified for 65- and 71-token inputs.', flush=True)


if __name__ == '__main__':
    main()
