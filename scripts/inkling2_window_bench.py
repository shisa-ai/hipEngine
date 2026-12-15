"""Score ordinary Inkling continuations in causal windows, not speculative transactions.

Run from the repository root with python -m scripts.inkling2_window_bench MODEL DRAFT.
Only full windows enter the timings. Check prompt, windows and tail against public
ordinary generation, without charging validation or proposal time to the target.
"""

import argparse
import json
import statistics
import time
from contextlib import closing
from pathlib import Path

import numpy as np

from hipengine import LLM, SamplingParams
from scripts.inkling2_gguf_task_check import _PREFIX, _SUFFIX, _digest


def measure_prompt(model, taps, prompt, ids, width):
    def check(position, scores):
        if scores.ndim != 1 or not np.isfinite(scores).all() or int(scores.argmax()) != ids[position]:
            raise ValueError(f'invalid scores or wrong target at position {position}')

    times = []
    with closing(model.session(512)) as session:
        check(0, model.prefill_with_taps(session, prompt, taps, {}, logits=True))
        stop = (len(ids) - 1) // width * width
        for i in range(0, stop, width):
            captured = {}
            start = time.perf_counter()
            model.prefill_with_taps(session, ids[i:i + width], taps, captured, logits=False)
            middle = time.perf_counter()
            if captured.keys() != taps:
                raise ValueError('missing or unexpected target features')
            hidden = captured[len(model.plan.visits)]
            scores = model.cap_logits(model.projection.project_decode_head(hidden))
            selected = scores.argmax(axis=-1)
            end = time.perf_counter()
            if scores.ndim != 2 or scores.shape[0] != width or not np.isfinite(scores).all():
                raise ValueError('invalid window logits')
            for j, token in enumerate(selected, i + 1):
                if token != ids[j]:
                    raise ValueError(f'wrong target at position {j}')
            times.append((1000 * (end - start), 1000 * (end - middle)))
        for i in range(stop, len(ids) - 1):
            check(i + 1, model.decode_with_taps(session, ids[i], taps, {}))
    return times


def references(model, backend):
    cases = {}
    root = Path(__file__).resolve().parents[1] / 'benchmarks/prompts'
    for source in ('mtpbench-code-general-ja', 'laguna-target-ar-code-general-ja-heldout'):
        for line in (root / f'{source}.jsonl').read_text().splitlines():
            row = json.loads(line)
            cases.setdefault(row['id'], row['messages'][0]['content'])
    params = SamplingParams(temperature=0, ignore_eos=True, max_tokens=24)
    with closing(LLM(model=model, backend=backend, max_sequence_length=512, prefix_cache='off',
                     execution_profile='production', speculative_mtp_serving='off')) as llm:
        if llm.resolved_execution_profile != 'production':
            raise RuntimeError('ordinary control requires production')
        result = {}
        for name, text in cases.items():
            prompt = llm.tokenize(_PREFIX + text + _SUFFIX)
            output, = llm.generate_detailed(prompt, params)
            if len(output.generated_token_ids) != params.max_tokens:
                raise ValueError(f'incomplete ordinary control for {name}')
            result[name] = (prompt, output.generated_token_ids)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model')
    parser.add_argument('draft')
    parser.add_argument('--backend', default='hip_gfx1100')
    parser.add_argument('--widths', type=int, nargs='+', choices=range(2, 9), default=[2, 3, 4, 5, 6, 7, 8])
    parser.add_argument('--reps', type=int, default=3)
    args = parser.parse_args()
    if args.reps < 1:
        parser.error('reps must be positive')
    cases = references(args.model, args.backend)
    print(json.dumps(dict(vars(args), oracle=_digest(cases), prompts=len(cases))), flush=True)
    with closing(LLM(model=args.model, backend=args.backend, max_sequence_length=512, prefix_cache='off',
                     execution_profile='production', speculative_provider='dspark', draft_model=args.draft,
                     speculative_candidate_budget=1)) as llm:
        draft = llm._get_text_generator()._draft_provider._draft
        if llm.resolved_execution_profile != 'production' or not draft.target.resident_block:
            raise RuntimeError('requires resident production target')
        taps = frozenset(draft.taps)
        for width in args.widths:
            measure_prompt(draft.target, taps, *next(iter(cases.values())), width)
            means = []
            for rep in range(args.reps):
                times = []
                for name, (prompt, ids) in cases.items():
                    try:
                        times.extend(measure_prompt(draft.target, taps, prompt, ids, width))
                    except ValueError as exc:
                        raise ValueError(f'{name}, width {width}: {exc}') from exc
                total, head = map(statistics.mean, zip(*times))
                means.append(total)
                print(json.dumps(dict(width=width, rep=rep, windows=len(times), total_ms=total, head_ms=head)), flush=True)
            print(json.dumps(dict(width=width, median_ms=statistics.median(means))), flush=True)


if __name__ == '__main__':
    main()
