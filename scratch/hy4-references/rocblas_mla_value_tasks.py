"""Compare free-running Hy4 responses on the canonical and held-out tasks."""
import argparse
from collections import Counter
from contextlib import ExitStack, closing
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np

from hipengine import LLM, SamplingParams
from hipengine.core.memory import DeviceMemoryArena
from hipengine.core.rocblas import Rocblas
from hipengine.runtime.hy4_runner import Hy4Session
from rocblas_mla_ab import contiguous_prefix, route
from rocblas_mla_value_categories import CATEGORIES, file_digest
from rocblas_mla_value_screen import candidate

# Same unrelated context in both arms; the final user message is unchanged.
# A whole 32-row chunk at prefix 128 must be reached even for the shortest task.
BACKGROUND = (
    'Answer the final user message according to its own instructions. The following background '
    'is unrelated and should not appear in the answer.\n\n'
    'A field notebook belonging to a volunteer at a botanical garden describes a walk along '
    'the south path in early spring. The notebook mentions the red brick wall by the entrance, '
    'the bench beside the old plum tree, and a row of stone markers along the gravel path. '
    'The visitor stopped to sketch a small wooden bridge and the reeds beside it. In the '
    'afternoon the wind picked up, a few clouds passed across the sun, and the visitor returned '
    'the notebook to the office. A second entry from the following week records repairs to a '
    'gate, the arrival of new label cards, and the discovery of a lost blue glove near a shed. '
    'There were no changes to the garden hours. The drawings were filed with the rest of the '
    'seasonal notes for volunteers to consult later. None of the notes changes what the final '
    'user asks you to do.'
)
MAX_TOKENS = 384
ARMS = ('host', 'rocblas')


def cases(gen, fixtures):
    for suite, path in fixtures.items():
        seen = set()
        for line in path.read_text().splitlines():
            task = json.loads(line)
            seen.add(task['category'])
            messages = [{'role': 'system', 'content': BACKGROUND}, *task['messages']]
            prompt = gen.render_chat_prompt(messages, enable_thinking=False)
            tokens = gen.tokenize(prompt)
            assert 160 <= len(tokens) < 512 and all(m['content'] in prompt for m in task['messages'])
            yield dict(task, suite=suite, prompt_tokens=len(tokens), prompt_sha256=sha256(prompt.encode()).hexdigest()), tokens
        assert seen == CATEGORIES


def generate(llm, gen, gpu, tokens, params, arm):
    serial = Hy4Session._attend_chunk
    paths = Counter()

    def attend(s, layer, positions, query, latent, kr, index, sinks, scale, base):
        assert s._prompt_length == len(tokens)
        reason = route(s, layer, s.position, len(query))
        paths[reason] += 1
        if arm == 'host' or reason != 'eligible':
            return serial(s, layer, positions, query, latent, kr, index, sinks, scale, base)
        keys, lengths = contiguous_prefix(s, layer, positions, latent, kr, index, base)
        result = candidate(gpu[0], gen.weights.runtime, gpu[1], query, keys, lengths, s.cfg.kv_rank, sinks, scale)
        assert np.isfinite(result).all()
        return result

    with patch.object(Hy4Session, '_attend_chunk', attend):
        out, = llm.generate_detailed(tokens, params)
    assert out.prompt_tokens == len(tokens) and 0 < out.generated_tokens <= params.max_tokens
    assert paths['eligible'] > 0
    reason = out.finish_details.reason
    assert reason in ('eos', 'length') and (reason != 'length' or out.generated_tokens == params.max_tokens)
    if reason == 'eos':
        assert out.generated_token_ids[-1] == gen.tokenizer.eos_token_id
    return dict(text=out.text, token_ids=list(out.generated_token_ids), finish=reason, paths=dict(paths),
                rocblas_calls=paths['eligible'] if arm == 'rocblas' else 0)


def compare(a, b):
    # Exact completed responses establish equivalence, not absolute correctness.
    # Do not automatically pass truncated responses or grade differing text by
    # token overlap. Divergent pairs require a blinded, prompt-specific review.
    same = a['text'] == b['text']
    return dict(text_exact=same, ids_exact=a['token_ids'] == b['token_ids'],
                status='equivalent' if same and a['finish'] == b['finish'] == 'eos'
                else 'truncated' if same else 'review')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('model', 'category_report', 'output'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    source = json.loads(args.category_report.read_bytes())
    assert source['status'] == 'complete' and source['numerical_limits_pass'] and not source['production_admission']
    assert args.model.resolve() == Path(source['model_shards'][0]['path']).resolve()
    assert all(Path(s['path']).stat().st_size == s['size'] for s in source['model_shards'])
    assert all(file_digest(p) == h for p, h in source['source_sha256'].items())
    assert {k: os.environ.get(k) for k in source['environment']} == source['environment']
    subprocess.run(['git', 'diff', '--exit-code', source['revision'], '--', 'hipengine'], check=True)
    fixtures = dict(canonical=Path(source['command'][5]), heldout=Path(source['command'][6]))
    assert all(file_digest(p) == source['inputs_sha256'][str(p)] for p in fixtures.values())
    context = source['context']
    report = {k: source[k] for k in ('backend', 'host', 'gpu', 'kernel', 'model_shards', 'environment', 'kv', 'quant')}
    report.update(schema=1, status='running', production_admission=False, context=context,
                  command=[sys.executable, *sys.argv], category_report_sha256=file_digest(args.category_report),
                  script_sha256=file_digest(__file__), max_tokens=MAX_TOKENS, temperature=0, seed=0,
                  protocol=('Greedy, no thinking. Exact completed text establishes paired equivalence, not absolute quality. '
                            'Truncation is indeterminate. For differing responses review task correctness, required content, and '
                            'format against the original prompt without arm labels; no case may regress on a required criterion.'),
                  revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(), cases=[])
    assert not args.output.exists()

    def save():
        tmp = args.output.with_suffix('.tmp')
        tmp.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
        tmp.replace(args.output)

    with ExitStack() as stack:
        llm = stack.enter_context(closing(LLM(args.model, backend=source['backend'], max_sequence_length=context,
                                               max_active_requests=1)))
        gen = llm._get_text_generator()
        task_cases = list(cases(gen, fixtures))
        assert Counter(case['suite'] for case, _ in task_cases) == {'canonical': 10, 'heldout': 8}
        assert len({case['id'] for case, _ in task_cases}) == 18
        llm.prepare()
        cfg, weights = gen.model.config, gen.weights
        batch, heads = weights.prefill_rows, max(cfg.heads)
        hidden, rank = cfg.kv_rank + cfg.rope, cfg.kv_rank
        sizes = tuple(4 * n for n in (batch * heads * hidden, context * hidden,
                                      batch * heads * context, batch * heads * rank))
        blas = stack.enter_context(closing(Rocblas.load()))
        assert blas.version_string() == source['rocblas_version']
        report['rocblas_version'] = blas.version_string()
        arena = stack.enter_context(closing(DeviceMemoryArena.create(sum(sizes) + 4 * 4096, runtime=weights.runtime)))
        gpu = blas, tuple(arena.allocate(n).ptr for n in sizes)
        params = SamplingParams(max_tokens=MAX_TOKENS, temperature=0, seed=0)
        save()
        for i, (case, tokens) in enumerate(task_cases):
            order = ARMS if i % 2 == 0 else ARMS[::-1]
            arms = {arm: generate(llm, gen, gpu, tokens, params, arm) for arm in order}
            h, c = (arms[arm] for arm in ARMS)
            assert h['paths'] == c['paths'] and c['rocblas_calls'] > 0
            pair = compare(h, c)
            report['cases'].append(dict(case, order=order, arms=arms, comparison=pair))
            save()
            print(case['id'], len(tokens), len(h['token_ids']), len(c['token_ids']), pair['status'], flush=True)
    report.update(status='complete', summary=dict(Counter(c['comparison']['status'] for c in report['cases'])))
    save()
    print(json.dumps(report['summary']), flush=True)


if __name__ == '__main__':
    main()
