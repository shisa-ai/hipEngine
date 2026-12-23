"""Supplement the W7900 release suite with local checkpoints and the Qwen4 draft head."""
import json
import statistics
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

import numpy as np
from hipengine import LLM, SamplingParams
from hipengine.core.memory import memory_stats
from scripts import qwen4exp_canonical_ar_bench as canon


def main():
    family, model, dest, *draft = sys.argv[1:]
    assert family == 'q4-mtp' and len(draft) == 1 and not Path(dest).exists()
    assert not subprocess.check_output(['git', 'status', '--porcelain'])
    kwargs = {}
    split = []
    if family == 'q4-mtp':
        from hipengine.generation.qwen4_exp_mtp import Qwen4ExpMTPTextProvider as provider
        kwargs = dict(speculative_provider='qwen4_exp_mtp', draft_model=draft[0], speculative_candidate_budget=3)
        method = 'iter_generate'
    elif family == 'inkling':
        from hipengine.generation.inkling2_mini import Inkling2ReferenceGenerator as provider
        method = '_iterate_row_with_session'
    if family != 'int4':
        original = getattr(provider, method)

        def timed(*args, **kw):
            iterator = original(*args, **kw)
            first = next(iterator)
            split.append(time.perf_counter())
            budget = yield first
            while True:
                try:
                    item = iterator.send(budget)
                except StopIteration as end:
                    return end.value
                budget = yield item

        setattr(provider, method, timed)
    src = canon.DEFAULT_SOURCE_PROMPTS
    report = dict(model_path=model, host=canon._host_metadata(), command=sys.argv,
                  commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                  dirty=False, source_sha256=canon.sha256_path(src), rows=[])
    report['host'].pop('machine_id', None)
    with closing(LLM(model, backend='hip_gfx1151', max_sequence_length=4096,
                     max_active_requests=1, prefix_cache='off', **kwargs)) as llm:
        g = llm._get_text_generator()
        if family == 'int4':
            assert llm.resolved_execution_profile is None
        else:
            assert llm.resolved_execution_profile == 'production' and not llm.execution_profile_fell_back_to_strict
        report.update(execution_profile=llm.resolved_execution_profile,
                      manifest=llm.execution_profile_manifest_sha256, quant=llm.resolved_quant)
        material = canon._read_prompt_rows(src)
        cases = {}
        for category in canon.CANONICAL_CATEGORIES:
            text, _ = canon._category_material(material, category)
            if family == 'q4-mtp':
                ids = canon._exact_case_tokens(g.tokenizer, category_material=text, target_tokens=512)
            else:
                ids = list(g.tokenize(text))
                ids = (ids * (512 // len(ids) + 1))[:512]
            cases[category] = tuple(ids)
        params = SamplingParams(max_tokens=129, temperature=0, ignore_eos=True)
        generate = llm.generate_speculative_detailed if draft else llm.generate_detailed
        refs = {}
        for visit in range(-1, 3):
            for category, ids in cases.items():
                split.clear()
                start = time.perf_counter()
                out, = generate([ids], params)
                end = time.perf_counter()
                seq = out.generated_token_ids
                diag = getattr(out.telemetry, 'diagnostics', None) or {}
                assert not diag.get('prefix_cache', {}).get('reused_tokens')
                counts = {}
                if draft:
                    spec = diag['specdec2_mtp2']
                    assert spec['cycles'] and spec['generated_draft_tokens']
                    counts = {k: spec[k] for k in ('cycles','generated_draft_tokens','accepted_draft_tokens')}
                if family == 'int4':
                    pp, tg = g.last_prefill_seconds, g.last_decode_seconds
                    assert not diag['decode_graph']['fallback']
                else:
                    first, = split
                    pp, tg = first - start, end - first
                print(category, visit, len(seq), len(set(seq)), 512/pp, 128/tg, flush=True)
                assert len(seq) == 129 and len(set(seq)) > 4 and out.prompt_tokens in (None, 512)
                assert refs.setdefault(category, seq) == seq and 0 < pp < end-start and 0 < tg < end-start
                report['rows'].append(dict(category=category, visit=visit, prompt=canon.token_ids_sha256(ids),
                                           output=canon.token_ids_sha256(seq), unique=len(set(seq)),
                                           prefill_s=pp, decode_s=tg, wall_s=end-start, **counts))
        report['peak_allocated_bytes'] = memory_stats()['peak_allocated_bytes']
        if not draft:
            ids = cases['code']
            if family == 'int4':
                row = g._ensure_session().prefill(ids)
            else:
                with closing(g.model.session(len(ids) + 128)) as session:
                    width = g.prefill_block_width
                    for start in range(0, len(ids), width):
                        block = ids[start:start+width]
                        final = start + width >= len(ids)
                        row = (session.step(block[0], logits=final) if len(block) == 1
                               else session.prefill_block(block, logits=final))
            row = np.asarray(row).reshape(-1)
            assert row.size > 10000 and np.isfinite(row).all() and row.max() > row.min()
            report['logits'] = dict(prompt=canon.token_ids_sha256(ids), count=row.size,
                                    minimum=float(row.min()), maximum=float(row.max()), finite=True)
    assert 'torch' not in sys.modules
    for key, tokens in [('prefill_s',512),('decode_s',128)]:
        print(key, statistics.median(tokens/x[key] for x in report['rows'] if x['visit'] >= 0))
    Path(dest).write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
