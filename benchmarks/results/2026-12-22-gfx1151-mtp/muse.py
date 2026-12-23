"""Measure only Muse Glimmer 1.5 DFlash2 on the release prompts."""
import json
import statistics
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

from hipengine import LLM, SamplingParams
from hipengine.core.memory import memory_stats
from scripts import qwen4exp_canonical_ar_bench as canon


def main():
    family, model, dest, draft = sys.argv[1:]
    assert family == 'muse' and not Path(dest).exists()
    assert not subprocess.check_output(['git', 'status', '--porcelain'])
    src = canon.DEFAULT_SOURCE_PROMPTS
    report = dict(model_path=model, host=canon._host_metadata(), command=sys.argv,
                  commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                  dirty=False, source_sha256=canon.sha256_path(src), rows=[])
    report['host'].pop('machine_id', None)
    with closing(LLM(model, backend='hip_gfx1151', max_sequence_length=4096,
                     max_active_requests=1, prefix_cache='off', speculative_provider='dflash',
                     speculative_candidate_budget=4, draft_model=draft)) as llm:
        g = llm._get_text_generator()
        provider = g._speculative_provider
        assert provider.provider_name == 'dflash' and llm.supports_speculative
        report.update(execution_profile=llm.resolved_execution_profile,
                      manifest=llm.execution_profile_manifest_sha256, quant=llm.resolved_quant)
        material = canon._read_prompt_rows(src)
        cases = {}
        for category in canon.CANONICAL_CATEGORIES:
            text, _ = canon._category_material(material, category)
            ids = list(g.tokenize(text))
            cases[category] = tuple((ids * (512 // len(ids) + 1))[:512])
        params = SamplingParams(max_tokens=129, temperature=0, ignore_eos=True, kv_storage='bf16')
        refs = {}
        for visit in range(-1, 3):
            for category, ids in cases.items():
                before = vars(provider.counters).copy()
                start = time.perf_counter()
                out, = llm.generate_speculative_detailed([ids], params)
                wall = time.perf_counter() - start
                counts = {k: v - before[k] for k, v in vars(provider.counters).items()}
                assert counts['draft_forwards'] > 0 and counts['proposed'] > 0
                diag = getattr(out.telemetry, 'diagnostics', None) or {}
                assert not diag.get('prefix_cache', {}).get('reused_tokens')
                seq = out.generated_token_ids
                tg = provider.last_decode_seconds
                print(category, visit, len(seq), counts, 128/tg, flush=True)
                assert len(seq) == 129 and len(set(seq)) > 4 and out.prompt_tokens == 512
                assert refs.setdefault(category, seq) == seq and 0 < tg < wall
                report['rows'].append(dict(category=category, visit=visit, prompt=canon.token_ids_sha256(ids),
                                           output=canon.token_ids_sha256(seq), unique=len(set(seq)),
                                           decode_s=tg, wall_s=wall, **counts))
        report['peak_allocated_bytes'] = memory_stats()['peak_allocated_bytes']
        print(statistics.median(128 / x['decode_s'] for x in report['rows'] if x['visit'] >= 0))
    assert 'torch' not in sys.modules
    Path(dest).write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
