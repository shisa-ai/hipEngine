"""Time one-slot greedy GGUF generation. Run from the repository with PYTHONPATH=."""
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


def stamp_first(owner, method, split):
    original = getattr(owner, method)

    def timed(*args, **kwargs):
        result = original(*args, **kwargs)
        if method == 'prefill_batch':
            split[:] = [time.perf_counter()]
        elif not split:
            split.append(time.perf_counter())
        return result

    setattr(owner, method, timed)


def main():
    family, model, dest, *options = sys.argv[1:]
    dspark = family == 'packed' and len(options) == 2 and options[0] == '--dspark'
    assistant = family == 'gemma' and len(options) == 2 and options[0] == '--assistant'
    assert dspark or assistant or options in ([], ['--mtp'])
    mtp = options == ['--mtp']
    provider = dict(speculative_provider='dspark', draft_model=options[1]) if dspark else {}
    if assistant:
        provider = dict(speculative_provider='gemma4_mtp', draft_model=options[1], speculative_candidate_budget=4)
    assert not Path(dest).exists()
    assert not subprocess.check_output(['git', 'status', '--porcelain'])
    split = []
    if family in ('dense', 'moe', 'ud', 'ornith'):
        from hipengine.generation.qwen35_gguf import Qwen35GGUFResidentModelRunner
        stamp_first(Qwen35GGUFResidentModelRunner, '_finish_native_prefill', split)
    elif family == 'maple':
        from hipengine.generation.maple import MapleResidentModelRunner
        stamp_first(MapleResidentModelRunner, 'prefill_batch', split)
    elif dspark:
        from hipengine.generation import inkling2_mini
        stamp_first(inkling2_mini, 'select_token', split)
    elif family == 'packed':
        from hipengine.generation.inkling2_gguf_resident import Inkling2ResidentRunner
        stamp_first(Inkling2ResidentRunner, 'prefill_batch', split)
    elif family == 'paro':
        from hipengine.generation.qwen35_paro import Qwen35ParoResidentModelRunner
        stamp_first(Qwen35ParoResidentModelRunner, 'prefill_batch', split)
    elif family == 'nemo':
        from hipengine.generation.nemochonk import NemochonkResidentModelRunner
        stamp_first(NemochonkResidentModelRunner, 'prefill_batch', split)
    elif family == 'gemma':
        from hipengine.runtime.gemma4 import Gemma4Runner
        stamp_first(Gemma4Runner, 'forward' if assistant else 'forward_argmax', split)
    else:
        assert family in ('flash', 'q4', 'muse')
    src = canon.DEFAULT_SOURCE_PROMPTS
    report = dict(model_path=model, host=canon._host_metadata(), command=sys.argv,
                  commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                  dirty=False, source_sha256=canon.sha256_path(src), rows=[])
    report['host'].pop('machine_id', None)
    with closing(LLM(model, backend='hip_gfx1100', max_sequence_length=4096,
                     max_active_requests=1, prefix_cache='off', **provider,
                     **({} if assistant else dict(
                         speculative_mtp_serving='opt_in' if mtp or dspark else 'off')))) as llm:
        g = llm._get_text_generator()
        if family in ('nemo', 'maple'):
            assert llm.resolved_execution_profile is None and llm.execution_profile_manifest_sha256 is None
        elif family == 'muse':
            # Glimmer's integer DFlash verifier was promoted to production after
            # this driver was first written; ordinary rows now record its plan.
            assert llm.resolved_execution_profile in (None, 'production')
            assert not llm.execution_profile_fell_back_to_strict
        else:
            assert llm.resolved_execution_profile == 'production' and not llm.execution_profile_fell_back_to_strict
        report['execution_profile'] = llm.resolved_execution_profile
        report['manifest'] = llm.execution_profile_manifest_sha256
        material = canon._read_prompt_rows(src)
        cases = {}
        for category in canon.CANONICAL_CATEGORIES:
            text, _ = canon._category_material(material, category)
            if family in ('q4', 'flash'):
                ids = canon._exact_case_tokens(g.tokenizer, category_material=text, target_tokens=512)
            else:
                ids = list(g.tokenize(text))
                ids = (ids * (512 // len(ids) + 1))[:512]
            cases[category] = tuple(ids)
        params = SamplingParams(max_tokens=129, temperature=0, ignore_eos=True, speculative_mtp=mtp)
        generate = llm.generate_speculative_mtp_detailed if dspark or assistant else llm.generate_detailed
        refs = {}
        for visit in range(-1, 3):
            for category, ids in cases.items():
                split.clear()
                start = time.perf_counter()
                out, = generate([ids], params)
                end = time.perf_counter()
                diag = getattr(out.telemetry, 'diagnostics', None) or {}
                spec = diag.get('specdec2_mtp2') or {}
                if mtp:
                    assert spec.get('cycles', 0) > 0 and spec['generated_draft_tokens'] > 0, spec
                elif not assistant:
                    assert not spec.get('cycles'), spec
                draft = diag['speculative_mtp'] if dspark else {}
                if assistant:
                    assert diag['speculative_provider'] == 'gemma4_mtp' and diag['proposed_draft_tokens'] > 0
                    draft = dict(generated_draft_tokens=diag['proposed_draft_tokens'],
                                 accepted_draft_tokens=diag['accepted_draft_tokens'])
                if dspark:
                    assert draft['provider'] == 'dspark' and draft['proposed_tokens'] > 0
                cache = diag.get('prefix_cache', {})
                assert not cache.get('reused_tokens')
                if family in ('q4', 'flash'):
                    ph = diag['request_phases']
                    assert ph['complete'] and ph['decode_transitions'] == 128 and not ph['cached_prompt_tokens']
                    pp, tg = ph['prefill_wall_ms'] / 1000, ph['decode_wall_ms'] / 1000
                elif family == 'muse':
                    pp, tg = g.last_prefill_seconds, g.last_decode_seconds
                    assert not diag['decode_graph']['fallback']
                else:
                    first, = split
                    pp, tg = first - start, end - first
                seq = out.generated_token_ids
                if family == 'nemo':
                    assert out.text == g.tokenizer.decode(seq, skip_special=False)
                print(category, visit, len(seq), len(set(seq)), 512/pp, 128/tg, flush=True)
                assert len(seq) == 129 and len(set(seq)) > 4 and out.prompt_tokens in (None, 512)
                assert refs.setdefault(category, seq) == seq and 0 < pp < end-start and 0 < tg < end-start
                report['rows'].append(dict(category=category, visit=visit, prompt=canon.token_ids_sha256(ids),
                                           output=canon.token_ids_sha256(seq), unique=len(set(seq)),
                                           prefill_s=pp, decode_s=tg, wall_s=end-start, **draft,
                                           **{k: spec[k] for k in ('cycles', 'generated_draft_tokens',
                                              'accepted_draft_tokens') if mtp}))
        report['peak_allocated_bytes'] = memory_stats()['peak_allocated_bytes']
        for field, tokens in [('prefill_s', 512), ('decode_s', 128)]:
            rates = [tokens / row[field] for row in report['rows'] if row['visit'] >= 0]
            print(field, min(rates), statistics.median(rates), max(rates))
    assert 'torch' not in sys.modules
    Path(dest).write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
