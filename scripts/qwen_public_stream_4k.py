"""Compare Qwen4 and Qwen3.6 on identical public streaming requests."""
from argparse import ArgumentParser
from contextlib import closing
import json
from pathlib import Path
from time import perf_counter_ns

from hipengine import LLM, SamplingParams
from hipengine.benchmark.provenance import _file_fingerprint
from hipengine.loading.gguf import discover_gguf_files, load_gguf_index
from hipengine.tokenization.gguf import Qwen35GGUFTokenizer, Qwen4ExpGGUFTokenizer
from scripts.qwen4exp_canonical_ar_bench import ROOT, _git_metadata, _host_metadata, _measurement_order, load_fixture, token_ids_sha256

QWEN36 = Path('/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf')


def sample(llm, case, params, *, warmup, visit):
    first = last = None
    count = 0
    terminal = None
    prompt = tuple(case['prompt_token_ids'])
    start = perf_counter_ns()
    for chunk in llm.stream_detailed(prompt, params):
        now = perf_counter_ns()
        # Count token events, not non-empty text: a token may carry a partial UTF-8 sequence.
        if count == 0:
            first = now
        count += 1
        if chunk.generated_token_ids is not None:
            assert terminal is None, case['id']
            terminal, last = chunk, now
    assert terminal is not None and first is not None and last > first
    ids = terminal.generated_token_ids
    assert count == len(ids) == params.max_tokens, (case['id'],count,len(ids))
    assert terminal.finish_details.reason == 'length'
    telemetry = terminal.telemetry
    state = telemetry.decode_state
    assert state.prompt_tokens == len(prompt) and state.generated_tokens == count
    diagnostics = telemetry.diagnostics or {}
    prefix = diagnostics.get('prefix_cache')
    if prefix is not None:
        assert prefix['reused_tokens'] == 0
    assert 'specdec' not in (state.execution_path or '').lower()
    phase = diagnostics.get('request_phases')
    if phase is not None:
        assert phase['complete'] and phase['decode_transitions'] == count-1 and phase['cached_prompt_tokens'] == 0
    return dict(case=case['id'],prompt_tokens=len(prompt),prompt_sha256=token_ids_sha256(prompt),
                output_tokens=count,output_sha256=token_ids_sha256(ids),warmup=warmup,visit=visit,
                first_token_ms=(first-start)/1e6,stream_decode_ms=(last-first)/1e6,
                prompt_tokens_per_first_token_s=len(prompt)*1e9/(first-start),stream_decode_tok_s=(count-1)*1e9/(last-first),
                execution_path=state.execution_path,prefix_cache=prefix,request_phases=phase,
                terminal_timing=telemetry.timing,kv_layout=diagnostics.get('kv_layout'))


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--fixture',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    fixture, sha = load_fixture(args.fixture)
    assert fixture['decode_transitions'] == 128
    cases=[c for c in fixture['cases'] if c['prompt_tokens']==4096]
    assert len(cases)==4
    q4=Path(fixture['model']['model_root'])
    q4tok=Qwen4ExpGGUFTokenizer.from_gguf_info(load_gguf_index(discover_gguf_files(q4)[0]))
    q36tok=Qwen35GGUFTokenizer.from_gguf_info(load_gguf_index(QWEN36))
    for c in cases:
        ids=c['prompt_token_ids']
        text=q4tok.decode(ids)
        assert q4tok.encode(text) == q36tok.encode(text) == ids, c['id']
    previous=json.loads((ROOT/'benchmarks/results/2026-12-05-gfx1151-qwen4-peer-4k-post-q8.json').read_text())
    old_q36=json.loads((ROOT/'benchmarks/results/2026-12-05-gfx1151-qwen4-peer-4k-post-bf16.json').read_text())
    q36_id=_file_fingerprint(QWEN36)
    prior_id = old_q36['qwen36_shape_only']['provenance']['model_fingerprint']
    assert prior_id['exists'] is True and prior_id['path_type'] == 'file'
    assert q36_id == {k: v for k, v in prior_id.items() if k not in ('exists', 'path_type')}
    assert sha == previous['hipengine']['original_fixture_sha256']
    refs={r['case_id']:r['output_token_ids_sha256'] for r in previous['hipengine']['rows']}
    source=_git_metadata(ROOT)
    assert source['tracked_clean']
    report=dict(source=source,host=_host_metadata(),fixture_sha256=sha,smoke=args.smoke,
                tokenizers_match_for_all_four=True,
                model_identity={'qwen4':previous['hipengine']['weights'],'qwen36':q36_id},models={})
    params=SamplingParams(max_tokens=9 if args.smoke else 129,temperature=0,ignore_eos=True)
    for name,model in [('qwen4',q4),('qwen36',QWEN36)]:
        rows=[]
        with closing(LLM(str(model),backend='hip_gfx1151',kv_storage='bf16',max_sequence_length=4240,
                         max_active_requests=1,prefix_cache='off',speculative_mtp_serving='off')) as llm:
            report['models'][name]=dict(path=str(model),profile=llm.resolved_execution_profile,
                manifest=llm.execution_profile_manifest_sha256,fell_back_to_strict=llm.execution_profile_fell_back_to_strict,rows=rows)
            outputs={}
            for visit in range(1 if args.smoke else 4):
                for case in _measurement_order(cases[:1] if args.smoke else cases,max(0,visit-1)):
                    row=sample(llm,case,params,warmup=visit==0,visit=visit)
                    if not args.smoke and name=='qwen4':
                        assert row['output_sha256']==refs[case['id']], row
                    assert outputs.setdefault(case['id'],row['output_sha256'])==row['output_sha256']
                    rows.append(row)
                    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
                    print(name,visit,case['id'],row['first_token_ms'],row['stream_decode_tok_s'],row['execution_path'],flush=True)
    assert all(len(m['rows']) == (1 if args.smoke else 16) for m in report['models'].values())


if __name__=='__main__':
    main()
