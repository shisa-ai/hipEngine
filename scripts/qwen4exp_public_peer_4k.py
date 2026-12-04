"""Refresh same-host Qwen4 prefill and decode at all four canonical 4K prompts."""
from argparse import ArgumentParser, Namespace
from contextlib import closing
import json
from pathlib import Path

from hipengine import LLM, SamplingParams
from scripts.qwen4exp_canonical_ar_bench import (
    ROOT, _git_metadata, _host_metadata, _measurement_order, load_fixture,
    run_llamacpp, sha256_path, token_ids_sha256,
)

def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--fixture', type=Path, required=True, help='Original full Qwen4 canonical fixture')
    parser.add_argument('--output-dir', type=Path, required=True)
    options = parser.parse_args()
    out = options.output_dir
    out.mkdir(parents=True, exist_ok=True)
    peer = json.loads((ROOT / 'benchmarks/results/2026-12-04-gfx1151-qwen4-35b-a3b-ar.json').read_text())['arms']['llama-q4']
    prior = peer['runs'][0]['metadata']
    fixture, digest = load_fixture(options.fixture)
    assert digest == prior['fixture_sha256']
    fixture['shapes'] = [4096]
    fixture['cases'] = [r for r in fixture['cases'] if r['prompt_tokens'] == 4096]
    assert len(fixture['cases']) == 4 and fixture['decode_transitions'] == 128
    path = out / 'fixture-4k.json'
    path.write_text(json.dumps(fixture, indent=2) + '\n')
    fixture, fixture_digest = load_fixture(path)
    server = Path(prior['command'][0])
    model = Path(prior['model'])
    assert sha256_path(server) == prior['server_binary_sha256']
    assert all((model.parent / Path(s['path']).name).stat().st_size == s['bytes'] for s in peer['weights']['shards'])
    command = prior['command']
    assert command[7:10] == ['--parallel', '1', '--no-webui']
    args = Namespace(server_bin=server, model=model, source_root=None, fixture=path,
                     engine_label='llama.cpp HIP 59b716523', output=out / 'llama.json',
                     server_log=out / 'llama-server.log', host='127.0.0.1', port=18804,
                     server_arg=command[10:], startup_timeout=180, request_timeout=60,
                     warmups=1, repetitions=3)
    llama = run_llamacpp(args)
    assert llama['command'] == prior['command'] and len(llama['samples']) == 12
    report = dict(source=_git_metadata(ROOT), host=_host_metadata(), original_fixture_sha256=digest,
                  fixture_sha256=fixture_digest, weights=peer['weights'], rows=[])
    assert report['source']['tracked_clean']
    assert llama['host']['machine_id'] == report['host']['machine_id'] == prior['host']['machine_id']
    previous = json.loads((ROOT/'benchmarks/results/2026-12-04-gfx1151-qwen4-gr-down-fused.json').read_text())['registered_public']
    assert previous['fixture_sha256'] == digest
    refs = {r['case']:r['output_sha256'] for r in previous['rows']}
    with closing(LLM(str(model.parent), backend='hip_gfx1151', max_sequence_length=4240,
                     max_active_requests=1, prefix_cache='off', speculative_mtp_serving='off')) as llm:
        assert llm.resolved_execution_profile == 'strict' and not llm.execution_profile_fell_back_to_strict
        report['manifest'] = llm.execution_profile_manifest_sha256
        for visit in range(4):
            for case in _measurement_order(fixture['cases'], max(visit-1, 0)):
                ids = tuple(case['prompt_token_ids'])
                result, = llm.generate_detailed([ids], SamplingParams(max_tokens=129, temperature=0, ignore_eos=True))
                phase = result.telemetry.diagnostics['request_phases']
                assert phase['complete'] and phase['cached_prompt_tokens'] == 0 and phase['decode_transitions'] == 128
                assert phase['prompt_tokens'] == 4096 and len(result.generated_token_ids) == 129
                assert result.telemetry.decode_state.execution_path == 'qwen4exp_full_model_ar_batch'
                out_hash = token_ids_sha256(result.generated_token_ids)
                assert refs.setdefault(case['id'], out_hash) == out_hash
                row = dict(case_id=case['id'], prompt_tokens=len(ids), prompt_token_ids_sha256=token_ids_sha256(ids),
                           repetition=visit-1, warmup=visit==0, output_token_ids_sha256=out_hash,
                           phase=phase, prefill_tok_s=4096000/phase['prefill_wall_ms'], decode_tok_s=128000/phase['decode_wall_ms'])
                report['rows'].append(row)
                (out/'hipengine.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
                print('hipEngine', visit-1, case['id'], row['prefill_tok_s'], row['decode_tok_s'], flush=True)
    assert len(report['rows']) == 16


if __name__ == '__main__':
    main()
