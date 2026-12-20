#!/usr/bin/env python3
"""Measure paired public PARO streaming calls without changing runtime routes."""
import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from contextlib import closing
from pathlib import Path

from hipengine import LLM, SamplingParams
from hipengine.benchmark.provenance import collect_artifact_provenance
from hipengine.core.memory import memory_stats
from hipengine.generation.qwen35_paro import Qwen35ParoResidentModelRunner
from tokenizers import Tokenizer


def find_runner(value):
    if isinstance(value, dict):
        if 'routes' in value and 'recent_completed' in value['routes']:
            return value
        for child in value.values():
            result = find_runner(child)
            if result is not None:
                return result
    return None


def token_hash(ids):
    return hashlib.sha256(json.dumps(list(ids), separators=(',', ':')).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--warmups', type=int, default=2)
    parser.add_argument('--repetitions', type=int, default=5)
    parser.add_argument('--cases', choices=('all', 'smoke', 'natural', 'heldout'), default='all')
    parser.add_argument('--depth', type=int, choices=(1,2,3),default=1)
    parser.add_argument('--tokens', type=int, choices=(25,128,512), default=128)
    args = parser.parse_args()
    root = Path.cwd()
    tokenizer = Tokenizer.from_file(str(args.model / 'tokenizer.json'))
    cases = []
    sources = []
    for split, name in [('category', 'mtpbench-code-general-ja.jsonl'), ('heldout', 'gdn-prefill-category-heldouts.jsonl')]:
        path = root / 'benchmarks/prompts' / name
        sources.append({'path': str(path.relative_to(root)), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        for line in path.read_text().splitlines():
            item = json.loads(line)
            prompt = '<|im_start|>user\n' + item['messages'][0]['content'] + '<|im_end|>\n<|im_start|>assistant\n'
            cases.append({'id': item['id'], 'category': item['category'], 'split': split, 'tokens': tokenizer.encode(prompt).ids})
    for length in (512, 1024, 4096):
        cases.append({'id': f'p{length}', 'category': 'length_control', 'split': 'control', 'tokens': [9707] * length})
    if args.cases == 'smoke':
        cases = [cases[0], cases[-3]]
    elif args.cases == 'natural':
        cases = [c for c in cases if c['split'] != 'control']
    elif args.cases == 'heldout':
        cases = [c for c in cases if c['split'] == 'heldout']
    assert all(len(c['tokens']) + args.tokens <= 4352 for c in cases)
    result = {'schema': 1, 'kind': 'public_paro_paired_streaming_retest', 'protocol': {
        'backend': 'hip_gfx1151', 'quant': 'w4_paro', 'kv_storage': 'bf16', 'max_active_requests': 1,
        'max_sequence_length': 4352, 'prefix_cache': 'off', 'temperature': 0, 'ignore_eos': True,
        'output_tokens': args.tokens, 'candidate_budget': args.depth, 'warmups_per_case_per_arm': args.warmups, 'samples_per_case_per_arm': args.repetitions,
        'order': 'AR then MTP on even pairs; MTP then AR on odd pairs',
        'surface': 'LLM.stream_detailed for AR; LLM.stream_speculative_mtp_detailed for MTP',
        'decode_timing': 'Observed first-token to last-token wall; denominator is generated tokens minus first observed cumulative count. Terminal duplicate chunks excluded.',
        'first_token_timing': 'Public call start to first token, including prefill and MTP prompt priming.',
        'whole_call_timing': 'Public call start through iterator exhaustion; model construction and snapshot extraction excluded after warmup.',
        'profile': 'Shipping backend defaults; no gfx1151 PARO execution-profile plan resolves. No arithmetic or variant override.',
        'cross_route_id_equality': 'Diagnostic, not a same-schedule repeatability check.',
        'sources': sources,
    }, 'driver_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'cases': [], 'passed': False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    def save():
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    completed_ids = []
    original_reclaim = Qwen35ParoResidentModelRunner.reclaim

    def observe_reclaim(owner, completed):
        original_reclaim(owner, completed)
        completed_ids.append(tuple(int(token) for token in completed.generated_tokens))

    # The AR stream need not expose final IDs. Observe scheduler-owned IDs at
    # reclaim, as the existing PARO live-server harness does; do not replace
    # generation, sampling, verification, or commitment.
    Qwen35ParoResidentModelRunner.reclaim = observe_reclaim
    try:
        with closing(LLM(str(args.model), backend='hip_gfx1151', quant='w4_paro', max_active_requests=1,
                         max_sequence_length=4352, prefix_cache='off', speculative_candidate_budget=args.depth)) as llm:
            result['manifest'] = llm.execution_profile_manifest_sha256
            for case in cases:
                record = {k: v for k, v in case.items() if k != 'tokens'}
                record.update(prompt_tokens=len(case['tokens']), prompt_ids_sha256=token_hash(case['tokens']), samples=[])
                result['cases'].append(record)
                references = {}
                for pair in range(args.warmups + args.repetitions):
                    for mtp in ((False, True) if pair % 2 == 0 else (True, False)):
                        arm = 'mtp' if mtp else 'ar'
                        params = SamplingParams(max_tokens=args.tokens, temperature=0, ignore_eos=True, speculative_mtp=mtp, kv_storage='bf16')
                        events = []
                        ids = None
                        text = []
                        previous_count = 0
                        completed_ids.clear()
                        started = time.perf_counter()
                        stream = (llm.stream_speculative_mtp_detailed([case['tokens']], params)
                                  if mtp else llm.stream_detailed(case['tokens'], params))
                        for chunk in stream:
                            observed = time.perf_counter()
                            text.append(chunk.text)
                            if chunk.generated_token_ids is not None:
                                ids = tuple(chunk.generated_token_ids)
                            if chunk.telemetry is not None:
                                count = int(chunk.telemetry.decode_state.generated_tokens)
                                assert count >= previous_count, (case['id'], count, previous_count)
                                if count > previous_count:
                                    events.append({'tokens': count, 'seconds': observed - started})
                                    previous_count = count
                        elapsed = time.perf_counter() - started
                        assert len(completed_ids) == 1, (case['id'], arm, completed_ids)
                        if ids is not None:
                            assert ids == completed_ids[0]
                        ids = completed_ids[0]
                        assert len(ids) == args.tokens, (case['id'], arm, ids)
                        assert events[0]['tokens'] == 1 and events[-1]['tokens'] == args.tokens, events
                        assert all(0 <= token < tokenizer.get_vocab_size(with_added_tokens=True) for token in ids)
                        runner = find_runner(llm.live_loop_snapshot())
                        assert runner is not None
                        route = dict(runner['routes']['recent_completed'][-1])
                        route.pop('scheduler_chunks', None)
                        assert bool(route['specdec2_mtp2_used']) == mtp, route
                        assert runner['model_runner']['active_requests'] == 0
                        if mtp:
                            assert route['specdec2_mtp2_cycles'] > 0
                            counts = route['specdec2_mtp2_candidate_counts']
                            assert max(counts)==args.depth and min(counts)>=1, counts
                            assert set(route['specdec2_mtp2_execution_routes']) == {'eager'}
                        fallback = runner['routes']['fallback_reasons']
                        assert not any(k.startswith('specdec2_mtp2_recovered') for k in fallback), fallback
                        if arm not in references:
                            references[arm] = ids
                            record[arm + '_ids'] = list(ids)
                            record[arm + '_text'] = ''.join(text)
                        assert ids == references[arm], (case['id'], arm, 'repeat mismatch')
                        decode_seconds = events[-1]['seconds'] - events[0]['seconds']
                        sample = {'pair': pair, 'warmup': pair < args.warmups, 'arm': arm,
                                  'generated_tokens': len(ids), 'generated_ids_sha256': token_hash(ids),
                                  'first_token_seconds': events[0]['seconds'], 'decode_seconds': decode_seconds,
                                  'decode_tokens': args.tokens - 1, 'decode_tokens_per_second': (args.tokens - 1) / decode_seconds,
                                  'whole_call_seconds': elapsed, 'whole_call_tokens_per_second': len(ids) / elapsed,
                                  'token_events': events, 'route': route, 'fallback_reasons': fallback}
                        record['samples'].append(sample)
                    save()
                record['ar_mtp_ids_equal'] = references['ar'] == references['mtp']
                record['medians'] = {arm: {key: statistics.median(s[key] for s in record['samples'] if s['arm'] == arm and not s['warmup'])
                                          for key in ('decode_tokens_per_second', 'first_token_seconds', 'whole_call_tokens_per_second')}
                                     for arm in ('ar', 'mtp')}
                print(json.dumps({'case': case['id'], 'medians': record['medians'], 'ar_mtp_ids_equal': record['ar_mtp_ids_equal']}), flush=True)
                save()
        result['memory_after_close'] = memory_stats()
        assert result['memory_after_close']['active_allocations'] == 0
        result['passed'] = True
    except Exception as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
        save()
        raise
    finally:
        Qwen35ParoResidentModelRunner.reclaim = original_reclaim
        result['provenance'] = collect_artifact_provenance(
            repo_root=root, configured_backend='hip_gfx1151', resolved_backend='hip_gfx1151', target_arch='gfx1151',
            model_path=args.model, quant='w4_paro', kv_dtype='bf16', command=[sys.executable, *sys.argv],
            build_profile='shipping public PARO staged adapter', timing_protocol=result['protocol']['decode_timing'],
            warmups=args.warmups, repetitions=args.repetitions, profiler={'enabled': False, 'reason': 'paired public latency measurement'},
            hipcc_version=Path(os.environ['HIPENGINE_COMPILER_VERSION_FILE']).read_text())
        save()
    print('PASS', args.output, flush=True)

if __name__ == '__main__':
    main()
