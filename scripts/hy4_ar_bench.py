#!/usr/bin/env python3
"""Compare Hy4 single-request prefill and plain decode on exact GGUF token IDs."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import socket
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hipengine import LLM, SamplingParams  # noqa: E402
from hipengine.loading.gguf import scan_gguf  # noqa: E402
from hipengine.loading.hy4_gguf import hy4_shards  # noqa: E402
from hipengine.generation import hy4_gguf  # noqa: E402
from hipengine.runtime.hy4_runner import Hy4Session  # noqa: E402

try:
    from hipengine.runtime.hy4_device import Hy4DeviceSession  # noqa: E402
except ImportError:  # pragma: no cover - the device session needs the gfx1151 glue package
    Hy4DeviceSession = None
from hipengine.runtime.hy4_weights import HY4_PREFILL_ROWS  # noqa: E402
from hipengine.tokenization.gguf import Hy4GGUFTokenizer  # noqa: E402
from hipengine.util.amdgpu_vram import VramSampler, select_card  # noqa: E402


AB_ARMS = {'ab': ('independent', 'grouped'),
           'prefill-ab': ('serial', 'chunked'),
           'dense-ab': ('scalar', 'tiled'),
           'selected-ab': ('grouped', 'pack8'),
           'wavecol-ab': ('pack8', 'wavecol'),
           'selected-pair-ab': ('separate', 'paired'),
           'routed-tail-ab': ('host', 'device'),
           'dense-group-ab': ('separate', 'shared'),
           'expert-pairrows-ab': ('wavecol', 'pairrows'),
           'router-prefill-ab': ('serial', 'threaded'),
           'head-pairrows-ab': ('pack8', 'pairrows')}
_LEGACY_AB_ARMS = frozenset(AB_ARMS) - {'router-prefill-ab', 'head-pairrows-ab'}


def completion_row(response, prompt, outputs):
    timing = response['timings']
    if (response.get('truncated') or response['tokens_evaluated'] != len(prompt)
            or timing['prompt_n'] != len(prompt) or timing['cache_n'] != 0
            or timing['predicted_n'] != outputs or len(response['tokens']) != outputs):
        raise ValueError('llama.cpp did not evaluate the complete uncached prompt and output')
    pp, tg = timing['prompt_ms'] / 1000, timing['predicted_ms'] / 1000
    if not all(math.isfinite(t) and t > 0 for t in (pp, tg)):
        raise ValueError('invalid phase timing')
    return response['tokens'], pp, tg


def stream_completion(lines, width):
    """Use the server's cumulative generation time, not HTTP arrival time."""
    ids, marks = [], {}
    for line in lines:
        if not line.startswith(b'data:'):
            continue
        event = json.loads(line[5:])
        ids.extend(event['tokens'])
        if event['stop']:
            return dict(event, tokens=ids), marks
        if event['tokens_predicted'] != len(ids):
            raise ValueError('missing streamed token IDs')
        transitions = len(ids) - 1
        if transitions > 0 and transitions % width == 0:
            marks[transitions] = event['timings']['predicted_ms'] / 1000
    raise ValueError('missing final completion event')


def decode_windows(marks, transitions, elapsed, width):
    """Partition completed transitions, excluding the first output from prefill."""
    if not width:
        return []
    result = []
    previous = 0.
    for start in range(0, transitions, width):
        stop = min(transitions, start + width)
        end = elapsed if stop == transitions else marks.get(stop)
        if end is None or not math.isfinite(end) or end <= previous:
            raise ValueError(f'missing or invalid decode timing at transition {stop}')
        seconds = end - previous
        result.append(dict(start=start, transitions=stop - start, seconds=seconds, tok_s=(stop - start) / seconds))
        previous = end
    return result


def make_cases(tokenizer, fixture, depths, names):
    rows = [json.loads(line) for line in fixture.read_text().splitlines() if line.strip()]
    found = {row['id'] for row in rows}
    if names - found:
        raise ValueError(f'unknown prompt IDs: {sorted(names - found)}')
    cases = []
    for row in rows:
        if names and row['id'] not in names:
            continue
        unit = '\n'.join(m['content'] for m in row['messages']) + '\n\n'
        if not unit.strip():
            raise ValueError(f"empty prompt: {row['id']}")
        # Encode before truncating so the two engines consume identical IDs.
        tokens = tokenizer.encode(unit * (max(depths) // max(1, len(tokenizer.encode(unit))) + 2))
        if len(tokens) < max(depths):
            raise ValueError(f"cannot construct requested depth: {row['id']}")
        for depth in depths:
            cases.append(dict(id=f"{row['id']}-p{depth}", category=row['category'], tokens=tokens[:depth]))
    if not cases:
        raise ValueError('no benchmark cases')
    return cases


def _instrument_session(cls, on_step, on_logits):
    """Time `step` and hash every logits vector of one session class; returns the restore pair."""
    producer = '_logits' if hasattr(cls, '_logits') else '_output'
    original_step, original_producer = cls.step, getattr(cls, producer)

    def step(self, token, *, logits=True):
        on_step(self)
        return original_step(self, token, logits=logits)

    def produce(self, *args, **kwargs):
        # Observe each actual output projection once, including singleton tails.
        result = original_producer(self, *args, **kwargs)
        on_logits(result)
        return result

    setattr(cls, 'step', step)
    setattr(cls, producer, produce)
    return step, producer, original_step, original_producer


@contextmanager
def native(args):
    profile = getattr(args, 'execution_profile', None)
    llm = LLM(args.model, backend='hip_gfx1151', max_sequence_length=args.context, max_active_requests=1,
              **({'execution_profile': profile} if profile else {}))
    width = getattr(args, 'window', 0)
    marks = {}
    position = first_decode = None
    digest = None
    sessions = set()

    def step(self):
        nonlocal first_decode
        sessions.add(type(self).__name__)
        if self.position == position:
            first_decode = time.perf_counter()
        elif width and self.position > position and (self.position - position) % width == 0:
            marks[self.position - position] = time.perf_counter() - first_decode

    def logits(result):
        if digest is not None:
            digest.update(memoryview(result).cast('B'))

    # The default engine runs whichever session the generator selects; every
    # session class the generator can pick is instrumented the same way.
    patched = [(cls, *_instrument_session(cls, step, logits))
               for cls in (Hy4Session, Hy4DeviceSession) if cls is not None and hasattr(cls, 'step')]
    # The older A/B arms compare kernel schedules on the host session's expert
    # and router controls; keep them there so each arm keeps its original meaning.
    original_make = hy4_gguf.Hy4GGUFGenerator._make_session
    if args.engine in AB_ARMS:
        def host_session(self, needed, prompt_length):
            return Hy4Session(self.model.config, self.weights, self.engram, needed, prompt_length=prompt_length)
        hy4_gguf.Hy4GGUFGenerator._make_session = host_session
    try:
        llm.prepare()
        generator = llm._get_text_generator()
        if profile and (generator.execution_profile != profile or generator.execution_profile_fell_back_to_strict):
            raise RuntimeError(f'Hy4 did not select requested profile {profile}')
        weights = generator.weights
        grouped = getattr(weights, '_selected', None)
        tiles = getattr(weights, '_dense_tiles', {})
        selected_tiles = getattr(weights, '_selected_tiles', {})
        if args.engine == 'ab' and not grouped:
            raise RuntimeError('A/B requires both the selected GEMV path and the independent fallback')
        if args.engine == 'dense-ab' and len(tiles) != 2:
            raise RuntimeError('Dense A/B requires both registered Q8_0 tile kernels')
        if args.engine in ('selected-ab', 'wavecol-ab'):
            from hipengine.kernels.registry import resolve
            from hipengine.quant.gguf import GGMLQuantizationType as Q

            if Q.Q4_K not in selected_tiles:
                raise RuntimeError('Selected Q4_K A/B requires tiled projections')
            pack8 = resolve(backend='hip_gfx1151', layer='linear', quant='gguf_q4_k',
                            variant='selected_pack8_gemv_f32_f32_out')
            pack8_tiles = {**selected_tiles, Q.Q4_K: pack8}
            if args.engine == 'wavecol-ab':
                wavecol = resolve(backend='hip_gfx1151', layer='linear', quant='gguf_q4_k',
                                  variant='selected_wavecol_gemv_f32_f32_out')
                wavecol_tiles = {**pack8_tiles, Q.Q4_K: wavecol}

        if args.engine == 'selected-pair-ab':
            if not grouped:
                raise RuntimeError('Selected pair A/B requires grouped selected projections')
            paired = weights.selected_pair

            def separate(first, second, x, indices):
                return weights.linear(first, x, indices), weights.linear(second, x, indices)

        if args.engine == 'dense-group-ab':
            dense_group = weights.dense_group

            def dense_separate(names, x):
                return tuple(weights.linear(name, x) for name in names)

        pair_rows = getattr(weights, '_pair_rows', None)
        if args.engine == 'expert-pairrows-ab' and pair_rows is None:
            raise RuntimeError('Expert pairrows A/B requires the paired-route FP32 kernel')
        routed_sum = getattr(weights, '_routed_sum', None)
        if args.engine == 'routed-tail-ab' and routed_sum is None:
            raise RuntimeError('Routed-tail A/B requires the device reducer and host fallback')
        if args.engine == 'router-prefill-ab' and not weights._threaded_router:
            raise RuntimeError('Router prefill A/B requires at least four available CPUs')
        head_pairs = getattr(weights, '_head_pairs', None)
        if args.engine == 'head-pairrows-ab' and head_pairs is None:
            raise RuntimeError('Head pairrows A/B requires the paired Q8_0 projection')

        def call(prompt, outputs, mode):
            nonlocal first_decode, position, digest
            if args.engine == 'ab':
                weights.prefill_rows = 1  # Isolate projection grouping from prompt chunking.
                weights._selected_tiles = {}  # Compare the original grouped kernel with independent calls.
                weights._selected = grouped if mode == 'grouped' else {}
                weights._routed_sum = None  # Do not vary the routed tail with projection grouping.
            elif args.engine == 'prefill-ab':
                weights.prefill_rows = 1 if mode == 'serial' else HY4_PREFILL_ROWS
            elif args.engine == 'dense-ab':
                weights._dense_tiles = tiles if mode == 'tiled' else {}
            elif args.engine == 'selected-ab':
                weights._selected_tiles = pack8_tiles if mode == 'pack8' else {}
            elif args.engine == 'wavecol-ab':
                weights._selected_tiles = wavecol_tiles if mode == 'wavecol' else pack8_tiles
            elif args.engine == 'selected-pair-ab':
                weights.selected_pair = paired if mode == 'paired' else separate
            elif args.engine == 'routed-tail-ab':
                weights._routed_sum = routed_sum if mode == 'device' else None
            elif args.engine == 'dense-group-ab':
                weights.dense_group = dense_group if mode == 'shared' else dense_separate
            if args.engine in _LEGACY_AB_ARMS:
                # Keep the pre-existing A/B controls on their original expert and router schedules.
                weights._pair_rows = pair_rows if args.engine == 'expert-pairrows-ab' and mode == 'pairrows' else None
                weights._threaded_router = False
            elif args.engine == 'router-prefill-ab':
                weights._threaded_router = mode == 'threaded'
            if args.engine in AB_ARMS:
                weights._head_pairs = head_pairs if args.engine == 'head-pairrows-ab' and mode == 'pairrows' else None
                weights._head_fourrows = None  # Keep legacy comparisons on their original schedules.
            position = len(prompt)
            first_decode = None
            sessions.clear()
            marks.clear()
            # Hashing is for exactness diagnostics only; it is symmetric in A/B.
            digest = hashlib.sha256() if args.engine in AB_ARMS else None
            start = time.perf_counter()
            result, = llm.generate_detailed(prompt, SamplingParams(
                max_tokens=outputs, temperature=0, seed=12345, ignore_eos=True,
            ))
            end = time.perf_counter()
            if (first_decode is None or result.prompt_tokens != len(prompt)
                    or len(result.generated_token_ids) != outputs
                    or result.finish_details.sampler_mode != 'greedy_fast'):
                raise RuntimeError('Hy4 did not perform the requested greedy prefill/decode')
            if not sessions:
                raise RuntimeError('Hy4 generated without an instrumented session')
            return dict(output_ids=list(result.generated_token_ids), prefill_s=first_decode - start,
                        decode_s=end - first_decode, wall_s=end - start, sessions=sorted(sessions),
                        windows=decode_windows(marks, outputs - 1, end - first_decode, width),
                        logits_sha256=digest.hexdigest() if digest is not None else None,
                        execution_profile=getattr(generator, 'execution_profile', None),
                        manifest_sha256=getattr(generator, 'execution_profile_manifest_sha256', None),
                        prefill_rows=weights.prefill_rows,
                        dense_tiles=sorted(name for name, _ in getattr(weights, '_dense_tiles', {}).values()),
                        selected_tiles=sorted(q.name for q in getattr(weights, '_selected_tiles', {})),
                        selected_codecs=sorted(q.name for q in getattr(weights, '_selected', {})))

        yield call
    finally:
        hy4_gguf.Hy4GGUFGenerator._make_session = original_make
        for cls, step, producer, original_step, original_producer in patched:
            cls.step = original_step
            setattr(cls, producer, original_producer)
        llm.close()


@contextmanager
def llama(args, command):
    with socket.socket() as sock:
        if sock.connect_ex(('127.0.0.1', args.port)) == 0:
            raise RuntimeError(f'port {args.port} is already in use')
    base = f'http://127.0.0.1:{args.port}'
    with args.output.with_suffix('.llama.log').open('wb') as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline and proc.poll() is None:
                try:
                    with urlopen(base + '/health', timeout=2) as response:
                        if response.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(.5)
            else:
                raise RuntimeError(f'llama-server failed to become ready; see {log.name}')

            def call(prompt, outputs, _mode):
                body = dict(prompt=prompt, n_predict=outputs, temperature=0, top_k=1,
                            seed=12345, ignore_eos=True, cache_prompt=False, return_tokens=True)
                if args.window:
                    body.update(stream=True, timings_per_token=True)
                request = Request(base + '/completion', data=json.dumps(body).encode(),
                                  headers={'Content-Type': 'application/json'})
                start = time.perf_counter()
                with urlopen(request, timeout=max(600, outputs)) as response:
                    result, marks = stream_completion(response, args.window) if args.window else (json.load(response), {})
                wall = time.perf_counter() - start
                ids, pp, tg = completion_row(result, prompt, outputs)
                return dict(output_ids=ids, prefill_s=pp, decode_s=tg, wall_s=wall,
                            windows=decode_windows(marks, outputs - 1, tg, args.window))

            yield call
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def checked_output(rows, compare_arms):
    """Require repeat determinism, and full logit identity for exact A/B."""
    by_case = defaultdict(set)
    for row in rows:
        group = (row['case'], None if compare_arms else row['arm'])
        by_case[group].add((tuple(row['output_ids']), row.get('logits_sha256')))
    if any(len(values) != 1 for values in by_case.values()):
        raise ValueError('generated IDs or full-logit digests differ between exact arms/repeats')
    if compare_arms and any(not row.get('logits_sha256') for row in rows):
        raise ValueError('missing full-logit digest for A/B')


def file_sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', choices=('hipengine', 'llama.cpp', *AB_ARMS), required=True)
    parser.add_argument('--model', type=Path, required=True, help='first GGUF shard')
    parser.add_argument('--execution-profile', choices=('strict', 'production', 'fast'))
    parser.add_argument('--llama-server', type=Path)
    parser.add_argument('--llama-source-revision')
    parser.add_argument('--port', type=int, default=18784)
    parser.add_argument('--batch', type=int, default=512)
    parser.add_argument('--depths', default='512,1024,4096')
    parser.add_argument('--cases', default='', help='comma-separated subset of prompt IDs')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--window', type=int, default=0, help='record groups of N decode transitions (0 disables)')
    parser.add_argument('--outputs', type=int, default=129, help='129 outputs means 128 decode transitions')
    parser.add_argument('--context', type=int, default=4352)
    parser.add_argument('--prompts', type=Path, default=ROOT / 'benchmarks/prompts/mtpbench-code-general-ja.jsonl')
    parser.add_argument('--hash-model', action='store_true', help='record SHA-256 of every GGUF shard')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        depths = tuple(int(n) for n in args.depths.split(','))
    except ValueError:
        parser.error('--depths must be comma-separated integers')
    if (args.repeats < 1 or args.outputs < 2 or args.batch < 1 or not depths or min(depths) < 1
            or len(set(depths)) != len(depths) or max(depths) + args.outputs > args.context):
        parser.error('require unique positive depths, positive batch/repeats and context >= depth + outputs >= 3')
    if args.window < 0:
        parser.error('--window must be nonnegative')
    if args.execution_profile and args.engine != 'hipengine':
        parser.error('--execution-profile requires --engine hipengine')
    compare_arms = args.engine in AB_ARMS
    if compare_arms and args.repeats % 2:
        parser.error('A/B requires even repeats to balance order')
    command = None
    if args.engine == 'llama.cpp':
        if args.llama_server is None or not args.llama_source_revision:
            parser.error('llama.cpp requires --llama-server and --llama-source-revision')
        command = [str(args.llama_server.resolve()), '-m', str(args.model), '-c', str(args.context),
                   '-ngl', '999', '-np', '1', '-b', str(args.batch), '-ub', str(args.batch),
                   '-ctk', 'f32', '-ctv', 'f32', '-fa', 'on', '--lazy-mode', 'on', '--no-warmup',
                   '--no-cache-prompt', '--fit', 'off', '--spec-type', 'none', '--host', '127.0.0.1',
                   '--port', str(args.port)]
    info = scan_gguf(args.model)
    cases = make_cases(Hy4GGUFTokenizer.from_gguf_info(info), args.prompts, depths,
                       set(filter(None, args.cases.split(','))))
    arms = AB_ARMS.get(args.engine, ('default',))
    shards = [dict(path=str(p.path), size=p.path.stat().st_size,
                   sha256=file_sha256(p.path) if args.hash_model else None)
              for p in hy4_shards(args.model, info)]
    git = lambda *cmd: subprocess.check_output(['git', *cmd], cwd=ROOT, text=True).strip()
    kfd = subprocess.check_output(['rocm-smi', '--showpids'], text=True)
    if 'No KFD PIDs currently running' not in kfd:
        raise RuntimeError(f'GPU is not idle:\n{kfd}')
    card = select_card()
    power = card.sysfs_path / 'power_dpm_force_performance_level'
    artifact = dict(schema=1, status='running', performance_claim=False, engine=args.engine,
                    host=socket.gethostname(), kernel=platform.release(), backend='hip_gfx1151',
                    hipcc=subprocess.check_output(['hipcc', '--version'], text=True).strip(),
                    power_at_start=power.read_text().strip(), command=[sys.executable, *sys.argv],
                    revision=git('rev-parse', 'HEAD'), tracked_diff_sha256=hashlib.sha256(
                        subprocess.check_output(['git', 'diff', '--binary', 'HEAD'], cwd=ROOT)).hexdigest(),
                    server_command=command, llama_source_revision=args.llama_source_revision,
                    llama_binary_sha256=file_sha256(args.llama_server) if args.llama_server else None,
                    model_shards=shards,
                    environment={k: os.environ[k] for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
                                                           'HIPENGINE_HIP_ARCH', 'GPU_MAX_HW_QUEUES')
                                 if k in os.environ},
                    quant='gguf_q4_k_m', kv='fp32', context=args.context, concurrency=1,
                    prompt_fixture_sha256=file_sha256(args.prompts), cases=cases, outputs=args.outputs,
                    warmup='same shape once per case per arm', rows=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        temp = args.output.with_suffix('.tmp')
        temp.write_text(json.dumps(artifact, indent=2) + '\n')
        temp.replace(args.output)

    save()
    manager = native(args) if command is None else llama(args, command)
    with VramSampler(card=card, interval_ms=100, memory_domain='gtt') as sampler:
        try:
            with manager as call:
                for case in cases:
                    for arm in arms:
                        call(case['tokens'], args.outputs, arm)
                    for repeat in range(args.repeats):
                        for arm in arms if repeat % 2 == 0 else arms[::-1]:
                            row = call(case['tokens'], args.outputs, arm)
                            if min(row['prefill_s'], row['decode_s']) <= 0:
                                raise ValueError('non-positive phase timing')
                            row.update(case=case['id'], arm=arm, repeat=repeat,
                                       prefill_tok_s=len(case['tokens']) / row['prefill_s'],
                                       decode_tok_s=(args.outputs - 1) / row['decode_s'])
                            artifact['rows'].append(row)
                            save()
                checked_output(artifact['rows'], compare_arms)
            artifact['status'] = 'complete'
        except Exception as exc:
            artifact.update(status='failed', error=repr(exc))
            raise
        finally:
            sampler.stop()
            artifact.update(memory=sampler.result().to_dict(), power_at_end=power.read_text().strip())
            save()
    for case in cases:
        for arm in arms:
            rows = [r for r in artifact['rows'] if (r['case'], r['arm']) == (case['id'], arm)]
            pp = len(case['tokens']) / statistics.median(r['prefill_s'] for r in rows)
            tg = (args.outputs - 1) / statistics.median(r['decode_s'] for r in rows)
            print(f"{case['id']} {arm}: prefill={pp:.3f} decode={tg:.3f} tok/s")


if __name__ == '__main__':
    main()
