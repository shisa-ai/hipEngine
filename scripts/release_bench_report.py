"""Check release_bench.py measurements and emit JSON and a Markdown speed table."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

if __package__:
    from .release_bench import SDK, matrix, summarize
else:
    from release_bench import SDK, matrix, summarize


def check_rows(key, rows):
    seen = {}
    for row in rows:
        pair = row['prompt'], row['output']
        if seen.setdefault(row['category'], pair) != pair:
            raise ValueError(f'{key}: repeat mismatch')
        if not all(math.isfinite(row[t]) and 0 < row[t] <= row['wall_s']
                   for t in ('prefill_s', 'decode_s', 'wall_s')):
            raise ValueError(f'{key}: invalid phase timing')
        if key.endswith(('-mtp', '-dspark')):
            proposed = row.get('generated_draft_tokens', row.get('proposed_tokens', 0))
            accepted = row.get('accepted_draft_tokens', row.get('accepted_tokens', -1))
            if proposed <= 0 or not 0 <= accepted <= proposed:
                raise ValueError(f'{key}: invalid draft counters')


def verify_pair(plain, draft):
    if [r['prompt'] for r in plain] != [r['prompt'] for r in draft]:
        raise ValueError('speculative and ordinary prompt IDs differ')


def weights(command, digests):
    files = []
    for arg in [command[2], *command[4:]]:
        if arg.startswith('--'):
            continue
        path = Path(arg)
        paths = sorted(p for p in path.iterdir() if p.suffix in ('.gguf', '.safetensors')) if path.is_dir() else [path]
        if not paths:
            raise ValueError(f'no weights in {path}')
        for p in paths:
            real = p.resolve(strict=True)
            if real not in digests:
                with real.open('rb') as stream:
                    digests[real] = hashlib.file_digest(stream, 'sha256').hexdigest()
            files.append([p.name, p.stat().st_size, digests[real]])
    return files


def assemble(source, keys, digests):
    models = {}
    report = dict(context=4096, capacity=1, prefix_cache='off', kv_storage='auto',
                  prompt_tokens=512, output_tokens=129, decode_transitions=128,
                  temperature=0, ignore_eos=True, warmups_per_category=1, repeats_per_category=3)
    for key in keys:
        data = json.loads((source / f'{key}.json').read_text())
        host = data['host']
        if (data['dirty'] or host['rocm_platform'] != SDK or 'W7900' not in data['gpu']
                or '_rocm_sdk_devel' not in host['hipcc_version']
                or not any('libamdhip64.' in p for p in data['libraries'])
                or not all(p.startswith('_rocm_sdk_') and '..' not in Path(p).parts for p in data['libraries'])):
            raise ValueError(f'{key}: unexpected source, GPU or ROCm stack')
        for field in ('source_sha256', 'host', 'device', 'gpu', 'commit', 'dirty'):
            value = data.pop(field)
            if report.setdefault(field, value) != value:
                raise ValueError(f'{key}: inconsistent {field}')
        rows = data['rows']
        check_rows(key, rows)
        if any(data['summary'][name] != stats for name, stats in summarize(rows).items()):
            raise ValueError(f'{key}: stale summary')
        if data['command'][3] != key + '.json' or data['command'][2] != data['model_path']:
            raise ValueError(f'{key}: wrong command')
        data['weights'] = weights(data['command'], digests)
        if key.startswith('paro'):
            data['environment'] = {'HIPENGINE_QWEN35_PACKED_PREFILL_FORCE_PER_SEGMENT_FULL_ATTN': '1'}
        models[key] = data
    for key, model in models.items():
        base = key.removesuffix('-mtp').removesuffix('-dspark')
        if base != key and base in models:
            verify_pair(models[base]['rows'], model['rows'])
            if not all(weight in model['weights'] for weight in models[base]['weights']):
                raise ValueError(f'{key}: speculative target weights differ')
    report['models'] = models
    return report


def table(models):
    yield '| Configuration | Prefill (tok/s) | Decode (tok/s) | Request (s) |'
    yield '| --- | ---: | ---: | ---: |'
    for key, data in models.items():
        stats = data['summary']
        rates = [stats[name]['median'] for name in ('prefill_tok_s', 'decode_tok_s', 'wall_s')]
        yield f'| `{key}` | {rates[0]:.1f} | {rates[1]:.1f} | {rates[2]:.3f} |'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--only', nargs='+')
    parser.add_argument('--sha256', type=Path, help='precomputed sha256sum file for unchanged local weights')
    args = parser.parse_args()
    digests = {}
    if args.sha256:
        for line in args.sha256.read_text().splitlines():
            digest, path = line.split(maxsplit=1)
            if len(bytes.fromhex(digest)) != 32:
                parser.error('invalid sha256sum file')
            digests[Path(path).resolve()] = digest
    jobs = matrix(Path('/models'), Path('int4'), Path('paro'))
    keys = args.only or list(jobs)
    if not set(keys) <= jobs.keys():
        parser.error('unknown matrix key')
    report = assemble(args.source, keys, digests)
    text = json.dumps(report, indent=1, allow_nan=False).replace(str(Path.home()) + '/', '~/')
    args.output.write_text(text + '\n')
    print(*table(report['models']), sep='\n')


if __name__ == '__main__':
    main()
