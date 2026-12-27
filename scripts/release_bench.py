"""Run the W7900 release speed matrix with an isolated TheRock 10.2 SDK.

Run with the SDK's Python from a clean checkout. Outputs go outside the tree.
The archived timing programs define the phase boundaries for this protocol.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import runpy
import statistics
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / 'benchmarks/results/2026-12-20-gfx1100-release'
SDK = '10.2.0'
CATEGORIES = ('code', 'general_en', 'general_ja', 'mixed_ja_en')


def matrix(root, int4, paro):
    gguf = root / 'gguf'
    q4 = gguf / 'Qwen4-35B-A3B-GGUF'
    jobs = {
        'dense': ('dense', gguf / 'Qwen3.8-27B-Q4_K_M.gguf'),
        'denseud': ('dense', gguf / 'Qwen3.8-27B-UD-Q4_K_M.gguf'),
        'moe': ('moe', gguf / 'Qwen3.6-35B-A3B-Q4_K_M.gguf'),
        'ud': ('ud', gguf / 'Qwen3.6-35B-A3B-UD-Q4_K_M.gguf'),
        'ornith': ('ornith', gguf / 'Ornith-1.5-35B-Q4_K_M.gguf'),
        'gemma': ('gemma', gguf / 'gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf'),
        'q4': ('q4', q4 / 'UD-Q4_K_XL'),
        'q4-mtp': ('q4-mtp', q4 / 'UD-Q4_K_XL', q4 / 'MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf'),
        'paro': ('paro', root / 'hipengine/Qwen3.6-35B-A3B-PARO-packed'),
        'paro-mtp': ('paro', paro, '--mtp'),
        'packed': ('packed', gguf / 'Inkling-2-Mini-UD-Q4_K_M.gguf'),
        'muse': ('muse', gguf / 'Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf'),
        'int4': ('muse', int4),
        'maple': ('maple', root / 'hf/maple-preview-2bit-mlx'),
    }
    jobs['packed-dspark'] = (*jobs['packed'], '--dspark', gguf / 'dspark-Inkling-2-Mini-Q8_0.gguf')
    jobs['gemma-mtp'] = (*jobs['gemma'], '--assistant', gguf / 'mtp-gemma-4-26B-A4B-it-Q8_0.gguf')
    jobs['denseud_Q4_K_S'] = ('dense', gguf / 'Qwen3.8-27B-UD-Q4_K_S.gguf')
    for key in ('dense', 'denseud', 'ornith', 'denseud_Q4_K_S'):
        jobs[key + '-mtp'] = (*jobs[key], '--mtp')
    for quant in ('Q4_K_M', 'Q8_0', 'Q4_1', 'UD-Q4_K_XL'):
        jobs['tiny_' + quant] = ('dense', gguf / f'Qwen3.5-0.8B-{quant}.gguf')
    for quant in ('Q3_K_M', 'Q4_K_S'):
        jobs['ud_' + quant] = ('ud', gguf / f'Qwen3.6-35B-A3B-UD-{quant}.gguf')
    jobs['q4_UD-IQ3_XXS'] = ('q4', q4 / 'UD-IQ3_XXS')
    jobs['q4_UD-IQ3_XXS-mtp'] = ('q4-mtp', q4 / 'UD-IQ3_XXS', *jobs['q4-mtp'][2:])
    jobs['nemo'] = ('nemo', root / 'hf/NemoChonk-Nano-95B-A7B-Preview')
    jobs['nemo-mtp'] = (*jobs['nemo'], '--mtp')
    return jobs


def check_libraries(paths, site):
    names = ('libamdhip64.', 'libhsa-runtime64.', 'librocblas.', 'libhipblas', 'libamd_comgr.')
    libs = set()
    for path in paths:
        if path.name.startswith(names):
            if not path.resolve().is_relative_to(site):
                raise ValueError(f'ROCm library outside TheRock: {path}')
            libs.add(str(path.resolve().relative_to(site)))
    if not any('libamdhip64.' in lib for lib in libs):
        raise ValueError('no mapped libamdhip64')
    return sorted(libs)


def summarize(rows):
    expected = [(cat, i) for i in range(-1, 3) for cat in CATEGORIES]
    if [(r['category'], r['visit']) for r in rows] != expected:
        raise ValueError('incomplete or reordered benchmark')
    result = {}
    for field, tokens, name in [('prefill_s', 512, 'prefill_tok_s'),
                                ('decode_s', 128, 'decode_tok_s'), ('wall_s', None, 'wall_s')]:
        rates = [tokens / r[field] if tokens else r[field] for r in rows if r['visit'] >= 0]
        median = statistics.median(rates)
        result[name] = dict(min=min(rates), median=median, max=max(rates),
                            relative_stdev=statistics.stdev(rates) / median)
    return result


def environment(output, device):
    env = {key: os.environ[key] for key in ('HOME', 'USER', 'LOGNAME') if key in os.environ}
    env['PATH'] = f'{Path(sys.executable).parent}:/usr/local/bin:/usr/bin:/bin'
    env['PYTHONNOUSERSITE'] = '1'
    def sdk(*args):
        return subprocess.check_output([sys.executable, '-m', 'rocm_sdk', *args], env=env, text=True).strip()
    if sdk('version') != SDK or 'gfx1100' not in sdk('targets').split(';'):
        raise RuntimeError('requires rocm[libraries,devel,device-gfx1100]==10.2.0')
    root = Path(sdk('path', '--root')).resolve()
    site = root.parent
    libs = [site / f'_rocm_sdk_{part}/lib' for part in ('core', 'devel', 'libraries')]
    env.update(PATH=f'{root}/bin:' + env['PATH'], LD_LIBRARY_PATH=os.pathsep.join(map(str, libs)),
               HIP_PATH=str(root), ROCM_PATH=str(root), HIP_LIB_PATH=str(root / 'lib'),
               HIP_INCLUDE_PATH=str(root / 'include'), HIP_VISIBLE_DEVICES=device,
               HIPENGINE_HIP_ARCH='gfx1100', PYTHONPATH=str(ROOT), PYTHONUNBUFFERED='1',
               HIPENGINE_BUILD_CACHE_ROOT=str(output / 'jit'))
    compiler = subprocess.check_output([root / 'bin/hipcc', '--version'], env=env, text=True)
    if str(site) not in compiler or '/opt/rocm' in compiler:
        raise RuntimeError(f'unexpected HIP compiler: {compiler}')
    # Without it, Qwen4 falls back to slower kernels and still finishes.
    if not (Path(sys.executable).parent / 'loom-compile').is_file():
        raise RuntimeError("requires loom-compile: install the hrx-loom version in pyproject.toml")
    version = output / 'hipcc.txt'
    version.write_text(compiler)
    env['HIPENGINE_COMPILER_VERSION_FILE'] = str(version)
    return env, compiler.strip()


def worker(key, job, dest):
    family, model, *options = job
    script = HARNESS / ('extra.py' if family == 'q4-mtp' else 'w7900.py')
    sys.argv = [str(script), family, model, str(dest), *options]
    runpy.run_path(str(script), run_name='__main__')
    data = json.loads(dest.read_text())
    site = Path(os.environ['ROCM_PATH']).parent
    mapped = (Path(line.split()[-1]) for line in Path('/proc/self/maps').read_text().splitlines())
    data['libraries'] = check_libraries(mapped, site)
    import ctypes
    name = ctypes.create_string_buffer(256)
    if ctypes.CDLL('libamdhip64.so').hipDeviceGetName(name, len(name), 0):
        raise RuntimeError('cannot identify HIP device 0')
    data['gpu'] = name.value.decode()
    # A sleeping card hides its clock policy, so read it after the run.
    from scripts.qwen4exp_canonical_ar_bench import _host_metadata
    data['host']['gpu_clock_policies'] = _host_metadata()['gpu_clock_policies']
    data['device'] = os.environ['HIP_VISIBLE_DEVICES']
    data['summary'] = summarize(data['rows'])
    data['summary']['peak_allocator_gib'] = data['peak_allocated_bytes'] / 2**30
    data['command'] = [script.name, family, model, key + '.json', *options]
    dest.write_text(json.dumps(data, indent=1) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--models-root', type=Path, default=Path('/models'))
    parser.add_argument('--int4', type=Path, help='Muse native INT4 snapshot')
    parser.add_argument('--paro-mtp', type=Path, help='assembled PARO with BF16 draft')
    parser.add_argument('--device', default='0')
    parser.add_argument('--only', nargs='+', help='run selected matrix keys')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--list', action='store_true')
    args = parser.parse_args()
    out = args.output.resolve()
    root = args.models_root.resolve()
    int4 = args.int4.resolve() if args.int4 else root / 'hf/Muse-Glimmer-1.5-30B-INT4'
    paro = args.paro_mtp.resolve() if args.paro_mtp else root / 'hipengine/Qwen3.6-35B-A3B-PARO-packed-MTP-BF16'
    os.chdir(ROOT)
    if out.is_relative_to(ROOT):
        parser.error('use an output directory outside the checkout')
    jobs = matrix(root, int4, paro)
    keys = args.only or list(jobs)
    if set(keys) - jobs.keys():
        parser.error(f'unknown keys: {set(keys) - jobs.keys()}')
    if args.list:
        for key in keys:
            print(key, *jobs[key])
        return 0
    if not __debug__ or subprocess.check_output(['git', 'status', '--porcelain']):
        parser.error('requires a clean checkout and Python assertions')
    out.mkdir(parents=True, exist_ok=True)
    env, compiler = environment(out, args.device)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    failures = []
    for key in keys:
        job = list(map(str, jobs[key]))
        path = out / f'{key}.json'
        if path.exists() and not args.resume:
            parser.error(f'{path} exists; use --resume or a fresh directory')
        print('Running', key, flush=True)
        child_env = env.copy()
        if job[0] == 'paro':
            child_env['HIPENGINE_QWEN35_PACKED_PREFILL_FORCE_PER_SEGMENT_FULL_ATTN'] = '1'
        try:
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                dest = path if path.exists() else Path(tmp) / path.name
                if dest != path:
                    subprocess.run([sys.executable, __file__, '_worker', key, *job, str(dest)],
                                   env=child_env, check=True, timeout=1800)
                data = json.loads(dest.read_text())
                if (data['commit'] != commit or data['dirty'] or data['host']['rocm_platform'] != SDK
                        or data['host']['hipcc_version'] != compiler or not data['libraries']
                        or data['device'] != args.device or 'W7900' not in data['gpu']
                        or data['command'][1:] != [*job[:2], path.name, *job[2:]]
                        or any(data['summary'][k] != v for k, v in summarize(data['rows']).items())):
                    raise ValueError(f'stale or invalid result: {dest}')
                if dest != path:
                    dest.rename(path)
                print(key, *(round(data['summary'][k]['median'], 2)
                             for k in ('prefill_tok_s', 'decode_tok_s')), flush=True)
        except (subprocess.SubprocessError, ValueError, KeyError) as exc:
            print(key, exc, file=sys.stderr)
            failures.append(key)
    if failures:
        print('Failed:', *failures, file=sys.stderr)
    return int(bool(failures))


if __name__ == '__main__':
    if sys.argv[1:2] == ['_worker']:
        worker(sys.argv[2], sys.argv[3:-1], Path(sys.argv[-1]))
    else:
        raise SystemExit(main())
