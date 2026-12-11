"""Explicit public-route execution for impact-selected phase probes."""
import json
import os
from pathlib import Path
import sys

from hipengine.benchmark.rocprof_cache import _run_monitored, RocprofCacheError
from .evidence import file_digest


def replay_phase(receipt, run):
    """Bind raw phase work to its measured report, never trust stored status."""
    packet = json.loads(Path(receipt).read_text())
    reasons = []
    for ref in packet.get('inputs', {}).values():
        path = Path(ref['path'])
        if not path.is_file() or file_digest(path) != ref['sha256']:
            return {'status': 'unknown', 'reasons': ['missing or changed raw phase evidence']}
    ref = packet.get('inputs', {}).get('capture')
    if not ref:
        return {'status': 'unknown', 'reasons': ['raw phase capture unavailable']}
    capture = json.loads(Path(ref['path']).read_text())
    if not isinstance(capture, dict):
        return {'status': 'unknown', 'reasons': ['invalid phase capture']}
    phase = run['scenario']['phase']
    if capture.get('kind') != 'perflint_owner_capture':
        reasons.append('unsupported capture kind')
    if not capture.get('run_id') or capture['run_id'] != run.get('capture_run_id'):
        reasons.append('capture identity differs from measured run')
    if capture.get('source') != run.get('source') or capture.get('source_changed_during_capture') is not False:
        reasons.append('source differs or changed during capture')
    from .report import workload_identity
    for key, expected in {'builds': capture.get('builds'),
                          'environment': capture.get('environment'),
                          'variant_manifest': capture.get('variant_manifest'),
                          'workload_identity': workload_identity(capture)}.items():
        if not expected or run.get(key) != expected:
            reasons.append(f'{key} differs or is unavailable')
    for key, expected in {'model': capture.get('model', {}).get('fingerprint'),
                          'shape': capture.get('shape'), 'profile': capture.get('profile'),
                          'quant': capture.get('quant'), 'entry_point': capture.get('entry_point')}.items():
        if expected is None or run['scenario'].get(key) != expected:
            reasons.append(f'{key} differs or is unavailable')
    if phase not in packet.get('phases', []):
        reasons.append('measured phase was not requested')
    steps = sum(sample.get('work', {}).get(phase, {}).get('logical_steps', 0)
                for sample in capture.get('samples', []))
    if steps <= 0:
        reasons.append('no observed phase work')
    if run.get('work', {}).get('logical_steps') != steps:
        reasons.append('logical steps differ from measured report')
    totals = {}
    for key in ('active_rows', 'input_positions'):
        values = [sample.get('work', {}).get(phase, {}).get(key)
                  for sample in capture.get('samples', [])]
        totals[key] = (sum(values) if values and all(type(v) is int and v >= 0 for v in values)
                       else None)
    totals['useful_tokens'] = totals['active_rows' if phase == 'decode' else 'input_positions']
    for key, total in totals.items():
        if total is None or run.get('work', {}).get(key) != total:
            reasons.append(f'{key} differs or is unavailable in raw phase work')
    failed = packet.get('returncode') != 0 or bool(packet.get('error')) or capture.get('work_valid') is not True
    return {'status': 'unknown' if reasons else 'failed' if failed else 'observed',
            'reasons': reasons, 'phase': phase, 'logical_steps': steps,
            'scope': 'Bound public phase execution only, not numerical qualification'}


def execute_phase(root, impact, directory, *, model, backend, timeout):
    phases = sorted({phase for probe in impact.get('probes', [])
                     if probe.get('kind') == 'public_route_census'
                     for phase in probe.get('phases', [])})
    if not phases:
        return {'status': 'not_applicable', 'phases': []}
    root, directory = Path(root).resolve(), Path(directory).resolve()
    output = directory / 'phase-capture.json'
    command = [sys.executable, str(root / 'audit/audit.py'), 'perflint', 'capture',
               '--model', str(Path(model).resolve()), '--backend', backend,
               '--concurrency', '1', '--prompt-length', '16', '--decode-tokens', '4',
               '--census-repetitions', '2', '--out', str(output)]
    stdout, stderr = directory / 'phase.stdout', directory / 'phase.stderr'
    if any(path.exists() for path in (output, stdout, stderr)):
        raise ValueError('phase results already exist; use a new results directory')
    error, returncode = None, None
    try:
        result = _run_monitored(command, cwd=root, environment=dict(os.environ),
                                stdout_path=stdout, stderr_path=stderr, timeout_seconds=timeout)
        returncode = result['returncode']
    except (OSError, RocprofCacheError) as exc:
        error = str(exc)
    refs = {key: {'path': str(path), 'sha256': file_digest(path)}
            for key, path in (('capture', output), ('stdout', stdout), ('stderr', stderr)) if path.is_file()}
    capture = {}
    if output.is_file():
        try:
            capture = json.loads(output.read_text())
            if not isinstance(capture, dict):
                raise ValueError('capture must be an object')
        except (ValueError, OSError) as exc:
            error = f'invalid capture: {exc}'
    status = 'observed' if not error and returncode == 0 and capture.get('work_valid') is True else 'failed'
    return {'status': status, 'phases': phases, 'command': command,
            'returncode': returncode, 'error': error, 'inputs': refs,
            'limitations': ['Public workload executed; phase engagement and numerical eligibility require report/evaluator replay.']}
