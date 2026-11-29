"""Explicit public-route execution for impact-selected phase probes."""
import json
import os
from pathlib import Path
import sys

from hipengine.benchmark.rocprof_cache import _run_monitored, RocprofCacheError
from .evidence import file_digest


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
