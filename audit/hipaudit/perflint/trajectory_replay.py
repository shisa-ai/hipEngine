"""Numerical-only replay of retained c1 trajectories with the base scorer."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from .evidence import frozen_scorer


def replay_trajectories(path, *, candidate, root, base='HEAD'):
    import numpy as np
    from scripts.execution_profile_gguf_c1_route_gate import load_retained_trajectories
    path = Path(path).resolve()
    raw = path.read_bytes()
    captures = load_retained_trajectories(json.loads(raw)['raw_trajectories'])
    strict, selected, rows = [], [], []
    repeat_equal = True
    for capture in captures:
        runs = capture.candidate_runs.get(candidate)
        if runs is None or len(runs) < 3:
            raise ValueError('replay needs at least three runs of the selected candidate')
        if any(len(run) != len(capture.strict) for run in runs):
            raise ValueError('trajectory row counts differ')
        for run in runs[1:]:
            repeat_equal = repeat_equal and all(
                a['token_id'] == b['token_id'] and np.array_equal(a['logits'], b['logits'])
                for a, b in zip(runs[0], run, strict=True))
        for step, (reference, observed) in enumerate(zip(capture.strict, runs[0], strict=True)):
            strict.append(reference['logits']); selected.append(observed['logits'])
            rows.append({'scenario_id': 'c1-replay', 'scenario_step': len(rows),
                         'request_id': capture.prompt_id, 'teacher_step': step,
                         'category': capture.category, 'shape': 'prefill_last' if step == 0 else 'c1',
                         'transition': 'prefill_to_c1' if step == 0 else 'steady',
                         'teacher_token_id': reference['token_id']})
    with frozen_scorer(root, base) as (frozen, scorer):
        np.save(frozen / 'strict.npy', np.stack(strict))
        np.save(frozen / 'candidate.npy', np.stack(selected))
        (frozen / 'rows.json').write_text(json.dumps(rows))
        script = frozen / 'replay.py'
        script.write_text('import sys,json,numpy as np\nfrom pathlib import Path\n'
            'sys.path.insert(0,str(Path(__file__).parent))\n'
            'from hipengine.benchmark.execution_profiles import RowDescriptor,compare_profile_logits\n'
            'rows=[RowDescriptor(**r) for r in json.loads(Path("rows.json").read_text())]\n'
            'result=compare_profile_logits(np.load("strict.npy"),np.load("candidate.npy"),rows)\n'
            'Path("result.json").write_text(json.dumps(result,allow_nan=False))\n')
        try:
            result = subprocess.run([sys.executable, '-I', str(script)], cwd=frozen,
                capture_output=True, text=True, timeout=120,
                env={k: v for k, v in os.environ.items() if not k.startswith('PYTHON')})
        except subprocess.TimeoutExpired as exc:
            raise ValueError('trajectory scorer timed out') from exc
        if result.returncode:
            raise ValueError('trajectory scorer failed: ' + result.stderr[-2000:])
        numerical = json.loads((frozen / 'result.json').read_text())
    return {'schema_version': 1, 'kind': 'perflint_trajectory_replay', 'status': 'observed',
            'input': {'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest()},
            'candidate': candidate, 'scorer': scorer, 'numerical': numerical,
            'repeat_logits_and_tokens_exact': repeat_equal, 'eligible_for_measured_best': False,
            'limitations': ['Numerical scorer is frozen; input adaptation and repeat comparison are local.',
                           'Producer authenticity, ownership, task quality and census association are not established.']}
