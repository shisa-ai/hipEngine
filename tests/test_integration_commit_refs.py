"""Rebases, amends and pushes in throwaway repositories with the hooks installed."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
FILES = ('scripts/commit_refs.py', 'scripts/_bench_registry.py', 'hipengine/benchmark/registry.py')
RECORD = 'benchmarks/registry/measurements/row.json'


class Clone:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.env = {**{k: v for k, v in os.environ.items() if not k.startswith('GIT_')},
                    'GIT_CONFIG_GLOBAL': os.devnull, 'GIT_CONFIG_NOSYSTEM': '1', 'GIT_EDITOR': 'true',
                    **{f'GIT_{who}_{key}': value for who in ('AUTHOR', 'COMMITTER')
                       for key, value in (('NAME', 'Test'), ('EMAIL', 'test@example.com'))}}

    def git(self, *args: str, ok: bool = True) -> str:
        done = subprocess.run(['git', *args], cwd=self.path, env=self.env, text=True, capture_output=True)
        assert (done.returncode == 0) == ok, done.stdout + done.stderr
        return (done.stdout + done.stderr).strip()

    def refs(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, 'scripts/commit_refs.py', *args], cwd=self.path, env=self.env,
                              text=True, capture_output=True)

    def commit(self, name: str, text: str, message: str) -> str:
        path = self.path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        self.git('add', name)
        self.git('commit', '-qm', message)
        return self.git('rev-parse', 'HEAD')

    def measure(self, commit: str) -> None:
        record = {'commit': commit, 'refresh_paths': ['hipengine/engine*'], 'review_paths': ['hipengine/core/**']}
        self.commit(RECORD, json.dumps(record, indent=2, sort_keys=True) + '\n', 'docs: record a row')
        self.commit('benchmarks/NOTES.md', f'At `{commit[:10]}`, not `{commit[:10]}x`.\n', 'docs: cite it')

    def record(self) -> dict:
        return json.loads((self.path / RECORD).read_text())


@pytest.fixture
def clones(tmp_path):
    """A clone with hooks, and a colleague whose pushes force it to rebase."""
    subprocess.run(['git', 'init', '-q', '--bare', '-b', 'main', tmp_path / 'origin'], check=True)
    made = []
    for name in ('mine', 'other'):
        subprocess.run(['git', 'clone', '-q', tmp_path / 'origin', tmp_path / name], check=True, capture_output=True)
        clone = Clone(tmp_path / name)
        if not made:
            clone.git('switch', '-qc', 'main')
            for file in FILES:
                (clone.path / file).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(REPO / file, clone.path / file)
            clone.git('add', '.')
            clone.git('commit', '-qm', 'chore: start')
            clone.git('push', '-q', 'origin', 'main')
        made.append(clone)
    return made


def publish(clone: Clone, name: str) -> None:
    clone.commit(name, 'theirs\n', f'perf: change {name}')
    clone.git('push', '-q', 'origin', 'main')


def test_rebase_updates_records_and_push_waits_for_the_commit(clones):
    mine, other = clones
    # A hook that is already there, like the one of Git LFS, still gets its input.
    hook = mine.path / '.git/hooks/pre-push'
    hook.write_text('#!/bin/sh\ncat > "$(git rev-parse --git-dir)/seen"\n')
    for _ in range(2):  # Installing again changes nothing.
        assert mine.refs('install-hooks').returncode == 0
    assert hook.read_text().count('refs=$(cat)') == 1
    old = mine.commit('hipengine/engine.py', 'faster\n', 'perf: speed up')
    mine.measure(old)
    publish(other, 'docs/note.md')
    output = mine.git('pull', '-q', '--rebase', 'origin', 'main')
    new = mine.git('log', '-1', '--format=%H', '--', 'hipengine/engine.py')
    assert new != old and f'{old[:10]} is now {new[:10]}' in output
    assert mine.record()['commit'] == new and 'rebased_paths' not in mine.record()
    assert (mine.path / 'benchmarks/NOTES.md').read_text() == f'At `{new[:10]}`, not `{old[:10]}x`.\n'
    assert f'name {old[:10]}, which is not published' in mine.git('push', 'origin', 'main', ok=False)
    assert not (mine.path / '.git/seen').exists()
    mine.git('commit', '-qam', 'docs: follow the rebase')
    mine.git('push', '-q', 'origin', 'main')
    assert mine.git('rev-parse', 'HEAD') in (mine.path / '.git/seen').read_text()
    assert mine.refs('check').returncode == 0


def test_code_that_came_with_the_rebase_marks_the_row(clones):
    mine, other = clones
    mine.refs('install-hooks')
    mine.measure(mine.commit('hipengine/engine.py', 'faster\n', 'perf: speed up'))
    publish(other, 'hipengine/engine_other.py')
    publish(other, 'hipengine/unrelated.py')
    mine.git('pull', '-q', '--rebase', 'origin', 'main')
    assert mine.record()['rebased_paths'] == ['hipengine/engine_other.py']


def test_amend_updates_but_not_inside_a_rebase(clones):
    mine, _ = clones
    mine.refs('install-hooks')
    old = mine.commit('hipengine/engine.py', 'faster\n', 'perf: speed up')
    (mine.path / 'docs').mkdir()
    (mine.path / 'docs/draft.md').write_text(old[:9])  # Not added yet.
    mine.git('commit', '-q', '--amend', '-m', 'perf: speed it up')
    new = mine.git('rev-parse', 'HEAD')
    assert (mine.path / 'docs/draft.md').read_text() == new[:9]
    mine.measure(new)
    mine.env['GIT_SEQUENCE_EDITOR'] = 'sed -i 1s/pick/edit/'
    mine.git('rebase', '-i', 'HEAD~3')
    mine.git('commit', '-q', '--amend', '-m', 'perf: speed up again')
    assert mine.git('status', '--porcelain', '--untracked-files=no') == ''
    mine.git('rebase', '--continue')
    final = mine.git('log', '-1', '--format=%H', '--', 'hipengine/engine.py')
    assert final != new and mine.record()['commit'] == final


def test_fix_without_hooks_and_with_a_named_commit(clones):
    mine, other = clones
    old = mine.commit('hipengine/engine.py', 'faster\n', 'perf: speed up')
    mine.measure(old)
    publish(other, 'docs/note.md')
    mine.git('pull', '-q', '--rebase', 'origin', 'main')
    assert mine.refs('check').returncode == 1 and mine.record()['commit'] == old
    assert mine.refs('fix').returncode == 0
    new = mine.git('log', '-1', '--format=%H', '--', 'hipengine/engine.py')
    assert mine.record()['commit'] == new
    mine.measure('a' * 40)  # No clone has this one.
    failed = mine.refs('fix')
    assert failed.returncode == 1 and 'fix aaaaaaaaaa=NEW' in failed.stderr
    assert mine.refs('fix', f'aaaaaaaaaa={new[:9]}').returncode == 0
    assert mine.record()['commit'] == new


def test_autostash_is_left_alone(clones):
    mine, other = clones
    mine.refs('install-hooks')
    old = mine.commit('hipengine/engine.py', 'faster\n', 'perf: speed up')
    mine.measure(old)
    note = mine.path / 'benchmarks/NOTES.md'
    note.write_text('mine\n' + note.read_text())
    publish(other, 'docs/note.md')
    assert 'commit_refs.py fix' in mine.git('pull', '-q', '--rebase', '--autostash', 'origin', 'main')
    assert note.read_text().startswith('mine\n') and mine.record()['commit'] == old
    assert mine.refs('fix').returncode == 0
    assert note.read_text().startswith('mine\n') and mine.record()['commit'] != old


def test_side_branches_on_the_remote_are_published(clones):
    mine, _ = clones
    mine.refs('install-hooks')
    mine.git('switch', '-qc', 'side')
    side = mine.commit('hipengine/engine.py', 'faster\n', 'perf: speed up')
    mine.git('push', '-q', 'origin', 'side')
    mine.git('switch', '-q', 'main')
    mine.measure(side)
    mine.git('push', '-q', 'origin', 'main')
    mine.git('push', '-q', 'origin', '--delete', 'side')


def test_rows_measured_before_a_rebase_are_not_current():
    from hipengine.benchmark.registry import Measurement, classify

    commit = 'a' * 40
    row = dict(id='r', model='m', quant='q', family='f', benchmark='b', host='gfx1100', measured_at='2027-01-01',
               commit=commit, release='unreleased', artifact='a.json', refresh_paths=['hipengine/engine*'],
               review_paths=['hipengine/core/**'])
    for paths, status in (([], 'MEASURED'), (['hipengine/engine_other.py'], 'REFRESH'), (['hipengine/core/x.py'], 'REVIEW')):
        record = Measurement.from_dict({**row, 'rebased_paths': paths})
        assert classify(record, target_commit=commit, changed=()).status == status
