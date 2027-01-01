#!/usr/bin/env python3
"""Keep recorded commit hashes valid when a rebase or amend rewrites them.

    python3 scripts/commit_refs.py install-hooks       once per clone; its worktrees share it
    python3 scripts/commit_refs.py check [REV]         do benchmark records name published commits?
    python3 scripts/commit_refs.py fix [OLD=NEW ...]   replace rewritten hashes in the working tree

The post-rewrite hook gets every old and new hash from git and replaces the old
ones under benchmarks/, docs/ and TODO.md. It leaves the edits for you to commit.
Worklog entries stay as they are. The pre-push hook refuses records that name a
commit nobody else can fetch. `fix` covers what the hook missed: it looks for the
commit with the same author, date and subject.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RECORDS = 'benchmarks/registry/measurements'
SCOPE = ('benchmarks', 'docs', 'TODO.md')
HASH = re.compile(r'(?<!\w)[0-9a-f]{7,40}(?!\w)')
MARKER = 'hipengine-commit-refs'
CALL = f'''# {MARKER}: installed by scripts/commit_refs.py install-hooks
script="$(git rev-parse --show-toplevel)/scripts/commit_refs.py"
'''
POST_REWRITE = f'''#!/bin/sh
{CALL}test ! -f "$script" || exec python3 "$script" post-rewrite "$1"
'''
# Hooks below this block, such as Git LFS, read the same refs from stdin.
PRE_PUSH = f'''{CALL}refs=$(cat)
if test -f "$script"; then
    printf '%s\\n' "$refs" | python3 "$script" pre-push || exit 1
fi
exec <<EOF
$refs
EOF
# end {MARKER}
'''


def run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(['git', *args], text=True, capture_output=True)


def git(*args: str) -> str:
    result = run(*args)
    if result.returncode:
        raise SystemExit(f'commit_refs: git {args[0]}: {result.stderr.strip()}')
    return result.stdout.strip()


def grep(*args: str) -> list[str]:
    result = run('grep', *args)
    if result.returncode > 1:
        raise SystemExit(f'commit_refs: git grep: {result.stderr.strip()}')
    return result.stdout.splitlines()


def recorded(rev: str | None = None) -> set[str]:
    """Commits named by benchmark records at a revision, or in the working tree."""
    lines = grep('-hoE', *([] if rev else ['--untracked']), '-e', '"commit": *"[0-9a-f]{7,40}"',
                 *([rev] if rev else []), '--', RECORDS)
    return {line.split('"')[3] for line in lines}


def unpublished(commits: set[str], revs: list[str]) -> list[str]:
    """Commits outside these revisions, the remote branches and the tags."""
    def found(commit: str) -> bool:
        return not run('cat-file', '-e', f'{commit}^{{commit}}').returncode and (
            any(not run('merge-base', '--is-ancestor', commit, rev).returncode for rev in revs)
            or bool(git('for-each-ref', '--count=1', '--contains', commit, 'refs/remotes', 'refs/tags')))
    return sorted(commit for commit in commits if not found(commit))


def report(bad: list[str]) -> int:
    for commit in bad:
        print(f'commit_refs: benchmark records name {commit[:10]}, which is not published', file=sys.stderr)
    if bad:
        print('commit_refs: run `python3 scripts/commit_refs.py fix`, commit the result and push again',
              file=sys.stderr)
    return int(bool(bad))


def successor(old: str) -> str | None:
    """The one commit on HEAD with the author, date and subject of a rewritten one."""
    fields = '%ae%x00%at%x00%s'
    known = run('log', '-1', f'--format={fields}', old)
    if known.returncode:
        return None
    rows = (row.split(' ', 1) for row in git('log', f'--format=%H {fields}').splitlines())
    found = [commit for commit, identity in rows if identity == known.stdout.strip('\n')]
    return found[0] if len(found) == 1 else None


def flag_changed_code(path: Path, old: str, new: str) -> None:
    """Note paths a record depends on that the rebase changed under its measurement."""
    from scripts._bench_registry import load_registry

    registry = load_registry()
    record = json.loads(path.read_text(encoding='utf-8'))
    selectors = [*record.get('refresh_paths', ()), *record.get('review_paths', ())]
    changed = {p for p in git('diff', '--name-only', '--no-renames', old, new).splitlines()
               if registry.path_matches(p, selectors)}
    if changed:
        record['rebased_paths'] = sorted(changed.union(record.get('rebased_paths', ())))
        path.write_text(json.dumps(record, indent=2, sort_keys=True) + '\n', encoding='utf-8')
        print(f'commit_refs: {path} was measured without {len(changed)} changed path(s) of {new[:10]}')


def replace(mapping: dict[str, str]) -> list[Path]:
    """Replace full and short hashes in the working tree; return the edited files."""
    short = {}
    for old, new in mapping.items():
        short.setdefault(old[:7], []).append((old, new))
    patterns = [part for prefix in short for part in ('-e', prefix)]
    names = grep('-lIF', '--untracked', *patterns, '--', *SCOPE) if patterns else []
    used, edited = {}, []

    def swap(match: re.Match[str]) -> str:
        token = match[0]
        hits = [pair for pair in short.get(token[:7], ()) if pair[0].startswith(token)]
        if len(hits) != 1 or token.isdigit():
            return token
        used.update(hits)
        return hits[0][1][:len(token)]

    for path in map(Path, names):
        text = path.read_text(encoding='utf-8')
        updated = HASH.sub(swap, text)
        if updated == text:
            continue
        path.write_text(updated, encoding='utf-8')
        edited.append(path)
        if path.is_relative_to(RECORDS) and path.suffix == '.json':
            old = json.loads(text).get('commit', '')
            new = json.loads(updated).get('commit', '')
            if old != new and not run('cat-file', '-e', f'{old}^{{commit}}').returncode:
                flag_changed_code(path, old, new)
    for old, new in used.items():
        print(f'commit_refs: {old[:10]} is now {new[:10]}')
    if any(path.is_relative_to('benchmarks') for path in edited):
        refresh_tables()
    return edited


def refresh_tables() -> None:
    readme, script = Path('benchmarks/README.md'), Path('scripts/bench_tables.py')
    target = re.search(r'bench_tables\.py; target=([0-9a-f]+)', readme.read_text()) if readme.is_file() else None
    if target and script.is_file():
        subprocess.run([sys.executable, str(script), '--write', '--target', target[1]])


def finish(edited: list[Path]) -> None:
    if edited:
        print('commit_refs: commit the updated files:', *sorted(edited), sep='\n  ')


def post_rewrite(kind: str) -> int:
    mapping = dict(line.split()[:2] for line in sys.stdin if line.strip())
    state = [Path(git('rev-parse', '--git-path', name)) for name in ('rebase-merge', 'rebase-apply')]
    if kind == 'amend' and any(path.is_dir() for path in state):
        return 0  # The running rebase reports the final hash when it ends.
    if any((path / 'autostash').exists() for path in state):
        # Edits made now could conflict with the changes git is about to restore.
        print('commit_refs: git is restoring stashed changes; run `python3 scripts/commit_refs.py fix` '
              'if benchmark records name a rewritten commit')
        return 0
    finish(replace(mapping))
    return 0


def pre_push() -> int:
    revs = [line.split()[1] for line in sys.stdin if line.strip()]
    revs = [rev for rev in revs if rev.strip('0')]
    return report(unpublished({commit for rev in revs for commit in recorded(rev)}, revs))


def fix(pairs: list[str]) -> int:
    bad = unpublished(recorded(), ['HEAD'])
    mapping = {}
    for pair in pairs:
        old, _, new = pair.partition('=')
        named = [commit for commit in bad if len(old) >= 7 and commit.startswith(old)]
        if len(named) != 1:
            raise SystemExit(f'commit_refs: no unpublished benchmark commit matches {old!r}')
        mapping[named[0]] = git('rev-parse', '--verify', f'{new}^{{commit}}')
        if run('cat-file', '-e', f'{named[0]}^{{commit}}').returncode:
            print(f'commit_refs: {named[0][:10]} is not in this clone, so its code was not compared')
    mapping.update((old, new) for old in bad if old not in mapping and (new := successor(old)))
    finish(replace(mapping))
    missing = [commit for commit in bad if commit not in mapping]
    for commit in missing:
        print(f'commit_refs: no match for {commit[:10]}. Run `fix` in the clone that made it, '
              f'or name its replacement: fix {commit[:10]}=NEW', file=sys.stderr)
    return int(bool(missing))


def install_hooks() -> int:
    if run('config', '--get', 'core.hooksPath').stdout.strip():
        raise SystemExit('commit_refs: core.hooksPath is set; call this script from your own hooks')
    hooks = Path(git('rev-parse', '--path-format=absolute', '--git-common-dir')) / 'hooks'
    hooks.mkdir(parents=True, exist_ok=True)
    rewrite, push = hooks / 'post-rewrite', hooks / 'pre-push'
    if rewrite.exists() and MARKER not in rewrite.read_text():
        raise SystemExit(f'commit_refs: refusing to overwrite an unrelated hook: {rewrite}')
    text = push.read_text() if push.exists() else '#!/bin/sh\n'
    text = re.sub(rf'# {MARKER}:.*?# end {MARKER}\n', '', text, flags=re.S)
    first, _, rest = text.partition('\n')
    if not re.match(r'#!.*\b(sh|bash|dash)$', first):
        raise SystemExit(f'commit_refs: {push} is not a shell script; call `commit_refs.py pre-push` from it')
    for path, body in ((rewrite, POST_REWRITE), (push, f'{first}\n{PRE_PUSH}{rest}')):
        path.write_text(body)
        path.chmod(0o755)
        print(f'commit_refs: installed {path}')
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('install-hooks')
    commands.add_parser('check').add_argument('rev', nargs='?', default='HEAD')
    commands.add_parser('fix').add_argument('pairs', nargs='*', metavar='OLD=NEW')
    commands.add_parser('post-rewrite').add_argument('kind')
    commands.add_parser('pre-push')
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    if args.command == 'install-hooks':
        return install_hooks()
    os.chdir(git('rev-parse', '--show-toplevel'))
    if args.command == 'check':
        return report(unpublished(recorded(args.rev), [args.rev]))
    if args.command == 'fix':
        return fix(args.pairs)
    return post_rewrite(args.kind) if args.command == 'post-rewrite' else pre_push()


if __name__ == '__main__':
    raise SystemExit(main())
