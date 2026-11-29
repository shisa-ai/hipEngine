#!/usr/bin/env python3
"""Read-only git evidence collector. Findings are leads, never automated verdicts."""
import argparse
import collections
import datetime as dt
import json
import pathlib
import re
import subprocess
import sys

RULES = {
    'fix_or_rework': r'\b(fix|regression|revert|repair|incorrect|broken|bug|dead code|silent(?:ly)?|wrong|unreachable)\b',
    'admission_or_fallback': r'\b(allowlist|whitelist|fingerprint|certif(?:y|ied|ication)|unsupported|fallback|decline|reject|admission|guard|gate|experimental)\b',
    'test_weakening': r'\b(xfail|skipif|pytest\.skip|allow_mismatch|allow_failure|continue-on-error|strict\s*=\s*False|atol|rtol)\b',
    'resource_or_hotpath': r'\b(hipcc|clang\+\+|ctypes\.CDLL|hipMalloc|hipFree|hipDeviceSynchronize|synchronize|subprocess|workspace|scratch)\b',
    'benchmark_validity': r'\b(non.finite|NaN|denominator|stale|route engagement|fallback|baseline|mismatch|incorrect|wrong|self.comparison)\b',
    'completion_claim': r'\b(done|completed|fully implemented|production.ready|all tests pass|certified|promoted|enabled by default)\b',
    'attribution_mention': r'\b(opus|sonnet|codex|gpt[- ]?[456]|gemini|fable|claude|deepseek|qwen|co-authored-by)\b',
}
COMPILED = {k: re.compile(v, re.I) for k,v in RULES.items()}


def git(repo, *args):
    p = subprocess.run(['git','-C',str(repo),*args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if p.returncode:
        raise RuntimeError(f'git {args!r}: {p.stderr.decode(errors="replace").strip()}')
    return p.stdout


def kind(path):
    if path.startswith(('worklog/', 'campaign-artifacts/')): return 'worklog_or_campaign'
    if path.startswith(('tests/', 'fixtures/')): return 'test'
    if path.startswith(('benchmarks/',)): return 'benchmark'
    if path.startswith(('docs/',)) or path.lower().endswith('.md'): return 'documentation'
    if path.startswith(('audit/', '.github/workflows/')): return 'audit_ci'
    if path.startswith(('hipengine/', 'kernels/')): return 'product'
    if path.startswith(('scripts/', 'tools/')): return 'tooling'
    return 'other'


def delta_lines(patch):
    path = None
    old_line = new_line = 0
    for line in patch.splitlines():
        if line.startswith('diff --git '): path = None
        elif line.startswith('+++ '): path = line[4:].removeprefix('b/')
        elif line.startswith('@@ '):
            m = re.match(r'@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@', line)
            if m: old_line,new_line=map(int,m.groups())
        elif path and line.startswith('+') and not line.startswith('+++'):
            yield path,'added',new_line,line[1:]; new_line += 1
        elif path and line.startswith('-') and not line.startswith('---'):
            yield path,'removed',old_line,line[1:]; old_line += 1
        elif path and line.startswith(' '): old_line += 1; new_line += 1


def collect(repo, output, since, until, ref):
    output.mkdir(parents=True, exist_ok=True)
    # Filter the full reachable history by committer time, not commit subject or agent label.
    # --since-as-filter avoids early traversal cutoff on non-monotonic dates.
    head = git(repo,'rev-parse','--verify',ref+'^{commit}').decode().strip()
    raw = git(repo,'log','--since-as-filter='+since,'--until='+until,'--format=%H',head)
    hashes = raw.decode().splitlines()
    stats = collections.Counter()
    missing = []
    with (output/'commits.jsonl').open('w',encoding='utf-8') as out, (output/'leads.jsonl').open('w',encoding='utf-8') as leads:
        for sha in hashes:
            try:
                fields=git(repo,'show','-s','--format=%H%x00%P%x00%aI%x00%cI%x00%an%x00%ae%x00%B',sha).decode(errors='replace').split('\x00',6)
                _,parents,author_date,committer_date,author,email,message=fields
                parents=parents.split()
                base=parents[0] if parents else None
                args=['diff','--no-ext-diff','--no-renames','--numstat','-z',base,sha] if parents else ['diff-tree','--root','--no-commit-id','--no-renames','-r','--numstat','-z',sha]
                records=git(repo,*args).decode(errors='replace').split('\x00')
                files=[]
                for rec in records:
                    if not rec: continue
                    a,d,path=rec.split('\t',2)
                    files.append({'path':path,'kind':kind(path),'added':int(a) if a.isdigit() else None,'deleted':int(d) if d.isdigit() else None})
                patch_args=['diff','--no-ext-diff','--no-renames','--no-color','-U0',base,sha] if parents else ['show','--format=','--no-ext-diff','--no-renames','--no-color','-U0',sha]
                patch=git(repo,*patch_args).decode(errors='replace')
                hits=collections.Counter(); examples=collections.defaultdict(list)
                for path,side,line,content in delta_lines(patch):
                    for rule,pat in COMPILED.items():
                        if pat.search(content):
                            hits[rule]+=1
                            if len(examples[rule])<12: examples[rule].append({'path':path,'side':side,'line':line,'text':content[:400]})
                subject=message.splitlines()[0] if message.splitlines() else ''
                msg_matches=[r for r,p in COMPILED.items() if p.search(message)]
                entry={'sha':sha,'parents':parents,'author_date':author_date,'committer_date':committer_date,'author':author,'author_email':email,'subject':subject,'message':message.strip(),'files':files,'message_matches':msg_matches,'diff_match_counts':dict(hits)}
                out.write(json.dumps(entry,ensure_ascii=True)+'\n')
                stats['commits_processed']+=1
                stats['merge_commits']+=len(parents)>1
                for f in files: stats['file_changes_'+f['kind']]+=1
                for rule in sorted(set(hits)|set(msg_matches)):
                    stats['candidate_commits_'+rule]+=1
                    leads.write(json.dumps({'sha':sha,'subject':subject,'rule':rule,'message_match':rule in msg_matches,'diff_match_count':hits[rule],'examples':examples[rule],'status':'unreviewed'},ensure_ascii=True)+'\n')
            except (RuntimeError,ValueError) as e:
                missing.append({'sha':sha,'error':str(e)})
    manifest={'schema':1,'repo':str(repo),'ref':ref,'resolved_head':head,'since':since,'until':until,'date_basis':'committer date; git log filters','diff_basis':'first parent for merge commits; do not sum merge and branch changes as independent work','history_scope':'all commits reachable from resolved ref, not all local branches','commits_enumerated':len(hashes),'counts':dict(stats),'failed_commits':missing,'warning':'Keyword candidates are not findings. Attribution mentions do not identify authorship. No benchmark or test was executed. Raw messages and excerpts may contain private information.'}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(manifest,indent=2))
    return 1 if missing else 0


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=pathlib.Path,default=pathlib.Path('.'))
    p.add_argument('--output',type=pathlib.Path,required=True)
    p.add_argument('--ref',default='HEAD')
    p.add_argument('--since',required=True,help='Absolute ISO date/time with timezone recommended')
    p.add_argument('--until',required=True,help='Absolute ISO date/time with timezone recommended')
    a=p.parse_args()
    return collect(a.repo.resolve(),a.output,a.since,a.until,a.ref)

if __name__=='__main__': sys.exit(main())
