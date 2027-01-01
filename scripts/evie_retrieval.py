"""Compare paired MaxSim rankings against relevance labels (one JSON row per query)."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


def _rank(scores: dict, relevant: set) -> tuple[int, set]:
    if not all(isinstance(s, (int, float)) and not isinstance(s, bool) and math.isfinite(s)
               for s in scores.values()):
        raise ValueError('expected finite scores')
    # Conservative tie handling: a tied distractor ranks before the relevant page.
    best = max(scores[p] for p in relevant)
    rank = 1 + sum(s >= best for p, s in scores.items() if p not in relevant)
    peak = max(scores.values())
    return rank, {p for p, s in scores.items() if s == peak}


def _summary(rows: list[dict]) -> dict:
    def metrics(arm):
        return {'top1': mean(r[arm] == 1 for r in rows), 'mrr': mean(1 / r[arm] for r in rows)}

    reference, candidate = metrics('reference'), metrics('candidate')
    return {'queries': len(rows), 'reference': reference, 'candidate': candidate,
            'passed': all(candidate[key] >= reference[key] for key in reference),
            'top1_agreement': mean(r['agree'] for r in rows),
            'lost': [r['query'] for r in rows if r['reference'] == 1 and r['candidate'] > 1]}


def compare(rows: list[dict]) -> dict:
    if len(rows) < 2 or len({r['query'] for r in rows}) != len(rows):
        raise ValueError('need distinct queries on a multi-page corpus')
    groups = defaultdict(list)
    results = []
    for row in rows:
        reference, candidate = row['reference'], row['candidate']
        if not isinstance(row['relevant'], list) or not row['relevant']:
            raise ValueError('missing relevance labels')
        relevant = set(row['relevant'])
        if not relevant < reference.keys() or reference.keys() != candidate.keys():
            raise ValueError('both arms need the same pages, including relevant pages and distractors')
        ref, ref_best = _rank(reference, relevant)
        cand, cand_best = _rank(candidate, relevant)
        result = {'query': row['query'], 'reference': ref, 'candidate': cand, 'agree': ref_best == cand_best}
        groups[row['group']].append(result)
        results.append(result)
    overall = _summary(results)
    slices = {name: _summary(group) for name, group in groups.items()}
    return {'overall': overall, 'groups': slices, 'ranks': results,
            'passed': overall['passed'] and all(group['passed'] for group in slices.values())}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scores', type=Path, help='paired scores and labels; see docs/model-cards/MODEL-EVIE.md')
    args = parser.parse_args()
    try:
        data = args.scores.read_bytes()
        result = compare([json.loads(line) for line in data.splitlines() if line.strip()])
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(f'invalid paired retrieval sample: {exc}')
    print(json.dumps({**result, 'scores_sha256': hashlib.sha256(data).hexdigest()}, indent=2))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
