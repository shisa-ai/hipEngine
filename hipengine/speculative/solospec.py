"""Proposal trees for SoloSpec, whose draft rows predict each position independently."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import heapq

import numpy as np


@dataclass(frozen=True, slots=True)
class Proposal:
    """A rooted tree in row order: the root, its likeliest chain, then the alternatives."""

    tokens: tuple[int, ...]
    parents: tuple[int, ...]
    chain: int  # Leading rows that form the likeliest chain, root included.

    def __post_init__(self) -> None:
        n = len(self.tokens)
        if not n or len(self.parents) != n or self.parents[0] != -1:
            raise ValueError('expected one root and a parent for every row')
        if any(not 0 <= parent < row for row, parent in enumerate(self.parents) if row):
            raise ValueError('parents must precede their children')
        if not 1 <= self.chain <= n or any(self.parents[r] != r - 1 for r in range(1, self.chain)):
            raise ValueError('the leading rows must form a chain')

    def depths(self) -> np.ndarray:
        depths = np.zeros(len(self.tokens), dtype=np.int64)
        for row, parent in enumerate(self.parents[1:], 1):
            depths[row] = depths[parent] + 1
        return depths

    def accept(self, choose: Callable[[int], int]) -> tuple[list[int], int]:
        """Rows on the path the target chooses, and its token after the last of them.

        ``choose(row)`` runs once per row of the path, in order, so a target that
        samples never draws for a rejected row.
        """
        path, token = [0], int(choose(0))
        for row in range(1, len(self.tokens)):
            # Children follow parents, so one pass visits the path in order.
            if self.parents[row] == path[-1] and self.tokens[row] == token:
                path.append(row)
                token = int(choose(row))
        return path, token


def chain(root: int, tokens: Sequence[int]) -> Proposal:
    n = len(tokens) + 1
    return Proposal((int(root), *map(int, tokens)), tuple(range(-1, n - 1)), n)


def plan_proposal(root: int, ids: np.ndarray, logits: np.ndarray, rows: int) -> Proposal:
    """The ``rows`` likeliest nodes given top-k ``ids`` and ``logits`` per following position.

    A node's score is the product of its tokens' probabilities. Every prefix of
    a node is at least as likely, so taking nodes in order keeps the tree closed.
    """
    if ids.ndim != 2 or logits.shape != ids.shape or rows < 1:
        raise ValueError('expected [positions, k] ids and logits and at least the root row')
    depth, k = ids.shape
    if rows == 1 or not depth:
        return Proposal((int(root),), (-1,), 1)
    p = np.exp(logits.astype(np.float64) - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    # (-score, level, parent, rank); parent is an index into ``nodes``.
    frontier = [(-p[0, 0], 0, -1, 0)]
    nodes: list[tuple[int, int, int]] = []
    while frontier and len(nodes) < rows - 1:
        score, level, parent, rank = heapq.heappop(frontier)
        index = len(nodes)
        nodes.append((level, parent, rank))
        if rank + 1 < k:
            heapq.heappush(frontier, (score / p[level, rank] * p[level, rank + 1], level, parent, rank + 1))
        if level + 1 < depth:
            heapq.heappush(frontier, (score * p[level + 1, 0], level + 1, index, 0))
    main, last = [], -1
    for index, (_, parent, rank) in enumerate(nodes):
        if parent == last and rank == 0:
            main.append(index)
            last = index
    kept = set(main)
    order = main + [i for i in range(len(nodes)) if i not in kept]
    row_of = {-1: 0, **{node: row for row, node in enumerate(order, 1)}}
    return Proposal(
        (int(root), *(int(ids[nodes[i][0], nodes[i][2]]) for i in order)),
        (-1, *(row_of[nodes[i][1]] for i in order)), len(main) + 1,
    )


def padded(proposal: Proposal, rows: int, token: int) -> Proposal:
    """Fill up to ``rows`` rows with ``token`` under the root, keeping one block shape."""
    spare = rows - len(proposal.tokens)
    if spare < 0:
        raise ValueError(f'proposal has {len(proposal.tokens)} rows, more than {rows}')
    return Proposal(proposal.tokens + (int(token),) * spare, proposal.parents + (0,) * spare, proposal.chain)


__all__ = ['Proposal', 'chain', 'padded', 'plan_proposal']
