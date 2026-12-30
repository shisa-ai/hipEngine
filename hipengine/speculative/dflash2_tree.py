"""Compile the likeliest reachable DFlash2 edges into a target verification batch."""

import heapq

import numpy as np

from hipengine.speculative.generic import TreeDraftRequest, compile_tree_draft
from hipengine.speculative.interfaces import TargetVerifyBatch


def proposal_tree(ids: np.ndarray, scores: np.ndarray, *, anchor: int, position: int,
                  budget: int, calibrated: bool = False, select=None) -> TargetVerifyBatch:
    """Select a prefix-closed tree from one request's conditional logits.

    ``scores[d,p,c]`` conditions column c on predecessor column p, not on
    the ordinal of a node in the flattened tree. All root edges use p=0.
    The priority is cumulative probability; break ties by parent and
    selector column so replay is independent of wall-clock timing.
    A full-width selector returns tokens, rooted parent rows and depths,
    or None to leave the entire decision to the reference heap.
    """
    if ids.ndim != 2 or scores.shape != (*ids.shape, ids.shape[1]):
        raise ValueError('expected [depth, k] IDs and [depth, k, k] scores')
    depth, k = ids.shape
    if select is not None and not calibrated and budget == depth == 15 and k == 16:
        selected = select(ids, scores)
        if selected is not None:
            # The selector already numbers parents from the root. Do not
            # renumber them through a candidate-only batch and back again.
            tokens, parents, depths = selected
            pos = int(position)
            return TargetVerifyBatch(
                request_ids=(0,), tokens=(int(anchor), *tokens),
                positions=(pos, *(pos + d for d in depths)), row_to_request=(0,) * 16,
                parent_rows=(-1, *parents), root_rows=(0,), candidate_rows=tuple(range(1, 16)),
                draft_depths=(0, *depths), active_mask=(True,) * 16, mode='verify_tree',
            )
    if budget < 1 or not depth or not k or not np.isfinite(scores).all():
        raise ValueError('expected finite scores, nonempty candidates and a positive budget')
    if not np.issubdtype(ids.dtype, np.integer) or np.any(ids < 0):
        raise ValueError('expected nonnegative integer candidate IDs')
    if np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0):
        raise ValueError('duplicate token within one candidate row')
    logits = scores.astype(np.float64)
    logits -= logits.max(axis=2, keepdims=True)
    probabilities = np.exp(logits)
    probabilities /= probabilities.sum(axis=2, keepdims=True)
    if calibrated:
        # Ratio of observed top-1 hits to predicted confidence on canonical
        # Glimmer requests, pooled by depth. Missing mass means no match.
        probabilities[1:3] *= .835
        probabilities[3:] *= .758
    frontier = [(-float(p), -1, col, 0) for col, p in enumerate(probabilities[0, 0])]
    heapq.heapify(frontier)
    tokens, parents = [], []
    for index in range(budget):
        if not frontier:
            raise ValueError('budget exceeds available paths in the draft block')
        negative_p, parent, col, level = heapq.heappop(frontier)
        # Charge the fourth and later candidates for their extra verify cost.
        if calibrated and index >= 3 and -negative_p < (.13 if index == 3 else .20):
            break
        tokens.append(int(ids[level, col]))
        parents.append(parent)
        if index + 1 < budget and level + 1 < depth:
            for child, p in enumerate(probabilities[level + 1, col]):
                heapq.heappush(frontier, (negative_p * float(p), index, child, level + 1))
    request = TreeDraftRequest(0, position, tuple(tokens), tuple(parents))
    draft = compile_tree_draft([request], max_verifier_rows=budget, resident_slots={0: 0}, cycle_id=0)
    return TargetVerifyBatch.from_draft(draft, root_tokens=(anchor,), root_positions=(position,))
