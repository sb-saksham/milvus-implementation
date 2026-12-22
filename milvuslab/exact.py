"""Exact top-k search (the ground truth) and the recall of §7.1.

The ground truth is computed with torch, on its own code path: none of the indexes or strategies under test is
used to grade itself.
"""

import numpy as np
import torch

from .data import f32


def exact_topk(base, queries, k: int, *, metric: str = "l2", attribute=None, ranges=None, device="cpu",
               block: int = 262_144):
    """The exact k nearest base vectors of every query, in one pass over the base.

    metric: "l2" (squared Euclidean distance, smaller is nearer) or "ip" (inner product, larger is nearer).
    With `attribute` and `ranges` [(lo, hi), ...] it returns one answer per range, restricted to the rows whose
    attribute lies in [lo, hi] (the attribute-filtering query of §4.1). Returns (scores, ids), each of shape
    (nq, k), or lists of them, one per range. Rows that do not exist (fewer than k rows pass) have id -1.
    """
    q = torch.from_numpy(f32(queries)).to(device)
    q_norm = (q * q).sum(1)
    n_answers = 1 if ranges is None else len(ranges)
    worst = float("inf") if metric == "l2" else float("-inf")
    best_scores = [torch.full((len(q), k), worst, device=device) for _ in range(n_answers)]
    best_ids = [torch.full((len(q), k), -1, dtype=torch.long, device=device) for _ in range(n_answers)]
    for start in range(0, len(base), block):
        x = torch.from_numpy(f32(base[start:start + block])).to(device)
        scores = q @ x.T
        if metric == "l2":
            scores = (x * x).sum(1)[None, :] - 2 * scores + q_norm[:, None]
        ids = torch.arange(start, start + len(x), device=device)
        attr = None if attribute is None else torch.from_numpy(attribute[start:start + block]).to(device)
        for answer in range(n_answers):
            block_scores = scores
            if ranges is not None:
                lo, hi = ranges[answer]
                block_scores = scores.masked_fill(((attr < lo) | (attr > hi))[None, :], worst)
            merged = torch.cat([best_scores[answer], block_scores], dim=1)
            merged_ids = torch.cat([best_ids[answer], ids.expand(len(q), -1)], dim=1)
            top = torch.topk(merged, k, dim=1, largest=metric == "ip")
            best_scores[answer] = top.values
            best_ids[answer] = torch.gather(merged_ids, 1, top.indices).masked_fill(top.values == worst, -1)
    scores = [s.cpu().numpy() for s in best_scores]
    ids = [i.cpu().numpy() for i in best_ids]
    return (scores[0], ids[0]) if ranges is None else (scores, ids)


def vector_scorer(base, queries, metric: str = "l2"):
    """score(row, ids): the true squared distance (or inner product) between query `row` and the base rows `ids`."""
    def score(row, ids):
        x, q = np.asarray(base[np.sort(ids)], dtype=np.float64), np.asarray(queries[row], dtype=np.float64)
        values = ((x - q) ** 2).sum(1) if metric == "l2" else x @ q
        return values[np.argsort(np.argsort(ids))]
    return score


def recall(result_ids, truth_ids, truth_scores, score, *, larger_is_better: bool = False, valid=None,
           rtol: float = 1e-6):
    """|S ∩ S'| / |S| per query [paper §7.1], S the exact top-k and S' the returned ids. Returns one value per query.

    A returned id outside S still counts when its true score, recomputed here with `score(row, ids)`, ties the
    k-th exact score: SIFT has duplicate descriptors, so ties at the k-th place are real. Ids of -1, repeated
    ids, and ids for which `valid(ids)` is False (rows that fail the attribute constraint) never count.
    """
    out = np.zeros(len(truth_ids))
    for row in range(len(truth_ids)):
        truth = truth_ids[row][truth_ids[row] >= 0]
        ids = np.unique(result_ids[row])
        ids = ids[ids >= 0]
        if valid is not None:
            ids = ids[valid(ids)]
        if len(truth) == 0:
            out[row] = float(len(ids) == 0)
            continue
        hits = np.isin(ids, truth)
        if not hits.all():
            kth = float(truth_scores[row][len(truth) - 1])
            tol = rtol * max(abs(kth), 1.0)
            others = score(row, ids[~hits])
            hits[~hits] = (others >= kth - tol) if larger_is_better else (others <= kth + tol)
        out[row] = min(int(hits.sum()), len(truth)) / len(truth)
    return out
