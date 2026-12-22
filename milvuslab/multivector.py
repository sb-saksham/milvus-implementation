"""Multi-vector queries (§4.2, Figure 16): every entity has μ vectors and the score of an entity is a weighted sum of
its μ per-vector scores.

    vector fusion       one search of the aggregated query against the concatenated vectors (inner product only)
    NRA                 Fagin's no-random-access algorithm over one sorted stream per vector field
    iterative merging   Algorithm 2: top-k' searches per field, NRA's stopping test, k' doubled up to a threshold

Each vector field has its own index (faiss), and a "vector query" is one search of it. Scores here are distances
(smaller is better) for "l2" and inner products (larger is better) for "ip"; internally everything is a cost to
minimise (the inner product is negated), so one NRA serves both.
"""

import faiss
import numpy as np

from .data import f32


class Fields:
    """The μ vector fields of a collection, one exact (flat) index per field [assumption: the paper's experiment uses
    IVF_FLAT; a flat index keeps the comparison about the merging algorithms, not about index recall]."""

    def __init__(self, fields: list[np.ndarray], metric: str):
        self.fields, self.metric = [f32(f) for f in fields], metric
        self.indexes = []
        for f in self.fields:
            index = faiss.IndexFlatL2(f.shape[1]) if metric == "l2" else faiss.IndexFlatIP(f.shape[1])
            index.add(f)
            self.indexes.append(index)
        self.vector_queries = 0  # how many times the vector query processing ran

    def query(self, i: int, q: np.ndarray, k: int):
        """VectorQuery(q.v_i, D_i, k): the k best entities of field i for one query vector, as (costs, ids)."""
        self.vector_queries += 1
        scores, ids = self.indexes[i].search(q[None].astype(np.float32), k)
        return (scores[0] if self.metric == "l2" else -scores[0]), ids[0]

    def exact_scores(self, queries: list[np.ndarray], weights) -> np.ndarray:
        """The true weighted-sum cost of every entity for one query entity (the ground truth)."""
        total = 0.0
        for w, f, q in zip(weights, self.fields, queries):
            part = ((f - q) ** 2).sum(1) if self.metric == "l2" else -(f @ q)
            total = total + w * part
        return total


def fusion_index(fields: list[np.ndarray]) -> faiss.Index:
    """Vector fusion's data: each entity's μ vectors concatenated [e.v0, ..., e.v(μ-1)], searched by inner product."""
    concat = np.concatenate([f32(f) for f in fields], axis=1)
    index = faiss.IndexFlatIP(concat.shape[1])
    index.add(concat)
    return index


def fusion_search(index: faiss.Index, queries: list[np.ndarray], weights, k: int):
    """One search of the aggregated query [w0 × q.v0, ..., w(μ-1) × q.v(μ-1)] (§4.2). Returns the k ids."""
    aggregated = np.concatenate([w * q for w, q in zip(weights, queries)])[None].astype(np.float32)
    return index.search(aggregated, k)[1][0]


def nra_bounds(lists, weights, k: int):
    """Fagin's NRA bookkeeping over sorted lists [(costs, ids), ...], each read to its current depth.

    For an entity, the costs it has been seen with are known; an unseen field's cost is at least the last cost read
    from that list (the list is sorted). So its best possible total is a lower bound and, while a field is unseen, its
    worst possible total is unbounded. Returns (top-k ids by lower bound, determined): the top k are determined when
    k entities are fully seen and the largest of their exact totals is at most the lower bound of every other entity,
    seen or not.
    """
    mu = len(lists)
    last = [costs[-1] for costs, _ in lists]
    seen = {}
    for i, (costs, ids) in enumerate(lists):
        for c, e in zip(costs, ids):
            if e >= 0:
                seen.setdefault(int(e), [None] * mu)[i] = float(c)
    lower = {e: sum(w * (c if c is not None else last[i]) for i, (w, c) in enumerate(zip(weights, parts)))
             for e, parts in seen.items()}
    complete = {e: lower[e] for e, parts in seen.items() if all(c is not None for c in parts)}
    order = sorted(lower, key=lower.get)
    top = order[:k]
    if len(complete) < k:
        return np.array(top), False
    best = sorted(complete, key=complete.get)[:k]
    kth = complete[best[-1]]
    others = [lower[e] for e in lower if e not in best]
    unseen = sum(w * c for w, c in zip(weights, last))  # an entity in no list yet
    determined = all(kth <= v for v in others) and kth <= unseen
    return np.array(best if determined else top), determined


def nra(fields: Fields, queries, weights, k: int, depth: int):
    """NRA as the paper first tried it (§4.2): each field's results are a stream read one entity at a time, in
    parallel, until the top k are determined or `depth` entities have been read from every stream. Vector indexes
    have no getNext(): reading the stream to depth j takes a top-j vector query, so every access is a search
    [paper §4.2: "a full search is required to get the next result"]."""
    for j in range(1, depth + 1):
        lists = [fields.query(i, q, j) for i, q in enumerate(queries)]
        top, determined = nra_bounds(lists, weights, k)
        if determined:
            break
    return top


def iterative_merging(fields: Fields, queries, weights, k: int, threshold: int):
    """Algorithm 2: k' ← k; while k' < threshold: R_i ← VectorQuery(q.v_i, D_i, k') for every i; if k results are
    fully determined with NRA on all R_i, return them; else k' ← 2k'. Finally the top-k of the union."""
    k_prime, top = k, None
    while k_prime < threshold:
        lists = [fields.query(i, q, k_prime) for i, q in enumerate(queries)]
        top, determined = nra_bounds(lists, weights, k)
        if determined:
            return top
        k_prime *= 2
    if top is None:  # threshold <= k: one round at k
        top = nra_bounds([fields.query(i, q, k) for i, q in enumerate(queries)], weights, k)[0]
    return top  # line 9: the top k from the union of the last R_i
