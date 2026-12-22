"""Attribute filtering: the five strategies of §4.1 (Figure 4) and the selectivity sweep of §7.5 (Figure 14).

A query is a batch of query vectors with one attribute range [lo, hi]: "top-k similar vectors whose attribute is
in the range". The vector search is faiss's IVF_FLAT [paper §2.2: Milvus is built on Faiss]; the bitmap test of
strategy B is faiss's own `IDSelectorBitmap`. What this module adds is the paper's part: the five strategies, the
cost-based choice, and the attribute partitions.
"""

import math
import time
from dataclasses import dataclass

import faiss
import numpy as np
from faiss.contrib.exhaustive_search import knn_ground_truth

from .data import f32
from .exact import exact_topk, recall, vector_scorer

BLOCK = 262_144  # rows read at a time when adding to an index or scanning


class AttributeColumn:
    """An attribute column as §2.4 stores it: an array of <attribute value, row id> pairs sorted by the value."""

    def __init__(self, keys: np.ndarray, rows: np.ndarray):
        self.keys, self.row_ids = keys, rows

    @classmethod
    def build(cls, attribute: np.ndarray) -> "AttributeColumn":
        order = np.argsort(attribute, kind="stable")
        return cls(attribute[order], order)

    def span(self, lo: int, hi: int) -> tuple[int, int]:
        """Binary search [paper §4.1, strategy A]: the positions of the pairs whose value is in [lo, hi]."""
        return int(np.searchsorted(self.keys, lo, "left")), int(np.searchsorted(self.keys, hi, "right"))

    def count(self, lo: int, hi: int) -> int:
        start, stop = self.span(lo, hi)
        return stop - start

    def rows(self, lo: int, hi: int) -> np.ndarray:
        start, stop = self.span(lo, hi)
        return np.sort(self.row_ids[start:stop])  # in row order, so the vectors are read front to back

    def slice(self, start: int, stop: int) -> "AttributeColumn":
        return AttributeColumn(self.keys[start:stop], self.row_ids[start:stop])


@dataclass
class Collection:
    """Rows that are searched together: the whole dataset, or one attribute partition of strategy E."""
    column: AttributeColumn   # its rows, sorted by attribute
    index: faiss.Index        # IVF_FLAT over its rows; the ids it returns are row ids of the whole dataset
    lo: int                   # every row's attribute is in [lo, hi]
    hi: int

    @property
    def size(self) -> int:
        return len(self.column.keys)

    @property
    def bucket(self) -> float:
        """Vectors per IVF bucket on average: what one probed bucket costs to scan."""
        return self.size / self.index.nlist


@dataclass
class UnitCosts:
    """Seconds per (query x vector) of each access path, measured once on this machine by `calibrate`."""
    scan: float    # full scan of gathered rows (strategies A)
    ivf: float     # a vector met in a probed IVF bucket, distance computed (B when it passes the bitmap; C)
    check: float   # a vector met in a probed IVF bucket and rejected by the bitmap (B)
    fetch: float   # one more result kept by the vector search (C asks for theta*k of them)


def nlist_for(n: int, factor: float) -> int:
    """[official code] faiss's guideline for the number of IVF buckets: a multiple of sqrt(n) (4 to 16 below 1M)."""
    return max(1, int(factor * math.sqrt(n)))


def build_ivf_flat(base, rows, nlist: int, seed: int) -> faiss.Index:
    """An IVF_FLAT index [paper §3.1] over `rows` of `base` (all of them when None), keyed by row id."""
    dim = base.shape[1]
    index = faiss.IndexIVFFlat(faiss.IndexFlatL2(dim), dim, nlist)
    index.cp.seed = seed
    index.cp.min_points_per_centroid = 1  # silences faiss's small-sample warning; the clustering is the same
    rows = np.arange(len(base)) if rows is None else rows
    # k-means reads at most 256 points per centroid [official code: ClusteringParameters.max_points_per_centroid]
    sample = np.random.default_rng(seed).choice(len(rows), min(len(rows), 256 * nlist), replace=False)
    index.train(f32(base[np.sort(rows[sample])]))
    for start in range(0, len(rows), BLOCK):
        ids = rows[start:start + BLOCK]
        index.add_with_ids(f32(base[ids]), ids)
    return index


def partition_bounds(column: AttributeColumn, rho: int, low: int, high: int) -> list[tuple[int, int]]:
    """Splits the attribute domain [low, high] into `rho` ranges holding about the same number of rows.

    [paper §4.1] "we create the partitions offline based on historical data"; `rho` is "a parameter configured
    by users". The ranges do not overlap and cover the domain, like the paper's P0[1~100] ... P4[401~500].
    """
    cuts = [int(column.keys[len(column.keys) * j // rho]) for j in range(1, rho)]
    starts = sorted({low, *cuts})
    return [(start, (starts[j + 1] - 1) if j + 1 < len(starts) else high) for j, start in enumerate(starts)]


def overlapping(bounds: list[tuple[int, int]], lo: int, hi: int) -> list[tuple[int, bool]]:
    """[paper §4.1, strategy E] The partitions a query range must search, as (partition, covered).

    Only "the partitions whose attribute-ranges overlap with the query range" are searched; in a partition whose
    range "is covered by the query range" the attribute constraint is not checked.
    """
    return [(j, lo <= p_lo and p_hi <= hi) for j, (p_lo, p_hi) in enumerate(bounds) if p_lo <= hi and lo <= p_hi]


def _pad(scores, ids, k):
    """Pads a (nq, <k) answer to k columns with id -1 and an infinite distance."""
    if scores.shape[1] == k:
        return scores, ids
    pad = k - scores.shape[1]
    return (np.pad(scores, ((0, 0), (0, pad)), constant_values=np.inf),
            np.pad(ids, ((0, 0), (0, pad)), constant_values=-1))


class FilterLab:
    """One dataset with a random attribute, its global IVF_FLAT index, and its attribute partitions."""

    def __init__(self, base, attribute, *, low: int, high: int, rho: int, nlist_factor: float, theta: float,
                 seed: int = 0):
        self.base, self.attribute, self.theta = base, attribute, theta
        column = AttributeColumn.build(attribute)
        self.whole = Collection(column, build_ivf_flat(base, None, nlist_for(len(base), nlist_factor), seed), low, high)
        self.bounds = partition_bounds(column, rho, low, high)
        self.partitions = []
        for p_lo, p_hi in self.bounds:
            part = column.slice(*column.span(p_lo, p_hi))
            rows = np.sort(part.row_ids)
            self.partitions.append(Collection(part, build_ivf_flat(base, rows, nlist_for(len(rows), nlist_factor),
                                                                    seed), p_lo, p_hi))
        self.costs = None

    # ── the access paths ────────────────────────────────────────────────────────────────────────────────────
    def scan(self, rows: np.ndarray, queries, k: int):
        """Full scan: compares every query with every one of `rows`; exact."""
        if len(rows) == 0:
            return _pad(np.empty((len(queries), 0), np.float32), np.empty((len(queries), 0), np.int64), k)
        blocks = (f32(self.base[rows[start:start + BLOCK]]) for start in range(0, len(rows), BLOCK))
        scores, positions = knn_ground_truth(queries, blocks, min(k, len(rows)), ngpu=0)
        return _pad(scores, rows[positions], k)

    def bitmap(self, rows: np.ndarray) -> faiss.IDSelectorBitmap:
        """[paper §4.1, strategy B] "a bitmap of the resultant entity IDs", one bit per row of the dataset."""
        bits = np.zeros(len(self.attribute), dtype=bool)
        bits[rows] = True
        return faiss.IDSelectorBitmap(np.packbits(bits, bitorder="little"))

    @staticmethod
    def search(collection: Collection, queries, k: int, nprobe: int, selector=None):
        """The normal vector query processing: the nprobe nearest buckets of IVF_FLAT are scanned."""
        params = faiss.SearchParametersIVF(nprobe=int(min(nprobe, collection.index.nlist)), sel=selector)
        return collection.index.search(queries, k, params=params)

    # ── strategies A to D, on the whole dataset or inside one partition ─────────────────────────────────────
    def a(self, collection, queries, k, lo, hi):
        """Strategy A, attribute-first-vector-full-scan: binary search on the attribute, then scan every hit."""
        return self.scan(collection.column.rows(lo, hi), queries, k)

    def b(self, collection, queries, k, lo, hi, nprobe):
        """Strategy B, attribute-first-vector-search: bitmap of the hits, then vector search testing the bitmap."""
        return self.search(collection, queries, k, nprobe, self.bitmap(collection.column.rows(lo, hi)))

    def fetch(self, collection, k, lo, hi) -> int:
        """How many results strategy C asks the vector search for.

        [paper §4.1] "it searches for theta*k (theta > 1) results"; §7.5 sets theta = 1.1. [assumption] theta is
        applied to the k / (fraction of rows that pass) results that are needed for k of them to pass on
        average: with theta*k literally, at most 1.1*k*(1 - selectivity) results can pass and the recall of
        Figure 14's scenarios (>= 0.95) is out of reach beyond a selectivity of about 0.14.
        """
        passing = max(collection.column.count(lo, hi), 1)
        return int(min(math.ceil(self.theta * k * collection.size / passing), collection.size, 1 << 20))

    def c(self, collection, queries, k, lo, hi, nprobe):
        """Strategy C, vector-first-attribute-full-scan: vector search first, then check every result's attribute."""
        scores, ids = self.search(collection, queries, self.fetch(collection, k, lo, hi), nprobe)
        attribute = self.attribute[np.maximum(ids, 0)]
        passes = (ids >= 0) & (attribute >= lo) & (attribute <= hi)
        keep = np.argsort(~passes, axis=1, kind="stable")[:, :k]  # the first k that pass, nearest first
        passes = np.take_along_axis(passes, keep, 1)
        return _pad(np.where(passes, np.take_along_axis(scores, keep, 1), np.inf),
                    np.where(passes, np.take_along_axis(ids, keep, 1), -1), k)

    def estimate(self, collection, n_queries, k, lo, hi, nprobe_b, nprobe_c) -> dict:
        """[paper §4.1, strategy D; ref. 65] The estimated seconds of A, B and C for this query batch.

        [assumption] The paper gives no formulas. Each estimate is (vectors the strategy reads) x (the measured
        seconds per vector of its access path); the number of vectors comes from statistics only: the count of
        rows in the range (a binary search) and the average bucket size.
        """
        passing = collection.column.count(lo, hi)
        fraction = passing / max(collection.size, 1)
        probed_b = min(nprobe_b, collection.index.nlist) * collection.bucket
        probed_c = min(nprobe_c, collection.index.nlist) * collection.bucket
        u = self.costs
        return {"A": n_queries * passing * u.scan,
                "B": n_queries * probed_b * (fraction * u.ivf + (1 - fraction) * u.check),
                "C": n_queries * (probed_c * u.ivf + self.fetch(collection, k, lo, hi) * u.fetch)}

    def d(self, collection, queries, k, lo, hi, nprobe_b, nprobe_c, menu="ABC"):
        """Strategy D, cost-based: estimates A, B and C and runs the one with the least cost. Returns its name too."""
        estimates = self.estimate(collection, len(queries), k, lo, hi, nprobe_b, nprobe_c)
        choice = min(menu, key=estimates.get)
        if choice == "A":
            return (*self.a(collection, queries, k, lo, hi), choice)
        if choice == "B":
            return (*self.b(collection, queries, k, lo, hi, nprobe_b), choice)
        return (*self.c(collection, queries, k, lo, hi, nprobe_c), choice)

    # ── strategy E ──────────────────────────────────────────────────────────────────────────────────────────
    def e(self, queries, k, lo, hi, nprobe, menu="ABC"):
        """Strategy E, partition-based [paper §4.1]: only the overlapping partitions are searched.

        A covered partition gets a plain vector search with no attribute check; a partition the range cuts gets
        the cost-based approach (strategy D) inside it. The per-partition answers are merged into the top-k.
        [assumption] One `nprobe` serves every partition, and D's options B and C inside a partition.
        """
        scores, ids = [], []
        for j, covered in overlapping(self.bounds, lo, hi):
            part = self.partitions[j]
            if covered:
                part_scores, part_ids = self.search(part, queries, k, nprobe)
            else:
                part_scores, part_ids, _ = self.d(part, queries, k, lo, hi, nprobe, nprobe, menu)
            scores.append(part_scores)
            ids.append(part_ids)
        if not scores:
            return _pad(np.empty((len(queries), 0), np.float32), np.empty((len(queries), 0), np.int64), k)
        scores, ids = np.concatenate(scores, 1), np.concatenate(ids, 1)
        scores = np.where(ids >= 0, scores, np.inf)
        top = np.argsort(scores, axis=1, kind="stable")[:, :k]
        return np.take_along_axis(scores, top, 1), np.take_along_axis(ids, top, 1)

    # ── the cost model's constants ──────────────────────────────────────────────────────────────────────────
    def calibrate(self, queries, k: int, repeats: int = 3) -> UnitCosts:
        """Measures the four unit costs of `estimate` on this machine (the best of `repeats` runs each)."""
        whole, n = self.whole, len(queries)

        def best(run):
            times = []
            for _ in range(repeats):
                start = time.perf_counter()
                run()
                times.append(time.perf_counter() - start)
            return min(times)

        rows = np.sort(whole.column.row_ids[:max(k, whole.size // 10)])  # the tenth of the rows with the lowest attribute
        nprobe = max(1, whole.index.nlist // 16)
        probed = n * nprobe * whole.bucket
        nothing = self.bitmap(np.empty(0, dtype=np.int64))
        big = int(min(20 * k, whole.size))
        t_small = best(lambda: self.search(whole, queries, k, nprobe))
        t_big = best(lambda: self.search(whole, queries, big, nprobe))
        self.costs = UnitCosts(
            scan=best(lambda: self.scan(rows, queries, k)) / (n * len(rows)),
            ivf=t_small / probed,
            check=best(lambda: self.search(whole, queries, k, nprobe, nothing)) / probed,
            fetch=max(t_big - t_small, 0.0) / (n * (big - k)))
        return self.costs


def selectivity_ranges(selectivity: float, low: int, high: int, count: int, rng) -> list[tuple[int, int]]:
    """`count` random ranges that a fraction `selectivity` of a uniform attribute fails [paper §7.5, after ref. 65]."""
    width = max(1, round((1 - selectivity) * (high - low + 1)))
    return [(int(start), int(start) + width - 1) for start in rng.integers(low, high - width + 2, size=count)]


def tune_nprobe(run, grade, target: float, nlist: int) -> tuple[int, float]:
    """The smallest nprobe (powers of two up to nlist) whose mean recall reaches `target`, and that recall."""
    grid = sorted({min(2 ** j, nlist) for j in range(nlist.bit_length() + 1)})
    for nprobe in grid:
        achieved = grade(run(nprobe))
        if achieved >= target:
            break
    return nprobe, achieved


def sweep(lab: FilterLab, *, k: int, target: float, selectivities, tune_queries, eval_queries, n_ranges: int,
          rounds: int, seed: int = 0, device: str = "cpu", log=print) -> dict:
    """The experiment of Figure 14: every strategy at every selectivity, tuned to the same recall target.

    For each selectivity, `n_ranges` random ranges are drawn for tuning and `n_ranges` others for the
    measurement. The nprobe of B, C and E is the smallest that reaches `target` on the tuning queries
    [assumption: the paper's "recall >= 0.95" scenario does not say how its parameters were set]; A has no
    parameter and D uses B's and C's. Times and recalls are then measured on the evaluation queries and ranges:
    `rounds` rounds, every strategy once per round and selectivity in rotating order (paired timing).
    """
    rng = np.random.default_rng(seed)
    low, high = lab.whole.lo, lab.whole.hi
    tune_ranges = [selectivity_ranges(s, low, high, n_ranges, rng) for s in selectivities]
    eval_ranges = [selectivity_ranges(s, low, high, n_ranges, rng) for s in selectivities]
    flat = lambda nested: [r for ranges in nested for r in ranges]
    truth = {}
    for name, queries, ranges in (("tune", tune_queries, tune_ranges), ("eval", eval_queries, eval_ranges)):
        scores, ids = exact_topk(lab.base, queries, k, attribute=lab.attribute, ranges=flat(ranges), device=device)
        truth[name] = [list(zip(scores[i * n_ranges:(i + 1) * n_ranges], ids[i * n_ranges:(i + 1) * n_ranges]))
                       for i in range(len(selectivities))]

    def recalls(answer, queries, ranges, truths):
        """Recall of every query of every range; answer(lo, hi) -> (scores, ids)."""
        out = []
        for (lo, hi), (truth_scores, truth_ids) in zip(ranges, truths):
            ids = answer(lo, hi)[1]
            valid = lambda rows: (lab.attribute[rows] >= lo) & (lab.attribute[rows] <= hi)
            out.append(recall(ids, truth_ids, truth_scores, vector_scorer(lab.base, queries), valid=valid))
        return np.concatenate(out)

    whole, nlist_part = lab.whole, max(part.index.nlist for part in lab.partitions)
    lab.calibrate(tune_queries, k)
    result = {"selectivities": list(selectivities), "k": k, "target": target, "nprobe": {s: [] for s in "BCE"},
              "pass_fraction": [], "partitions_searched": [], "partitions_covered": [], "d_choice": [],
              "recall": {s: [] for s in "ABCDE"}, "a_recall_min": 1.0, "e_exhaustive_recall_min": 1.0,
              "seconds": {s: np.zeros((rounds, len(selectivities))) for s in "ABCDE"}, "costs": lab.costs}
    arms = []
    for i, selectivity in enumerate(selectivities):
        t_ranges, t_truth = tune_ranges[i], truth["tune"][i]
        grade = lambda fn: float(recalls(fn, tune_queries, t_ranges, t_truth).mean())
        nb, _ = tune_nprobe(lambda p: (lambda lo, hi: lab.b(whole, tune_queries, k, lo, hi, p)), grade, target,
                            whole.index.nlist)
        nc, _ = tune_nprobe(lambda p: (lambda lo, hi: lab.c(whole, tune_queries, k, lo, hi, p)), grade, target,
                            whole.index.nlist)
        ne, _ = tune_nprobe(lambda p: (lambda lo, hi: lab.e(tune_queries, k, lo, hi, p)), grade, target, nlist_part)
        for strategy, nprobe in zip("BCE", (nb, nc, ne)):
            result["nprobe"][strategy].append(nprobe)
        ranges = eval_ranges[i]
        arms.append({
            "A": lambda lo, hi: lab.a(whole, eval_queries, k, lo, hi),
            "B": lambda lo, hi, nb=nb: lab.b(whole, eval_queries, k, lo, hi, nb),
            "C": lambda lo, hi, nc=nc: lab.c(whole, eval_queries, k, lo, hi, nc),
            "D": lambda lo, hi, nb=nb, nc=nc: lab.d(whole, eval_queries, k, lo, hi, nb, nc),
            "E": lambda lo, hi, ne=ne: lab.e(eval_queries, k, lo, hi, ne)})
        per_query = {s: recalls(arms[i][s], eval_queries, ranges, truth["eval"][i]) for s in "ABCDE"}
        for strategy in "ABCDE":
            result["recall"][strategy].append(float(per_query[strategy].mean()))
        result["a_recall_min"] = min(result["a_recall_min"], float(per_query["A"].min()))
        exhaustive = recalls(lambda lo, hi: lab.e(eval_queries, k, lo, hi, nlist_part, menu="AB"), eval_queries,
                             ranges, truth["eval"][i])
        result["e_exhaustive_recall_min"] = min(result["e_exhaustive_recall_min"], float(exhaustive.min()))
        plans = [overlapping(lab.bounds, lo, hi) for lo, hi in ranges]
        result["partitions_searched"].append(float(np.mean([len(plan) for plan in plans])))
        result["partitions_covered"].append(float(np.mean([sum(c for _, c in plan) for plan in plans])))
        result["pass_fraction"].append(float(np.mean([whole.column.count(lo, hi) for lo, hi in ranges]) / whole.size))
        result["d_choice"].append("".join(lab.d(whole, eval_queries[:1], k, lo, hi, nb, nc)[2] for lo, hi in ranges))
        log(f"selectivity {selectivity:<4}: nprobe B {nb:>5} C {nc:>5} E {ne:>4} | D runs {result['d_choice'][-1]} | "
            f"recall " + "  ".join(f"{s} {result['recall'][s][-1]:.3f}" for s in "ABCDE"))

    for round_no in range(rounds):
        for i in range(len(selectivities)):
            order = "ABCDE"[round_no % 5:] + "ABCDE"[:round_no % 5]
            for strategy in order:
                start = time.perf_counter()
                for lo, hi in eval_ranges[i]:
                    arms[i][strategy](lo, hi)
                result["seconds"][strategy][round_no, i] = time.perf_counter() - start
    return result


def sweep_metrics(result: dict, prefix: str = "filter") -> dict:
    """The measurements the claims' rules read, from one sweep. Ratios are taken round by round, then the median."""
    seconds = result["seconds"]
    med = {s: np.median(seconds[s], axis=0) for s in "ABCDE"}
    d_over_e = np.median(seconds["D"] / seconds["E"], axis=0)
    best_abc = np.minimum(np.minimum(seconds["A"], seconds["B"]), seconds["C"])
    spread = lambda values: math.log(values.max() / values.min())
    first, last = 0, len(result["selectivities"]) - 1
    return {
        f"{prefix}_e_speedup_over_d_max": float(d_over_e.max()),
        f"{prefix}_e_recall_minus_d_recall_min": float(np.min(np.array(result["recall"]["E"])
                                                              - np.array(result["recall"]["D"]))),
        f"{prefix}_a_time_sel0_over_sel99": float(np.median(seconds["A"][:, first] / seconds["A"][:, last])),
        f"{prefix}_b_logspread_over_a_logspread": spread(med["B"]) / spread(med["A"]),
        f"{prefix}_d_time_over_best_abc_max": float(np.median(seconds["D"] / best_abc, axis=0).max()),
        f"{prefix}_a_recall_min": result["a_recall_min"],
        f"{prefix}_e_exhaustive_recall_min": result["e_exhaustive_recall_min"],
    }


def paper_partition_example() -> dict:
    """The worked example of §4.1: P0[1~100] ... P4[401~500] and the query range [50~250]."""
    bounds = [(1, 100), (101, 200), (201, 300), (301, 400), (401, 500)]
    plan = overlapping(bounds, 50, 250)
    return {"searched": [f"P{j}" for j, _ in plan], "no_attribute_check": [f"P{j}" for j, covered in plan if covered]}
