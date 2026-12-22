"""Dynamic data management (§2.3) and snapshot isolation (§5.2), as an LSM-style store of vectors.

    insert / delete   go to the MemTable; a delete is out of place: a tombstone, the old vector stays where it is
    flush             the MemTable becomes an immutable segment
    merge             tiered: segments of approximately equal size are merged until a size limit; the merge drops
                      vectors that tombstones have deleted
    snapshot          the set of segments (and a frozen MemTable) at the moment a query starts; later updates make
                      new snapshots and never change an old one
    gc                a segment that merging made obsolete is deleted only when no snapshot references it

Every insert and delete gets a logical time, so a snapshot sees exactly the rows that were live when it was taken.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Segment:
    id: int
    ids: np.ndarray        # entity ids of the rows
    vectors: np.ndarray
    times: np.ndarray      # the logical time each row was inserted
    tombstones: tuple      # (entity id, time) deletes recorded in this segment
    sources: tuple = ()    # the segments a merge built this one from

    @property
    def size(self) -> int:
        return len(self.ids)


@dataclass
class Snapshot:
    time: int
    segments: tuple
    memtable: tuple        # (ids, vectors, times) frozen at the snapshot
    tombstones: tuple
    released: bool = False

    def live(self):
        """(ids, vectors) visible in this snapshot: inserted at or before its time, and not deleted after the insert."""
        deleted = defaultdict(list)
        for entity, t in self.tombstones + tuple(x for s in self.segments for x in s.tombstones):
            if t <= self.time:
                deleted[entity].append(t)
        latest = {}
        parts = [(s.ids, s.vectors, s.times) for s in self.segments] + [self.memtable]
        for ids, vectors, times in parts:
            for entity, vector, t in zip(ids, vectors, times):
                entity, t = int(entity), int(t)
                if t > self.time or any(d > t for d in deleted.get(entity, ())):
                    continue
                if entity not in latest or latest[entity][1] < t:  # an id re-inserted later wins
                    latest[entity] = (vector, t)
        ids = np.array(sorted(latest), dtype=np.int64)
        vectors = np.array([latest[e][0] for e in ids], dtype=np.float32).reshape(len(ids), -1)
        return ids, vectors


class LSMStore:
    def __init__(self, dim: int, memtable_limit: int, merge_factor: int, size_limit: int):
        self.dim, self.memtable_limit = dim, memtable_limit
        self.merge_factor, self.size_limit = merge_factor, size_limit
        self.clock, self.next_segment = 0, 1
        self.mem_ids, self.mem_vectors, self.mem_times, self.mem_tombstones = [], [], [], []
        self.segments = []            # the current version
        self.disk = {}                # segment id -> Segment: what is stored, including obsolete segments
        self.obsolete = set()
        self.refs = Counter()         # segment id -> live snapshots that reference it
        self.merges, self.collected = [], []

    def _tick(self) -> int:
        self.clock += 1
        return self.clock

    def insert(self, entity: int, vector):
        self.mem_ids.append(entity)
        self.mem_vectors.append(np.asarray(vector, dtype=np.float32))
        self.mem_times.append(self._tick())
        if len(self.mem_ids) >= self.memtable_limit:
            self.flush()

    def delete(self, entity: int):
        self.mem_tombstones.append((entity, self._tick()))

    def flush(self):
        """The MemTable becomes an immutable segment, then the merge policy runs."""
        if not self.mem_ids and not self.mem_tombstones:
            return None
        segment = Segment(self.next_segment, np.array(self.mem_ids, dtype=np.int64),
                          np.array(self.mem_vectors, dtype=np.float32).reshape(-1, self.dim),
                          np.array(self.mem_times, dtype=np.int64), tuple(self.mem_tombstones))
        self.next_segment += 1
        self.disk[segment.id] = segment
        self.segments.append(segment)
        self.mem_ids, self.mem_vectors, self.mem_times, self.mem_tombstones = [], [], [], []
        self.merge()
        return segment

    def _tier(self, size: int) -> int:
        """Segments within a factor merge_factor of each other share a tier: "approximately equal sizes"."""
        tier, limit = 0, self.memtable_limit
        while size > limit:
            tier, limit = tier + 1, limit * self.merge_factor
        return tier

    def merge(self):
        """Tiered merge: whenever merge_factor segments share a tier and their merged size stays within the size
        limit, they are merged into one; the merge drops rows that tombstones of the current version delete."""
        merged_any = True
        while merged_any:
            merged_any = False
            tiers = defaultdict(list)
            for s in self.segments:
                tiers[self._tier(s.size)].append(s)
            for tier in sorted(tiers):
                group = tiers[tier][:self.merge_factor]
                if len(group) < self.merge_factor or sum(s.size for s in group) > self.size_limit:
                    continue
                deletes = defaultdict(list)
                for s in self.segments:
                    for entity, t in s.tombstones:
                        deletes[entity].append(t)
                keep = [(i, v, t) for s in group for i, v, t in zip(s.ids, s.vectors, s.times)
                        if not any(d > t for d in deletes.get(int(i), ()))]
                segment = Segment(self.next_segment, np.array([i for i, _, _ in keep], dtype=np.int64),
                                  np.array([v for _, v, _ in keep], dtype=np.float32).reshape(-1, self.dim),
                                  np.array([t for _, _, t in keep], dtype=np.int64),
                                  tuple(x for s in group for x in s.tombstones), tuple(s.id for s in group))
                self.next_segment += 1
                self.disk[segment.id] = segment
                self.segments = [s for s in self.segments if s not in group] + [segment]
                self.obsolete.update(s.id for s in group)
                self.merges.append({"inputs": [s.size for s in group], "output": segment.size,
                                    "dropped": sum(s.size for s in group) - segment.size})
                merged_any = True
                break
        self.gc()

    def snapshot(self) -> Snapshot:
        """What a query starting now works on; it holds a reference to every segment it lists."""
        snap = Snapshot(self.clock, tuple(self.segments),
                        (np.array(self.mem_ids, dtype=np.int64), np.array(self.mem_vectors, dtype=np.float32).reshape(-1, self.dim),
                         np.array(self.mem_times, dtype=np.int64)), tuple(self.mem_tombstones))
        for s in snap.segments:
            self.refs[s.id] += 1
        return snap

    def release(self, snap: Snapshot):
        if not snap.released:
            snap.released = True
            for s in snap.segments:
                self.refs[s.id] -= 1
            self.gc()

    def gc(self):
        """Deletes the obsolete segments no snapshot references."""
        for sid in sorted(self.obsolete):
            if self.refs[sid] == 0:
                self.obsolete.discard(sid)
                del self.disk[sid]
                self.collected.append(sid)


def search(snap: Snapshot, query, k: int) -> np.ndarray:
    """Exact top-k (squared Euclidean distance) over the rows a snapshot sees."""
    ids, vectors = snap.live()
    if len(ids) == 0:
        return ids
    d = ((vectors - np.asarray(query, dtype=np.float32)) ** 2).sum(1)
    return ids[np.argsort(d, kind="stable")[:k]]


def checks(dim: int = 8, n_ops: int = 3000, seed: int = 0) -> dict:
    """The five properties claim c12 states, each checked on this store after random inserts, deletes and flushes."""
    rng = np.random.default_rng(seed)
    out = {}

    # 1. a search on the newest snapshot sees exactly the live set (a plain dict replaying the same operations)
    store, truth = LSMStore(dim, memtable_limit=64, merge_factor=4, size_limit=2048), {}
    for _ in range(n_ops):
        entity = int(rng.integers(0, 800))
        if rng.random() < 0.8:
            vector = rng.random(dim, dtype=np.float32)
            store.insert(entity, vector)
            truth[entity] = vector
        else:
            store.delete(entity)
            truth.pop(entity, None)
    snap = store.snapshot()
    ids, _ = snap.live()
    queries = rng.random((20, dim), dtype=np.float32)
    live_ids = np.array(sorted(truth))
    live_vectors = np.array([truth[e] for e in live_ids])
    out["lsm_search_matches_live_set"] = bool(np.array_equal(ids, live_ids)) and all(
        np.array_equal(search(snap, q, 10), live_ids[np.argsort(((live_vectors - q) ** 2).sum(1), kind="stable")[:10]])
        for q in queries)

    # 2. snapshot isolation: results on an old snapshot do not change when updates, flushes and merges follow
    before = [search(snap, q, 10) for q in queries]
    for _ in range(1500):
        entity = int(rng.integers(0, 800))
        store.insert(entity, rng.random(dim, dtype=np.float32)) if rng.random() < 0.7 else store.delete(entity)
    store.flush()
    out["lsm_snapshot_isolation_ok"] = all(np.array_equal(b, search(snap, q, 10)) for b, q in zip(before, queries))
    newest = store.snapshot()
    out["lsm_new_snapshot_sees_updates"] = not all(np.array_equal(b, search(newest, q, 10)) for b, q in zip(before, queries))

    # 3. tiered merge: merges take segments of approximately equal size (within merge_factor), never exceed the size
    #    limit, and drop the vectors tombstones deleted
    out["lsm_merge_policy_ok"] = bool(store.merges) and all(
        max(m["inputs"]) <= store.merge_factor * max(1, min(m["inputs"])) and m["output"] <= store.size_limit
        for m in store.merges) and sum(m["dropped"] for m in store.merges) > 0

    # 4. garbage collection: obsolete segments stay while a snapshot references them, and go when it is released
    still_held = [sid for sid in store.obsolete if store.refs[sid] > 0]
    store.release(snap)
    store.release(newest)
    out["lsm_gc_ok"] = bool(still_held) and all(sid in store.collected for sid in still_held) and not store.obsolete
    out["held_then_collected"] = len(still_held)

    # 5. the paper's example (§5.2): segment 1 flushed at t1 is referenced by snapshot 1, and by snapshot 2 after
    #    segment 2 is generated at t2; a query on snapshot 1 does not see segment 2
    paper = LSMStore(dim, memtable_limit=10**9, merge_factor=10**9, size_limit=10**9)
    for e in range(5):
        paper.insert(e, rng.random(dim, dtype=np.float32))
    seg1 = paper.flush()
    snapshot1 = paper.snapshot()
    for e in range(5, 10):
        paper.insert(e, rng.random(dim, dtype=np.float32))
    seg2 = paper.flush()
    snapshot2 = paper.snapshot()
    out["lsm_paper_example_ok"] = (snapshot1.segments == (seg1,) and snapshot2.segments == (seg1, seg2)
                                   and paper.refs[seg1.id] == 2 and paper.refs[seg2.id] == 1
                                   and len(snapshot1.live()[0]) == 5 and len(snapshot2.live()[0]) == 10)
    return out
