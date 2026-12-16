"""CPU optimisations of §3.2: cache-aware blocked query processing (§3.2.1, Equation 1) and SIMD dispatch (§3.2.2)."""

import time

import faiss
import numpy as np

from .data import f32


def _topk_merge(best_d, best_i, d, ids, k):
    """Merges a block's distances into the running top-k of each query (smaller is nearer)."""
    all_d = np.concatenate([best_d, d], axis=1)
    all_i = np.concatenate([best_i, np.broadcast_to(ids, d.shape)], axis=1)
    part = np.argpartition(all_d, k - 1, axis=1)[:, :k]
    return np.take_along_axis(all_d, part, 1), np.take_along_axis(all_i, part, 1)


def query_at_a_time(base, queries, k: int, data_block: int):
    """The order the paper improves on: each query scans all the data on its own (one thread per query in Faiss),
    so the data is read from memory once per query. The kernel is the same squared-distance computation as below."""
    base, norms = f32(base), (f32(base) ** 2).sum(1)
    out_d, out_i = np.full((len(queries), k), np.inf, np.float32), np.full((len(queries), k), -1, np.int64)
    for qi, q in enumerate(f32(queries)):
        best_d, best_i = out_d[qi:qi + 1], out_i[qi:qi + 1]
        for start in range(0, len(base), data_block):
            x = base[start:start + data_block]
            d = (norms[start:start + data_block] - 2 * (x @ q))[None]
            best_d, best_i = _topk_merge(best_d, best_i, d, np.arange(start, start + len(x)), k)
        out_d[qi], out_i[qi] = best_d[0], best_i[0]
    return out_d, out_i


def blocked(base, queries, k: int, data_block: int, query_block: int):
    """§3.2.1: the queries are cut into blocks of s queries; every block of data vectors that is loaded is compared
    against the whole query block before the next one is loaded, so the data is read m/s times instead of m times."""
    base, norms = f32(base), (f32(base) ** 2).sum(1)
    queries = f32(queries)
    out_d, out_i = [], []
    for qs in range(0, len(queries), query_block):
        q = queries[qs:qs + query_block]
        best_d, best_i = np.full((len(q), k), np.inf, np.float32), np.full((len(q), k), -1, np.int64)
        for start in range(0, len(base), data_block):
            x = base[start:start + data_block]
            d = norms[start:start + data_block][None] - 2 * (q @ x.T)
            best_d, best_i = _topk_merge(best_d, best_i, d, np.arange(start, start + len(x)), k)
        out_d.append(best_d)
        out_i.append(best_i)
    return np.concatenate(out_d), np.concatenate(out_i)


def query_block_size(l3_bytes: int, dim: int, k: int, threads: int) -> int:
    """Equation 1: s = L3 / (d × sizeof(float) + t × k × (sizeof(int64) + sizeof(float))), the number of queries
    whose vectors and per-thread top-k heaps fit in the L3 cache."""
    return max(1, int(l3_bytes // (dim * 4 + threads * k * (8 + 4))))


def l3_cache_bytes() -> int | None:
    """This machine's L3 cache size, from Linux's sysfs (None when it is not reported)."""
    import glob
    for path in glob.glob("/sys/devices/system/cpu/cpu0/cache/index*/"):
        try:
            if open(path + "level").read().strip() == "3":
                size = open(path + "size").read().strip()
                return int(size[:-1]) * 1024 if size.endswith("K") else int(size)
        except OSError:
            continue
    return None


# ── SIMD (§3.2.2) ────────────────────────────────────────────────────────────────────────────────────────────────
SIMD_ORDER = ["NONE", "AVX2", "AVX512", "AVX512_SPR"]  # x86 levels from narrow to wide


def simd_levels() -> dict:
    """What faiss's single binary contains and what it chose at load time: the levels compiled in, the level its
    dynamic dispatch selected from the CPU's flags, and the CPU's own x86 features."""
    from faiss import loader
    compiled = [name for name in SIMD_ORDER if faiss.compiled_simd_levels() >> getattr(faiss, f"SIMDLevel_{name}") & 1]
    cpu = loader.supported_instruction_sets()
    usable = [name for name in compiled if name == "NONE" or name.split("_")[0] in cpu or name in cpu]
    return {"compiled": compiled, "cpu": sorted(x for x in cpu if x.startswith(("AVX", "SSE"))),
            "selected": faiss.SIMDConfig.get_level_name(), "widest_usable": usable[-1],
            "dynamic_dispatch": bool(faiss.SIMDConfig.has_dynamic_dispatch())}


def time_at_level(index, queries, k: int, level: str, rounds: int):
    """Search time (median of `rounds`) and the result ids with faiss's dispatch forced to `level`."""
    selected = faiss.SIMDConfig.get_level()
    faiss.SIMDConfig.set_level(getattr(faiss, f"SIMDLevel_{level}"))
    try:
        times = []
        for _ in range(rounds):
            start = time.perf_counter()
            ids = index.search(f32(queries), k)[1]
            times.append(time.perf_counter() - start)
    finally:
        faiss.SIMDConfig.set_level(selected)
    return float(np.median(times)), ids
