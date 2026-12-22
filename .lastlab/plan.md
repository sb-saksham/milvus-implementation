# Milvus lab: plan

Paper: Wang et al., "Milvus: A Purpose-Built Vector Data Management System", SIGMOD 2021.

**Provenance.** A June 2026 "iteration 1" notebook (git HEAD `replicate_milvus_attribute_filtering.ipynb`, never
executed) existed. The claims in `claims.json` were written from the paper on 2026-11-17 before the package; the
`filtering`, `exact`, `data`, `timing` and `config` modules were written then, and `multivector`, `cpu`, `hybrid`
and `lsm` on 2026-11-18, each from the paper's text (Algorithm 2 for iterative merging, §3.2 for blocking and
SIMD, Algorithm 1 for SQ8H, §2.3 and §5.2 for the storage).

## What is implemented, and from where

| Piece | File | Source |
|---|---|---|
| Strategies A–E, cost model, partitions, recall-matched tuning, paired timing | `milvuslab/filtering.py`, `timing.py` | §4.1, Figure 14, §7.5 |
| Exact ground truth (torch, its own code path) and recall with ties | `milvuslab/exact.py` | §7.1 |
| Vector fusion, NRA, iterative merging (Algorithm 2) | `milvuslab/multivector.py` | §4.2 |
| Blocked query processing, Equation 1; SIMD levels | `milvuslab/cpu.py` | §3.2.1, §3.2.2 |
| IVF_SQ8 on CPU (faiss), on GPU (torch), SQ8H | `milvuslab/hybrid.py` | §3.4, Algorithm 1 |
| MemTable, segments, tiered merge, tombstones, snapshots, GC | `milvuslab/lsm.py` | §2.3, §5.2 |

## Assumptions

1. Data: SIFT1M (learning set 100K for minimal, base 1M for GPU-adjusted) instead of SIFT10M/100M; full scale reads
   the first 100M vectors of SIFT1B as the paper does.
2. Strategy E: ρ = 10 attribute partitions; nlist = 4·√n; every strategy's nprobe is the smallest that reaches
   recall 0.95 on separate tuning queries.
3. Multi-vector data: each SIFT descriptor's two 64-d halves as an entity's two vectors (Recipe1M needs
   registration); equal weights; flat (exact) per-field indexes, so the comparison is about the merging algorithms.
4. NRA cannot call getNext() on a vector index, so reading a stream to depth j is a top-j search (§4.2).
5. Cache-aware blocking: the same NumPy distance kernel in both orders; the query block from Equation 1 with the
   machine's L3 size; 100 queries (one query at a time over 100K vectors costs ~0.25 s per query on one core).
6. SIMD: faiss's dynamic dispatch (one binary, NONE / AVX2 / AVX512 / AVX512_SPR compiled in) stands for Milvus's
   own; the comparison forces the next narrower level on an 8-bit scalar-quantizer scan.
7. SQ8H: the GPU path is a torch implementation that decodes faiss's own codes (faiss's GPU build is not on PyPI);
   "data does not fit in GPU memory" is simulated by copying the probed lists to the GPU for every batch.
8. LSM: tiers by size within a factor of 4; merged size limit 2048 rows; checks on 3,000 random operations.

## Results

**Minimal · CPU** (lab image, 2026-11-18, shipped run): 56 s, kernel peak 856 MiB, no failed cell.
Reproduced c2, c4, c5, c8, c9, c10, c11, c12. Not reproduced: c3, c7.

- **BLAS oversubscription, found and fixed.** The container is limited to one CPU but sees the host's 12 cores; numpy's
  and faiss's BLAS started 12 threads each. A probe in the lab image timed one query at a time at 4.39 s for 20
  queries with the default pools and 0.074 s with one BLAS thread (60×). Earlier runs therefore reported c9 at 22.8×,
  an artefact. The setup cell now calls `threadpoolctl.threadpool_limits(THREADS)`; c9 is 1.87×. TurboQuant's c11
  (faiss k-means timing) was checked the same way and does not move (40.5–41.5× either way). The rule was added to
  `tools/LAB_CONTRACT.md`. Earlier notebooks and results are kept outside the lab (~/.cache/lastlab-build/milvus_runs).
- **c2 and c3 flip between runs.** E/D over five runs: 1.115, above 1.15, 1.108, 1.135, 1.285 (rule ≥ 1.15); D/best
  of A, B, C: 1.02, below 1.15, 1.18, 1.18, 1.28 (rule ≤ 1.15). The shipped run passes c2 and fails c3; the README
  reads c2 as "E is not slower than D at 100K", not as a reproduction.
- **c7** (iterative merging vs NRA, Euclidean): IMG-256 is 32× faster than NRA-128 at higher recall (+0.04), but its
  recall gain over NRA-50 is +0.056 against the rule's +0.2: NRA-50 already reaches 0.44 on SIFT halves (the paper's
  0.1 is on Recipe1M).
- c8: fusion 6.2× faster than IMG at recall 1.0 vs 0.13. c9: blocked 1.87× faster, identical top-50. c10: AVX2
  auto-selected, 14.9× faster than no SIMD. c11: SQ8H identical to the CPU search; the GPU path agrees on 0.9999.
  c12: all five storage properties hold.

**GPU-adjusted** (SIFT1M, RTX 4070 Laptop, 12 threads, 2026-11-18, run 2 shipped): 537 s, no failed cell. Reproduced
c4, c5, c8 (8.1×), c9 (1.68×), c10 (6.0×), c12. Not reproduced: c2 (E/D 1.72× at k = 50 and 3.36× at k = 500, but
recall E − D −0.022 at k = 500 against −0.02), c3 (B's spread 0.52, D 1.67× the best), c7 (+0.094 over NRA-50), c11
(SQ8H 0.51× the best pure path; GPU slower than CPU and the gap shrinking both pass).

- Run 1 (before the thread cap and the SQ8H fix) measured c9 at 0.72× and SQ8H at 0.30× the best pure path. Both
  were this lab's bugs: the oversubscribed BLAS pools (above), and faiss's `search_preassigned`, which runs on one
  thread in the default parallel_mode 0 because faiss's `search()` parallelises over query slices before calling it
  (faiss v1.16.0 IndexIVF.cpp: `do_parallel = ... pmode == 0 ? false`). A probe on SIFT1M showed identical results in
  every mode and search_preassigned at 50 ms vs search 54 ms at batch 500 with mode 3; `search_hybrid` uses mode 3.
- SQ8H can only save step 1, which costs about 1.4 ms of a 50–60 ms search with 1,024 lists; the paper's gain needs a
  coarse step that is a large share of the search. A second probe (~/.cache/lastlab-build/probes/sq8h_threads_probe.log) timed CPU and SQ8H with and without the GPU arm between them, at 12 and 6 threads: alone, SQ8H is within about 10% of the CPU (12 threads, batch 500: 57.8 vs 61.1 ms); with the GPU arm interleaved, SQ8H falls behind (92.7 vs 64.0 ms). The notebook's gap is that interaction, not SQ8H's own cost; c11's verdict is the same either way.

**Full scale**: smoke run passes (23 s, kernel peak 1.4 GiB; SIFT1M learning set standing in for SIFT1B, tiny sizes).
