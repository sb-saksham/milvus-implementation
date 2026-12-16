# Milvus: a purpose-built vector data management system

A runnable, verified replication of the query algorithms and storage design in **Wang et al. (2021), "Milvus: A
Purpose-Built Vector Data Management System"**, SIGMOD 2021,
[doi:10.1145/3448016.3457550](https://doi.org/10.1145/3448016.3457550). Every algorithm is written from the paper's
text and pseudocode; choices the paper does not make are tagged `[assumption]` in the notebooks and listed in
`.lastlab/plan.md`.

Milvus stores vectors with their attributes, keeps the data changing while queries run, and answers similarity
searches on CPUs and GPUs. The paper's claims are about algorithms and designs: how to combine a vector search with
an attribute filter (§4.1), how to search entities that have several vectors (§4.2), how to use the CPU cache and
SIMD units (§3.2), how to split a search between GPU and CPU (§3.4), and how to keep snapshots consistent while data
is inserted, deleted and merged (§2.3, §5.2). Each one is checked here by running it.

## Three environments, one codebase

| Environment | Notebook | What it runs | Hardware |
|---|---|---|---|
| Minimal · CPU | `milvus_minimal_cpu.ipynb` | Every check on SIFT1M's 100,000 learning vectors; the SQ8H check runs its "GPU" step on the CPU | 1 CPU core, 2 GiB, ~1 minute |
| GPU-adjusted | `milvus_gpu_adjusted.ipynb` | SIFT1M's 1,000,000 base vectors; Figure 14's k = 50 and k = 500 sweeps; SQ8H against pure CPU and pure GPU across batch sizes | one GPU, 8 GB or more |
| Full scale | `milvus_full_scale.ipynb` | The filtering study on the first 100 million vectors of SIFT1B, as in §7.5 | 64+ GB RAM, 50 GB disk, a GPU |

| Code | |
|---|---|
| `milvuslab/filtering.py` | Attribute filtering: strategies A–E (Figure 4), the cost model of strategy D, the attribute partitions of strategy E, recall-matched tuning of every strategy |
| `milvuslab/multivector.py` | Vector fusion, Fagin's NRA, iterative merging (Algorithm 2) |
| `milvuslab/cpu.py` | Cache-aware blocked query processing (Equation 1), SIMD level detection and forcing |
| `milvuslab/hybrid.py` | IVF_SQ8 on the CPU (faiss), on the GPU (torch, decoding faiss's own codes), and SQ8H (Algorithm 1) |
| `milvuslab/lsm.py` | MemTable, immutable segments, tiered merge, tombstones, snapshots, garbage collection |
| `milvuslab/exact.py` | Exact ground truth with its own code path (torch), recall that counts ties |
| `milvuslab/data.py`, `timing.py` | SIFT1M (INRIA's files, from the Hugging Face Hub mirror `qbo-odp/sift1m`) and SIFT1B (streamed from INRIA's TEXMEX server); paired, interleaved timing |

## Results

Claims and pass rules are in `.lastlab/claims.json`, written from the paper before any code; each notebook's
scorecard grades its own measurements, and `.lastlab/verify.py` re-runs a notebook from scratch and grades it the
same way. c1 and c6 are the paper's absolute numbers (13.7× on SIFT100M; the Recipe1M recalls) and are graded only at
full scale.

### Minimal · CPU: 8 reproduced, 2 not reproduced, 2 need full scale

Measured in the Last Lab CPU image (1 core, 2 GiB) on 2026-11-18: 56 s, kernel peak 856 MiB.

| Claim | Paper | Measured |
|---|---|---|
| c4: strategy A is exact; strategy E skips the attribute check in partitions the range covers | §4.1, the paper's [50~250] example | A recall 1.000 at every selectivity; the example searches P0–P2 and skips the attribute check in P1, as the paper lists; E with exhaustive search recall 1.000 |
| c5: vector fusion is exact for inner product | §4.2 | recall 1.000 against brute force; also for Euclidean distance on unit vectors |
| c8: fusion is faster than iterative merging (inner product) | 3.4–5.8× (Recipe1M) | 6.2× faster, recall 1.000 vs 0.128 for IMG-256 |
| c9: cache-aware blocking | Equation 1, §3.2.1 | s = 33,946 queries per block on a 36 MB L3; 1.9× faster than one query at a time, the same top-50 (see below) |
| c10: one binary picks the widest SIMD at run time | §3.2.2 | faiss's dynamic dispatch picks AVX2 on this CPU (AVX-512 compiled in, not available); 14.9× faster than no SIMD on an SQ8 scan, identical results |
| c11: SQ8H is the same search as IVF_SQ8 | Algorithm 1 | top-50 agreement 1.000 with the CPU search; the all-GPU path (torch) 0.9999 |
| c12: LSM storage with snapshot isolation | §2.3, §5.2 | all five properties hold after 3,000 random operations: newest snapshot = live set, old snapshots unchanged by later updates and merges, tiered merges within the size limit drop deleted rows, obsolete segments collected only after release, the paper's two-snapshot example |
| c2: partition-based E faster than cost-based D at the same recall | up to 13.7× (SIFT100M) | 1.29× (rule ≥ 1.15), recall E − D ≥ 0: passes in this run only (see below) |

| Claim | Rule (set before any code) | Measured |
|---|---|---|
| c3: A speeds up with selectivity, B is flat, D tracks the best of A/B/C | A: ≥ 5×; B's spread ≤ 0.5 of A's; D ≤ 1.15 × best of A, B, C | A 169×, B 0.12: pass; **D 1.28 ×** best at one selectivity |
| c7: iterative merging vs NRA (Euclidean) | IMG recall ≥ NRA-50's + 0.2; IMG ≥ 1.15× faster than deep NRA at similar recall | IMG-256 32× faster than NRA-128 at +0.04 recall: pass; **+0.056** over NRA-50 |

**c2 and c3 are timing ratios near their thresholds, and their verdicts flip between runs.** Five runs on this machine
gave E/D = 1.115, above 1.15, 1.108, 1.135, 1.285 (rule ≥ 1.15: passes 2 of 5) and D/best(A, B, C) = 1.02, below
1.15, 1.18, 1.18, 1.28 (rule ≤ 1.15: passes 2 of 5). At 100,000 vectors strategy E's partitions save little work: D
already picks the right plan (the printed plans show D running B at low selectivity and A at 0.99), and E's advantage
is a few milliseconds that one shared core's noise can hide. Read c2 as "E is not slower than D here", not as a
reproduction; the paper's 13.7× is a 100-million-vector result. The shipped notebook holds the last run.

**c9: an earlier version measured 22.8×, and it was wrong.** The lab container is limited to one CPU but sees all the
host's cores, and numpy's BLAS started one thread per core. One query at a time makes hundreds of small BLAS calls,
and on one oversubscribed CPU each was about 60× slower than with one thread; the blocked order makes a few large
calls and suffered far less. The setup cell now caps every thread pool at the lab's CPU limit (`threadpoolctl`), and
blocking is 1.9× faster: the honest size of the effect in NumPy, where both orders spend most of their time on the
same top-k selection. Milvus's C++ kernel keeps a heap per thread instead, which this lab does not reproduce.

**c7: NRA is better here than on Recipe1M.** The paper reports recall 0.1 for NRA-50; on SIFT's two 64-d halves
NRA-50 already reaches 0.44, and iterative merging with a threshold of 256 reaches 0.49. The speed result
reproduces (NRA needs a full search per extra entity it reads, §4.2), the recall gap does not, at these sizes.

### GPU-adjusted: 6 reproduced, 4 not reproduced, 2 need full scale

Measured on SIFT1M (1,000,000 vectors) with an RTX 4070 Laptop and 12 CPU threads on 2026-11-18: 537 s, kernel
peak 3.4 GiB.

| Claim | Paper | Measured |
|---|---|---|
| c4, c5, c12 | as above | as in the minimal run, at 1M vectors |
| c8: fusion faster than iterative merging | 3.4–5.8× | 8.1×, recall 1.000 vs 0.035 for IMG-512 |
| c9: cache-aware blocking | §3.2.1 | 1.7× faster on 12 threads, the same top-50 |
| c10: SIMD | §3.2.2 | AVX2 selected; 6.0× faster than no SIMD |

| Claim | Rule | Measured |
|---|---|---|
| c2: E faster than D at the same recall, k = 50 and k = 500 | E/D ≥ 1.15; recall E − D ≥ −0.02 | E/D 1.72× (k = 50), 3.36× (k = 500): the speed-up grows with the data as the paper says; recall E − D −0.011 and **−0.022** at k = 500: fails the recall rule by 0.002 |
| c3: the prior strategies across selectivity | A ≥ 5×; B's spread ≤ 0.5 of A's; D ≤ 1.15 × best | A 163×: pass; B **0.52**; D **1.67 ×** the best |
| c7: iterative merging vs NRA | IMG ≥ NRA-50 + 0.2 recall; ≥ 1.15× faster than deep NRA | IMG-512 69× faster than NRA-256 at +0.045 recall: pass; **+0.094** over NRA-50 |
| c11: SQ8H against pure CPU and pure GPU (Figure 13) | GPU slower than CPU; the gap shrinks with the batch; SQ8H ≥ 1.15× faster than both | GPU 6–48× slower than CPU: pass; gap 16× → 6× from batch 1 to 500: pass; **SQ8H 0.51 ×** the best pure path |

**c11: where SQ8H's time goes.** SQ8H moves step 1 (finding each query's 32 nearest of 1,024 centroids) to the GPU.
On this index step 1 costs about 1.4 ms of a 50–60 ms CPU search at batch 500, so SQ8H could save at most a few
per cent: the paper's gain needs a coarse step that is a large share of the search, as with SIFT1B's much larger
indexes. A first GPU run measured SQ8H 3.4× slower than the CPU; the cause was this lab's code, not the GPU: faiss's
`search_preassigned`, which SQ8H calls with the GPU's lists, runs on one thread in faiss's default parallel mode
(faiss's own `search()` splits the queries over threads before calling it). SQ8H now uses parallel mode 3, which
gives the same results. A separate probe timed SQ8H against the CPU alone, with no GPU arm between them: SQ8H was within about 10% of the CPU search (batch 100: 21.0 vs 18.7 ms; batch 500: 57.8 vs 61.1 ms), as expected when step 1 is so small a share. The larger gap in the table below appears only when the pure-GPU arm runs between them, probably because its host-side copies compete with faiss's threads; the notebook keeps all three arms in one paired comparison, as Figure 13 does.

| Batch | CPU | GPU (codes copied per batch) | SQ8H |
|---|---|---|---|
| 1 | 0.9 ms | 14.4 ms | 1.7 ms |
| 10 | 2.3 ms | 109.8 ms | 7.3 ms |
| 100 | 27.9 ms | 248.5 ms | 36.6 ms |
| 500 | 62.9 ms | 379.0 ms | 97.4 ms |

## Run it

```bash
python .lastlab/verify.py milvus_minimal_cpu.ipynb                     # re-run from scratch and grade the claims
python .lastlab/verify.py milvus_gpu_adjusted.ipynb --env gpu_adjusted # on a GPU
```

## What is not here

- **The Milvus server itself.** This lab implements the paper's algorithms on faiss and torch; it does not run or
  benchmark the Milvus product, and it does not compare against the other systems of §7 (Jingdong Vearch, Alibaba
  AnalyticDB-V, Vespa, …).
- **Recipe1M** (§7.6) needs registration; the multi-vector checks use each SIFT descriptor's two 64-d halves as an
  entity's two vectors.
- **faiss's GPU build** is not on PyPI; the GPU side of SQ8H is a torch implementation that reads faiss's own codes.
- **Distributed Milvus** (§5: sharding, the log as the database, coordinator failover) is outside this lab.
