"""Writes the lab's three notebooks: python .lastlab/build_notebooks.py [minimal_cpu|gpu_adjusted|full_scale]"""

import json
import sys
from pathlib import Path

import nbformat

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "tools"))
from nbstyle import PLOT_STYLE, Builder, banner  # noqa: E402

SLUG = "milvus"
CITATION = ('<strong style="color:#e2e8f0;">Wang et al., SIGMOD 2021</strong> &nbsp;·&nbsp; '
            '<a href="https://doi.org/10.1145/3448016.3457550" style="color:#e94560;">doi:10.1145/3448016.3457550</a>')
ENV_NAMES = {"minimal_cpu": "Environment 1 of 3 · Minimal · CPU", "gpu_adjusted": "Environment 2 of 3 · GPU-adjusted",
             "full_scale": "Environment 3 of 3 · Full scale"}
DATA = {"minimal_cpu": "SIFT1M's 100,000 learning vectors (1 CPU core, 2 GiB, ~5 minutes)",
        "gpu_adjusted": "SIFT1M's 1,000,000 base vectors, and a GPU for SQ8H",
        "full_scale": "the first 100 million vectors of SIFT1B, as the paper's filtering experiment"}


def build(env):
    nb = Builder()
    md, code = nb.md, nb.code
    gpu = env != "minimal_cpu"
    md(banner("🗄️ Milvus", "A purpose-built vector data management system, its query algorithms checked on " +
              ("one CPU core" if not gpu else "real data and a GPU"), "A runnable replication of " + CITATION, ENV_NAMES[env]))
    md(rf"""
---
## 🧭 About this environment

Milvus is a database for vectors: it stores them with their attributes, keeps the data changing under queries, and
answers similarity searches fast on CPUs and GPUs. The paper's claims are about *algorithms and designs*, and each
one is checked here by running it on {DATA[env]}.

| Paper result | What is checked here | Cell |
|---|---|---|
| §4.1, Figure 14 | Attribute filtering: strategies A–E across selectivity, tuned to the same recall; partition-based E against cost-based D | 5 |
| §4.2, Figure 16 | Multi-vector queries: vector fusion is exact for inner product; iterative merging (Algorithm 2) against NRA; fusion against iterative merging | 6 |
| §3.2.1, Equation 1 | Cache-aware blocked query processing against one query at a time | 7 |
| §3.2.2 | SIMD: the widest instruction set is picked at run time from one binary, and it is faster | 8 |
| §3.4, Algorithm 1, Figure 13 | SQ8H: GPU for step 1, CPU for step 2 — the same search{', and its speed across batch sizes' if gpu else ''} | 9 |
| §2.3, §5.2 | LSM storage: MemTable, segments, tiered merge, out-of-place deletes, snapshot isolation, garbage collection | 10 |

The paper's absolute numbers (13.7× on SIFT100M, the Recipe1M recalls) belong to its machines and data; the
full-scale environment runs the filtering study at the paper's size.

| Environment | Data | Hardware |
|---|---|---|
| **Minimal · CPU** (`milvus_minimal_cpu.ipynb`) | SIFT1M learning set, 100K | 1 CPU core, 2 GiB |
| **GPU-adjusted** (`milvus_gpu_adjusted.ipynb`) | SIFT1M, 1M | a machine with a GPU |
| **Full scale** (`milvus_full_scale.ipynb`) | SIFT1B, first 100M | 64+ GB RAM, a GPU |
""")
    md("""
---
## 📦 Cell 1 — Project setup

The `milvuslab` package: `filtering.py` (strategies A–E), `multivector.py` (fusion, NRA, Algorithm 2), `cpu.py`
(blocking, SIMD), `hybrid.py` (IVF_SQ8 on CPU, GPU and SQ8H), `lsm.py` (storage and snapshots), `exact.py` (the
ground truth, computed on its own code path). The indexes are faiss's.
""")
    code(f'''
import importlib.util
import subprocess
import sys

if importlib.util.find_spec("uv") is None:  # Last Lab labs ship uv; anywhere else, fetch it once
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "uv"], check=True)
subprocess.run([sys.executable, "-m", "uv", "pip", "install", "--no-progress", "--python", sys.executable,
                "-r", "envs/{env}/pyproject.toml"], check=True)
''')
    code(r'''
import html
import inspect
import json
import operator
import os
import platform
import time

import faiss
import matplotlib.pyplot as plt
import numpy as np
import torch
from IPython.display import HTML, Code, display
from threadpoolctl import threadpool_limits

from milvuslab import config as cfg, cpu, data, exact, filtering, hybrid, lsm, multivector, timing

THREADS = cfg.cpu_threads()
torch.set_num_threads(THREADS)
faiss.omp_set_num_threads(THREADS)
# numpy's and faiss's BLAS start one thread per core the machine has, not per core this lab may use: in a 1-CPU
# container that oversubscription made one query at a time 60x slower, so every pool is capped at THREADS
threadpool_limits(THREADS)
''' + PLOT_STYLE + f'''
ENV = "{env}"
C = cfg.load_config(ENV)
SMOKE = C["smoke"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS = {{}}   # metric -> [measured values]; the scorecard grades them and writes the results file
STARTED = time.time()
show = lambda *functions: display(Code("\\n\\n".join(inspect.getsource(f) for f in functions), language="python"))
if SMOKE:
    display(HTML("<h3 style='color:#f5a623'>⚠️ Smoke run (LASTLAB_SMOKE=1): every size is tiny, the numbers mean nothing.</h3>"))
print(f"faiss {{faiss.__version__}} · torch {{torch.__version__}} · {{THREADS}} CPU thread(s) · device {{DEVICE}}")
''')
    md(r"""
---
## 🧠 Cell 3 — Background: Milvus in one page

- **Attribute filtering (§4.1).** "Find the k nearest vectors whose price is between 10 and 50." Prior systems pick
  one of: A (filter on the attribute, then scan those vectors), B (vector search with a bitmap of allowed rows),
  C (vector search first, then filter, fetching more results), or D (a cost model choosing among A, B, C). Milvus
  adds **E**: partition the data by the attribute, so a query only searches the partitions its range overlaps, and
  does no attribute check at all in a partition its range fully covers.
- **Multi-vector queries (§4.2).** An entity has several vectors (a recipe's text and image); its score is a
  weighted sum of per-vector similarities. **Vector fusion** concatenates them and searches once (exact for inner
  product). **Iterative merging** (Algorithm 2) searches each vector field for its top k′, runs Fagin's NRA
  stopping test, and doubles k′ until the top k is determined or a threshold is reached.
- **CPU (§3.2).** Queries are processed in blocks sized to the L3 cache (Equation 1), so the data is read from
  memory once per block, not once per query; and one binary picks the widest SIMD instructions at run time.
- **GPU (§3.4).** IVF_SQ8 has two steps: find the probed clusters, scan their 8-bit codes. **SQ8H** runs step 1 on
  the GPU and step 2 on the CPU for small batches, avoiding copying the data to the GPU.
- **Storage (§2.3, §5.2).** An LSM structure: inserts go to a MemTable, flushed as immutable segments, merged in
  tiers; deletes are tombstones applied at merge; every query runs on a snapshot of the segments.
""")
    md(r"""
---
## 📚 Cell 4 — Data

SIFT from corpus-texmex (via its Hugging Face mirror for SIFT1M): 128-d image descriptors and the dataset's own query
set, disjoint from the base. Every vector gets a random integer attribute in [0, 10000], as in §7.5.
""")
    code(r'''
vectors = data.load_vectors(C["data"])
base, queries = vectors["base"], vectors["queries"]
F = C["filter"]
attribute = data.random_attribute(len(base), F["low"], F["high"], seed=0)
print(f"{vectors['name']}: base {base.shape} · queries {queries.shape} · attribute in [{attribute.min()}, {attribute.max()}]")
''')
    md(r"""
---
## 🔎 Cell 5 — Attribute filtering, strategies A to E (§4.1, Figure 14)

Every strategy is tuned to the same recall target (0.95) on separate tuning queries, then timed on evaluation
queries with paired timing (every strategy once per round, in rotating order). The selectivity is the fraction of
entities that **fail** the attribute constraint.
""")
    code(r'''
show(filtering.FilterLab.e)
started = time.time()
lab = filtering.FilterLab(base, attribute, low=F["low"], high=F["high"], rho=F["rho"], nlist_factor=F["nlist_factor"],
                          theta=F["theta"])
tq, eq = F["tune_queries"], F["eval_queries"]
result = filtering.sweep(lab, k=F["k"], target=F["target"], selectivities=F["selectivities"], tune_queries=queries[:tq],
                         eval_queries=queries[tq:tq + eq], n_ranges=F["n_ranges"], rounds=F["rounds"])
RESULTS.update({key: [value] for key, value in filtering.sweep_metrics(result, "filter").items()})
example = filtering.paper_partition_example()
RESULTS["partition_example_ok"] = [example == {"searched": ["P0", "P1", "P2"], "no_attribute_check": ["P1"]}]
print(f"\nthe paper's example, range [50~250] over P0[1~100] .. P4[401~500]: searched {example['searched']}, "
      f"no attribute check in {example['no_attribute_check']} · [{time.time() - started:.0f} s]")

med = {s: np.median(result["seconds"][s], axis=0) for s in "ABCDE"}
fig, ax = plt.subplots(figsize=(9, 4.6))
for strategy, color in zip("ABCDE", PALETTE):
    ax.plot(result["selectivities"], med[strategy], "o-", color=color, label=f"strategy {strategy}")
ax.set(xlabel="query selectivity (fraction failing the constraint)", ylabel="seconds (median over rounds)", yscale="log",
       title=f"Figure 14 — attribute filtering, k = {F['k']}, recall ≥ {F['target']}")
ax.grid(True); ax.legend(); plt.tight_layout(); plt.show()
for key in ("filter_e_speedup_over_d_max", "filter_e_recall_minus_d_recall_min", "filter_a_time_sel0_over_sel99",
            "filter_b_logspread_over_a_logspread", "filter_d_time_over_best_abc_max", "filter_a_recall_min", "filter_e_exhaustive_recall_min"):
    print(f"{key:<38} {RESULTS[key][0]:.3f}")
''' + ('''
# the paper's second setting of Figure 14: k = 500
result500 = filtering.sweep(lab, k=F["k_large"], target=F["target"], selectivities=F["selectivities"], tune_queries=queries[:tq],
                            eval_queries=queries[tq:tq + eq], n_ranges=F["n_ranges"], rounds=F["rounds"])
RESULTS.update({key: [value] for key, value in filtering.sweep_metrics(result500, "filter500").items()})
print(f"k = {F['k_large']}: E over D up to {RESULTS['filter500_e_speedup_over_d_max'][0]:.2f}x · "
      f"recall E − D, lowest {RESULTS['filter500_e_recall_minus_d_recall_min'][0]:+.3f}")
''' if gpu else ""))
    md(r"""
---
## 🧩 Cell 6 — Multi-vector queries (§4.2, Figure 16)

Each entity has two vectors: the two halves of a SIFT descriptor (upper and lower half of the image patch)
[assumption: the paper's Recipe1M needs registration]. The score of an entity is a weighted sum of its two
per-vector scores. Recall is measured against the exact top-k of that sum.

- **Euclidean distance (not decomposable):** NRA read to depth 50 (NRA-50), NRA read deeper, and iterative merging
  with a threshold twice that depth (the paper pairs NRA-2048 with IMG-4096). NRA cannot ask an index for "the next
  result", so every access is a search; iterative merging issues a few searches with doubling k′.
- **Inner product (decomposable):** vector fusion — one search of the aggregated query against the concatenated
  vectors — against iterative merging. Fusion should be exact.
- **Normalised data:** with unit vectors, Euclidean distance becomes inner product, so fusion answers it exactly.
""")
    code(r'''
show(multivector.iterative_merging, multivector.fusion_search)
MV = C["multivector"]
halves = data.two_vector_entities(base[:MV["n_base"]])
query_halves = data.two_vector_entities(queries[:MV["queries"]])
weights, K = tuple(MV["weights"]), MV["k"]
queries_mv = [[query_halves[0][j], query_halves[1][j]] for j in range(MV["queries"])]


def recall_of(fields, run):
    out = []
    for q in queries_mv:
        truth = set(np.argsort(fields.exact_scores(q, weights), kind="stable")[:K].tolist())
        out.append(len(truth & set(np.asarray(run(q)).tolist())) / K)
    return np.array(out)


l2 = multivector.Fields(halves, "l2")
arms_l2 = {"NRA-%d" % MV["nra_shallow"]: lambda q: multivector.nra(l2, q, weights, K, MV["nra_shallow"]),
           "NRA-%d" % MV["nra_deep"]: lambda q: multivector.nra(l2, q, weights, K, MV["nra_deep"]),
           "IMG-%d" % MV["img_threshold"]: lambda q: multivector.iterative_merging(l2, q, weights, K, MV["img_threshold"])}
recalls_l2 = {name: recall_of(l2, run) for name, run in arms_l2.items()}
times_l2 = timing.paired_times({name: (lambda run=run: [run(q) for q in queries_mv]) for name, run in arms_l2.items()}, MV["rounds"])
names = list(arms_l2)
for name in names:
    print(f"Euclidean · {name:<9} recall {recalls_l2[name].mean():.3f} · {timing.median(times_l2[name]):.2f} s for {len(queries_mv)} queries")
RESULTS["mv_img_recall_minus_nra50_recall"] = [float(recalls_l2[names[2]].mean() - recalls_l2[names[0]].mean())]
RESULTS["mv_img_speedup_over_nra"] = [timing.ratio(times_l2[names[1]], times_l2[names[2]])]
RESULTS["mv_img_recall_minus_nra_recall"] = [float(recalls_l2[names[2]].mean() - recalls_l2[names[1]].mean())]

ip = multivector.Fields(halves, "ip")
fused = multivector.fusion_index(halves)
arms_ip = {"fusion": lambda q: multivector.fusion_search(fused, q, weights, K),
           "IMG-%d" % MV["img_threshold"]: lambda q: multivector.iterative_merging(ip, q, weights, K, MV["img_threshold"])}
recalls_ip = {name: recall_of(ip, run) for name, run in arms_ip.items()}
times_ip = timing.paired_times({name: (lambda run=run: [run(q) for q in queries_mv]) for name, run in arms_ip.items()}, MV["rounds"])
ratios = np.asarray(times_ip[names[2]]) / np.asarray(times_ip["fusion"])
for name in arms_ip:
    print(f"inner product · {name:<9} recall {recalls_ip[name].mean():.3f} · {timing.median(times_ip[name]):.3f} s")
RESULTS["mv_fusion_speedup_over_img_min"] = [float(ratios.min())]
RESULTS["mv_fusion_recall_minus_img_recall_min"] = [float((recalls_ip["fusion"] - recalls_ip[names[2]]).min())]
RESULTS["fusion_exact_recall_min"] = [float(recalls_ip["fusion"].min())]

unit = [h / np.linalg.norm(h, axis=1, keepdims=True) for h in halves]
unit_q = [[q / np.linalg.norm(q) for q in pair] for pair in queries_mv]
fused_unit = multivector.fusion_index(unit)
l2_unit = multivector.Fields(unit, "l2")
normalized = []
for q in unit_q:
    truth = set(np.argsort(l2_unit.exact_scores(q, weights), kind="stable")[:K].tolist())
    normalized.append(len(truth & set(multivector.fusion_search(fused_unit, q, weights, K).tolist())) / K)
RESULTS["fusion_normalized_l2_recall_min"] = [float(min(normalized))]
print(f"fusion on unit vectors against the exact Euclidean top-{K}: lowest recall {min(normalized):.3f}")
''')
    md(r"""
---
## 🧱 Cell 7 — Cache-aware query processing (§3.2.1, Equation 1)

The same squared-distance kernel, in two orders: one query at a time over all the data (the order Milvus improves
on), and Milvus's blocked order, where each block of data is compared with a whole block of queries while it is in
cache. The query block size comes from Equation 1 with this machine's L3 cache. Both must return the same top-k.
""")
    code(r'''
show(cpu.blocked, cpu.query_block_size)
CA = C["cache"]
l3 = cpu.l3_cache_bytes() or 32 * 2**20
s = cpu.query_block_size(l3, base.shape[1], 50, THREADS)
q_cache = queries[:CA["n_queries"]]
base_c = base[:CA.get("n_base", len(base))]  # one query at a time costs a full pass per query: a subset larger than L3 suffices
print(f"L3 cache {l3 / 2**20:.1f} MB · data {base_c.nbytes / 2**20:.0f} MB · Equation 1: s = {s} queries per block")
results_cache = {}
arms = {"one query at a time": lambda: results_cache.__setitem__("single", cpu.query_at_a_time(base_c, q_cache, 50, CA["data_block"])),
        "blocked": lambda: results_cache.__setitem__("blocked", cpu.blocked(base_c, q_cache, 50, CA["data_block"], s))}
times_cache = timing.paired_times(arms, CA["rounds"])
same = np.mean([set(a) == set(b) for a, b in zip(results_cache["single"][1], results_cache["blocked"][1])])
RESULTS["cache_blocked_speedup"] = [timing.ratio(times_cache["one query at a time"], times_cache["blocked"])]
RESULTS["cache_blocked_recall_vs_unblocked"] = [float(same)]
print(f"one query at a time {timing.median(times_cache['one query at a time']):.2f} s · blocked {timing.median(times_cache['blocked']):.2f} s · "
      f"speedup {RESULTS['cache_blocked_speedup'][0]:.2f}x · same top-50 for {same:.3f} of the queries")
''')
    md(r"""
---
## ⚡ Cell 8 — SIMD chosen at run time (§3.2.2)

faiss, the library under Milvus's indexes, ships one binary with several SIMD code paths and picks one at load
time from the CPU's flags — the mechanism of §3.2.2. The check: the selected level is the widest this CPU and the
binary share, and forcing the next narrower level makes the same scans slower (an 8-bit scalar-quantizer scan, the
kernel of IVF_SQ8, with the same results).
""")
    code(r'''
levels = cpu.simd_levels()
print(f"compiled into the binary: {levels['compiled']} · this CPU: {levels['cpu']} · selected: {levels['selected']} · "
      f"widest usable: {levels['widest_usable']} · dynamic dispatch: {levels['dynamic_dispatch']}")
RESULTS["simd_auto_selected_widest"] = [levels["selected"] == levels["widest_usable"]]
narrower = cpu.SIMD_ORDER[cpu.SIMD_ORDER.index(levels["selected"]) - 1] if levels["selected"] != "NONE" else None
SI = C["simd"]
sq8 = faiss.IndexScalarQuantizer(base.shape[1], faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_L2)
sq8.train(base[:20000]); sq8.add(base)
if narrower:
    t_wide, ids_wide = cpu.time_at_level(sq8, queries[:SI["n_queries"]], 10, levels["selected"], SI["rounds"])
    t_narrow, ids_narrow = cpu.time_at_level(sq8, queries[:SI["n_queries"]], 10, narrower, SI["rounds"])
    RESULTS["simd_wider_speedup"] = [t_narrow / t_wide]
    print(f"SQ8 scan: {levels['selected']} {t_wide * 1000:.1f} ms · {narrower} {t_narrow * 1000:.1f} ms · "
          f"{t_narrow / t_wide:.2f}x · same results: {bool((ids_wide == ids_narrow).all())}")
''')
    md(r"""
---
## 🔀 Cell 9 — SQ8H: the GPU for step 1, the CPU for step 2 (§3.4, Algorithm 1)

The same IVF_SQ8 index answers the queries three ways: all in faiss on the CPU; step 1 on the GPU and step 2 in
faiss on the CPU (SQ8H for a small batch); and all on the GPU (this lab's torch implementation, decoding faiss's own
codes). SQ8H must return the same results as the CPU search: only where each step runs changes.
""" + ("""
**Speed across batch sizes.** The paper's setting is data that does not fit in GPU memory: here the GPU path copies
the codes of the clusters a batch probes from host memory for every batch. The checks: pure GPU is slower than pure
CPU for these batch sizes, the gap shrinks as the batch grows, and SQ8H beats both.
""" if gpu else ""))
    code(r'''
show(hybrid.search_hybrid)
SQ = C["sq8h"]
index = hybrid.build_ivf_sq8(base, SQ["nlist"], train_size=min(len(base), 100 * SQ["nlist"]))
host = hybrid.HostLists(index)
gpu_centroids = host.centroids.to(DEVICE)
q8 = queries[:SQ["n_queries"]]
_, ids_cpu = hybrid.search_cpu(index, q8, SQ["k"], SQ["nprobe"])
_, ids_h = hybrid.search_hybrid(index, gpu_centroids, q8, SQ["k"], SQ["nprobe"])
_, ids_g = hybrid.search_gpu(host, gpu_centroids, q8, SQ["k"], SQ["nprobe"], DEVICE)
RESULTS["sq8h_topk_agreement"] = [hybrid.topk_agreement(ids_h, ids_cpu)]
print(f"step 1 on {DEVICE}: SQ8H agrees with the CPU search on {RESULTS['sq8h_topk_agreement'][0]:.4f} of the top-{SQ['k']} · "
      f"the all-GPU path agrees on {hybrid.topk_agreement(ids_g, ids_cpu):.4f}")
''' + ('''
rows = []
for b in SQ["batches"]:
    qb = queries[:b]
    arms = {"CPU": lambda: hybrid.search_cpu(index, qb, SQ["k"], SQ["nprobe"]),
            "GPU": lambda: hybrid.search_gpu(host, gpu_centroids, qb, SQ["k"], SQ["nprobe"], DEVICE),
            "SQ8H": lambda: hybrid.search_hybrid(index, gpu_centroids, qb, SQ["k"], SQ["nprobe"])}
    t = timing.paired_times(arms, SQ["rounds"])
    rows.append({"batch": b, **{name: timing.median(v) for name, v in t.items()},
                 "gpu_over_cpu": timing.ratio(t["GPU"], t["CPU"]),
                 "best_pure_over_sq8h": float(np.median(np.minimum(np.asarray(t["CPU"]), np.asarray(t["GPU"])) / np.asarray(t["SQ8H"])))})
    print(f"batch {b:>4}: CPU {rows[-1]['CPU'] * 1000:8.1f} ms · GPU {rows[-1]['GPU'] * 1000:8.1f} ms · SQ8H {rows[-1]['SQ8H'] * 1000:8.1f} ms")
RESULTS["sq8_gpu_over_cpu_time_min"] = [min(r["gpu_over_cpu"] for r in rows)]
RESULTS["sq8_gpu_cpu_gap_shrink"] = [rows[0]["gpu_over_cpu"] / rows[-1]["gpu_over_cpu"]]
RESULTS["sq8h_speedup_over_best_pure_min"] = [min(r["best_pure_over_sq8h"] for r in rows)]
fig, ax = plt.subplots(figsize=(8, 4.4))
for name, color in zip(("CPU", "GPU", "SQ8H"), PALETTE):
    ax.plot([r["batch"] for r in rows], [r[name] for r in rows], "o-", color=color, label=name)
ax.set(xscale="log", yscale="log", xlabel="query batch size", ylabel="seconds", title="Figure 13 — IVF_SQ8 on CPU, GPU and SQ8H")
ax.grid(True); ax.legend(); plt.tight_layout(); plt.show()
''' if gpu else ""))
    md(r"""
---
## 🗂️ Cell 10 — LSM storage and snapshot isolation (§2.3, §5.2)

A store built the paper's way (`lsm.py`), checked on 3,000 random inserts and deletes: a search on the newest
snapshot sees exactly the live set; an old snapshot's results do not change while updates, flushes and merges go on;
merges take segments of about equal size and drop deleted vectors; obsolete segments stay while a snapshot holds
them and are collected after; and the paper's two-snapshot example.
""")
    code(r'''
show(lsm.LSMStore.merge, lsm.LSMStore.snapshot)
checks = lsm.checks()
for key, value in checks.items():
    print(f"{key:<32} {value}")
RESULTS.update({key: [value] for key, value in checks.items() if key.startswith("lsm_")})
''')
    claims = json.loads((LAB / ".lastlab" / "claims.json").read_text())
    rules_field = "gpu_adjusted" if gpu else "minimal"
    results_name = {"minimal_cpu": "results.json", "gpu_adjusted": "results.gpu_adjusted.json",
                    "full_scale": "results.full_scale.json"}[env]
    md(r"""
---
## 🏁 Cell 11 — Scorecard

Each row is a claim with the rule a faithful run at this scale must meet, written before the code
(`.lastlab/claims.json`); the verdict is computed from this run's measurements.
""")
    code("CLAIMS = " + json.dumps(claims, ensure_ascii=False).replace("null", "None").replace("true", "True").replace("false", "False") + rf'''

OPS = {{"<": operator.lt, "<=": operator.le, "==": operator.eq, ">=": operator.ge, ">": operator.gt}}
fmt = lambda v: "-" if v is None else str(v) if isinstance(v, (bool, int, np.bool_)) else f"{{v:.4g}}"
table, verdicts = "", {{}}
for claim in CLAIMS:
    rules = claim["{rules_field}"] if "{rules_field}" in claim else claim["minimal"]
    if rules is None:
        verdicts[claim["id"]] = "needs full scale"
        table += f"<tr><td>{{claim['id']}}</td><td style='text-align:left'>{{html.escape(claim['text'][:140])}}…</td><td colspan=2></td><td>⏭️ needs full scale</td></tr>"
        continue
    held = []
    for rule in rules:
        values = RESULTS.get(rule["metric"], [])
        ok = len(values) >= claim["seeds"] and all(v is not None and OPS[rule["op"]](v, rule["value"]) for v in values)
        held.append(ok)
        table += (f"<tr><td>{{claim['id']}}</td><td style='text-align:left'>{{html.escape(claim['text'][:140])}}…</td>"
                  f"<td style='text-align:left'><code>{{rule['metric']}} {{html.escape(rule['op'])}} {{rule['value']}}</code></td>"
                  f"<td style='text-align:left'>{{', '.join(fmt(v) for v in values) or 'not measured'}}</td><td>{{'✅' if ok else '❌'}}</td></tr>")
    verdicts[claim["id"]] = "reproduced" if all(held) else "not reproduced"
display(HTML("<table><tr><th>Claim</th><th style='text-align:left'>Paper</th><th style='text-align:left'>Rule</th>"
             "<th style='text-align:left'>Measured</th><th>Holds</th></tr>" + table + "</table>"))
for claim_id, verdict in verdicts.items():
    print(f"{{claim_id:<4}} {{verdict}}")
RESULTS["_run"] = {{"environment": ENV, "date": time.strftime("%Y-%m-%d"), "machine": platform.platform(), "threads": THREADS,
                   "wall_seconds": round(time.time() - STARTED, 1), "smoke": SMOKE,
                   "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}}
path = "results.smoke.json" if SMOKE else "{results_name}"
with open(path, "w") as out:
    json.dump(RESULTS, out, indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v))
print(f"measurements written to {{path}}")
''')
    return nb


if __name__ == "__main__":
    for env in sys.argv[1:] or ENV_NAMES:
        path = LAB / f"{SLUG}_{env}.ipynb"
        nbformat.write(build(env).notebook(), path)
        print("wrote", path.name)
