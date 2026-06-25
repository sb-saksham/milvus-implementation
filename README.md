<div align="center">

# ⚡ Milvus — Attribute Filtering

**A minimal, from-scratch implementation of the attribute-filtering algorithms in
[*Milvus: A Purpose-Built Vector Data Management System*](https://doi.org/10.1145/3448016.3457550) (Wang et al., SIGMOD 2021).**

[![Python](https://img.shields.io/badge/python-3.10%E2%80%933.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Notebook](https://img.shields.io/badge/format-Jupyter-F37626?logo=jupyter&logoColor=white)](replicate_milvus_attribute_filtering.ipynb)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
![Status](https://img.shields.io/badge/Last%20Lab-iteration%201-8957e5)
![Verified](https://img.shields.io/badge/dry--run-passing-3fb950)

*🧪 Last Lab · Iteration 1 — minimal baseline · 🤝 co-authored with Claude*

</div>

---

## What this is

A single, self-contained **Jupyter notebook** that replicates the **one central result** of the
Milvus paper's *advanced query processing* section — **Figure 14 / §7.5, attribute filtering** —
and is written to be **read and run one cell at a time** so a learner can understand the method,
see intermediate output, and "train" the index themselves.

It reproduces the five filtering strategies the paper catalogues (Figure 4) and shows that Milvus's
**partition-based Strategy E** is the lowest-cost approach in its regime — the paper's headline
contribution in this section.

> **Attribute filtering** = *"find the top-k vectors most similar to `q` **whose attribute is in
> `[lo, hi]`**"* — e.g. *houses similar to this one, **priced \$100–\$500**.* A query combines a
> vector condition `C_V` with an attribute condition `C_A`; the question is how to evaluate both
> efficiently.

This is built for **understanding and reproducibility**, not for matching the paper's absolute
numbers. Every cell runs in seconds on a laptop CPU; no GPU required.

---

## The headline result, honestly

| Metric | This notebook | Paper (§7.5) |
|---|---:|---:|
| Peak **Strategy E vs D** speedup (cost) | **~2.1×** | **13.7×** |
| Peak **Strategy E vs naïve B** speedup (cost) | **~98×** | — |
| Strategy C recall at selectivity 0.99 | **~0.01** (collapses) | low (~0.1) |
| Strategy E recall (avg over sweep) | **1.00** | ≥ 0.95 |

We reproduce the **qualitative** result — the cost-vs-selectivity *curves* of Figure 14 and the
ordering **E ≤ D ≤ {A,B,C}** in the regime where it holds — **not** the absolute 13.7×. That number
is a 100-million-vector measurement; at our 50k–100k scale, strategy D's exact-scan fallback stays
cheap, so the gap is smaller. The notebook reports its own numbers exactly as measured and explains
the gap rather than rounding toward the paper. See the *Honest comparison* and *Limitations* cells.

---

## Quickstart

```bash
# 1. clone
git clone <your-fork-url> milvus-attribute-filtering
cd milvus-attribute-filtering

# 2. install (CPU-only; ~1 min)
pip install -r requirements.txt

# 3. open and Run All
jupyter lab replicate_milvus_attribute_filtering.ipynb
```

The notebook runs end-to-end with **Run All** on a laptop CPU in **well under a minute**
(`FAST_MODE=True`, the default). Flip `FAST_MODE=False` in the Config cell for a larger, slower run.

> No data download is required: the notebook generates clustered synthetic vectors (with an optional
> public `siftsmall` path that auto-falls back to synthetic on any failure).

---

## Notebook walkthrough

| # | Cell | What happens |
|---|---|---|
| 1 | 📦 **Dependencies** | Pinned imports, house style, CPU/GPU detection |
| 2 | 🧭 **Background & Motivation** | Vector search, attribute filtering, *selectivity*, scope table |
| 3 | 🏗️ **Algorithm Architecture** | Diagram of the two query pipelines (global index vs partition routing) |
| 4 | ⚙️ **Configuration** | Every hyperparameter + the `FAST_MODE` toggle, in one dataclass |
| 5 | 🎲 **Reproducibility** | Seeds; notes on residual nondeterminism |
| 6 | 📊 **Data** | Clustered vectors + random attributes (paper's augmentation); shapes & samples |
| 7 | 🧩 **The IVF Index** | A tiny, transparent IVF (k-means coarse quantizer, §3.1) |
| 8 | 🛠️ **Build & Train** | Build global + partition indexes; the k-means "training curve" |
| 9 | 🎯 **Ground Truth & Recall** | Exact top-k among passing rows; recall metric (§7.1) |
| 10 | 🧪 **The Five Strategies** | A–E (§4.1, Fig. 4), each a few lines mapped to the paper |
| 11 | ✅ **Sanity Checks** | Assertions on one query before the full sweep |
| 12 | 📈 **Reproduce Figure 14** | Sweep selectivity × strategies; collect cost + recall |
| 13 | 🖼️ **Results** | The cost-vs-selectivity and recall plots |
| 14 | ⚖️ **Honest Comparison** | Our numbers vs the paper, with the gap explained |
| 15 | 🔧 **Try It Yourself** | Concrete knobs (`rho`, `cand_budget`, `theta`, `FAST_MODE`) |
| 16 | ⚠️ **Limitations & Roadmap** | What's descoped, and what later iterations will add |

---

## The five strategies (paper §4.1, Figure 4)

| | Strategy | Idea | Cost vs selectivity |
|---|---|---|---|
| **A** | attribute-first, full-scan | filter, then brute-force the survivors (exact) | **falls** (fewer pass) |
| **B** | attribute-first, vector-search | bitmap-filter during IVF search | **rises** (scan deeper) |
| **C** | vector-first, attribute-scan | search `θk`, then filter | fixed, **recall collapses** |
| **D** | cost-based (prior SOTA) | run the cheaper of A / B | **lower envelope** |
| **E** | **partition-based (Milvus)** | route to overlapping attribute partitions only | **lowest in its regime** |

---

## Repository structure

```
.
├── replicate_milvus_attribute_filtering.ipynb   # the lab (run this)
├── requirements.txt                             # pinned, CPU-only deps
├── README.md
└── LICENSE
```

The paper PDF is intentionally **not** committed (ACM copyright); get it from the
[DOI](https://doi.org/10.1145/3448016.3457550).

---

## Reproducing / verifying

The notebook is verified to execute top-to-bottom in a fresh kernel with zero errors:

```bash
jupyter nbconvert --to notebook --execute \
  --ExecutePreprocessor.timeout=180 \
  replicate_milvus_attribute_filtering.ipynb
```

Results are seeded and stable across re-runs (up to negligible BLAS float noise).

---

## Limitations

A deliberately minimal first iteration. We do **not** reproduce: the absolute 13.7× speedup
(scale), wall-clock timing (we measure distance-computation *work* instead), billion-scale data, the
GPU SQ8H index (§3.3), SIMD/cache C++ kernels (§3.2), LSM dynamic data (§2.3), the distributed
system (§5.3), or multi-vector queries (§4.2). Our IVF is a teaching implementation, and we model
the *paper's* Strategy E (offline attribute partitions) rather than today's evolved production code
(which uses a `BitsetView` + hint-driven iterative filter). Full details in the notebook's
*Limitations* cell.

## Roadmap

Future iterations are planned to:

- [ ] Swap the toy IVF for FAISS `IVF_FLAT`/`IVF_PQ` and scale to 1M+ vectors (pushing E-vs-D up).
- [ ] Add wall-clock timing on a compiled backend alongside the work metric.
- [ ] Reproduce multi-vector query processing (§4.2).
- [ ] Add the GPU SQ8H hybrid index (§3.3) where CUDA is available.

This iteration is intentionally scoped to be small, transparent, and correct — about as faithful as
a from-scratch CPU notebook gets at this scale. The accuracy improves with scale, not with rewriting
the method.

---

## Citation

```bibtex
@inproceedings{wang2021milvus,
  title     = {Milvus: A Purpose-Built Vector Data Management System},
  author    = {Wang, Jianguo and Yi, Xiaomeng and Guo, Rentong and Jin, Hai and Xu, Peng and
               Li, Shengjun and Wang, Xiangyu and Guo, Xiangzhou and Li, Chengming and Xu, Xiaohai
               and Yu, Kun and Yuan, Yuxing and Zou, Yinghao and Long, Jiquan and Cai, Yudong and
               Li, Zhenxiang and Zhang, Zhifeng and Mo, Yihua and Gu, Jun and Jiang, Ruiyi and
               Wei, Yi and Xie, Charles},
  booktitle = {Proceedings of the 2021 International Conference on Management of Data (SIGMOD '21)},
  year      = {2021},
  doi       = {10.1145/3448016.3457550}
}
```

Official system: [github.com/milvus-io/milvus](https://github.com/milvus-io/milvus).

---

<div align="center">

*🧪 Last Lab · Iteration 1 · co-authored with Claude*

</div>
