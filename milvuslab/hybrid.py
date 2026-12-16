"""IVF_SQ8 three ways (§3.4, Algorithm 1): all on the CPU (faiss), all on the GPU (torch), and SQ8H.

IVF_SQ8 answers a batch of queries in two steps: (1) find each query's nprobe nearest cluster centroids;
(2) scan the 8-bit codes of the vectors in those clusters. SQ8H runs step 1 on the GPU and step 2 on the CPU when the
batch is small, and everything on the GPU otherwise: the same search, only the place where each step runs changes.

The GPU path is this lab's torch implementation of IVF_SQ8 [assumption: faiss's GPU build is not on PyPI]. It
decodes the codes with faiss's own trained scalar quantizer, so it computes the same distances. The paper's setting
is data that cannot fit in GPU memory (SIFT1B): the codes live in host memory and every batch copies the codes of the
clusters it probes to the GPU, which is what makes pure-GPU search slow for small batches.
"""

import faiss
import numpy as np
import torch

from .data import f32


def build_ivf_sq8(base, nlist: int, train_size: int, seed: int = 0) -> faiss.IndexIVFScalarQuantizer:
    base = f32(base)
    quantizer = faiss.IndexFlatL2(base.shape[1])
    index = faiss.IndexIVFScalarQuantizer(quantizer, base.shape[1], nlist, faiss.ScalarQuantizer.QT_8bit,
                                          faiss.METRIC_L2)
    index.cp.min_points_per_centroid = 1  # silences faiss's small-sample warning; the clustering is the same
    sample = base[np.random.default_rng(seed).choice(len(base), min(train_size, len(base)), replace=False)]
    index.train(sample)
    index.add(base)
    return index


class HostLists:
    """The inverted lists of a faiss IVF_SQ8 index as host (pinned) tensors: per list its 8-bit codes and ids, plus
    the scalar quantizer's per-dimension minimum and range."""

    def __init__(self, index: faiss.IndexIVFScalarQuantizer):
        invlists, d = index.invlists, index.d
        self.codes, self.ids = [], []
        for list_no in range(index.nlist):
            n = invlists.list_size(list_no)
            codes = faiss.rev_swig_ptr(invlists.get_codes(list_no), n * index.code_size).copy().reshape(n, d)
            ids = faiss.rev_swig_ptr(invlists.get_ids(list_no), n).copy()
            self.codes.append(torch.from_numpy(codes).pin_memory() if torch.cuda.is_available() else torch.from_numpy(codes))
            self.ids.append(torch.from_numpy(ids))
        trained = faiss.vector_to_array(index.sq.trained).reshape(2, d)
        self.vmin, self.vdiff = torch.from_numpy(trained[0]), torch.from_numpy(trained[1])
        self.centroids = torch.from_numpy(index.quantizer.reconstruct_n(0, index.nlist))
        self.by_residual = bool(index.by_residual)  # faiss encodes x - centroid by default

    def decode(self, codes: torch.Tensor, owner: torch.Tensor, device) -> torch.Tensor:
        """faiss's 8-bit codec: x = vmin + (code + 0.5) / 255 × vdiff, plus the list's centroid when the index
        encodes residuals."""
        x = self.vmin.to(device) + (codes.float() + 0.5) / 255 * self.vdiff.to(device)
        return x + self.centroids.to(device)[owner] if self.by_residual else x


def coarse_step(centroids: torch.Tensor, queries: torch.Tensor, nprobe: int):
    """Step 1: the nprobe nearest centroids of every query (on whatever device the tensors are on)."""
    d = (queries ** 2).sum(1, keepdim=True) - 2 * queries @ centroids.T + (centroids ** 2).sum(1)[None]
    distances, lists = torch.topk(d, nprobe, dim=1, largest=False)
    return distances, lists


def search_cpu(index, queries, k: int, nprobe: int):
    """Pure CPU: both steps in faiss."""
    index.nprobe = nprobe
    return index.search(f32(queries), k)


def search_hybrid(index, gpu_centroids: torch.Tensor, queries, k: int, nprobe: int):
    """SQ8H for a small batch: step 1 on the GPU, step 2 on the CPU (faiss search_preassigned with those lists).

    faiss's search() splits the queries over its threads and calls search_preassigned on each slice, so in the
    default parallel_mode 0 a direct search_preassigned call runs on one thread [faiss IndexIVF.cpp]. Mode 3, "split
    over queries with a finer granularity", runs the same scan on all threads; the results are identical."""
    q = torch.from_numpy(f32(queries)).to(gpu_centroids.device)
    distances, lists = coarse_step(gpu_centroids, q, nprobe)
    index.nprobe, mode = nprobe, index.parallel_mode
    index.parallel_mode = 3
    try:
        return index.search_preassigned(f32(queries), k, lists.cpu().numpy().astype(np.int64),
                                        distances.cpu().numpy().astype(np.float32))
    finally:
        index.parallel_mode = mode  # search_cpu keeps faiss's default


def search_gpu(host: HostLists, gpu_centroids, queries, k: int, nprobe: int, device, query_chunk: int = 64):
    """Pure GPU: step 1 and step 2 on the GPU. The codes of every list the batch probes are copied from host memory
    once for this batch (the data does not fit in GPU memory), decoded with the trained quantizer, and each query
    scans only its own nprobe lists (a chunk of queries at a time, to bound memory)."""
    q_all = torch.from_numpy(f32(queries)).to(device)
    _, lists = coarse_step(gpu_centroids, q_all, nprobe)
    probed = torch.unique(lists).tolist()
    codes = torch.cat([host.codes[j] for j in probed]).to(device, non_blocking=True)
    ids = torch.cat([host.ids[j] for j in probed]).to(device)
    owner = torch.cat([torch.full((len(host.ids[j]),), j, dtype=torch.long) for j in probed]).to(device)
    x = host.decode(codes, owner, device)
    x_norm = (x ** 2).sum(1)
    out_d, out_i = [], []
    for start in range(0, len(q_all), query_chunk):
        q, l = q_all[start:start + query_chunk], lists[start:start + query_chunk]
        probes = torch.zeros(len(q), len(host.ids), dtype=torch.bool, device=device)
        probes[torch.arange(len(q), device=device)[:, None], l] = True
        d = ((q ** 2).sum(1, keepdim=True) - 2 * q @ x.T + x_norm[None]).masked_fill(~probes[:, owner], float("inf"))
        top = torch.topk(d, k, dim=1, largest=False)
        out_d.append(top.values)
        out_i.append(ids[top.indices].masked_fill(torch.isinf(top.values), -1))
    if device.type == "cuda":
        torch.cuda.synchronize()
    return torch.cat(out_d).cpu().numpy(), torch.cat(out_i).cpu().numpy()


def topk_agreement(a_ids, b_ids) -> float:
    """The fraction of returned ids two searches share, query by query (order ignored)."""
    shared = [len(set(x[x >= 0]) & set(y[y >= 0])) / max(1, len(set(y[y >= 0]))) for x, y in zip(a_ids, b_ids)]
    return float(np.mean(shared))
