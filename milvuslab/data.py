"""The datasets: SIFT vectors from their public home, the random attribute of §7.5, two-vector entities.

SIFT1M and SIFT1B (BIGANN) are published by INRIA at http://corpus-texmex.irisa.fr [paper §7.1, ref. 34]. The
SIFT1M files are read from the Hugging Face Hub dataset `qbo-odp/sift1m`, which holds the four files of
ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz unpacked. A download that fails raises: nothing here falls
back to synthetic vectors.
"""

import gzip
import os
import shutil
import urllib.request
from pathlib import Path

import numpy as np

SIFT1M_REPO = "qbo-odp/sift1m"
TEXMEX_FTP = "ftp://ftp.irisa.fr/local/texmex/corpus/"


def read_vecs(path, dtype: str) -> np.ndarray:
    """A memory-mapped view of a TEXMEX .fvecs / .ivecs / .bvecs file: one row per vector, without the length field.

    Every record is a little-endian int32 dimension followed by that many float32, int32 or uint8 components.
    """
    item = np.dtype(dtype).itemsize
    dim = int(np.fromfile(path, dtype="<i4", count=1)[0])
    raw = np.memmap(path, dtype=dtype, mode="r")
    return raw.reshape(-1, dim + 4 // item)[:, 4 // item:]


def f32(vectors) -> np.ndarray:
    """A contiguous float32 copy of a slice of vectors (what faiss and torch take)."""
    return np.ascontiguousarray(vectors, dtype=np.float32)


def _sift1m(filename: str) -> str:
    from huggingface_hub import hf_hub_download
    return hf_hub_download(SIFT1M_REPO, filename, repo_type="dataset")


def _bigann(filename: str, records: int | None) -> Path:
    """A BIGANN file: from $BIGANN_DIR when it is there, else the first `records` vectors streamed from TEXMEX."""
    local = Path(os.environ.get("BIGANN_DIR", "")) / filename
    if os.environ.get("BIGANN_DIR") and local.exists():
        return local
    cache = Path(os.environ.get("LASTLAB_DATA", Path.home() / ".cache" / "lastlab-milvus"))
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / (filename if records is None else f"{Path(filename).stem}.first{records}.bvecs")
    if not target.exists():
        size = None if records is None else records * (4 + 128)
        with urllib.request.urlopen(TEXMEX_FTP + filename + ".gz", timeout=600) as response, \
                gzip.GzipFile(fileobj=response) as stream, open(str(target) + ".part", "wb") as out:
            if size is None:
                shutil.copyfileobj(stream, out, 1 << 24)
            else:
                while size > 0:
                    block = stream.read(min(size, 1 << 24))
                    if not block:
                        raise IOError(f"{filename}.gz ended {size} bytes early")
                    out.write(block)
                    size -= len(block)
        os.replace(str(target) + ".part", target)
    return target


def load_vectors(config: dict) -> dict:
    """The base vectors and the query vectors of an environment's `[data]` table.

    `dataset` is `sift1m_learn` (the 100,000 learning vectors of SIFT1M as the base), `sift1m` (its 1,000,000 base
    vectors) or `bigann` (the first `n_base` vectors of SIFT1B, as the paper takes its SIFT10M and SIFT100M). The
    queries are always the dataset's own query file, disjoint from the base.
    """
    name, n_base = config["dataset"], config["n_base"]
    if name == "sift1m_learn":
        base, queries = read_vecs(_sift1m("sift_learn.fvecs"), "<f4"), read_vecs(_sift1m("sift_query.fvecs"), "<f4")
    elif name == "sift1m":
        base, queries = read_vecs(_sift1m("sift_base.fvecs"), "<f4"), read_vecs(_sift1m("sift_query.fvecs"), "<f4")
    elif name == "bigann":
        base = read_vecs(_bigann("bigann_base.bvecs", n_base), "u1")
        queries = read_vecs(_bigann("bigann_query.bvecs", None), "u1")
    else:
        raise ValueError(f"unknown dataset {name!r}")
    if len(base) < n_base:
        raise ValueError(f"{name} has {len(base):,} base vectors, the config asks for {n_base:,}")
    # in memory as float32 when that is small (SIFT1M: 512 MB); a larger base stays memory-mapped on disk
    base = f32(base[:n_base]) if n_base <= 2_000_000 else base[:n_base]
    return {"name": name, "base": base, "queries": f32(queries)}


def sift1m_ground_truth() -> np.ndarray:
    """SIFT1M's published exact neighbours: for each of its 10,000 queries, the 100 nearest base vectors."""
    return np.asarray(read_vecs(_sift1m("sift_groundtruth.ivecs"), "<i4"))


def random_attribute(n: int, low: int, high: int, seed: int) -> np.ndarray:
    """"augment each vector with an attribute of a random value ranging from 0 to 10000" [paper §7.5]."""
    return np.random.default_rng(seed).integers(low, high + 1, size=n, dtype=np.int64)


def two_vector_entities(vectors: np.ndarray) -> list[np.ndarray]:
    """Splits every 128-d SIFT descriptor into two 64-d vectors, so that each entity has two vectors.

    [assumption] The paper's multi-vector data is Recipe1M (a text vector and an image vector per recipe), which
    is not public without registration. A SIFT descriptor is a 4x4 grid of 8-bin gradient histograms; its first
    64 components describe the upper half of the image patch and its last 64 the lower half: two correlated but
    different views of one entity.
    """
    half = vectors.shape[1] // 2
    return [f32(vectors[:, :half]), f32(vectors[:, half:])]
