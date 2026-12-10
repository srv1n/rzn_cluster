"""Reference fixtures for placing new rows (spec 6.2, "Placement, layout"), from umap-learn's `transform`.

    python3 tests/reference/place/make_place_fixtures.py

Each data set is split by row: row i is placed when i % 3 == 2 and fitted otherwise. For seeds 0 to 4,
umap-learn fits on the fitted rows (n_neighbors = 16, which is the crate's k = 15, `random_state` = seed,
its default spectral start) and `transform`s the placed rows. The written map has one row per input row:
fitted rows at their fitted coordinates, placed rows at their transformed coordinates.

Trustworthiness of the placed rows: scikit-learn's formula (Venna and Kaski 2001) with only the placed
rows as queries, and neighbours and ranks taken among all rows (fitted and placed), ties by index.

Reads tests/reference/data and tests/reference/layout; writes raw little-endian files with a one-line
header ("f32 <rows> <cols>") and expected.txt into this folder.
"""
import os
import sys
import warnings

import numpy as np
import sklearn
import umap

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "..")
K = 15
SEEDS = range(5)
expected = [f"numpy {np.__version__}", f"sklearn {sklearn.__version__}", f"umap-learn {umap.__version__}"]


def read(path):
    with open(path, "rb") as f:
        kind, rows, cols = f.readline().split()
        dt = {b"f32": "<f4", b"u32": "<u4"}[kind]
        return np.frombuffer(f.read(), dtype=dt).reshape(int(rows), int(cols))


def write(name, arr):
    arr = np.ascontiguousarray(arr.astype(np.float32))
    rows, cols = arr.shape
    with open(os.path.join(HERE, name + ".bin"), "wb") as f:
        f.write(f"f32 {rows} {cols}\n".encode())
        f.write(arr.astype("<f4").tobytes())


def input_dist(x, metric):
    x = x.astype(np.float64)
    if metric == "cosine":
        u = x / np.linalg.norm(x, axis=1, keepdims=True)
        return 1.0 - u @ u.T
    sq = (x * x).sum(1)
    return np.maximum(sq[:, None] + sq[None, :] - 2.0 * x @ x.T, 0.0)


def placed_trust(x, emb, metric, queries, k=K):
    n = x.shape[0]
    dx = input_dist(x, metric)
    e = emb.astype(np.float64)
    penalty = 0.0
    for i in queries:
        di = dx[i].copy()
        di[i] = np.inf
        order = np.lexsort((np.arange(n), di))
        rank = np.empty(n, np.int64)
        rank[order] = np.arange(1, n + 1)
        de = ((e - e[i]) ** 2).sum(1)
        de[i] = np.inf
        nn = np.lexsort((np.arange(n), de))[:k]
        penalty += np.maximum(rank[nn] - k, 0).sum()
    s = len(queries)
    return 1.0 - penalty * 2.0 / (s * k * (2.0 * n - 3.0 * k - 1.0))


def place_reference(name, x, metric):
    n = x.shape[0]
    placed = np.arange(n) % 3 == 2
    queries = np.where(placed)[0]
    trust = []
    for s in SEEDS:
        m = umap.UMAP(n_neighbors=K + 1, metric=metric, random_state=s).fit(x[~placed])
        emb = np.empty((n, 2), np.float32)
        emb[~placed] = m.embedding_
        emb[placed] = m.transform(x[placed])
        write(f"{name}_seed{s}", emb)
        trust.append(placed_trust(x, emb, metric, queries))
    expected.append(f"{name}.place_trust " + " ".join(f"{t:.6f}" for t in trust))
    expected.append(f"{name}.place_trust_median {np.median(trust):.6f}")
    print(name, trust, file=sys.stderr)


def main():
    warnings.filterwarnings("ignore")
    place_reference("digits", read(os.path.join(REF, "data", "digits.bin")), "euclidean")
    place_reference("cosine", read(os.path.join(REF, "data", "cosine.bin")), "cosine")
    place_reference("cancer", read(os.path.join(REF, "layout", "cancer.bin")), "euclidean")
    with open(os.path.join(HERE, "expected.txt"), "w") as f:
        f.write("\n".join(expected) + "\n")
    print("\n".join(expected), file=sys.stderr)


if __name__ == "__main__":
    main()
