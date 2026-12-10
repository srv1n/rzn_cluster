"""Reference fixtures for the layout (spec 6.2: fuzzy graph, curve fit, layout), from umap-learn.

    python3 tests/reference/layout/make_layout_fixtures.py

Reads the data and kNN fixtures of tests/reference/data (written by tests/reference/make_fixtures.py) and
writes raw little-endian files with a one-line header ("f32 <rows> <cols>" or "u32 <rows> <cols>") and
expected.txt into this folder.

umap-learn counts the point itself as its first neighbour, so the crate's graph of k = 15 neighbours is
umap-learn's n_neighbors = 16; every umap-learn call here uses 16.
"""
import os
import sys
import warnings

import numpy as np
import sklearn
import umap
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.manifold import trustworthiness
from sklearn.preprocessing import StandardScaler
from umap.umap_ import find_ab_params, fuzzy_simplicial_set

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
K = 15
SEEDS = range(5)
expected = [f"numpy {np.__version__}", f"sklearn {sklearn.__version__}", f"umap-learn {umap.__version__}"]


def read(path):
    with open(path, "rb") as f:
        kind, rows, cols = f.readline().split()
        dt = {b"f32": "<f4", b"u32": "<u4"}[kind]
        return np.frombuffer(f.read(), dtype=dt).reshape(int(rows), int(cols))


def write(name, arr):
    arr = np.ascontiguousarray(arr)
    kind = {np.dtype(np.float32): "f32", np.dtype(np.uint32): "u32"}[arr.dtype]
    rows, cols = (arr.shape[0], 1) if arr.ndim == 1 else arr.shape
    with open(os.path.join(HERE, name + ".bin"), "wb") as f:
        f.write(f"{kind} {rows} {cols}\n".encode())
        f.write(arr.astype(arr.dtype.newbyteorder("<")).tobytes())


def fuzzy_reference(name):
    """umap-learn's fuzzy graph on the scikit-learn brute-force kNN, with each point prepended as its own
    first neighbour at distance 0, as umap-learn's own kNN returns it."""
    ids = read(os.path.join(DATA, f"{name}_knn_ids.bin")).astype(np.int64)
    dist = read(os.path.join(DATA, f"{name}_knn_dist.bin")).astype(np.float32)
    n = ids.shape[0]
    ids = np.hstack([np.arange(n)[:, None], ids])
    dist = np.hstack([np.zeros((n, 1), np.float32), dist])
    g, _, _ = fuzzy_simplicial_set(
        np.zeros((n, 1)), K + 1, np.random.RandomState(0), "euclidean", knn_indices=ids, knn_dists=dist
    )
    g = g.tocsr()
    g.sort_indices()
    write(f"{name}_fuzzy_offsets", g.indptr.astype(np.uint32))
    write(f"{name}_fuzzy_cols", g.indices.astype(np.uint32))
    write(f"{name}_fuzzy_vals", g.data.astype(np.float32))
    expected.append(f"{name}.fuzzy_edges {g.nnz}")


def curve_reference():
    lines = []
    for spread in [0.5, 1.0, 2.0, 3.0]:
        for md in [0.0, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.8, 0.99]:
            md = md * spread
            a, b = find_ab_params(spread, md)
            lines.append(f"{md!r} {spread!r} {float(a)!r} {float(b)!r}")
    with open(os.path.join(HERE, "curve.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


def knn_accuracy(emb, y, k=K):
    """Leave-one-out k-nearest-neighbour accuracy on the map: majority of the k nearest other points
    (ties in distance by index), ties in the vote to the smallest label."""
    d = ((emb[:, None, :].astype(np.float64) - emb[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d, np.inf)
    nn = np.argsort(d, axis=1, kind="stable")[:, :k]
    votes = y[nn]
    pred = np.array([np.bincount(v, minlength=y.max() + 1).argmax() for v in votes])
    return float((pred == y).mean())


def layout_reference(name, x, y, metric):
    for init in ["spectral", "pca"]:
        trust, acc = [], []
        for s in SEEDS:
            emb = umap.UMAP(n_neighbors=K + 1, metric=metric, init=init, random_state=s).fit_transform(x)
            trust.append(trustworthiness(x, emb, n_neighbors=K, metric=metric))
            acc.append(knn_accuracy(emb, y))
            if name == "digits" and init == "spectral" and s == 0:
                write("digits_umap_seed0", emb.astype(np.float32))
                expected.append(f"digits.umap_seed0_trust {trust[-1]:.6f}")
        expected.append(f"{name}.{init}.trust " + " ".join(f"{t:.6f}" for t in trust))
        expected.append(f"{name}.{init}.trust_median {np.median(trust):.6f}")
        expected.append(f"{name}.{init}.knn_acc " + " ".join(f"{a:.6f}" for a in acc))
        expected.append(f"{name}.{init}.knn_acc_median {np.median(acc):.6f}")
        print(name, init, np.median(trust), np.median(acc), file=sys.stderr)


def main():
    warnings.filterwarnings("ignore")
    curve_reference()
    fuzzy_reference("digits")
    fuzzy_reference("cosine")

    digits = load_digits()
    write("digits_truth", digits.target.astype(np.uint32))
    layout_reference("digits", read(os.path.join(DATA, "digits.bin")), digits.target, "euclidean")

    cosine = read(os.path.join(DATA, "cosine.bin"))
    y = read(os.path.join(DATA, "cosine_truth.bin")).ravel().astype(np.int64)
    layout_reference("cosine", cosine, y, "cosine")

    bc = load_breast_cancer()
    x = StandardScaler().fit_transform(bc.data).astype(np.float32)
    write("cancer", x)
    write("cancer_truth", bc.target.astype(np.uint32))
    layout_reference("cancer", x, bc.target, "euclidean")

    with open(os.path.join(HERE, "expected.txt"), "w") as f:
        f.write("\n".join(expected) + "\n")
    print("\n".join(expected), file=sys.stderr)


if __name__ == "__main__":
    main()
