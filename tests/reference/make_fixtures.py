"""Reference fixtures for rzn_cluster's tests (spec section 6).

Writes raw little-endian files with a one-line text header ("f32 <rows> <cols>" or "u32 <rows> <cols>")
into tests/reference/data/, and scalar expectations into tests/reference/data/expected.txt.

    python3 tests/reference/make_fixtures.py

Pinned versions this was generated with are written to expected.txt.
"""
import os
import sys

import numpy as np
import sklearn
from sklearn.cluster import KMeans
from sklearn.datasets import load_digits, make_blobs
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
K_NN = 15
SEEDS = range(5)
expected = [f"numpy {np.__version__}", f"sklearn {sklearn.__version__}"]


def write(name, arr):
    arr = np.ascontiguousarray(arr)
    kind = {np.dtype(np.float32): "f32", np.dtype(np.uint32): "u32"}[arr.dtype]
    rows, cols = (arr.shape[0], 1) if arr.ndim == 1 else arr.shape
    with open(os.path.join(OUT, name + ".bin"), "wb") as f:
        f.write(f"{kind} {rows} {cols}\n".encode())
        f.write(arr.astype(arr.dtype.newbyteorder("<")).tobytes())


def unique_rows(x):
    """Drops exact duplicate rows, keeping first occurrences in order (the crate collapses them)."""
    _, idx = np.unique(x, axis=0, return_index=True)
    return x[np.sort(idx)], len(x) - len(idx)


def kmeans_reference(name, x, k, weights=None):
    inertia = []
    for s in SEEDS:
        km = KMeans(n_clusters=k, n_init=1, random_state=s).fit(x, sample_weight=weights)
        inertia.append(km.inertia_)
    expected.append(f"{name}.kmeans_k {k}")
    expected.append(f"{name}.kmeans_inertia " + " ".join(f"{v:.6f}" for v in inertia))
    expected.append(f"{name}.kmeans_inertia_median {np.median(inertia):.6f}")
    return km


def knn_reference(name, x, metric):
    nn = NearestNeighbors(n_neighbors=K_NN, algorithm="brute", metric=metric).fit(x)
    dist, ids = nn.kneighbors()  # excludes each point itself
    write(f"{name}_knn_ids", ids.astype(np.uint32))
    write(f"{name}_knn_dist", dist.astype(np.float32))


def main():
    os.makedirs(OUT, exist_ok=True)

    # Well separated blobs: k-means must recover the truth exactly.
    x, y = make_blobs(n_samples=3000, n_features=32, centers=8, cluster_std=1.0, center_box=(-20, 20), random_state=0)
    x = x.astype(np.float32)
    write("blobs_sep", x)
    write("blobs_sep_truth", y.astype(np.uint32))
    km = kmeans_reference("blobs_sep", x, 8)
    expected.append(f"blobs_sep.sklearn_ari {adjusted_rand_score(y, km.labels_):.6f}")
    knn_reference("blobs_sep", x, "euclidean")

    # Overlapping blobs: local minima matter.
    x, y = make_blobs(n_samples=5000, n_features=16, centers=20, cluster_std=2.5, center_box=(-10, 10), random_state=1)
    x = x.astype(np.float32)
    write("blobs_hard", x)
    kmeans_reference("blobs_hard", x, 20)
    knn_reference("blobs_hard", x, "euclidean")

    # Digits, 8x8 images; exact duplicate images removed.
    x, dropped = unique_rows(load_digits().data.astype(np.float32))
    expected.append(f"digits.duplicates_removed {dropped}")
    write("digits", x)
    kmeans_reference("digits", x, 10)
    knn_reference("digits", x, "euclidean")

    # Weighted k-means: integer weights 1..4 on 2,000 overlapping-blob rows.
    rng = np.random.default_rng(3)
    x, _ = make_blobs(n_samples=2000, n_features=16, centers=10, cluster_std=2.5, center_box=(-10, 10), random_state=2)
    x = x.astype(np.float32)
    w = rng.integers(1, 5, size=len(x)).astype(np.float32)
    write("weighted", x)
    write("weighted_w", w.astype(np.uint32))
    kmeans_reference("weighted", x, 10, weights=w)

    # Cosine: 4,000 noisy directions around 12 random unit centres in 128 dimensions.
    rng = np.random.default_rng(4)
    centres = rng.standard_normal((12, 128))
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    y = rng.integers(0, 12, size=4000)
    x = centres[y] + rng.standard_normal((4000, 128)) * 0.06
    x = (x * rng.uniform(0.5, 2.0, size=(4000, 1))).astype(np.float32)  # scale must not matter
    write("cosine", x)
    write("cosine_truth", y.astype(np.uint32))
    knn_reference("cosine", x, "cosine")

    with open(os.path.join(OUT, "expected.txt"), "w") as f:
        f.write("\n".join(expected) + "\n")
    print("\n".join(expected), file=sys.stderr)


if __name__ == "__main__":
    main()
