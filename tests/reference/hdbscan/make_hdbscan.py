"""Reference fixtures for the exact HDBSCAN path (spec 2.6, 6.2; story S6).

Writes raw little-endian files with a one-line text header ("f32 <rows> <cols>" or "u32 <rows> <cols>")
next to this script, and scalar expectations into expected.txt here.

    python3 tests/reference/hdbscan/make_hdbscan.py

Fixtures (2-D and 5-D points, the space HDBSCAN runs on in the pipeline):
  blobs     make_blobs, 6 centres of unequal spread, plus uniform background noise
  moons     make_moons with noise, plus uniform background noise
  digits2   umap-learn 2-D layout of scikit-learn digits (n_neighbors 15, min_dist 0, random_state 42)
  digits5   umap-learn 5-D layout of the same (the pipeline's clustering layout, spec 2.6)

For every fixture and parameter set, all from the f32 points read back as float64:
  <name>_<tag>_labels    sklearn.cluster.HDBSCAN labels (noise as u32::MAX)
  <name>_<tag>_levelset  the same single-linkage tree from sklearn, condensed with merges at equal distance
                         taken together (level_set below), which is the crate's rule (src/hdbscan/tree.rs)
  expected.txt           cluster count and noise share of both, the number of tied merges in sklearn's tree,
                         and the total weight of scipy's minimum spanning tree of the mutual-reachability matrix

Ties: mutual-reachability distances repeat (every edge dominated by a point's core distance has that
value), so with min_samples > 1 sklearn's binary tree orders some merges at one distance by their position
in the edge list. Only min_samples = 1 (plain distances) is tie-free on these fixtures.
"""
import os

import numpy as np
import scipy
import sklearn
import umap
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.cluster import HDBSCAN
from sklearn.datasets import load_digits, make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score, pairwise_distances

OUT = os.path.dirname(os.path.abspath(__file__))
# (name, min_cluster_size, min_samples, selection)
SETTINGS = [
    ("d", 10, None, "eom"),
    ("m25s5", 25, 5, "eom"),
    ("s1", 10, 1, "eom"),
    ("leaf", 10, None, "leaf"),
    ("leafs1", 10, 1, "leaf"),
]
expected = [f"numpy {np.__version__}", f"sklearn {sklearn.__version__}", f"scipy {scipy.__version__}",
            f"umap {umap.__version__}"]


def write(name, arr):
    arr = np.ascontiguousarray(arr)
    kind = {np.dtype(np.float32): "f32", np.dtype(np.uint32): "u32"}[arr.dtype]
    rows, cols = (arr.shape[0], 1) if arr.ndim == 1 else arr.shape
    with open(os.path.join(OUT, name + ".bin"), "wb") as f:
        f.write(f"{kind} {rows} {cols}\n".encode())
        f.write(arr.astype(arr.dtype.newbyteorder("<")).tobytes())


def mst_weight(x, min_samples):
    d = pairwise_distances(x)
    core = np.sort(d, axis=1)[:, min_samples - 1]  # includes the point itself, as sklearn does
    mr = np.maximum(d, np.maximum(core[:, None], core[None, :]))
    np.fill_diagonal(mr, 0.0)
    off = mr[~np.eye(len(x), dtype=bool)]
    assert off.min() > 0.0, "zero mutual-reachability distance: scipy would drop the edge"
    return minimum_spanning_tree(mr).sum()


def level_set(slt, n, mcs, selection):
    """Condense sklearn's single-linkage tree with all merges at one distance taken as one multi-way merge,
    then select (excess of mass or leaf) and label as sklearn does. Unit weights only."""
    rows = list(slt)
    rep = list(range(n)) + [0] * len(rows)  # a point inside each sklearn node
    for i, r in enumerate(rows):
        rep[n + i] = rep[int(r["left_node"])]
    uf = list(range(n))

    def find(a):
        while uf[a] != a:
            uf[a] = uf[uf[a]]
            a = uf[a]
        return a

    comp, size, level, kids = list(range(n)), [1] * n, [], []
    i = 0
    while i < len(rows):
        j = i
        while j < len(rows) and rows[j]["value"] == rows[i]["value"]:
            j += 1
        pairs = [(find(rep[int(r["left_node"])]), find(rep[int(r["right_node"])])) for r in rows[i:j]]
        for a, b in pairs:
            a, b = find(a), find(b)
            if a != b:
                uf[b] = a
        touched = []
        for a, b in pairs:
            for t in (a, b):
                if t not in touched:
                    touched.append(t)
        fresh = {}
        for t in touched:
            root = find(t)
            if root not in fresh:
                fresh[root] = n + len(level)
                level.append(rows[i]["value"])
                kids.append([])
                size.append(0)
            x = fresh[root]
            kids[x - n].append(comp[t])
            size[x] += size[comp[t]]
        for root, x in fresh.items():
            comp[root] = x
        i = j
    lam = lambda d: 1.0 / d if d > 0 else np.inf
    parent, birth, stab, has_child, left = [-1], [0.0], [0.0], [False], [0] * n
    stack = [(n + len(level) - 1, 0)]
    while stack:
        x, c = stack.pop()
        lv = lam(level[x - n])
        big = [k for k in kids[x - n] if size[k] >= mcs]
        for k in kids[x - n]:
            if size[k] >= mcs:
                if len(big) >= 2:
                    parent.append(c), birth.append(lv), stab.append(0.0), has_child.append(False)
                    has_child[c] = True
                    stab[c] += (lv - birth[c]) * size[k]
                    stack.append((k, len(parent) - 1))
                else:
                    stack.append((k, c))
                continue
            sub = [k]
            while sub:
                y = sub.pop()
                if y < n:
                    left[y] = c
                    stab[c] += lv - birth[c]
                else:
                    sub.extend(kids[y - n])
    k = len(parent)
    selected = [False] * k
    if selection == "leaf":
        for c in range(1, k):
            selected[c] = not has_child[c]
    else:
        st, child_sum, chose = stab[:], [0.0] * k, [False] * k
        for c in range(k - 1, 0, -1):
            if child_sum[c] > st[c]:
                st[c] = child_sum[c]
            else:
                chose[c] = True
            child_sum[parent[c]] += st[c]
        hidden = [False] * k
        for c in range(1, k):
            p = parent[c]
            hidden[c] = hidden[p] or (p != 0 and chose[p])
            selected[c] = chose[c] and not hidden[c]
    label = [-1] * k
    for c in range(k):
        if selected[c]:
            label[c] = c
        elif c > 0:
            label[c] = label[parent[c]]
    return np.array([label[left[i]] for i in range(n)])


def as_u32(labels):
    """Noise as u32::MAX, clusters renumbered 0..k by first appearance."""
    ids = {}
    out = []
    for l in labels:
        out.append(np.iinfo(np.uint32).max if l < 0 else ids.setdefault(l, len(ids)))
    return np.array(out, dtype=np.uint32)


def reference(name, x32):
    write(name, x32)
    x = x32.astype(np.float64)
    assert len(np.unique(x32, axis=0)) == len(x32), f"{name} has exact duplicates"
    expected.append(f"{name}.n {len(x)}")
    for tag, mcs, ms, sel in SETTINGS:
        hd = HDBSCAN(min_cluster_size=mcs, min_samples=ms, cluster_selection_method=sel).fit(x)
        write(f"{name}_{tag}_labels", as_u32(hd.labels_))
        k = int(hd.labels_.max()) + 1
        noise = float((hd.labels_ < 0).mean())
        _, counts = np.unique(hd._single_linkage_tree_["value"], return_counts=True)
        ties = int(counts[counts > 1].sum())
        ls = level_set(hd._single_linkage_tree_, len(x), mcs, sel)
        write(f"{name}_{tag}_levelset", as_u32(ls))
        ls_k = len(set(ls.tolist()) - {-1})
        expected.append(f"{name}.{tag}.n_clusters {k}")
        expected.append(f"{name}.{tag}.noise {noise:.6f}")
        expected.append(f"{name}.{tag}.tied_merges {ties}")
        expected.append(f"{name}.{tag}.levelset_n_clusters {ls_k}")
        expected.append(f"{name}.{tag}.levelset_ari_vs_sklearn {adjusted_rand_score(ls, hd.labels_):.6f}")
        w = mst_weight(x, ms if ms is not None else mcs)
        expected.append(f"{name}.{tag}.mst_weight {w:.9g}")
        print(name, tag, "clusters", k, "noise", round(noise, 4), "tied merges", ties, "level-set clusters", ls_k,
              "ARI", round(adjusted_rand_score(ls, hd.labels_), 6))


def main():
    rng = np.random.default_rng(7)

    x, _ = make_blobs(n_samples=2000, n_features=2, centers=6, cluster_std=[0.4, 0.8, 1.2, 0.6, 1.0, 0.5],
                      center_box=(-12, 12), random_state=3)
    noise = rng.uniform(x.min(axis=0) - 2, x.max(axis=0) + 2, size=(200, 2))
    reference("blobs", np.vstack([x, noise]).astype(np.float32))

    x, _ = make_moons(n_samples=1500, noise=0.07, random_state=1)
    noise = rng.uniform(x.min(axis=0) - 0.3, x.max(axis=0) + 0.3, size=(100, 2))
    reference("moons", np.vstack([x, noise]).astype(np.float32))

    digits = load_digits().data
    for dim in (2, 5):
        lay = umap.UMAP(n_neighbors=15, min_dist=0.0, n_components=dim, random_state=42).fit_transform(digits)
        reference(f"digits{dim}", lay.astype(np.float32))

    with open(os.path.join(OUT, "expected.txt"), "w") as f:
        f.write("\n".join(expected) + "\n")


if __name__ == "__main__":
    main()
