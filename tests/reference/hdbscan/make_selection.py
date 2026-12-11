"""Reference fixtures for HDBSCAN's selection options against the `hdbscan` library 0.8 (story S21, ruling R21).

    python3 tests/reference/hdbscan/make_selection.py

The options: max_cluster_size, cluster_selection_epsilon, cluster_selection_epsilon_max, allow_single_cluster
and alpha, alone and in combination, under excess of mass and leaf selection.

How each reference is made, for the f32 points read back as float64:
  1. Mutual reachability as the crate defines it: core distance = distance to the min_samples-th nearest
     point, the point itself included (sklearn's convention); mr(a, b) = max(core(a), core(b), d(a, b) / alpha)
     with core distances unscaled (the library's alpha: `mst_linkage_core_vector`, `mutual_reachability`).
  2. Its minimum spanning tree (scipy), condensed with min_cluster_size and merges at one distance taken
     together (the crate's level-set rule, `src/hdbscan/tree.rs`), written as the library's condensed tree
     (parent, child, lambda_val, child_size).
  3. The library's own `compute_stability` and `get_clusters` (hdbscan/_hdbscan_tree.pyx) on that tree with
     the options: the labels the crate must reproduce exactly.

Checks of the reference itself, asserted here:
  - with min_samples 1 (plain distances, no ties) step 2 equals the library's own `condense_tree` of scipy's
    single-linkage tree, so steps 2 and 3 are the library end to end on those settings;
  - for min_samples >= 2, `hdbscan.HDBSCAN(algorithm="generic", min_samples=min_samples - 1, ...)` (the library
    counts neighbours without the point) is run end to end and its ARI against the reference is recorded in
    selection_expected.txt (ties in mutual reachability can move a few points; it is not asserted).

Outputs (header "f32 <rows> <cols>" / "u32 <rows> <cols>", little-endian):
  sel_<fixture>.bin                 points of giant and single (blobs and digits5 are the S6 fixtures' files)
  sel_<fixture>_labels.bin          "u8 <rows> <settings>": reference labels, one column per setting in the
                                    order of selection.txt, noise as 255, renumbered by first appearance
  selection.txt                     one setting per line: fixture tag selection mcs ms max_cluster_size eps
                                    eps_max allow_single alpha (0 = no max size, inf = no eps max)
  selection_expected.txt            library versions, clusters and noise per setting, end-to-end ARI

Fixtures:
  blobs, digits5   the S6 fixtures (make_hdbscan.py)
  giant            the arXiv collapse in small (ruling R19a): one large blob made of 8 close sub-blobs and a
                   small far island; excess of mass keeps the large blob whole (2 clusters) unless
                   max_cluster_size stops it
  single           one Gaussian blob in uniform noise: no cluster without allow_single_cluster, one with it
"""
import os

import hdbscan
import numpy as np
import scipy
from hdbscan._hdbscan_tree import compute_stability, condense_tree, get_clusters
from scipy.cluster.hierarchy import linkage
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.metrics import adjusted_rand_score, pairwise_distances

OUT = os.path.dirname(os.path.abspath(__file__))
INF = float("inf")


def write(name, arr):
    arr = np.ascontiguousarray(arr)
    kind = {np.dtype(np.float32): "f32", np.dtype(np.uint32): "u32", np.dtype(np.uint8): "u8"}[arr.dtype]
    rows, cols = (arr.shape[0], 1) if arr.ndim == 1 else arr.shape
    with open(os.path.join(OUT, name + ".bin"), "wb") as f:
        f.write(f"{kind} {rows} {cols}\n".encode())
        f.write(arr.astype(arr.dtype.newbyteorder("<")).tobytes())


def read(name):
    with open(os.path.join(OUT, name + ".bin"), "rb") as f:
        head = f.readline().split()
        rows, cols = int(head[1]), int(head[2])
        return np.frombuffer(f.read(), dtype="<f4").reshape(rows, cols).astype(np.float32)


def as_u32(labels):
    ids, out = {}, []
    for l in labels:
        out.append(np.iinfo(np.uint32).max if l < 0 else ids.setdefault(int(l), len(ids)))
    return np.array(out, dtype=np.uint32)


def mst_edges(x, ms, alpha):
    d = pairwise_distances(x)
    core = np.sort(d, axis=1)[:, ms - 1]
    mr = np.maximum(d / alpha, np.maximum(core[:, None], core[None, :]))
    np.fill_diagonal(mr, 0.0)
    assert mr[~np.eye(len(x), dtype=bool)].min() > 0.0, "zero mutual reachability: scipy would drop the edge"
    t = minimum_spanning_tree(mr).tocoo()
    order = np.lexsort((t.col, t.row, t.data))
    return [(int(t.row[i]), int(t.col[i]), float(t.data[i])) for i in order]


def level_set_tree(n, edges, mcs):
    """The condensed tree, in the library's format, of the single-linkage hierarchy of `edges` with all
    merges at one distance taken together; clusters numbered n (root), n + 1, ... in creation order."""
    uf = list(range(n))

    def find(a):
        while uf[a] != a:
            uf[a] = uf[uf[a]]
            a = uf[a]
        return a

    comp, size, level, kids = list(range(n)), [1] * n, [], []
    i = 0
    while i < len(edges):
        j = i
        while j < len(edges) and edges[j][2] == edges[i][2]:
            j += 1
        pairs = [(find(a), find(b)) for a, b, _ in edges[i:j]]
        pairs = [(a, b) for a, b in pairs if a != b]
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
                level.append(edges[i][2])
                kids.append([])
                size.append(0)
            x = fresh[root]
            kids[x - n].append(comp[t])
            size[x] += size[comp[t]]
        for root, x in fresh.items():
            comp[root] = x
        i = j
    assert len({find(a) for a in range(n)}) == 1, "the spanning tree must join every point"
    rows = []  # (parent, child, lambda, size)
    next_id = [n + 1]
    stack = [(n + len(level) - 1, n)]
    while stack:
        x, c = stack.pop()
        lam = 1.0 / level[x - n]
        ks = sorted(kids[x - n])
        big = [k for k in ks if size[k] >= mcs]
        for k in reversed(ks):
            if size[k] >= mcs:
                if len(big) >= 2:
                    cid = next_id[0]
                    next_id[0] += 1
                    rows.append((c, cid, lam, size[k]))
                    stack.append((k, cid))
                else:
                    stack.append((k, c))
                continue
            sub = [k]
            while sub:
                y = sub.pop()
                if y < n:
                    rows.append((c, y, lam, 1))
                else:
                    sub.extend(kids[y - n])
    dt = np.dtype([("parent", np.intp), ("child", np.intp), ("lambda_val", float), ("child_size", np.intp)])
    return np.array(rows, dtype=dt)


def library_labels(tree, s):
    stab = compute_stability(tree)
    labels, _, _ = get_clusters(tree, stab, s["sel"], bool(s["single"]), False, float(s["eps"]),
                                int(s["max"]), float(s["eps_max"]))
    return labels


def binary_tree(x, alpha, mcs):
    """The library's own condensed tree of scipy's single linkage on d / alpha (min_samples 1, no ties)."""
    z = linkage(x / alpha, method="single")
    return condense_tree(z, mcs)


def split_points(values):
    """Distances strictly between distinct sorted values (so no birth distance equals a threshold)."""
    v = np.unique(values)
    return (v[:-1] + v[1:]) / 2


def settings_for(name, x, mcs=10, ms=5):
    """The parameter sets, with epsilon, epsilon max and max_cluster_size picked from the fixture's own
    condensed tree so that each one changes the result."""
    n = len(x)
    tree = level_set_tree(n, mst_edges(x, ms, 1.0), mcs)
    ct = tree[tree["child_size"] > 1]
    births = 1.0 / ct["lambda_val"]
    mid = split_points(births)
    eps = float(mid[len(mid) // 2]) if len(mid) else 0.5
    eps_hi = float(mid[(3 * len(mid)) // 4]) if len(mid) else 1.0
    eps_max = float(mid[-1]) if len(mid) else INF
    sizes = np.sort(ct["child_size"])
    biggest = int(sizes[-1]) if len(sizes) else n
    cap = max(mcs, biggest - 1)  # stops the largest cluster, nothing else of its size
    share = int(np.ceil(0.2 * n))
    base = dict(mcs=mcs, ms=ms, max=0, eps=0.0, eps_max=INF, single=0, alpha=1.0)
    out = []

    def add(tag, sel, **kw):
        out.append(dict(base, tag=tag, sel=sel, **kw))

    for sel in ("eom", "leaf"):
        add(f"{sel}", sel)
        add(f"{sel}_max", sel, max=cap)
        add(f"{sel}_max20", sel, max=share)
        add(f"{sel}_eps", sel, eps=eps)
        add(f"{sel}_epshi", sel, eps=eps_hi)
        add(f"{sel}_single", sel, single=1)
        add(f"{sel}_alpha07", sel, alpha=0.7)
        add(f"{sel}_alpha15", sel, alpha=1.5)
        add(f"{sel}_single_eps", sel, single=1, eps=eps_hi)
        add(f"{sel}_eps_alpha", sel, eps=eps, alpha=0.7)
        add(f"{sel}_s1_eps", sel, ms=1, eps=eps)
    add("eom_epsmax", "eom", eps_max=eps_max)
    add("eom_max_eps", "eom", max=share, eps=eps)
    add("eom_single_max", "eom", single=1, max=cap)
    add("eom_all", "eom", max=share, eps=eps, eps_max=max(eps_max, eps), single=1, alpha=1.5)
    add("eom_s1_max", "eom", ms=1, max=cap)
    add("eom_s1_single", "eom", ms=1, single=1)
    return out


def main():
    rng = np.random.default_rng(21)
    fixtures = {"blobs": read("blobs"), "digits5": read("digits5")}
    # giant: 8 sub-blobs of 150 points on a ring of radius 3 (sd 0.6: they touch) and an island of 40 points
    # 40 units away.
    centres = [(3 * np.cos(a), 3 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
    big = np.vstack([rng.normal(c, 0.6, size=(150, 2)) for c in centres])
    island = rng.normal((40.0, 0.0), 0.5, size=(40, 2))
    fixtures["giant"] = np.vstack([big, island]).astype(np.float32)
    blob = rng.normal((0.0, 0.0), 1.0, size=(300, 2))
    noise = rng.uniform(-8, 8, size=(40, 2))
    fixtures["single"] = np.vstack([blob, noise]).astype(np.float32)

    lines, expected = [], [f"hdbscan {hdbscan.__version__ if hasattr(hdbscan, '__version__') else '0.8'}",
                           f"numpy {np.__version__}", f"scipy {scipy.__version__}"]
    for name, x32 in fixtures.items():
        assert len(np.unique(x32, axis=0)) == len(x32), f"{name} has exact duplicates"
        if name not in ("blobs", "digits5"):
            write(f"sel_{name}", x32)
        x = x32.astype(np.float64)
        n = len(x)
        columns = []
        for s in settings_for(name, x):
            tree = level_set_tree(n, mst_edges(x, s["ms"], s["alpha"]), s["mcs"])
            ref = library_labels(tree, s)
            if s["ms"] == 1:
                lib = library_labels(binary_tree(x, s["alpha"], s["mcs"]), s)
                assert (as_u32(lib) == as_u32(ref)).all(), f"{name} {s['tag']}: level-set tree differs from library"
            else:
                hd = hdbscan.HDBSCAN(algorithm="generic", min_cluster_size=s["mcs"], min_samples=s["ms"] - 1,
                                     alpha=float(s["alpha"]), cluster_selection_method=s["sel"],
                                     allow_single_cluster=bool(s["single"]),
                                     cluster_selection_epsilon=float(s["eps"]), max_cluster_size=int(s["max"]),
                                     cluster_selection_epsilon_max=float(s["eps_max"])).fit(x)
                expected.append(f"{name}.{s['tag']}.library_end_to_end_ari {adjusted_rand_score(hd.labels_, ref):.6f}")
            col = as_u32(ref)
            assert col[col != np.iinfo(np.uint32).max].max(initial=0) < 255
            columns.append(np.where(col == np.iinfo(np.uint32).max, 255, col).astype(np.uint8))
            k = int(ref.max()) + 1 if (ref >= 0).any() else 0
            big = np.bincount(ref[ref >= 0]).max() / n if k else 0.0
            expected.append(f"{name}.{s['tag']}.n_clusters {len(set(ref[ref >= 0].tolist()))}")
            expected.append(f"{name}.{s['tag']}.noise {(ref < 0).mean():.6f}")
            lines.append(f"{name} {s['tag']} {s['sel']} {s['mcs']} {s['ms']} {s['max']} {s['eps']!r} "
                         f"{s['eps_max']!r} {s['single']} {s['alpha']!r}")
            print(f"{name:8} {s['tag']:16} clusters {len(set(ref[ref >= 0].tolist())):3} "
                  f"noise {(ref < 0).mean():.3f} largest {big:.3f}")
        write(f"sel_{name}_labels", np.stack(columns, axis=1))
    with open(os.path.join(OUT, "selection.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(OUT, "selection_expected.txt"), "w") as f:
        f.write("\n".join(expected) + "\n")


if __name__ == "__main__":
    main()
