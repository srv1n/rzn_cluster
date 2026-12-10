"""Reference for S8: Ward linkage against scipy and a brute-force Lance-Williams implementation.

scipy's `linkage(method="ward")` takes observations, not weighted centroids. Two comparisons:
  unit: all weights 1, scipy on the points themselves.
  weighted: centroid i has weight w_i. scipy runs on the points with each centroid repeated w_i times
    (coincident points merge first at height 0; those sum(w_i - 1) zero-height merges are dropped, the rest
    are the heights of the weighted Ward tree). A brute-force numpy Lance-Williams on the weighted
    centroids (O(m^3), written from the recurrence, no scipy) must agree with it; the script asserts that.
Outputs (header `f32 rows cols` or `u32 rows cols`, then little-endian data):
  <case>_points.bin f32 m x d (f32-rounded; scipy sees the same values), <case>_sizes.bin u32 m x 1,
  <case>_heights.bin f32 (m-1) x 1, <case>_cuts.bin u32 len(CUTS) x m (labels of each centroid at each cut).
"""
import sys, pathlib
import numpy as np
from scipy.cluster.hierarchy import linkage, cut_tree

out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).parent)
CUTS = [50, 10, 3]


def write(name, arr, kind):
    arr = np.ascontiguousarray(arr, dtype="<f4" if kind == "f32" else "<u4")
    rows, cols = arr.shape
    with open(out / f"{name}.bin", "wb") as f:
        f.write(f"{kind} {rows} {cols}\n".encode())
        f.write(arr.tobytes())


def brute_ward(x, w):
    """Naive weighted Ward by Lance-Williams on the cost S = 2 n_i n_j / (n_i + n_j) |c_i - c_j|^2.
    Returns (heights sorted, merge list of (a, b) as sets of original members)."""
    m = len(x)
    n = {i: float(w[i]) for i in range(m)}
    members = {i: [i] for i in range(m)}
    S = {}
    for i in range(m):
        for j in range(i + 1, m):
            S[(i, j)] = 2 * n[i] * n[j] / (n[i] + n[j]) * np.sum((x[i] - x[j]) ** 2)
    key = lambda a, b: (a, b) if a < b else (b, a)
    heights, merges = [], []
    nxt = m
    while len(n) > 1:
        (a, b), s = min(S.items(), key=lambda kv: kv[1])
        heights.append(np.sqrt(max(s, 0)))
        merges.append((list(members[a]), list(members[b])))
        for k in list(n):
            if k in (a, b):
                continue
            S[key(k, nxt)] = ((n[k] + n[a]) * S[key(k, a)] + (n[k] + n[b]) * S[key(k, b)] - n[k] * s) / (n[k] + n[a] + n[b])
        for k in list(n):
            for z in (a, b):
                S.pop(key(k, z), None)
        n[nxt] = n.pop(a) + n.pop(b)
        members[nxt] = members.pop(a) + members.pop(b)
        nxt += 1
    return np.array(heights), merges


def brute_cut(m, merges, count):
    lab = list(range(m))
    for a, b in merges[: m - count]:
        la = lab[a[0]]
        for i in b:
            lab[i] = la
        for i in a:
            lab[i] = la
    # renumber by smallest member
    ids, out_ = {}, []
    for v in lab:
        if v not in ids:
            ids[v] = len(ids)
        out_.append(ids[v])
    return np.array(out_)


def same_partition(a, b):
    return len(set(zip(a, b))) == len(set(a)) == len(set(b))


rng = np.random.default_rng(7)


def points(m, d, groups):
    centers = rng.normal(size=(groups, d)) * 3
    x = centers[rng.integers(0, groups, m)] + rng.normal(size=(m, d))
    return x.astype(np.float32)


# unit weights: scipy directly
x = points(150, 16, 12)
w = np.ones(150, dtype=np.uint32)
z = linkage(x.astype(np.float64), method="ward")
bh, bm = brute_ward(x.astype(np.float64), w)
assert np.allclose(bh, z[:, 2], rtol=1e-9), "brute force disagrees with scipy (unit)"
cuts = np.stack([cut_tree(z, n_clusters=c)[:, 0] for c in CUTS])
for c, row in zip(CUTS, cuts):
    assert same_partition(row, brute_cut(150, bm, c))
write("unit_points", x, "f32"); write("unit_sizes", w[:, None], "u32")
write("unit_heights", z[:, 2:3], "f32"); write("unit_cuts", cuts, "u32")

# weighted: scipy on repeated points, zero-height merges dropped
x = points(120, 12, 9)
w = rng.integers(1, 6, 120).astype(np.uint32)
rep = np.repeat(x.astype(np.float64), w, axis=0)
owner = np.repeat(np.arange(120), w)
z = linkage(rep, method="ward")
zero = int(np.sum(w - 1))
assert np.all(z[:zero, 2] == 0) and z[zero, 2] > 0
heights = z[zero:, 2]
bh, bm = brute_ward(x.astype(np.float64), w)
assert np.allclose(bh, heights, rtol=1e-9), "brute force disagrees with scipy (weighted)"
first = np.array([np.where(owner == i)[0][0] for i in range(120)])
cuts = []
for c in CUTS:
    lab = cut_tree(z, n_clusters=c)[:, 0][first]
    assert same_partition(lab, brute_cut(120, bm, c))
    cuts.append(lab)
write("weighted_points", x, "f32"); write("weighted_sizes", w[:, None], "u32")
write("weighted_heights", heights[:, None], "f32"); write("weighted_cuts", np.stack(cuts), "u32")
print("ok")
