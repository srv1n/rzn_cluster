"""Scores the runs of `benches/evals.rs` (story S15, spec 6.4). Prints aggregate numbers only.

python3 -I benches/evals.py gold <f32> <dim> <dir>
    The gold graph: exact cosine top 15 among the distinct rows (first occurrence of byte-equal rows kept, as the
    crate's guards do), written as `<dir>/gold_knn.ids` / `.dist` in the layout `evals.rs gold` reads (one list of
    input-row ids per row; `u32::MAX` for collapsed rows). NumPy on Accelerate: minutes where the crate's exact
    search on 3 threads takes far longer.
python3 -I benches/evals.py order <ids.txt> <out.u32> [<posts.jsonl> ...]
    Row order by post time, oldest first. Reddit post ids are base-36 counters, so the id is the sort key;
    each `posts.jsonl` (lines with `id` and `created_utc`) is used to check that id order is time order.
python3 -I benches/evals.py score <f32> <dim> <dir> <ref> <name> [<name> ...]
    Each run against the reference run: ARI on all rows (noise one class), ARI on rows clustered in both,
    noise share, clusters, small-topic recall (reference clusters under 4 x 50 rows matched by a cluster
    with Jaccard >= 0.5), trustworthiness at 15 of the 2-D map on a fixed 5,000-row sample (cosine).
    A run with a `.src` file has planted rows after the first n: they are scored apart (copies labelled
    like their source row).
python3 -I benches/evals.py stale <dir> <steps> <seeds> [tag]
    E5: per step, ARI of the placed map against each rebuild, and the floor (rebuilds against each other).
"""

import itertools
import json
import os
import sys

import numpy as np
from scipy.sparse import coo_matrix
from sklearn.manifold import trustworthiness
from sklearn.metrics import adjusted_rand_score

MCS = 50
TRUST_ROWS = 5000


def labels(path):
    return np.fromfile(path, dtype="<i4")


def ari_pair(a, b):
    keep = (a != -2) & (b != -2)
    both = keep & (a >= 0) & (b >= 0)
    return adjusted_rand_score(a[keep], b[keep]), adjusted_rand_score(a[both], b[both])


def small_topic_recall(ref, var):
    sizes = np.bincount(ref[ref >= 0])
    small = np.flatnonzero((sizes > 0) & (sizes < 4 * MCS))
    if len(small) == 0:
        return float("nan"), 0
    m = (ref >= 0) & (var >= 0)
    cont = coo_matrix((np.ones(m.sum()), (ref[m], var[m]))).tocsr()
    vsizes = np.bincount(var[var >= 0], minlength=cont.shape[1])
    hit = 0
    for c in small:
        row = cont.getrow(c) if c < cont.shape[0] else None
        if row is None or row.nnz == 0:
            continue
        inter = row.data
        cols = row.indices
        jac = inter / (sizes[c] + vsizes[cols] - inter)
        hit += jac.max() >= 0.5
    return hit / len(small), len(small)


def trust(x, mapfile, n, rows):
    y = np.fromfile(mapfile, dtype="<f4").reshape(-1, 2)[:n]
    ok = rows[np.isfinite(y[rows]).all(axis=1)]
    return trustworthiness(np.asarray(x[ok]), y[ok], n_neighbors=15, metric="cosine")


def score(args):
    path, dim, d, ref = args[0], int(args[1]), args[2], args[3]
    x = np.memmap(path, dtype="<f4", mode="r").reshape(-1, dim)
    n = x.shape[0]
    rows = np.sort(np.random.default_rng(0).choice(n, TRUST_ROWS, replace=False))
    r = labels(f"{d}/{ref}.lab")
    rn = (r == -1).mean()
    print(f"ref {ref}: clusters {r.max() + 1} noise {rn:.4f}")
    print("name\tari_all\tari_clustered\tnoise\tnoise_diff\tclusters\tsmall_recall\ttrust15\textra")
    for name in args[4:]:
        v = labels(f"{d}/{name}.lab")
        extra = ""
        src_path = f"{d}/{name}.src"
        if os.path.exists(src_path):
            src = np.fromfile(src_path, dtype="<u4")
            planted = v[n:]
            same = (planted == v[src]).mean()
            extra = f"planted {len(src)} copies_like_source {same:.4f} planted_noise {(planted == -1).mean():.4f}"
        base = name.split("_far")[0]
        mapfile = f"{d}/{base}.map"
        v = v[:n]
        a_all, a_cl = ari_pair(r, v)
        noise = (v == -1).mean()
        sr, ns = small_topic_recall(r, v)
        t = trust(x, mapfile, n, rows) if os.path.exists(mapfile) else float("nan")
        print(
            f"{name}\t{a_all:.4f}\t{a_cl:.4f}\t{noise:.4f}\t{noise - rn:+.4f}\t{v.max() + 1}\t{sr:.4f} ({ns})\t{t:.4f}\t{extra}"
        )


def stale(args):
    d, steps, seeds = args[0], int(args[1]), [int(s) for s in args[2].split(",")]
    tag = args[3] if len(args) > 3 else ""
    print("step\trows\tari_all_vs_rebuild(min..max)\tari_cl_vs_rebuild\tfloor_all(min..max)\tfloor_cl(min..max)")
    for j in range(steps + 1):
        p = labels(f"{d}/stale{tag}_step{j}.lab")
        rb = [labels(f"{d}/stale{tag}_rebuild{j}_s{s}.lab") for s in seeds]
        vs = [ari_pair(p, b) for b in rb]
        fl = [ari_pair(a, b) for a, b in itertools.combinations(rb, 2)]
        f = lambda xs, i: f"{min(x[i] for x in xs):.4f}..{max(x[i] for x in xs):.4f}"
        print(f"{j}\t{len(p)}\t{f(vs, 0)}\t{f(vs, 1)}\t{f(fl, 0)}\t{f(fl, 1)}")


def gold(args):
    path, dim, out = args[0], int(args[1]), args[2]
    k = 15
    x = np.fromfile(path, dtype="<f4").reshape(-1, dim)
    n = x.shape[0]
    _, first = np.unique(x.view(np.dtype((np.void, 4 * dim))).ravel(), return_index=True)
    kept = np.sort(first)
    print("rows", n, "distinct", len(kept))
    xk = x[kept] / np.linalg.norm(x[kept], axis=1, keepdims=True)
    ids = np.full((n, k), 0xFFFFFFFF, dtype="<u4")
    dist = np.full((n, k), np.inf, dtype="<f4")
    for a in range(0, len(kept), 1024):
        s = xk[a : a + 1024] @ xk.T
        s[np.arange(s.shape[0]), np.arange(a, a + s.shape[0])] = -np.inf
        top = np.argpartition(-s, k, axis=1)[:, :k]
        ts = np.take_along_axis(s, top, axis=1)
        o = np.argsort(-ts, axis=1, kind="stable")
        top, ts = np.take_along_axis(top, o, axis=1), np.take_along_axis(ts, o, axis=1)
        ids[kept[a : a + 1024]] = kept[top]
        dist[kept[a : a + 1024]] = np.maximum(1.0 - ts, 0.0)
    ids.tofile(f"{out}/gold_knn.ids")
    dist.tofile(f"{out}/gold_knn.dist")


def order(args):
    ids = [l.strip() for l in open(args[0])]
    key = np.array([int(i, 36) for i in ids], dtype=np.int64)
    perm = np.argsort(key, kind="stable").astype("<u4")
    perm.tofile(args[1])
    t = {}
    for f in args[2:]:
        for line in open(f):
            rec = json.loads(line)
            t[rec["id"]] = rec["created_utc"]
    have = np.array([t.get(i, -1) for i in ids], dtype=np.int64)
    m = have >= 0
    if m.any():
        # Share of time-adjacent pairs (in id order, rows with a timestamp) that are out of time order.
        ts = have[perm][m[perm]]
        print(f"rows {len(ids)}, with a timestamp {m.sum()}; id-order pairs out of time order {(np.diff(ts) < 0).mean():.6f}")
    print(f"wrote {args[1]}")


if __name__ == "__main__":
    {"score": score, "stale": stale, "order": order, "gold": gold}[sys.argv[1]](sys.argv[2:])
