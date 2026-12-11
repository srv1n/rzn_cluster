"""Scoring and the Python baselines of the public benchmarks (story S18, docs/BENCHMARKS.md).

  python3 -I score.py truth <data.f32> <out.npz> <dim,dim,...>       exact top-15 cosine neighbours of 2,000 rows
  python3 -I score.py recall <truth.npz> <dim> <knn.u32>              recall at 15 of a saved kNN graph
  python3 -I score.py overlap <a.u32> <b.u32>                         mean shared neighbours of two graphs
  python3 -I score.py pynndescent <data.f32> <truth.npz> <k,k,...>   pynndescent time and recall at 15
  python3 -I score.py hdbscan <layout5.f32> <mcs> <min_samples> [<labels5.i32>]
                                                                    fast_hdbscan and hdbscan on our 5-D layout
  python3 -I score.py topics <run_dir> <prefix> [count]               example topics: keywords and a title
  python3 -I score.py arxiv <run_dir> <meta.tsv> [rows.npy|-] [tree file]  ARI/NMI of clusters and tree levels
  python3 -I score.py sample <data.f32> <rows> <out_prefix>           fixed-seed sample: <out>.f32, <out>.rows.npy
  python3 -I score.py pyarxiv <sample.f32> <meta.tsv> <rows.npy> <out_dir> [--seeded]
                                                                    pynndescent + umap-learn + fast_hdbscan/hdbscan

Every timing is wall seconds with os.getloadavg() beside it. Recall at 15 excludes the query row itself and
is measured on 2,000 evenly spaced rows (row i * n // 2000), as in benches/pipeline.rs. Truncated
dimensions keep the first m values of each row and renormalise (Matryoshka).
"""
import json, os, resource, sys, time

import numpy as np

K = 15


def load():
    return "%.2f %.2f %.2f" % os.getloadavg()


def timed(name, f, out=None):
    l0 = load()
    t = time.time()
    r = f()
    s = round(time.time() - t, 3)
    print(f"{name}: {s:.2f} s (load {l0} -> {load()})", flush=True)
    if out is not None:
        out[name] = s
    return r


def open_raw(path, dtype="<f4"):
    """The rows of a raw file as a read-only memmap (header `<kind> <rows> <cols>`)."""
    with open(path, "rb") as f:
        head = f.readline()
    parts = head.split()
    shape = tuple(int(x) for x in parts[1:])
    if len(shape) == 1:
        shape = (shape[0],)
    return np.memmap(path, dtype=dtype, mode="r", offset=len(head), shape=shape)


def write_raw(path, a, kind="f32", dtype="<f4"):
    a = np.ascontiguousarray(a, dtype=dtype)
    with open(path, "wb") as f:
        f.write((f"{kind} " + " ".join(str(s) for s in a.shape) + "\n").encode())
        f.write(a.tobytes())


def queries(n):
    return np.arange(2000, dtype=np.int64) * n // 2000


def unit(x, m):
    y = np.asarray(x[:, :m], dtype=np.float32)
    return y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-30)


def truth(path, out, dims):
    x = open_raw(path)
    n = x.shape[0]
    qs = queries(n)
    res = {"queries": qs}
    for m in dims:
        t = time.time()
        q = unit(x[qs], m)
        best_d = np.full((len(qs), K), np.inf, dtype=np.float32)
        best_i = np.zeros((len(qs), K), dtype=np.int64)
        for c0 in range(0, n, 65536):
            c = unit(x[c0:c0 + 65536], m)
            dist = 1.0 - q @ c.T
            idx = np.arange(c0, c0 + c.shape[0])
            dist[idx[None, :] == qs[:, None]] = np.inf
            dd = np.concatenate([best_d, dist], axis=1)
            ii = np.concatenate([best_i, np.broadcast_to(idx, dist.shape)], axis=1)
            sel = np.argpartition(dd, K, axis=1)[:, :K]
            best_d = np.take_along_axis(dd, sel, 1)
            best_i = np.take_along_axis(ii, sel, 1)
        res[f"ids_{m}"] = best_i
        res[f"dist_{m}"] = best_d
        print(f"truth at {m}: {time.time() - t:.1f} s; rows at distance 0: {(best_d <= 1e-6).sum()}", flush=True)
    np.savez(out, **res)


def recall_of(ids, qs, tr):
    hits = 0
    for a, q in enumerate(qs):
        nb = [j for j in ids[a] if j != q and j != 0xFFFFFFFF][:K]
        hits += len(set(int(j) for j in nb) & set(tr[a].tolist()))
    return hits / (len(qs) * K)


def recall(truth_path, m, knn_path):
    t = np.load(truth_path)
    qs = t["queries"]
    g = open_raw(knn_path, "<u4")
    r = recall_of(np.asarray(g[qs]), qs, t[f"ids_{m}"])
    print(json.dumps({"graph": knn_path, "dim": int(m), "recall_at_15": round(r, 4)}), flush=True)


def overlap(a_path, b_path):
    a, b = open_raw(a_path, "<u4"), open_raw(b_path, "<u4")
    n = a.shape[0]
    shared = 0
    for c0 in range(0, n, 100000):
        x, y = np.asarray(a[c0:c0 + 100000]), np.asarray(b[c0:c0 + 100000])
        shared += int(((x[:, :, None] == y[:, None, :]) & (x[:, :, None] != 0xFFFFFFFF)).any(-1).sum())
    print(json.dumps({"a": a_path, "b": b_path, "knn_overlap": round(shared / (n * a.shape[1]), 4)}), flush=True)


def warm_nnd():
    from pynndescent import NNDescent
    w = np.random.default_rng(0).standard_normal((3000, 64)).astype(np.float32)
    NNDescent(w, n_neighbors=16, metric="cosine", random_state=1, low_memory=True)


def pynndescent(path, truth_path, ks):
    from pynndescent import NNDescent
    warm_nnd()
    x = open_raw(path)
    t = np.load(truth_path)
    qs, tr = t["queries"], t[f"ids_{x.shape[1]}"]
    for k in ks:
        # A memmap keeps the input in the page cache; pynndescent copies and normalises it once.
        nnd = timed(f"pynndescent n_neighbors {k}",
                    lambda: NNDescent(x, n_neighbors=k, metric="cosine", random_state=1, low_memory=True))
        ids = nnd.neighbor_graph[0][qs]
        print(json.dumps({"n_neighbors": k, "recall_at_15": round(recall_of(ids, qs, tr), 4),
                          "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)}), flush=True)
        del nnd


def ari_report(name, a, b):
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    return {"what": name, "rows": int(len(a)), "ari": round(adjusted_rand_score(a, b), 4),
            "nmi": round(normalized_mutual_info_score(a, b), 4)}


def hdbscan_run(path, mcs, ms, ours=None):
    import fast_hdbscan, hdbscan
    w = np.random.default_rng(0).standard_normal((3000, 5)).astype(np.float32)
    fast_hdbscan.HDBSCAN(min_cluster_size=10, min_samples=10).fit_predict(w)
    hdbscan.HDBSCAN(min_cluster_size=10, min_samples=9).fit_predict(w)
    u = np.asarray(open_raw(path))
    ok = np.isfinite(u).all(axis=1)
    u = u[ok]
    res = {}
    for name, f in (("fast_hdbscan", lambda: fast_hdbscan.HDBSCAN(min_cluster_size=mcs, min_samples=ms).fit_predict(u)),
                    # hdbscan's min_samples counts the point itself one fewer than fast_hdbscan's and ours
                    ("hdbscan", lambda: hdbscan.HDBSCAN(min_cluster_size=mcs, min_samples=ms - 1).fit_predict(u))):
        lab = timed(name, f, res)
        res[name + "_clusters"] = int(lab.max() + 1)
        res[name + "_noise"] = int((lab == -1).sum())
        if ours is not None:
            o = np.asarray(open_raw(ours, "<i4"))[:, 0][ok]
            res[name + "_vs_ours"] = ari_report("all rows, noise one class", o, lab)
    print(json.dumps(res), flush=True)


def topics(run, prefix, count=8):
    vocab = open(prefix + ".vocab.txt").read().split("\n")
    titles = {}
    reps = [l.rstrip("\n").split("\t") for l in open(os.path.join(run, "reps.tsv"))][1:]
    kws = {int(l.split("\t")[0]): l.rstrip("\n").split("\t")[1] for l in open(os.path.join(run, "keywords.tsv"))}
    rows = []
    for cl, size, levels, rr in reps:
        lv = [int(x) for x in levels.split(",")] if levels else []
        rows.append((int(cl), int(size), lv, [int(r) for r in rr.split(",") if r]))
    top = {}
    for cl, size, lv, rr in rows:
        key = lv[-1] if lv else 0
        if key not in top or size > top[key][1]:
            top[key] = (cl, size, lv, rr)
    node_size = {}
    for cl, size, lv, rr in rows:
        key = lv[-1] if lv else 0
        node_size[key] = node_size.get(key, 0) + size
    picks = [top[k] for k in sorted(top, key=lambda k: -node_size[k])][:count]
    need = {rr[0] for _, _, _, rr in picks if rr}
    with open(prefix + ".titles.tsv") as f:
        for line in f:
            r, _, title = line.rstrip("\n").split("\t", 2)
            if int(r) in need:
                titles[int(r)] = title
    out = []
    for cl, size, lv, rr in picks:
        words = [vocab[int(x.split(":")[0])] for x in kws.get(cl, "").split(",") if x][:8]
        out.append({"cluster": cl, "size": size, "top_node": lv[-1] if lv else None,
                    "top_node_size": node_size[lv[-1] if lv else 0], "keywords": words,
                    "title": titles.get(rr[0], "") if rr else ""})
        print(json.dumps(out[-1]), flush=True)


def read_meta(path, rows=None):
    cat, arch = [], []
    for line in open(path):
        p = line.rstrip("\n").split("\t")
        cat.append(p[2])
        arch.append(p[3])
    cat, arch = np.array(cat), np.array(arch)
    if rows is not None:
        cat, arch = cat[rows], arch[rows]
    return cat, arch


def score_labels(lab, cat, arch, tag):
    """ARI and NMI of `lab` (-1 noise, -2 excluded) against the archive and the first category; clustered
    rows only, and every row with noise as one class."""
    out = []
    known = (cat != "") & (lab != -2)
    for truth_name, t in (("archive", arch), ("category", cat)):
        c = known & (lab >= 0)
        r = ari_report(f"{tag} vs {truth_name}, clustered rows", t[c], lab[c])
        r["share_of_rows"] = round(float(c.sum()) / len(lab), 4)
        out.append(r)
        out.append(ari_report(f"{tag} vs {truth_name}, noise one class", t[known], lab[known]))
    for r in out:
        print(json.dumps(r), flush=True)
    return out


def arxiv(run, meta, rows=None, tree_file="tree.i32"):
    lab = np.asarray(open_raw(os.path.join(run, "labels.i32"), "<i4"))[:, 0]
    tree = np.asarray(open_raw(os.path.join(run, tree_file), "<i4"))
    cat, arch = read_meta(meta, np.load(rows) if rows else None)
    print(json.dumps({"rows": int(len(lab)), "archives": int(len(set(arch) - {""})),
                      "categories": int(len(set(cat) - {""})), "clusters": int(lab.max() + 1),
                      "noise_share": round(float((lab == -1).mean()), 4)}), flush=True)
    res = score_labels(lab, cat, arch, f"clusters ({int(lab.max() + 1)})")
    for lv in range(tree.shape[1]):
        res += score_labels(tree[:, lv], cat, arch, f"tree level {lv + 1} ({int(tree[:, lv].max() + 1)} nodes)")
    json.dump(res, open(os.path.join(run, f"arxiv_scores_{tree_file}.json"), "w"), indent=1)


def sample(path, count, out):
    x = open_raw(path)
    rows = np.sort(np.random.default_rng(18).choice(x.shape[0], count, replace=False))
    write_raw(out + ".f32", x[rows])
    np.save(out + ".rows.npy", rows)
    print(f"sample of {count} rows of {path} (seed 18) -> {out}.f32", flush=True)


def pyarxiv(path, meta, rows, out, seeded=False):
    from pynndescent import NNDescent
    import umap, fast_hdbscan, hdbscan
    warm_nnd()
    w = np.random.default_rng(0).standard_normal((3000, 32)).astype(np.float32)
    umap.UMAP(n_components=5, min_dist=0.0, n_neighbors=16, random_state=1 if seeded else None).fit_transform(w)
    fast_hdbscan.HDBSCAN(min_cluster_size=10, min_samples=10).fit_predict(w[:, :5])
    x = np.asarray(open_raw(path))
    n = x.shape[0]
    mcs = min(max((n + 1500) // 3000, 10), 100)  # ruling R12, as HdbscanParams::default() resolves it
    rs = 1 if seeded else None
    T = {"rows": n, "min_cluster_size": mcs, "min_samples": 10, "seeded": seeded}
    nnd = timed("pynndescent", lambda: NNDescent(x, n_neighbors=16, metric="cosine", random_state=rs, low_memory=True), T)
    ki, kd = nnd.neighbor_graph
    u5 = timed("umap5", lambda: umap.UMAP(n_components=5, min_dist=0.0, n_neighbors=16, metric="cosine", random_state=rs,
                                         precomputed_knn=(ki, kd, nnd)).fit_transform(x), T)
    lab_f = timed("fast_hdbscan", lambda: fast_hdbscan.HDBSCAN(min_cluster_size=mcs, min_samples=10).fit_predict(u5), T)
    lab_h = timed("hdbscan", lambda: hdbscan.HDBSCAN(min_cluster_size=mcs, min_samples=9).fit_predict(u5), T)
    T["end_to_end_fast_hdbscan"] = round(T["pynndescent"] + T["umap5"] + T["fast_hdbscan"], 2)
    T["end_to_end_hdbscan"] = round(T["pynndescent"] + T["umap5"] + T["hdbscan"], 2)
    T["peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)
    cat, arch = read_meta(meta, np.load(rows))
    for name, lab in (("fast_hdbscan", lab_f), ("hdbscan", lab_h)):
        T[name + "_clusters"] = int(lab.max() + 1)
        T[name + "_noise_share"] = round(float((lab == -1).mean()), 4)
        T[name + "_scores"] = score_labels(lab, cat, arch, f"python {name} ({int(lab.max() + 1)})")
    os.makedirs(out, exist_ok=True)
    write_raw(os.path.join(out, "py_labels.i32"), lab_f.reshape(-1, 1), "i32", "<i4")
    print(json.dumps(T), flush=True)
    json.dump(T, open(os.path.join(out, "python.json"), "w"), indent=1)


if __name__ == "__main__":
    a = sys.argv[1:]
    cmd = a[0]
    if cmd == "truth":
        truth(a[1], a[2], [int(x) for x in a[3].split(",")])
    elif cmd == "recall":
        recall(a[1], int(a[2]), a[3])
    elif cmd == "overlap":
        overlap(a[1], a[2])
    elif cmd == "pynndescent":
        pynndescent(a[1], a[2], [int(x) for x in a[3].split(",")])
    elif cmd == "hdbscan":
        hdbscan_run(a[1], int(a[2]), int(a[3]), a[4] if len(a) > 4 else None)
    elif cmd == "topics":
        topics(a[1], a[2], int(a[3]) if len(a) > 3 else 8)
    elif cmd == "arxiv":
        arxiv(a[1], a[2], a[3] if len(a) > 3 and a[3] != "-" else None, a[4] if len(a) > 4 else "tree.i32")
    elif cmd == "labels":
        # labels <meta.tsv> <rows.npy|-> <labels.i32>...: ARI and NMI of label files against the arXiv categories
        cat, arch = read_meta(a[1], np.load(a[2]) if a[2] != "-" else None)
        for f in a[3:]:
            score_labels(np.asarray(open_raw(f, "<i4"))[:, 0], cat, arch, f)
    elif cmd == "sample":
        sample(a[1], int(a[2]), a[3])
    elif cmd == "pyarxiv":
        pyarxiv(a[1], a[2], a[3], a[4], "--seeded" in a)
    else:
        print(__doc__)
