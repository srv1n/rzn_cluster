"""Python side of the S14 parity run (spec 5.4): the same synthetic rows as benches/pipeline.rs, through the
reference tools, each step timed (wall seconds, os.getloadavg beside it).

  python3 benches/parity.py check <n> [d]                 checksums of the generated set (compare with the bench)
  python3 benches/parity.py steps <n> <out_dir> [--no-unseeded] [--no-kmeans]
  python3 benches/parity.py rest <n> <out_dir>             the steps after UMAP, on <out_dir>/layout5_<n>.f32
  python3 benches/parity.py blobs <out_dir>               exact-HDBSCAN comparison at 30,000 x 5 (S6's data)
  python3 benches/parity.py kmeans <n> [k] [rounds]          scikit-learn KMeans rounds from the first k rows
  python3 benches/parity.py knn <n> <k,k,...>             pynndescent at larger k (recall at 15 against brute force)

`steps` runs, after a JIT warm-up on a small set: pynndescent 0.8 (k 16 with the point itself, cosine, seeded
and unseeded) with recall at 15 on 2,000 evenly spaced rows against brute force; umap-learn 0.6 to 2-D
(min_dist 0.1) and 5-D (min_dist 0) from the seeded kNN graph, seeded and unseeded; hdbscan (min_samples 9,
its meaning excludes the point) and fast_hdbscan (min_samples 10) on the seeded 5-D layout, which it writes
to <out_dir>/layout5_<n>.f32 for the bench's `hdbscan` mode; scikit-learn KMeans(n_init=1) rounds from the
first 1,000 rows; Ward on cluster centroids and nearest-centroid representatives as in the owner's
pipeline.py. The end-to-end sum follows pipeline.py (seeded kNN, seeded UMAP 5-D and 2-D, fast_hdbscan,
Ward, representatives).
"""
import json, os, resource, sys, time

import numpy as np

K_CENTRE, K_NOISE, K_TOPIC = np.uint64(1 << 60), np.uint64(2 << 60), np.uint64(3 << 60)
M1, M2, M3 = np.uint64(0x9E3779B97F4A7C15), np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB)


def splitmix(x):
    z = x + M1
    z = (z ^ (z >> np.uint64(30))) * M2
    z = (z ^ (z >> np.uint64(27))) * M3
    return z ^ (z >> np.uint64(31))


def unif(key):
    return ((splitmix(key) >> np.uint64(11)).astype(np.float64) + 0.5) / float(1 << 53)


def normal(key):
    k2 = key * np.uint64(2)
    u, v = unif(k2), unif(k2 + np.uint64(1))
    return np.sqrt(-2.0 * np.log(u)) * np.cos(2.0 * np.pi * v)


def topic_of(rows, topics):
    r2 = K_TOPIC + np.uint64(2) * rows.astype(np.uint64)
    return np.minimum((unif(r2) * unif(r2 + np.uint64(1)) * topics).astype(np.int64), topics - 1)


def synth(n, d=768, topics=2000):
    """Same rows as `synth` in benches/pipeline.rs."""
    with np.errstate(over="ignore"):
        centres = normal(K_CENTRE + np.arange(topics * d, dtype=np.uint64)).reshape(topics, d)
        spread = 0.4 + 0.6 * ((np.arange(topics) * 7919) % 101) / 100.0
        x = np.empty((n, d), dtype=np.float32)
        cols = np.arange(d, dtype=np.uint64)
        step = 20000
        for r0 in range(0, n, step):
            rows = np.arange(r0, min(n, r0 + step), dtype=np.uint64)
            j = topic_of(rows, topics)
            keys = K_NOISE + rows[:, None] * np.uint64(d) + cols[None, :]
            x[r0:r0 + len(rows)] = (centres[j] + spread[j][:, None] * normal(keys)).astype(np.float32)
    return x


def load():
    return "%.2f %.2f %.2f" % os.getloadavg()


T = {}


def timed(name, f):
    l0 = load()
    t = time.time()
    r = f()
    T[name] = round(time.time() - t, 3)
    print(f"{name}: {T[name]:.2f} s (load {l0} -> {load()})", flush=True)
    return r


def brute_truth(x, qs, k=15):
    xn = x / np.linalg.norm(x, axis=1, keepdims=True)
    q = xn[qs]
    best_d = np.full((len(qs), k), np.inf, dtype=np.float32)
    best_i = np.zeros((len(qs), k), dtype=np.int64)
    for c0 in range(0, len(x), 100000):
        dist = 1.0 - q @ xn[c0:c0 + 100000].T
        idx = np.arange(c0, c0 + dist.shape[1])
        dist[idx[None, :] == qs[:, None]] = np.inf
        dd = np.concatenate([best_d, dist], axis=1)
        ii = np.concatenate([best_i, np.broadcast_to(idx, dist.shape)], axis=1)
        sel = np.argpartition(dd, k, axis=1)[:, :k]
        best_d = np.take_along_axis(dd, sel, 1)
        best_i = np.take_along_axis(ii, sel, 1)
    return best_i


def recall(knn_i, qs, truth):
    hits = 0
    for a, q in enumerate(qs):
        nb = [j for j in knn_i[q] if j != q][:15]
        hits += len(set(nb) & set(truth[a].tolist()))
    return hits / (len(qs) * 15)


def write_raw(path, a):
    a = np.ascontiguousarray(a, dtype=np.float32)
    with open(path, "wb") as f:
        f.write(f"f32 {a.shape[0]} {a.shape[1]}\n".encode())
        f.write(a.astype("<f4").tobytes())


def warm():
    from pynndescent import NNDescent
    import umap, hdbscan, fast_hdbscan
    w = synth(3000, 32, 20)
    nnd = NNDescent(w, n_neighbors=16, metric="cosine", random_state=1, low_memory=True)
    i, dd = nnd.neighbor_graph
    for rs in (1, None):
        for dim, md in ((2, 0.1), (5, 0.0)):
            umap.UMAP(n_components=dim, min_dist=md, n_neighbors=16, metric="cosine", random_state=rs,
                      precomputed_knn=(i, dd, nnd)).fit_transform(w)
    u = umap.UMAP(n_components=5, min_dist=0.0, n_neighbors=16, random_state=1).fit_transform(w)
    hdbscan.HDBSCAN(min_cluster_size=10, min_samples=9).fit_predict(u)
    fast_hdbscan.HDBSCAN(min_cluster_size=10, min_samples=10).fit_predict(u)


def steps(n, out, unseeded=True, do_kmeans=True):
    print(f"threads {os.cpu_count()}, load {load()}", flush=True)
    t = time.time(); warm(); print(f"JIT warm-up {time.time() - t:.1f} s", flush=True)
    x = timed("generate", lambda: synth(n))
    from pynndescent import NNDescent
    import umap, hdbscan, fast_hdbscan
    qs = np.arange(0, n, max(1, n // 2000))[:2000]
    truth = timed("brute_force_truth_2000", lambda: brute_truth(x, qs))
    nnd = timed("knn_pynndescent_seeded",
                lambda: NNDescent(x, n_neighbors=16, metric="cosine", random_state=1, low_memory=True))
    ki, kd = nnd.neighbor_graph
    T["knn_recall_seeded"] = round(recall(ki, qs, truth), 4)
    print(f"pynndescent seeded recall at 15: {T['knn_recall_seeded']}", flush=True)
    if unseeded:
        nn2 = timed("knn_pynndescent_unseeded", lambda: NNDescent(x, n_neighbors=16, metric="cosine", low_memory=True))
        T["knn_recall_unseeded"] = round(recall(nn2.neighbor_graph[0], qs, truth), 4)
        print(f"pynndescent unseeded recall at 15: {T['knn_recall_unseeded']}", flush=True)
        del nn2
    pre = (ki, kd, nnd)
    u5 = timed("umap5_seeded", lambda: umap.UMAP(n_components=5, min_dist=0.0, n_neighbors=16, metric="cosine",
                                                 random_state=1, precomputed_knn=pre).fit_transform(x))
    write_raw(os.path.join(out, f"layout5_{n}.f32"), u5)
    timed("umap2_seeded", lambda: umap.UMAP(n_components=2, min_dist=0.1, n_neighbors=16, metric="cosine",
                                             random_state=1, precomputed_knn=pre).fit_transform(x))
    if unseeded:
        timed("umap5_unseeded", lambda: umap.UMAP(n_components=5, min_dist=0.0, n_neighbors=16, metric="cosine",
                                                   precomputed_knn=pre).fit_transform(x))
        timed("umap2_unseeded", lambda: umap.UMAP(n_components=2, min_dist=0.1, n_neighbors=16, metric="cosine",
                                                   precomputed_knn=pre).fit_transform(x))
    lab_h = timed("hdbscan", lambda: hdbscan.HDBSCAN(min_cluster_size=10, min_samples=9).fit_predict(u5))
    lab = timed("fast_hdbscan", lambda: fast_hdbscan.HDBSCAN(min_cluster_size=10, min_samples=10).fit_predict(u5))
    for name, l in (("hdbscan", lab_h), ("fast_hdbscan", lab)):
        print(f"{name}: {len(set(l.tolist()) - {-1})} clusters, {(l == -1).sum()} noise", flush=True)
    leaves = sorted(set(lab.tolist()) - {-1})

    def ward():
        from scipy.cluster.hierarchy import linkage, fcluster
        cent = np.stack([x[lab == c].mean(axis=0) for c in leaves])
        cent /= np.linalg.norm(cent, axis=1, keepdims=True)
        z = linkage(cent, method="ward")
        return cent, fcluster(z, 10, criterion="maxclust")
    cent, _ = timed("ward", ward)

    def reps():
        rng = np.random.default_rng(7)
        out = []
        for j, c in enumerate(leaves):
            members = np.where(lab == c)[0]
            sims = x[members] @ cent[j]
            near = members[np.argsort(-sims)[:5]]
            out.append(near)
        return out
    timed("representatives", reps)
    if do_kmeans:
        from sklearn.cluster import KMeans
        init = x[:1000]
        for r in (1, 6):
            km = timed(f"kmeans_{r}_rounds", lambda: KMeans(n_clusters=1000, init=init, n_init=1, max_iter=r,
                                                            tol=0.0).fit(x))
            print(f"kmeans {r} rounds: n_iter {km.n_iter_}, inertia {km.inertia_:.6e}", flush=True)
    T["e2e_seeded"] = round(sum(T[k] for k in ("knn_pynndescent_seeded", "umap5_seeded", "umap2_seeded",
                                                 "fast_hdbscan", "ward", "representatives")), 2)
    if unseeded:
        T["e2e_unseeded"] = round(sum(T[k] for k in ("knn_pynndescent_unseeded", "umap5_unseeded", "umap2_unseeded",
                                                       "fast_hdbscan", "ward", "representatives")), 2)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS, KiB on Linux
    T["peak_rss_gb"] = round(rss * (1 if sys.platform == "darwin" else 1024) / 1e9, 2)
    print(json.dumps(T), flush=True)
    json.dump(T, open(os.path.join(out, f"python_{n}.json"), "w"), indent=1)


def blobs(out):
    from sklearn.datasets import make_blobs
    from sklearn.cluster import HDBSCAN
    import hdbscan, fast_hdbscan
    x, _ = make_blobs(30000, n_features=5, centers=40, cluster_std=0.6, random_state=5)
    x = x.astype(np.float32)
    write_raw(os.path.join(out, "blobs30k.f32"), x)
    w = x[:2000]
    hdbscan.HDBSCAN(min_cluster_size=10, min_samples=9).fit_predict(w)
    fast_hdbscan.HDBSCAN(min_cluster_size=10, min_samples=10).fit_predict(w)
    for name, f in (("sklearn_HDBSCAN", lambda: HDBSCAN(min_cluster_size=10, min_samples=10).fit_predict(x)),
                    ("hdbscan", lambda: hdbscan.HDBSCAN(min_cluster_size=10, min_samples=9).fit_predict(x)),
                    ("fast_hdbscan", lambda: fast_hdbscan.HDBSCAN(min_cluster_size=10, min_samples=10).fit_predict(x))):
        for run in range(2):
            l = timed(f"{name}_{run}", f)
        print(f"{name}: {len(set(l.tolist()) - {-1})} clusters, {(l == -1).sum()} noise", flush=True)


def read_raw(path):
    with open(path, "rb") as f:
        head = f.readline().split()
        r, c = int(head[1]), int(head[2])
        return np.frombuffer(f.read(), dtype="<f4").reshape(r, c)


def rest(n, out):
    """hdbscan, fast_hdbscan, Ward, representatives and k-means, as in `steps`, on the saved seeded 5-D layout."""
    import hdbscan, fast_hdbscan
    w = synth(3000, 5, 20)
    hdbscan.HDBSCAN(min_cluster_size=10, min_samples=9).fit_predict(w)
    fast_hdbscan.HDBSCAN(min_cluster_size=10, min_samples=10).fit_predict(w)
    print(f"threads {os.cpu_count()}, load {load()}", flush=True)
    x = timed("generate", lambda: synth(n))
    u5 = read_raw(os.path.join(out, f"layout5_{n}.f32"))
    lab_h = timed("hdbscan", lambda: hdbscan.HDBSCAN(min_cluster_size=10, min_samples=9).fit_predict(u5))
    lab = timed("fast_hdbscan", lambda: fast_hdbscan.HDBSCAN(min_cluster_size=10, min_samples=10).fit_predict(u5))
    for name, l in (("hdbscan", lab_h), ("fast_hdbscan", lab)):
        print(f"{name}: {len(set(l.tolist()) - {-1})} clusters, {(l == -1).sum()} noise", flush=True)
    leaves = sorted(set(lab.tolist()) - {-1})

    def ward():
        from scipy.cluster.hierarchy import linkage, fcluster
        order = np.argsort(lab, kind="stable")
        bounds = np.searchsorted(lab[order], leaves + [leaves[-1] + 1])
        cent = np.stack([x[order[bounds[j]:bounds[j + 1]]].mean(axis=0) for j in range(len(leaves))])
        cent /= np.linalg.norm(cent, axis=1, keepdims=True)
        return cent, fcluster(linkage(cent, method="ward"), 10, criterion="maxclust")
    cent, _ = timed("ward", ward)

    def reps():
        order = np.argsort(lab, kind="stable")
        bounds = np.searchsorted(lab[order], leaves + [leaves[-1] + 1])
        out = []
        for j in range(len(leaves)):
            members = order[bounds[j]:bounds[j + 1]]
            out.append(members[np.argsort(-(x[members] @ cent[j]))[:5]])
        return out
    timed("representatives", reps)
    from sklearn.cluster import KMeans
    init = x[:1000]
    for r in (1, 6):
        km = timed(f"kmeans_{r}_rounds", lambda: KMeans(n_clusters=1000, init=init, n_init=1, max_iter=r, tol=0.0).fit(x))
        print(f"kmeans {r} rounds: n_iter {km.n_iter_}, inertia {km.inertia_:.6e}", flush=True)
    print(json.dumps(T), flush=True)
    json.dump(T, open(os.path.join(out, f"python_rest_{n}.json"), "w"), indent=1)


def knn_sweep(n, ks):
    from pynndescent import NNDescent
    warm()
    x = synth(n)
    qs = np.arange(0, n, max(1, n // 2000))[:2000]
    truth = brute_truth(x, qs)
    for k in ks:
        nnd = timed(f"knn_pynndescent_k{k}", lambda: NNDescent(x, n_neighbors=k, metric="cosine", random_state=1,
                                                               low_memory=True))
        print(f"pynndescent n_neighbors {k}: recall at 15 {recall(nnd.neighbor_graph[0], qs, truth):.4f}", flush=True)
        del nnd


def kmeans_only(n, k, rounds):
    from sklearn.cluster import KMeans
    x = synth(n)
    init = x[:k]
    for r in (1, rounds, 1, rounds):
        km = timed(f"kmeans_{r}_rounds", lambda: KMeans(n_clusters=k, init=init, n_init=1, max_iter=r, tol=0.0).fit(x))
        print(f"kmeans {r} rounds: n_iter {km.n_iter_}, inertia {km.inertia_:.6e}", flush=True)


def check(n, d):
    x = synth(n, d)
    print(f"sum {x.astype(np.float64).sum():.6f}")
    t = topic_of(np.array([0, 1, n // 2, n - 1], dtype=np.uint64), 2000)
    for a, r in enumerate([0, 1, n // 2, n - 1]):
        print(f"row {r} topic {t[a]}: {x[r, 0]:.7f} {x[r, 1]:.7f} {x[r, d - 1]:.7f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "check":
        check(int(a[1]), int(a[2]) if len(a) > 2 else 768)
    elif a[0] == "steps":
        steps(int(a[1]), a[2], "--no-unseeded" not in a, "--no-kmeans" not in a)
    elif a[0] == "rest":
        rest(int(a[1]), a[2])
    elif a[0] == "kmeans":
        kmeans_only(int(a[1]), int(a[2]) if len(a) > 2 else 1000, int(a[3]) if len(a) > 3 else 6)
    elif a[0] == "knn":
        knn_sweep(int(a[1]), [int(k) for k in a[2].split(",")])
    elif a[0] == "blobs":
        blobs(a[1])
