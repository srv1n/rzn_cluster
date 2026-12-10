"""NumPy reference for rzn_cluster::segment (spec 2.9, 2.11).

Writes tests/reference/segment/cases.bin-style fixtures: case<i>.bin ("f32 rows cols" header, little-endian
data) and expected.txt with one line per run: "<case> <window> <cutoff> <min_len> <max_len or 0> : <starts>".

    python3 tests/reference/segment/make_reference.py

This is an independent implementation of the same algorithm, written in float64 with direct window means.
"""
import os

import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))


def kept_rows(x):
    """Rows that are not excluded by the guards of 2.11 under cosine (duplicates stay)."""
    n = len(x)
    finite = np.isfinite(x).all(axis=1)
    norms = np.zeros(n)
    norms[finite] = np.sqrt((x[finite].astype(np.float64) ** 2).sum(axis=1))
    med = np.median(norms[finite]) if finite.any() else 0.0
    zero = norms <= np.finfo(np.float32).eps * med
    const = np.zeros(n, dtype=bool)
    if x.shape[1] >= 2:
        xf = np.where(finite[:, None], x, 0.0)
        const = (xf.max(axis=1) - xf.min(axis=1)) <= np.finfo(np.float32).eps * np.abs(xf).max(axis=1)
    return [i for i in range(n) if finite[i] and not zero[i] and not const[i] and norms[i] > 0], norms


def segment(x, window, cutoff, min_len, max_len):
    rows, norms = kept_rows(x)
    m = len(rows)
    if m < 2:
        return [0]
    u = np.stack([x[i].astype(np.float64) / norms[i] for i in rows])
    sim = np.zeros(m)
    for g in range(1, m):
        b = u[max(0, g - window):g].sum(axis=0)
        a = u[g:g + window].sum(axis=0)
        nb, na = np.linalg.norm(b), np.linalg.norm(a)
        sim[g] = (b @ a) / (nb * na) if nb > 0 and na > 0 else 0.0
    depth = np.zeros(m)
    for g in range(1, m):
        l = g
        while l > 1 and sim[l - 1] > sim[l]:
            l -= 1
        r = g
        while r + 1 < m and sim[r + 1] > sim[r]:
            r += 1
        depth[g] = (sim[l] - sim[g]) + (sim[r] - sim[g])
    d = depth[1:]
    thr = d.mean() - cutoff * d.std()
    cand = [g for g in range(1, m) if depth[g] > thr and depth[g] > 1e-9]
    cand.sort(key=lambda g: (-depth[g], g))
    cuts = []
    for g in cand:
        if g < min_len or m - g < min_len or any(abs(g - c) < min_len for c in cuts):
            continue
        cuts.append(g)
    cuts.sort()
    if max_len:
        todo = list(zip([0] + cuts, cuts + [m]))
        while todo:
            a, b = todo.pop()
            if b - a <= max_len or b - a < 2 * min_len:
                continue
            best = a + min_len
            for g in range(a + min_len, b - min_len + 1):
                if depth[g] > depth[best]:
                    best = g
            cuts.append(best)
            todo += [(a, best), (best, b)]
        cuts.sort()
    return [0] + [rows[g] for g in cuts]


def transcript(rng, runs, dim, noise):
    """Topic runs (lengths) around random topic directions, plus bad rows and duplicates."""
    topics = rng.normal(size=(len(runs), dim))
    x = np.concatenate([topics[i] + noise * rng.normal(size=(r, dim)) for i, r in enumerate(runs)])
    x = x.astype(np.float32)
    n = len(x)
    x[rng.integers(0, n)] = np.nan
    x[rng.integers(0, n)] = 0.0
    x[rng.integers(0, n)] = 1.0  # constant row
    k = rng.integers(1, n - 1)
    x[k + 1] = x[k]  # exact duplicate that must stay
    return x


def write(name, arr):
    arr = np.ascontiguousarray(arr, dtype="<f4")
    with open(os.path.join(OUT, name + ".bin"), "wb") as f:
        f.write(f"f32 {arr.shape[0]} {arr.shape[1]}\n".encode())
        f.write(arr.tobytes())


def main():
    rng = np.random.default_rng(10)
    cases = {
        "case0": transcript(rng, [14, 9, 20, 11, 16], 16, 1.2),
        "case1": transcript(rng, [30, 25, 40, 12, 33, 28], 24, 1.5),
        "case2": transcript(rng, [8, 8, 8, 8, 8, 8, 8, 8], 12, 1.0),
    }
    # an edge: first and last rows bad, and a short transcript
    e = transcript(rng, [7, 6], 8, 0.8)
    e[0] = np.nan
    e[-1] = 0.0
    cases["case3"] = e
    lines = ["numpy " + np.__version__]
    grid = [(1, 1.0, 1, 0), (2, 0.5, 2, 0), (3, 1.0, 3, 0), (3, 0.5, 4, 0), (4, 0.0, 3, 0), (2, -0.5, 2, 0),
            (3, 1.0, 2, 12), (2, 1.5, 3, 10)]
    for name, x in cases.items():
        write(name, x)
        for w, c, ml, mx in grid:
            s = segment(x, w, c, ml, mx)
            lines.append(f"{name} {w} {c} {ml} {mx} : " + " ".join(map(str, s)))
    with open(os.path.join(OUT, "expected.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
