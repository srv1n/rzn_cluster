"""Fixtures for the keyword tests (S9).

bertopic is not installed, so this reimplements `bertopic.vectorizers.ClassTfidfTransformer` (default
settings: no bm25 weighting, no idf reduction) from its published source:

    X = class-by-term counts;  df = X.sum(axis=0);  avg = X.sum(axis=1).mean()
    idf = log(avg / df + 1);   X = l1_normalize_rows(X) * idf

Noise and excluded documents are not a class (spec 2.8, 2.11). Terms with df 0 are absent.
Files (header `<type> <rows> <cols>`, little-endian):
  terms.bin     u32 <tokens> 1     flat term ids
  offsets.bin   u32 <docs+1> 1     document boundaries
  labels.bin    u32 <docs> 1       cluster id, 4294967294 noise, 4294967295 excluded
  scores.bin    f32 <clusters> <vocab>   full dense score matrix (0 where the term is absent)
  top10.bin     u32 <clusters> 10  top 10 term ids per cluster (score desc, term id asc)
Run: python3 -I make_keywords.py
"""
import os
import numpy as np

NOISE, EXC = 4294967294, 4294967295
here = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(5)
V, K, N = 400, 12, 1500

# Zipf background plus a block of favoured terms per cluster.
zipf = 1.0 / np.arange(1, V + 1); zipf /= zipf.sum()
fav = [rng.choice(V, 25, replace=False) for _ in range(K)]
labels = rng.integers(0, K, N).astype(np.uint32)
labels[rng.random(N) < 0.10] = NOISE
labels[rng.random(N) < 0.03] = EXC
# Cluster ids as the crate numbers them: in order of each cluster's smallest row.
order = {}
for l in labels:
    if l < K and l not in order:
        order[l] = len(order)
fav = [fav[c] for c, _ in sorted(order.items(), key=lambda kv: kv[1])]
labels = np.array([order[l] if l < K else l for l in labels], dtype=np.uint32)
terms, offsets = [], [0]
for i in range(N):
    n = int(rng.integers(0, 40))  # empty documents included
    c = labels[i]
    if c < K:
        p = zipf.copy(); p[fav[c]] += 0.04; p /= p.sum()
    else:
        p = zipf
    terms.extend(rng.choice(V, n, p=p))
    offsets.append(len(terms))
terms = np.array(terms, dtype=np.uint32); offsets = np.array(offsets, dtype=np.uint32)

X = np.zeros((K, V))
for i in range(N):
    if labels[i] < K:
        np.add.at(X[labels[i]], terms[offsets[i]:offsets[i + 1]], 1)
df = X.sum(0); avg = X.sum(1).mean()
idf = np.zeros(V); m = df > 0
idf[m] = np.log(avg / df[m] + 1)
S = X / X.sum(1, keepdims=True) * idf
top = np.stack([np.lexsort((np.arange(V), -S[c]))[:10] for c in range(K)]).astype(np.uint32)
assert (S[np.arange(K)[:, None], top] > 0).all()

def w(name, kind, arr, shape):
    with open(f"{here}/{name}.bin", "wb") as f:
        f.write(f"{kind} {shape[0]} {shape[1]}\n".encode())
        f.write(arr.astype("<u4" if kind == "u32" else "<f4").tobytes())
w("terms", "u32", terms, (len(terms), 1)); w("offsets", "u32", offsets, (len(offsets), 1))
w("labels", "u32", labels, (N, 1)); w("scores", "f32", S, (K, V)); w("top10", "u32", top, (K, 10))
