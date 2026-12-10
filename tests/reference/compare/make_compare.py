"""Fixtures for the compare tests (S11): label pairs and scikit-learn's adjusted_rand_score.

Output (next to this script): pairs.bin, `u32 <n> <2*cases>`-style is awkward, so each case is one file
`case<i>.bin` with header `u32 <n> 2` and rows (a, b); noise is 4294967294, excluded is 4294967295.
`expected.txt`: one line per case: `case<i> <ari_all> <ari_no_noise> <rows_scored>`.
Noise as one class: the sklearn call is made on labels where noise is the id 4294967294.
Run: python3 -I make_compare.py
"""
import os
import numpy as np
from sklearn.metrics import adjusted_rand_score

NOISE, EXC = 4294967294, 4294967295
here = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(11)
lines = []

def make(i, n, ka, kb, flip, noise_a, noise_b, exc):
    truth = rng.integers(0, ka, n)
    a = truth.copy()
    b = np.where(truth < kb, truth, truth % kb)
    m = rng.random(n) < flip
    b[m] = rng.integers(0, kb, m.sum())
    a = a.astype(np.uint32); b = b.astype(np.uint32)
    a[rng.random(n) < noise_a] = NOISE
    b[rng.random(n) < noise_b] = NOISE
    a[rng.random(n) < exc] = EXC
    b[rng.random(n) < exc] = EXC
    keep = (a != EXC) & (b != EXC)
    ari = adjusted_rand_score(a[keep], b[keep])
    nn = keep & (a != NOISE) & (b != NOISE)
    ari2 = adjusted_rand_score(a[nn], b[nn])
    with open(f"{here}/case{i}.bin", "wb") as f:
        f.write(f"u32 {n} 2\n".encode())
        f.write(np.stack([a, b], 1).astype("<u4").tobytes())
    lines.append(f"case{i} {ari!r} {ari2!r} {int(keep.sum())}")

make(0, 3000, 12, 12, 0.10, 0.0, 0.0, 0.0)
make(1, 3000, 12, 9, 0.20, 0.10, 0.15, 0.0)
make(2, 4000, 30, 25, 0.30, 0.20, 0.30, 0.05)
make(3, 2000, 5, 40, 0.50, 0.05, 0.0, 0.02)
make(4, 3000, 8, 8, 1.00, 0.30, 0.30, 0.0)
open(f"{here}/expected.txt", "w").write("\n".join(lines) + "\n")
