"""Reference for Matryoshka truncation (rzn_cluster S4): keep the first m values, re-normalise (cosine).

    python3 tests/reference/reduce/make_reduce.py

Writes raw little-endian f32 files (header line `f32 <rows> <cols>`) next to this script. Input has
300 x 384 rows with varied norms; row 7 has a NaN, row 11 is all zero, row 20 repeats row 3. Reference rows
for 7 and 11 are NaN (excluded). Maths in float64, stored as float32.
"""
import os
import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(4)
x = rng.standard_normal((300, 384)) * rng.uniform(0.2, 5.0, size=(300, 1))
x[:, :8] += 3.0  # mean offset so truncated norms differ from full norms
x = x.astype(np.float32)
x[7, 100] = np.nan
x[11, :] = 0.0
x[20] = x[3]


def write(name, a):
    a = np.ascontiguousarray(a.astype("<f4"))
    with open(os.path.join(OUT, name + ".bin"), "wb") as f:
        f.write(f"f32 {a.shape[0]} {a.shape[1]}\n".encode())
        f.write(a.tobytes())


def truncate(m, cosine):
    y = x[:, :m].astype(np.float64)
    bad = ~np.isfinite(x).all(axis=1)
    if cosine:  # the guards also exclude zero-norm rows under cosine only
        bad |= np.linalg.norm(np.nan_to_num(x.astype(np.float64)), axis=1) == 0
        with np.errstate(invalid="ignore", divide="ignore"):
            y = y / np.linalg.norm(y, axis=1, keepdims=True)
    y[bad] = np.nan
    return y.astype(np.float32)


write("input", x)
write("cos_128", truncate(128, True))
write("cos_48", truncate(48, True))
write("euc_128", truncate(128, False))
print("numpy", np.__version__)
