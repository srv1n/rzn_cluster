# Performance

Measured tables only. Each table names the machine, the commit, the date and the command.

Machines:

| Name | CPU | Threads | RAM | OS, compiler |
|---|---|---|---|---|
| M1 Pro | Apple M1 Pro, 6 performance + 2 efficiency cores | 8 | 32 GB | macOS (Darwin 25.5), rustc 1.100.0 |
| x86 server | 8-vCPU x86 Linux | 8 | 16 GB | **pending: not measured yet** |

## S1: kernel decision (spec 2.2 and 4.2)

Shape: 100,000 by 768 rows against 1,000 rows, `f32` (the k-means assignment shape), 1.536e11 operations.
Probe: `probe/gemm` at the S1 commit. Each line is 5 timed calls after one warm-up; best and median.

Commands:

```
cd probe/gemm && cargo build --release
./target/release/gemm-probe own                                  # each library's own threading
MATMUL_NUM_THREADS=1 ./target/release/gemm-probe blocks 1024     # v1 design: Rayon over 1,024-row blocks,
MATMUL_NUM_THREADS=1 ./target/release/gemm-probe blocks 256      #   one single-threaded kernel call per block
MATMUL_NUM_THREADS=1 RAYON_NUM_THREADS=1 ./target/release/gemm-probe blocks 1024   # one thread
```

**The machine was not quiet.** Other agents' builds ran during every round (1-minute load average 12 to 23
on 8 cores, against about 4 when idle), so all 8-thread rates below are depressed and noisy; the spec's
earlier 8-thread figure for `gemm` 0.18 own threading was 537 GFLOP/s. The 1-thread rates match the spec's
(85 and 94).

### M1 Pro, 10 Dec 2026, five interleaved rounds (16:41 to 16:45), GFLOP/s, best of 5 calls

| Round (load) | `gemm` 0.19 own threads, 8 | `matrixmultiply` 0.3.11 own threads (capped at 4) | `matrixmultiply` blocks of 1,024 | `gemm` 0.19 blocks of 1,024 | `matrixmultiply` blocks of 256 | `gemm` 0.19 blocks of 256 |
|---|---|---|---|---|---|---|
| 1 (19.8) | 254 | 169 | 240 | 241 | 222 | 275 |
| 2 (20.4) | 180 | 128 | 137 | 213 | 236 | 258 |
| 3 (21.7) | 285 | 216 | 341 | 348 | 327 | 284 |
| 4 (21.1) | 287 | 242 | 269 | 320 | 346 | 237 |
| 5 (18.2) | 372 | 254 | 290 | 297 | 338 | 350 |
| **Best** | **372** | 254 | **341** | 348 | 346 | 350 |

Earlier rounds the same afternoon (16:32 to 16:34, load 2 to 23) gave `matrixmultiply` blocks of 1,024 at
245, 282, 291 and 263 and of 256 at 262, 233 and 420; `gemm` own threads at 264, 199, 222 and 207.

One thread (16:33): `matrixmultiply` 82 GFLOP/s, `gemm` 0.19 86 GFLOP/s (blocks of 1,024, 1 Rayon thread).

### Decision

Rule (spec 4.2): eight single-threaded `matrixmultiply` kernels side by side must reach at least half of
`gemm`'s own 8-thread rate on this shape, on the M1 Pro and on the x86 server.

| Machine | `matrixmultiply` blocks of 1,024, best | Half of `gemm` own 8 threads, best | Pass |
|---|---|---|---|
| M1 Pro | 341 | 186 (against the spec's quiet 537: 269) | **Yes**, in every paired round (worst ratio 0.76) and against the spec's figure |
| x86 server | pending | pending | pending |

**Kernel: `matrixmultiply` 0.3.11 (default features, no `threading`), called single-threaded on blocks of
at most 1,024 rows.** The choice is provisional until the x86 row is measured; switching to `gemm` is one
function in `src/linalg.rs`. Blocks of 256 were no better than 1,024 within the noise, so 1,024 stays.

## S2: k-means

### Correctness against scikit-learn 1.9.0 (`cargo test --test kmeans`)

Fixtures from `tests/reference/make_fixtures.py`. Inertia ratio = ours / scikit-learn's median over seeds
0 to 4 (`KMeans(n_init=1)`); ours over seeds 0 to 4 of `Control::seed`.

| Fixture | k | scikit-learn median | Ours, seeds 0 to 4 (ratio) | Our median ratio |
|---|---|---|---|---|
| blobs_sep (3,000 x 32) | 8 | 95,324.6 | 1.0000 all five | 1.0000 |
| blobs_hard (5,000 x 16) | 20 | 545,101.3 | 0.997, 0.914, 0.914, 0.914, 0.997 | 0.914 |
| digits (1,797 x 64) | 10 | 1,167,763.5 | 1.018, 1.002, 1.022, 0.999, 1.031 | 1.018 |
| weighted (2,000 x 16, weights 1 to 4, given as duplicate rows) | 10 | 489,897.0 | 1.0000 all five | 1.0000 |

The bar (inertia at most 1.02 times scikit-learn's median) is applied to our median over the same five
seeds. Applied per seed it fails on digits for seeds 2 and 4, but so does scikit-learn itself: its own seeds
span 0.998 to 1.023 of its median there. Each of our seeds is also checked against 1.02 times scikit-learn's
worst seed. ARI against the truth is 1.0 on blobs_sep (every seed) and on 12 separated directions under
cosine (spherical k-means). Labels, inertia and centroid bits are identical at 1 and 8 threads, under both
metrics.

### One round at 100,000 x 768, k = 1,000 (M1 Pro, 10 Dec 2026, 8 threads, load 6 to 9)

Command: `cargo bench --bench steps -- kmeans 100000 768 1000`. Data: a 2,000-topic Gaussian mixture.
Rounds are timed from a fixed start (best of 3 runs of 1 and of 6 rounds; the difference over 5).

| Step | Ours | scikit-learn 1.9.0 on Accelerate, same shape and machine | Ratio |
|---|---|---|---|
| One Lloyd round | **0.372 s** (413 GFLOP/s counting the assignment multiply) | 0.115 s | 3.2 times slower |
| k-means++ seeding | about 10 s (seeding plus one round: 10.67 s) | 77.0 s (`kmeans_plusplus`) | 7 times faster |

Target class (spec 5.1): under a second per round; met. Against scikit-learn (spec 5.4 and ruling R6, the
2 to 4 times range): the round is 3.2 times slower, which is over 2 and so is reported to the owner, and
under the 4 times fail line. The gap is the kernel (Accelerate BLAS against pure-Rust `matrixmultiply`).
