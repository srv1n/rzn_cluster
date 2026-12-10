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
