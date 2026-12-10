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

## S4: Matryoshka truncation over a memory-mapped file (10 Dec 2026)

`reduce(&Vectors, &Reduction::Truncate(m), &Control)` keeps the first m values of each row and, under cosine,
re-normalises it (in `f64`, stored as `f32`). It is one parallel sequential pass that writes the owned
working copy. It matches a NumPy reference to 0 on the fixtures (bar 1e-6; `tests/reduce.rs`, fixture script
`tests/reference/reduce/make_reduce.py`).

### Memory at 1,000,000 x 768 (measured), and why 5M was not run

Command: `cargo bench --bench reduce_mmap -- write|run ...` (`benches/reduce_mmap.rs`: `mmap` and `munmap`
declared by the bench itself, a counting global allocator, `getrusage` max RSS). Input: a 3.07 GB raw file
mapped read-only and truncated to 256 (working copy 1.024 GB). M1 Pro, 8 threads, load average 60 to 68
(other projects on the machine). The file was deleted afterwards.

| Measure | Result |
|---|---|
| Heap in use after the guards (norms, kept rows, weights: 16 bytes per row) | 0.016 GB |
| Heap peak during the reduction pass | 1.040 GB = guards 0.016 + working copy 1.024 + 0.000 scratch |
| Heap peak during the guards | 0.031 GB |
| Reduction pass | 0.43 to 0.82 s (3.8 to 7.1 GB/s of input, page cache warm) |
| Max RSS, mapping left alone | 4.14 GB: the clean file pages stay resident (3.12 GB after the guards) and add to the copy |
| Max RSS, with a helper thread that maps the file over itself every 1 ms (drops the resident clean pages) | 1.56 to 1.70 GB: the copy plus 0.5 to 0.66 GB of input pages in flight between two drops |

So the memory the crate allocates is exactly the working copy plus 16 bytes per row. The resident set is the
copy plus whatever input pages the pass has read since the last time the caller dropped them; those pages are
clean file pages the kernel can take back at any moment, so they are cache, not working memory. macOS ignores
`madvise(MADV_DONTNEED)` on file pages, hence the remap in the bench. The truncation pass itself needs no scratch.

The 5M x 768 case was not run: the input file is 15.36 GB and the machine has about 12 GB free disk. Arithmetic
at 5M rows, 768 to 256: input 5e6 x 768 x 4 = 15.36 GB (mapped, not resident); working copy 5e6 x 256 x 4 =
5.12 GB; guards 16 bytes x 5e6 = 0.08 GB held (0.16 GB at their peak). Heap peak about 5.2 GB, the same
shape as the measured 1.04 GB at 1M (all of it scales with the row count). At the measured 4 to 7 GB/s the
pass would take 2 to 4 s from a warm cache; a cold file is bounded by the disk read speed instead.

## S6: exact HDBSCAN at 30,000 x 5 (M1 Pro, 10 Dec 2026, load average 120 to 165)

Data: `make_blobs(30000, 5 features, 40 centres, std 0.6, random_state 5)`, `min_cluster_size` 10,
`min_samples` 10 (sklearn's meaning). Command: `RZN_HDBSCAN_TIMING_DATA=<file> cargo test --release --test
hdbscan -- --ignored --nocapture timing` under `/usr/bin/time -p`; Python with `time.process_time()`. The
machine was overloaded by other jobs (load 120 to 165 on 8 cores), so wall times are meaningless and CPU
times are inflated against an idle machine; the comparison holds only because every tool ran under the same
load within ten minutes.

| Tool | CPU time | Wall | Result |
|---|---|---|---|
| Ours, 1 thread | 7.1 s (Prim alone, `min_samples` 1: 3.0 s) | 68 s | 37 clusters, 5 noise |
| Ours, 8 threads | 6.8 s | 35 s (core distances 1.8 s) | identical |
| `sklearn.cluster.HDBSCAN` 1.9.0 (k-d tree core distances, O(n²) Prim) | 6.8 s | 17.7 s | 37 clusters, 5 noise |
| `hdbscan` (Boruvka over a k-d tree, `min_samples` 9) | 1.4 s | 3.4 s | 39 clusters, 177 noise |
| `fast_hdbscan` (includes its JIT compile) | 2.7 s | 5.6 s | 37 clusters, 5 noise |

Core distances are a plain all-pairs loop (spec 4.2); Prim is O(n²) with the remaining nodes kept compacted
and the scan run in parallel above 8,192 remaining. CPU time is on par with scikit-learn's and about 5 times
the `hdbscan` library's. Spec 5.4 asks for no slower than `hdbscan` at 100k and 1M rows, where the plan uses
the graph path (S7), so this is not that bar; S14 measures it on a quiet machine. If the exact path must
match `hdbscan` at 30,000, the levers are a k-d tree or grid for core distances in 2 to 5 dimensions, or a
lower threshold for the graph path. Per-iteration synchronisation makes the parallel Prim scan sensitive to
an overloaded machine (8 threads gave 35 s wall against 68 s on 1).

## S3: kNN graph (M1 Pro, 10 Dec 2026)

### Defaults chosen, and the recall they give

Partitioned defaults: `cell_factor` 1.0 (cells = √n), `probes` 8, `refine` 1, `exact_below` 30,000.

The bar of spec 6.2 (recall at k = 15 at least 0.90 against the crate's exact graph) passes on every fixture
(`cargo test --release --test knn -- --nocapture partitioned`): blobs_sep 0.9999, blobs_hard 1.0000,
digits 0.9994, cosine 0.9996, mixture 20k x 64 Euclidean 0.9996, mixture 20k x 256 cosine 0.9928.

Fixtures are easy. The defaults were chosen on real vectors: the parenting questions (162,651 x 768,
EmbeddingGemma 2, cosine; 160,837 nodes after collapsing 1,814 exact duplicates), full recall over every node
against the exact graph. Command: `cargo bench --bench steps -- knn-file <questions.f32> 768` (grid set with
`RZN_GRID`). Times are wall seconds at load average 70 to 180 on 8 cores (other projects' builds), so read them
only as relative; recall does not depend on load. Exact search took 160 to 418 s across the runs.

**Cell-level probe lists** (spec 2.4 as first written: every row of a cell searches the same nearest cells):

| Cells | 2 probes | 4 | 8 | 16 | 16 probes + 1 refine pass |
|---|---|---|---|---|---|
| 0.5 √n (201) | 0.700 | 0.752 | 0.815 | 0.877 | 0.931 |
| √n (401) | 0.674 | 0.728 | 0.792 | 0.854 | 0.909 |
| 2 √n (802) | 0.659 | 0.713 | 0.774 | 0.838 | 0.894 |

No setting up to 16 probes passed 0.90 on real data, which triggered the fallback of spec 2.4 / question 9.1.

**Per-row probe lists** (each row searches its own cell plus its own `probes` nearest other cells by centroid
distance) **and the refinement pass** (one local join of NN-Descent: each row compared with its neighbours'
neighbours and reverse neighbours, run on a snapshot so the result does not depend on thread count):

| Cells | Probes | Refine | Recall | Seconds (loaded) |
|---|---|---|---|---|
| √n | 2 | 0 | 0.801 | 12 |
| √n | 4 | 0 | 0.873 | 20 |
| √n | 8 | 0 | 0.929 | 30 |
| √n | 12 | 0 | 0.953 | 37 |
| √n | 16 | 0 | 0.966 | 48 |
| √n | 4 | 1 | 0.956 | 28 |
| **√n** | **8** | **1** | **0.979** | **39** |
| 0.5 √n | 8 | 0 | 0.944 | 42 |
| 0.5 √n | 16 | 0 | 0.976 | 60 |
| 2 √n | 8 | 0 | 0.916 | 30 |
| 2 √n | 16 | 0 | 0.957 | 46 |
| 2 √n | 8 | 1 | 0.971 | 54 |

Per-row lists answer question 9.1: they lift recall by 0.11 to 0.14 at the same probe count, at the same
kernel work. The default keeps a margin over 0.90 because recall at a fixed probe count falls as n grows
(the probed share of cells shrinks as 1/√n). Eval E2 re-tunes on the owner's 100k and 1M sets.

### 1,000,000 x 768 (synthetic topics, cosine)

Command: `cargo bench --bench steps -- knn 1000000 768 1.0 8 0.0 1`. Data: about 2,000 Gaussian topics of
unequal size and spread.

| Machine | Load average | Cells | Time | Recall at 15, 2,000 sampled rows against brute force |
|---|---|---|---|---|
| M1 Pro | 105 to 170 (about 15 to 20 times oversubscribed) | 1,000 | 578 s | 0.9994 |
| x86 server | pending: no access yet | | | |

The machine was nowhere near quiet, so 578 s is an upper bound. The target class of spec 5.1 is "under a
few minutes"; it has to be re-timed on a quiet machine before it can be judged (S14). Under 6 GB: the
input is 3.1 GB, the graph 0.12 GB.

## S5: layout

M1 Pro, 10 Dec 2026, 8 threads, commit `d1b6f34` (branch `clu-s5`), rustc 1.100.0, release profile.
**The machine was heavily loaded by other projects throughout: 1-minute load average 80 to 160 on 8
cores** (noted per run below). All times are therefore inflated and noisy; S14 re-measures on a quiet
machine. The 100k runs used the same code with one extra `powf` per attraction (removed before the 1M
runs).

Command (built with `cargo test --release --test layout --no-run`, run outside the cargo lock):

```
LAYOUT_N=<n> LAYOUT_D=<d> [LAYOUT_CENTRE=<c>] LAYOUT_RUNS=<optimiser:epochs,...> LAYOUT_SAMPLE=<s> \
  target/release/.../layout-<hash> --ignored --nocapture timing
```

Data: synthetic embedding-like rows, cosine, 2,000 Gaussian topics of unequal size and spread (0.4 to 1.0
per value) around centres with values of spread `LAYOUT_CENTRE` (default 1: well separated; 0.5:
overlapping). kNN graph: `knn_graph` defaults (k = 15, partitioned above 30,000 rows). Layout: defaults
(2-D, `min_dist` 0.1, seed 1). Stage times from the progress callback. Quality on `LAYOUT_SAMPLE` evenly
spaced rows: trustworthiness at 15 against exact input-space ranks over all rows, and leave-one-out 15-NN
topic accuracy on the map.

### Timing at 100,000 and 1,000,000 by 768 (separated topics)

| n by d | Load | kNN graph (with guards) | Optimiser, epochs | Fuzzy graph | PCA start | Epochs (per epoch) | Layout total | Sampled trust / 15-NN acc |
|---|---|---|---|---|---|---|---|---|
| 100k by 768 | 115 to 160 | 8.1 s | Sgd, 200 | 0.2 s | 1.3 s | 19.7 s (0.098 s) | **21.2 s** | 0.9899 / 0.952 (500 rows) |
| 100k by 768 | 115 to 160 | | Adam, 200 | 0.2 s | 1.7 s | 21.5 s (0.108 s) | 23.4 s | 0.9874 / 0.950 |
| 1M by 768 | 130 to 145 | 231.2 s | Sgd, 200 | 3.4 s | 15.8 s | 240.4 s (1.20 s) | **259.7 s** | 0.9994 / 1.000 (300 rows) |
| 1M by 768 | 130 | | Adam, 200 | 2.5 s | 13.7 s | 224.8 s (1.12 s) | 241.1 s | 0.9993 / 1.000 |
| 1M by 768 | 120 to 130 | | Sgd, 500 | 3.0 s | 13.8 s | 458.2 s (0.92 s) | 475.1 s | 0.9993 / 1.000 |

Spec 5.2's interim rule (at 1M no layout stage longer than the kNN step on the same machine): the fuzzy
graph (3.4 s) and the PCA start (15.8 s) pass; **the optimisation at the default 200 epochs took 240 s
against 231 s for the kNN step, 4% over (the whole layout call 260 s, 12% over)**, measured minutes apart
under load 130 to 145. Not met as measured; to be re-measured quietly in S14 before anything is changed.
Memory: the fuzzy graph keeps 8 bytes per edge (column and weight; the sampling schedule is computed from
the epoch, not stored) plus two copies of the map (and two Adam moment arrays with Adam).

### Question 9.3: plain steps or Adam, and is 200 epochs enough at 1M?

The separated set above is too easy to tell the optimisers apart (trustworthiness 0.999, accuracy 1.0 for
every run), so the comparison uses 1,000,000 by 64 overlapping topics (`LAYOUT_CENTRE=0.5`, kNN 23.9 s;
the optimiser's cost does not depend on d), 500 sampled rows, load 80 to 160:

| Optimiser, epochs | Epochs time (per epoch) | Sampled trustworthiness | 15-NN topic accuracy (± 0.02) |
|---|---|---|---|
| Sgd, 200 (default) | 165.9 s (0.83 s) | 0.9196 | 0.674 |
| Adam, 200 | 175.3 s (0.88 s) | 0.9261 | 0.668 |
| Sgd, 500 | 521.5 s (1.04 s) | **0.9328** | 0.664 |
| Adam, 500 | 519.9 s (1.04 s) | 0.9294 | 0.660 |

On the fixtures (medians over seeds 0 to 4, 500 epochs; `cargo test --release --test layout`):

| Data | Sgd trust / acc | Adam trust / acc | `umap-learn` trust / acc |
|---|---|---|---|
| digits | 0.9874 / 0.9878 | 0.9865 / 0.9866 | 0.9872 / 0.9872 |
| cosine (synthetic) | 0.9658 / 1.0000 | 0.9661 / 1.0000 | 0.9657 / 1.0000 |
| breast cancer | 0.9259 / 0.9561 | 0.9286 / 0.9543 | 0.9200 / 0.9578 |

Answer:

- **Plain steps are enough.** Summing each epoch's clipped gradients and applying them once is stable at
  every size tried (no divergence, every 6.2 bar passed), and it matches or beats `umap-learn` on the
  fixtures. `uwot` recommends Adam in batch mode for stability; here it is not needed.
- **Adam is not a clear win.** It converges faster (+0.0065 trustworthiness at 200 epochs on 1M overlapping
  topics, +0.003 on breast cancer) but ends lower with more epochs (-0.003 at 500 epochs on 1M) and is lower
  on digits and on the 100k set; topic accuracy is the same within sampling noise everywhere. Same cost per
  epoch. Default: `Optimizer::Sgd`; Adam stays available.
- **200 epochs at 1M are not converged** on trustworthiness: 500 plain epochs give +0.013 (0.9196 to 0.9328)
  for 2.5 times the time, with no change in topic accuracy. The default stays `umap-learn`'s (200 above
  10,000 nodes) because the time already reaches the kNN step's; whether the extra 0.013 is worth it is a
  question for the evals on the owner's data (E1/E3), not settled here.

## S12: place

M1 Pro, 10 Dec 2026, 8 threads, branch `clu-s12`, release profile, load average 6 to 12 (other projects).
Command: `PLACE_N=<n> PLACE_D=<d> PLACE_NEW=<m> cargo test --release --test place -- --ignored --nocapture timing`
(built with `--no-run`, run outside the cargo lock). Data: synthetic topics (1,000 Gaussians), cosine; fit on
`n` rows with the partitioned graph (√n cells, 8 probes), place `m` more rows with default parameters (8
probes, 66 epochs). Stage times from the progress callback.

| Fit, n by d | Cells | New rows | Neighbour search | 66 epochs | Total | Per row |
|---|---|---|---|---|---|---|
| 100,000 by 256 | 316 | 100,000 | 2.36 s | 0.62 s | 2.98 s | 30 us |
| 100,000 by 768 | 316 | 20,000 | 1.66 s | 0.83 s | 2.48 s | 124 us |

The search is the kernel work of 9 cells of about 316 rows per new row (1.4 MFLOP per row at 256-D, 4.4 at
768-D), so it grows with √n of the fit and linearly with `probes`. Small fixtures (`place_bar_*`): 599 digits
rows in 0.047 s, 1,333 cosine rows in 0.085 s (exact search, 166 epochs).

## S7: HDBSCAN graph path

M1 Pro, 10 Dec 2026, 8 threads, branch `clu-s7`, rustc 1.100.0, release profile; load average noted per row
(other projects' jobs). Wall times.

| Points | Load | Exact path | Graph path (kNN of the points included) | Result |
|---|---|---|---|---|
| Parenting 5-D layout, 160,837 nodes, `min_cluster_size` 10 | 15 to 25 | 39.3 s | 1.2 s (98 pieces joined) | ARI 0.9996, weight ratio 1.000367 |
| Parenting 2-D map, 160,837 nodes | 15 to 25 | 33.4 s | 1.6 s (16 pieces) | ARI 0.9999, weight ratio 1.000104 |
| Parenting 5-D, `min_cluster_size` 25 / 50 / 100 (k 50 / 100 / 200) | 30 to 40 | | 4.7 to 5.5 s / 13.8 to 22.8 s / 45.8 to 54.2 s | |
| 1,000,000 x 5, mixture of 2,000 Gaussians, defaults | 25 to 35 | | 19.9 s, of which the kNN graph (k 20) 14.9 s; 1,483 pieces joined | 1,965 clusters, peak RSS 1.0 GB for the test |

Commands: `clustering_space` and `graph_timing` in `tests/hdbscan_graph.rs` (`--ignored --nocapture`). The
kNN of the points dominates; at large `min_cluster_size` its refinement pass (quadratic in k per row) is most
of the time. Spec 5.2's interim rule (at 1M no HDBSCAN stage longer than the kNN step): the whole graph path
at 1M by 5 took 19.9 s against 578 s for the raw 1M by 768 kNN graph in S3 (both under load).

## S13: kernel calibration (`calibrate`)

M1 Pro, 10 Dec 2026, 8 threads, branch `clu-s13`, load average 7 to 10 (other projects).
Command: `cargo test --release --test plan -- --nocapture calibrate`. `calibrate()` runs 16 single-threaded
1,024 x 1,024 x 768 kernel calls in parallel per round, best of 3 rounds after a warm-up.

| Run | GFLOP/s | Wall |
|---|---|---|
| 1 | 457 | 0.23 s |
| 2 | 450 | 0.24 s |

This is the rate the planner's rule 8 divides kernel operation counts by; the other time constants stay
provisional until S14.
