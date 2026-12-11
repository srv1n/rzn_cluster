# Performance

Measured tables only. Each table names the machine, the commit, the date and the command.

Machines:

| Name | CPU | Threads | RAM | OS, compiler |
|---|---|---|---|---|
| M1 Pro | Apple M1 Pro, 6 performance + 2 efficiency cores | 8 | 32 GB | macOS (Darwin 25.5), rustc 1.100.0 |
| x86 server | Hetzner cx43: AMD EPYC-Rome, 8 vCPU | 8 | 16 GB (16.4 GB seen) | Linux, release profile (S1 and S14, 10 Dec 2026) |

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
| x86 server | 626 (rounds: 626, 625, 624) | 274 (`gemm` own threads best 548) | **Yes**, in every round (`matrixmultiply` blocks 1.14 to 1.21 times `gemm` own threads); `gemm` blocks of 1,024: 679 |

**Kernel: `matrixmultiply` 0.3.11 (default features, no `threading`), called single-threaded on blocks of
at most 1,024 rows.** The x86 row confirms it (S14, `x86-s1.log`, load 1.3 to 3.5): the rule passes there
by a wide margin. `gemm` in the same blocks is 8% faster (679 against 626 GFLOP/s), which is not enough to
change kernels. One thread on x86: `matrixmultiply` 84, `gemm` 90 GFLOP/s. Switching to `gemm` is one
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
| x86 server (S14, `pipeline knn 1000000 768 8:1`) | 6.6 | 1,000 | 59.64 s | 0.9994 |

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

## S14: scale and parity run (spec 5.3, 5.4 and 7)

M1 Pro, 10 Dec 2026, 8 threads, branch `clu-s14` (code at commit `50d8c7d` unless a row says otherwise),
rustc 1.100.0, release profile. Python 3.12.9: umap-learn 0.6.0, pynndescent 0.8.0, hdbscan 0.8.44,
fast_hdbscan 0.3.4, scikit-learn 1.9.0, NumPy 2.4.3 on Accelerate, SciPy 1.18.0, Numba 0.65.1.
**The machine was shared with other agents throughout; the 1-minute load average on 8 cores is given beside
every timing** (from `uptime`, start and end of the run). Loads ran from 6 to over 200; the Rust side uses
all 8 threads and slows with load much more than single-threaded Python steps (UMAP with a seed, hdbscan)
or Accelerate's matrix unit (scikit-learn's k-means). Ratios taken at different loads are marked.
The x86 server rows were measured afterwards by the lead on the approved box, which was quiet (load 1 to 8).
They are in the x86 subsection at the end of this section, with the commands.

Data: synthetic embedding-like rows generated in RAM (never written), identical in Rust and NumPy:
row r = centre of topic j(r) + spread(j) x Gaussian noise, every value a pure function of (row, column)
through SplitMix64; 2,000 topics of unequal size (j = floor(2000 u u')) and spread (0.4 to 1.0); cosine.
`cargo bench --bench pipeline -- check 20000 768` and `python3 benches/parity.py check 20000 768` print the
same checksums (sum -800.109263).

Commands (bench built with `cargo bench --bench pipeline --no-run`, its binary run outside the cargo lock):

```
pipeline map <n> <d> [topics] [fit_cap]       # topic_map with defaults, one line per stage, peak heap
pipeline knn <n> <d> 8:1,4:1,2:1,2:0          # knn_graph at probes:refine, recall at 15 on 2,000 rows
pipeline kmeans <n> <d> 1000 6                # Lloyd rounds from the first 1,000 rows
pipeline hdbscan <file> [auto|exact|graph] 10 # on a saved low-dimensional layout (two runs)
pipeline reduce 1000000 768 256               # Matryoshka truncation
pipeline layout <n> <d> [out5]                # the 2-D map and the 5-D layout alone; out5 saves the 5-D one
python3 -I benches/parity.py steps <n> <dir>  # pynndescent, umap-learn, hdbscan, fast_hdbscan, Ward, k-means
python3 -I benches/parity.py rest <n> <dir>   # the steps after UMAP, on <dir>/layout5_<n>.f32
python3 -I benches/parity.py knn <n> 24,32,48 # pynndescent at larger n_neighbors, with recall
python3 -I benches/parity.py kmeans <n>       # KMeans, 1 and 6 rounds from the first 1,000 rows
python3 -I benches/parity.py blobs <dir>      # S6's 30,000 x 5 blobs
```

The Python reference follows the owner's pipeline (`backend/tools/index-library/topic-maps/pipeline.py`):
pynndescent (n_neighbors 16, cosine, low_memory), umap-learn from that precomputed graph (5-D,
`min_dist` 0, for clustering; 2-D, `min_dist` 0.1, for the map; 200 epochs), hdbscan on the 5-D layout
(`min_cluster_size` 10, `min_samples` 9) with fast_hdbscan recorded, Ward over the leaf centroids,
representatives by cosine to the centroid. "Seeded" sets `random_state=1` (umap-learn then runs on one
thread); "unseeded" lets it use all threads. Nothing calls a network service. Peak RSS of the Python
process at 100k: 7.35 GB.

### 100,000 x 768

`pipeline map 100000 768`, code `50d8c7d`, load 10 to 16 (`map_100k_quiet`):

| Stage | Span s | Heap peak GB |
|---|---|---|
| kNN: Partition / Neighbors / Refine | 0.84 / 2.15 / 0.94 (3.93) | 0.411 |
| Map (2-D): fuzzy graph / start / epochs | 0.06 / 0.21 / 5.14 (5.41) | 0.399 |
| Clustering space (5-D): fuzzy graph / start / epochs | 0.06 / 0.22 / 7.79 (8.07) | 0.401 |
| HDBSCAN: Partition / Neighbors / Refine / SpanningTree / Condense | 0.03 / 0.41 / 0.23 / 0.37 / 0.25 (1.29) | 0.409 |
| Describe (centroids, tree, representatives) | 0.03 | 0.332 |
| **topic_map** | **18.74** (guards before it 0.05) | **0.411** |

1,657 clusters, 479 noise. The same code at load 36 to 39 earlier (`map_100k_v4`, before the tiled
transpose) took 14.34 s (kNN 3.27, map 4.02, 5-D 5.87, HDBSCAN 1.16): the spread between the two is load.
Peak heap 0.411 GB = input 0.307 + working 0.103 GB, against the spec 5.3 target 700 x n + 0.5 GB =
0.570 GB: **met**. At 100k the working peak is mostly fixed scratch (1,034 bytes per row with it).

Parity against Python at 100k (Python at load 6 to 23, `py_100k.log`, `python_100000.json`):

| Step | Ours | Python | Ratio ours / reference | Bar (spec 5.4) |
|---|---|---|---|---|
| kNN graph, k 15 | 2.45 s at recall 0.9877 (4 probes, refine 1, load 35); 3.09 to 3.59 s at 0.9902 (defaults, load 8 to 35) | pynndescent seeded 3.37 s at 0.9855, unseeded 2.68 s at 0.9871 | 0.91 against unseeded at equal recall (defaults: 1.2 to 1.3 at higher recall) | no slower at equal recall: **met** |
| Map layout (2-D) | 4.02 to 5.41 s | umap-learn seeded 143.37 s, unseeded 101.23 s | 0.03 to 0.04 seeded, 0.05 unseeded | no slower than seeded: **met** |
| Clustering layout (5-D) | 5.87 to 8.07 s | umap-learn seeded 154.75 s, unseeded 112.95 s | 0.04 to 0.05 seeded, 0.07 unseeded | **met** |
| HDBSCAN on the same 5-D layout (umap-learn's, saved) | 0.76 s (graph path; 1,642 clusters, 398 noise), load 52 | hdbscan 3.70 s (1,642 clusters, 391 noise); fast_hdbscan 0.95 s | 0.21 (fast_hdbscan: 0.80) | no slower than hdbscan: **met** |
| Ward and representatives | 0.03 s (Describe) | 0.71 + 0.10 s | 0.04 | |
| k-means round, k 1,000 | 0.456 and 0.457 s (two runs around the Python one, load 32 to 33) | 0.128 and 0.140 s (scikit-learn KMeans on Accelerate) | **3.3 to 3.6** | 2 to 4 times: over 2, so **reported**; under the 4 times fail line |
| **End to end** | **14.34 to 18.74 s** | **seeded 303.25 s, unseeded 218.63 s** | **0.05 to 0.06 seeded, 0.07 to 0.09 unseeded** | no slower: **met** |

The kNN row is after the S14 fix below. Before it, the defaults took 6.98 s at the same recall (2.1 times
pynndescent seeded; 2.6 times unseeded), which failed the bar.

### 1,000,000 x 768

`pipeline map 1000000 768`, code `50d8c7d`, load 14 at the start rising to 65 (`map_1m_final`):

| Stage | Span s | Heap peak GB |
|---|---|---|
| kNN: Partition / Neighbors / Refine | 6.53 / 47.47 / 21.59 (75.59) | 3.436 |
| Map (2-D): fuzzy graph / start / epochs | 0.77 / 2.13 / 44.68 (47.58) | 3.688 |
| Clustering space (5-D): fuzzy graph / start / epochs | 0.68 / 1.69 / 93.94 (96.31) | 3.696 |
| HDBSCAN: Partition / Neighbors / Refine / SpanningTree / Condense | 0.40 / 7.53 / 3.29 / 5.71 / 0.69 (17.62) | 3.695 |
| Describe | 0.38 | 3.303 |
| **topic_map** | **237.49** (guards before it 0.37) | **3.696** |

1,959 clusters, 91 noise. Peak heap 3.696 GB = input 3.072 + working 0.624 GB (624 bytes per row with
scratch), against the target 1.2 GB: **met**. Earlier runs of the same pipeline: 290.4 s before the kNN
fix (load 25 to 38), and 273.5 s and 291.6 s after it, before the tiled transpose (load 50 to 210). The start of
each layout took 3.8 to 4.4 s before the transpose change and 1.7 to 2.1 s after it. Alone
(`pipeline layout 1000000 768`, load 46 to 54): kNN 79.36 s, map 41.22 s, 5-D 100.73 s.

### 5,000,000, reduced to 256

5M x 768 is 15.4 GB of input. With swap already in use on the shared Mac, it is not safe, so the set is
generated at 256 directly: `pipeline map 5000000 256 2000 5000000`, a full fit of 5M rows with no
sampling. `reduce` is timed separately at 1M, the largest safe size: 1M x 768 to 256 takes 1.01 s
(3.0 GB/s, fresh pages) and adds 1.024 GB of heap for the reduced copy.

**Mac: not completed.** Two attempts were made.
- 21:07, load 23 to 37: stopped while other jobs ran beside it, under the lead's rule of one big job at a time.
- 21:54, alone, load 23 to 80, with 72% of memory free at the start: generation took 6.0 s (5.12 GB), the
  guards 0.62 s, and calibration measured 447 GFLOP/s. At 13 minutes the process's resident size was
  8.67 GB. That is not a measured peak, but it puts the working memory at no more than about 3.5 GB,
  against the target of 4.0 GB. At 16 minutes other processes had pushed the system into heavy memory
  compression: 0.3 GB of pages free, and the process's resident size down to 1.26 GB. The run was
  stopped there rather than risk swap.

- 11 Dec 01:37, third attempt, alone (load 5 to 17), `nice -n 19` at 8 threads, on main 86b950d. That
  build includes S15's change of the default probes from 8 to 16, so the kNN rows are not directly comparable
  with the x86 run, which used 8. **Completed: 1,791.0 s** (1,797 s wall clock with generation), 1,919 clusters, 2,218 noise.
  Peak heap 8.280 GB = input 5.120 + working 3.160 GB (632 bytes per row), against the 4.000 GB target: **met**.
  Max RSS 10.65 GB, no swaps. Stages:
  - kNN for the map: partition 16.2 s, neighbours 529.8 s, refine 72.7 s;
  - 2-D layout 345.9 s, 5-D layout 571.4 s;
  - kNN in the 5-D space 203.0 s;
  - spanning tree 30.7 s, condense 3.8 s, describe 1.6 s.

  The planner estimated 1,370.9 s, 1.31 times low.

### Python at 1M and the parity ratios

Python at 1M (`py_1m.log`, `py_rest_1m.log`, `py_knn_1m.log`). Each step ran alone, with no Rust run beside it:

- generate 18.3 s; brute-force truth for 2,000 rows 35.1 s.
- pynndescent at `n_neighbors` 16: 24.12 s seeded (recall 0.8803), 25.21 s unseeded (0.8809), load 19 to 25.
- pynndescent at larger `n_neighbors`, load 19 to 26: 24 neighbours 37.43 s (0.9683), 32 neighbours 45.73 s (0.9904), 48 neighbours 77.48 s (0.9991).
- umap-learn seeded, 5-D: **did not finish**. After 94 minutes (20:03 to 21:37, load 10 to 100) it was
  still in the spectral start: ARPACK `dsaupd`, sampled at 61 and 94 minutes. It was stopped there, and
  the other umap-learn runs at 1M were not made (the 1M UMAP run was allowed only once).
- hdbscan on our saved 1M 5-D layout: 54.39 s, 1,957 clusters, 80 noise. fast_hdbscan: 22.36 s, 1,952
  clusters, 92 noise. Load 34 to 51.
- Ward 1.28 s; representatives 0.64 s.
- KMeans, k 1,000: 1 round 4.49 s, 6 rounds 16.27 s, so 2.36 s a round. Load 32 to 34.

| Step at 1M | Ours | Python | Ratio ours / reference | Bar |
|---|---|---|---|---|
| kNN graph, k 15, equal recall | 2 probes, no refine: 28.97 s at 0.9918 (load 18 to 45); defaults: 75.59 s in `topic_map`, 79.36 s and 85.86 s alone, at 0.9994 | pynndescent, 32 neighbours: 45.73 s at 0.9904; 48 neighbours: 77.48 s at 0.9991 | 0.63 at 0.99; 0.98 to 1.11 at 0.999 | no slower at equal recall: **met** (within the noise at 0.999) |
| Map layout (2-D) | 41.2 to 47.6 s | umap-learn seeded: not run (see above) | | |
| Clustering layout (5-D) | 93.9 to 100.7 s | umap-learn seeded: more than 5,640 s, unfinished | under 0.018 | **met** |
| HDBSCAN on the same 1M 5-D layout | 15.95 and 16.94 s (graph path; 1,957 clusters, 82 noise), load 77 to 87 | hdbscan 54.39 s; fast_hdbscan 22.36 s | 0.29 to 0.31 (fast_hdbscan: 0.71 to 0.76) | **met** |
| Ward and representatives | 0.38 s | 1.92 s | 0.20 | |
| k-means round, k 1,000 | 4.12 s (1 round 7.94 s, 6 rounds 28.52 s; load 30 to 39) | 2.36 s | **1.75** | 2 to 4 times: **met** |
| **End to end** | **237.49 s** | **more than 5,720 s**: pynndescent 24 + the unfinished UMAP 5,640 + hdbscan 54 + Ward and representatives 2, with the 2-D UMAP left out | **under 0.042** | no slower: **met** |

### The kNN fix (spec 5.4 bar, `src/knn/join.rs`)

The first parity run at 100k found the partitioned kNN step 2.1 times slower than pynndescent at its
recall. A profile showed a third of the step gathering rows, a third recomputing distances after every
per-cell join, and the kernel on small masked blocks. The search is now organised by the cell searched
(`docs/ALGORITHMS.md`, S14): same lists, same recall, same bytes at any thread count.

| Run | Before (`f1e54bc`) | After | Load |
|---|---|---|---|
| 100k x 768, defaults (8 probes, refine 1) | 6.98 s, recall 0.9902 | 3.09 to 3.59 s, recall 0.9902 | 8 to 35 |
| 100k, 4 probes, refine 1 | 5.41 s, 0.9877 | 2.45 to 2.85 s, 0.9877 | 8 to 35 |
| 1M x 768 inside `topic_map` (Partition + Neighbors + Refine) | 15.5 + 52.6 + 41.9 = 110.0 s | 7.2 + 52.6 + 23.8 = 83.6 s | 25 to 38 before, 50 to 75 after |
| 1M, `knn` defaults alone | 578 s upper bound in S3 (load 80 to 160) | 85.9 s, recall 0.9994 | 18 to 43 |

The refinement pass's working copy is batched (65,536 rows at a time); an unbatched first version raised
the 1M working peak to 772 bytes per row, the batched one is back to 624.

### Memory (spec 5.3)

| Run | Input GB | Working peak GB | Bytes per row | Target 700 x n + 0.5 GB | Met |
|---|---|---|---|---|---|
| 100k x 768 | 0.307 | 0.103 | 1,034 (mostly fixed scratch) | 0.570 | yes |
| 1M x 768 | 3.072 | 0.624 | 624 | 1.200 | yes |
| 5M x 256 (x86) | 5.120 | 3.160 | 632 | 4.000 | yes |
| 5M x 256 (Mac, probes 16) | 5.120 | 3.160 | 632 | 4.000 | yes |
| `reduce` 1M x 768 to 256 | 3.072 | 1.024 (the reduced copy itself) | | | |

The working peak is the whole heap peak (counting global allocator) less the input. Planner rule 2 now uses
600 bytes per fitted row (`PlanLimits::bytes_per_row`): 579 bytes per row is the slope between 100k and 1M,
rounded up.

### Planner time constants (rule 8), measured

`PlanLimits` replaces S13's provisional constants with these (`src/plan.rs`). Each is core-seconds
(seconds times 8 cores) per unit of work at 1M, where the plan matters:

| Constant | Value | From |
|---|---|---|
| `kernel_efficiency` | 0.7 | kNN Partition + Neighbors op count / (time x calibrated rate): 0.68 at 100k, 0.74 at 1M |
| `refine_value_core_seconds` | 2.5e-7 | 1M refine 23.8 s / (1M x 768) x 8 (memory-bound; 8e-8 at 100k, in cache). **S19 replaced it**: 2.1e-10 per row, value and squared pool entry of NN-Descent (section S19 below) |
| `layout_value_core_seconds` | 5e-8 | fuzzy graph and start at 1M (4.8 to 5.1 s per layout) |
| `epoch_core_seconds` | 3.5e-6 | layout epochs at 1M: 49 s (2-D) and 124 s (5-D) over 200 epochs |
| `pair_core_seconds` | 4e-8 | exact HDBSCAN at 2,000 and 5,000 x 5 (0.02 and 0.12 s) |
| `graph_row_core_seconds` | 2e-4 | graph HDBSCAN at 1M (24.7 s) |
| `copy_bytes_per_second` | 3e9 | `reduce` 1M x 768 to 256 into fresh memory: 1.01 s |

Estimates against measured: 100k, 25.4 s estimated, 18.7 s measured; 1M, 286.3 s estimated, 237.5 s
measured (at 484 GFLOP/s calibrated). The epoch constant comes from a loaded run; the final 1M run gives
2.8e-6. The estimates err on the slow side.

### Re-checks of S3, S5 and S6

- **S3** (1M x 768 kNN took 578 s, an upper bound under load 80 to 160): now 85.9 s alone (load 18 to 43)
  and 83.6 s inside `topic_map`; recall 0.9994.
- **S5** (spec 5.2 interim rule: at 1M no layout or HDBSCAN stage longer than the kNN step): **not met in the final run.** At 1M (`map_1m_final`), the kNN step took 75.59 s, the
  2-D map 47.58 s, HDBSCAN 17.62 s and the 5-D clustering layout **96.31 s, 1.27 times the kNN step**.
  Before the kNN fix the order was the other way: kNN 110.0 s, 5-D layout 104.6 s (`map_1m`). Making the
  kNN step faster made the rule fail. Two changes to the epoch loop were tried and dropped; both gave the
  same bytes. Code compiled per dimension gave 5-D 103.1 s against 123.2 s for the old code, run back to
  back at load 53 to 58. Drawing a sample's negatives before using them gave 99.3 s against 104.2 s. The
  load swung more than either difference, so neither result can be trusted, and neither would bring
  96 s under 76 s. The epochs are memory-bound (random reads of other points' coordinates). The 5-D
  layout runs 200 epochs, like the map. Meeting the rule needs fewer or cheaper epochs for the
  clustering space, which changes its output: a design change, left to the owner. The layout is still
  more than 58 times faster than umap-learn, against a bar of 1.
- **S6** (exact HDBSCAN about 5 times the hdbscan library at 30,000 x 5): re-measured on S6's blobs at
  2,000 to 30,000 points (load 59 to 68, best of 2 or 3 runs, `py_blobs.log`, `hdb_blobs_*.log`):

| Points x 5 | Exact path | Graph path | hdbscan | fast_hdbscan | Exact / hdbscan | Graph / hdbscan |
|---|---|---|---|---|---|---|
| 2,000 | 0.02 s | 0.02 s | 0.039 s | 0.069 s | 0.5 | 0.5 |
| 5,000 | 0.12 s | 0.09 s | 0.066 s | 0.035 s | 1.8 | 1.4 |
| 10,000 | 1.17 s | 0.15 s | 0.228 s | 0.120 s | 5.1 | 0.7 |
| 20,000 | 8.25 s | 0.42 s | 0.381 s | 0.158 s | 22 | 1.1 |
| 30,000 | 9.90 s | 0.78 s | 0.54 s | 0.26 s | 18 | 1.4 |

  scikit-learn's HDBSCAN took 6.9 to 7.0 s at 30,000. The exact path is O(n²) and passes the bar only up
  to about 5,000 points; above that the graph path is faster than the exact path at every size and within
  1.4 times hdbscan (single-threaded, so less slowed by the load). Same clusters on all paths (37). **Fix:
  `HdbscanParams::exact_below` and `PlanLimits::hdbscan_exact_below` default to 5,000 (were 30,000).**

### Not met, and why

- **Spec 5.2 interim rule at 1M**: the 5-D layout (96.3 s) takes 1.27 times the kNN step (75.6 s). See S5
  above. The fix is a design change (fewer epochs, or another schedule, for the clustering space). (Rule
  dropped by ruling R19 in S20.)
- **k-means at 100k: 3.3 to 3.6 times scikit-learn.** That is over 2 times, so it is reported; it is under
  the 4 times fail line. At 1M the ratio is 1.75. The gap is the matrix kernel. NumPy's `sgemm` on
  Accelerate runs on the M1's matrix unit: 975 GFLOP/s at this shape, measured at load 38. The pure-Rust
  `matrixmultiply` calibrates at 334 to 484 GFLOP/s on 8 cores, and our round runs at that rate. Closing
  the gap means another kernel (spec 4.2, S1), which is not a change for S14. S2 measured 3.2 times
  quietly.
- **Python end to end at 1M is a lower bound.** umap-learn did not finish its spectral start in 94
  minutes (above).
- **5M x 256 completed on both machines.** The Mac took 1,791.0 s at 16 probes, on its third attempt, run
  alone. x86 took 2,312.6 s at 8 probes. Both met the memory target.
- **Spec 5.2 interim rule on x86: fails by more** (rule dropped by ruling R19 in S20). At 1M the 5-D layout
  took 144.6 s against 58.7 s for the kNN step (2.46 times). At 5M the layouts took 620 and 1,076 s against 274 + 59 s for the kNN step
  (Neighbors and Refine). See the x86 subsection and the options below.
- **The planner's time estimate is 2 times low at 5M on x86**: 1,199.5 s against 2,312.6 s (below).

### x86 server

Hetzner cx43 (AMD EPYC-Rome, 8 vCPU, 16 GB), 10 Dec 2026, code `6312358`, run by the lead. The full stdout
is `x86-s14.log` and `x86-s1.log` in the main checkout's `.tusker/scratch/CLU-T-0012/`. The box was quiet:
the 1-minute load was 1.3 to 8 throughout, about 6 to 8 during its own Rust runs. The same Python package
versions were used, in a virtualenv. The checksum matched the Mac's (sum -800.109263). With 16 GB, 5M x 768
does not fit, so 5M was generated at 256 directly.

Commands:

```
cargo bench --bench pipeline --no-run      # then B=<the printed executable>
$B check 20000 768
$B map 100000 768 ; $B knn 100000 768 8:1,4:1,2:0 ; $B kmeans 100000 768 1000 6
$B map 1000000 768 ; $B knn 1000000 768 8:1,2:0 ; $B kmeans 1000000 768 1000 6 ; $B reduce 1000000 768 256
$B layout 1000000 768 $S/layout5_1000000.f32 ; $B hdbscan $S/layout5_1000000.f32 auto 10
$B map 5000000 256 2000 5000000
python3 -I benches/parity.py steps 100000 $S
python3 -I benches/parity.py knn 1000000 16,24,32
python3 -I benches/parity.py rest 1000000 $S
python3 -I benches/parity.py blobs $S ; $B hdbscan $S/blobs30k.f32 exact 10 ; $B hdbscan $S/blobs30k.f32 graph 10
cd probe/gemm && cargo build --release && ./target/release/gemm-probe own   # and the other S1 lines (S1 above)
```

Stages of `topic_map`, span in seconds (`pipeline map`):

| Stage | 100k x 768 (load 2.4 to 3.6) | 1M x 768 (load 6.5) | 5M x 256 (load 5.7 to 7.3) |
|---|---|---|---|
| Calibrated kernel | 619 GFLOP/s | 604 GFLOP/s | 643 GFLOP/s |
| kNN: Partition / Neighbors / Refine | 0.53 / 1.52 / 0.45 (2.50) | 5.38 / 42.99 / 11.31 (59.68) | 15.55 / 274.40 / 59.38 (349.33) |
| Map (2-D): fuzzy graph / start / epochs | 0.09 / 0.28 / 4.24 (4.61) | 1.70 / 2.69 / 58.26 (62.65) | 11.35 / 4.41 / 619.71 (635.47) |
| Clustering space (5-D): fuzzy graph / start / epochs | 0.09 / 0.28 / 5.51 (5.88) | 1.76 / 2.80 / 134.07 (138.63) | 11.25 / 4.65 / 1075.57 (1091.47) |
| HDBSCAN: Partition / Neighbors / Refine / SpanningTree / Condense | 0.04 / 0.45 / 0.21 / 0.31 / 0.20 (1.21) | 0.42 / 9.10 / 3.49 / 5.69 / 1.08 (19.78) | 4.13 / 158.61 / 25.28 / 41.17 / 5.21 (234.40) |
| Describe | 0.03 | 0.35 | 1.93 |
| **topic_map** | **14.23** | **281.09** | **2,312.60** |
| Clusters, noise | 1,661, 488 | 1,959, 103 | 1,990, 1,024 |
| Peak heap = input + working | 0.410 = 0.307 + 0.103 GB | 3.696 = 3.072 + 0.624 GB | 8.280 = 5.120 + 3.160 GB |
| Working bytes per row (scratch included) | 1,026 | 624 | 632 |
| Spec 5.3 target 700 x n + 0.5 GB | 0.570 GB: **met** | 1.200 GB: **met** | 4.000 GB: **met** |
| Planner estimate | 24.8 s | 275.9 s | 1,199.5 s |

The working bytes per row are the same as on the Mac (624 at 1M), and 632 at 5M. The 600 per row of rule 2
holds to 5M, with about 30 MB of fixed scratch.

Other x86 runs:
- `knn`:
  - 100k: 2.40 s at recall 0.9902 (8 probes, refine 1); 1.87 s at 0.9877 (4:1); 1.18 s at 0.9563 (2:0).
  - 1M: 59.64 s at 0.9994 (8:1); 22.26 s at 0.9918 (2:0).
- `kmeans`, k 1,000:
  - 100k: 1 round 0.713 s, 6 rounds 2.464 s, so 0.350 s a round.
  - 1M: 1 round 6.648 s, 6 rounds 22.947 s, so 3.26 s a round.
- `reduce` 1M x 768 to 256: 0.39 and 0.36 s (7.9 and 8.5 GB/s).
- `layout 1000000 768`: kNN 58.67 s, map 61.69 s, 5-D 144.60 s.
- `hdbscan` on that 1M 5-D layout: 19.76 and 19.69 s (1,957 clusters, 94 noise).
- S6's blobs at 30,000 x 5: exact path 3.75 and 3.62 s; graph path 0.50 and 0.52 s; 37 clusters both.

Python on x86:
- 100k `steps` (load 1.3 to 7):
  - Numba JIT warm-up 162.9 s, not counted.
  - pynndescent seeded 60.01 s at recall 0.9859. This first seeded call seems to include compilation the
    warm-up missed; unseeded took 2.41 s at 0.9862.
  - umap-learn: 5-D seeded 121.38 s, 2-D seeded 110.83 s; 5-D unseeded 77.28 s, 2-D unseeded 73.81 s.
  - hdbscan 3.77 s (1,646 clusters, 434 noise); fast_hdbscan 1.73 s (1,621 clusters, 479 noise).
  - Ward 0.72 s; representatives 0.12 s.
  - KMeans: 1 round 0.74 s, 6 rounds 2.19 s, so 0.29 s a round.
  - End to end: seeded 294.79 s, unseeded 156.07 s.
  - The script's peak RSS read 0.01 GB because Linux reports `ru_maxrss` in KiB. That means 5 to 15 GB;
    the script is fixed for later runs.
- 1M:
  - pynndescent: 16 neighbours 23.32 s (recall 0.8837); 24 neighbours 33.98 s (0.9674); 32 neighbours
    45.87 s (0.9909).
  - `rest` on our 1M 5-D layout: hdbscan 47.35 s (1,957 clusters, 70 noise); fast_hdbscan 31.19 s;
    Ward 1.11 s; representatives 0.62 s; KMeans 1 round 6.16 s, 6 rounds 20.69 s (2.91 s a round).
  - UMAP at 1M was not run on x86: on the Mac it had not finished its spectral start after 94 minutes.
- Blobs at 30,000 x 5: scikit-learn HDBSCAN 5.22 and 5.14 s; hdbscan 1.64 then 0.56 s; fast_hdbscan
  0.19 and 0.20 s.

Parity on x86 (ours ÷ reference; both sides on a quiet machine, so these ratios are cleaner than the Mac's):

| Step | 100k | 1M | Bar |
|---|---|---|---|
| kNN graph at equal recall | 4:1 1.87 s at 0.9877 against unseeded pynndescent 2.41 s at 0.9862: **0.78**. Defaults 2.40 s at 0.9902: 1.00 | 2:0 22.26 s at 0.9918 against 32 neighbours 45.87 s at 0.9909: **0.49** | **met** |
| Map layout (2-D) | 4.61 s against umap-learn seeded 110.83 s: **0.042** (unseeded 0.062) | (umap-learn not run) | **met** |
| Clustering layout (5-D) | 5.88 s against 121.38 s: **0.048** (unseeded 0.076) | (umap-learn not run) | **met** |
| HDBSCAN | 1.21 s on our layout against hdbscan 3.77 s on umap-learn's: 0.32 (fast_hdbscan 1.73 s) | 19.7 s against 47.35 s on the same layout: **0.42** (fast_hdbscan 31.19 s: 0.63) | **met** |
| Ward and representatives | 0.03 s against 0.84 s | 0.35 s against 1.73 s | |
| k-means round, k 1,000 | 0.350 s against 0.29 s: **1.21** | 3.26 s against 2.91 s: **1.12** (6 rounds: 22.9 s against 20.7 s) | 2 to 4 times: **met** (under 2) |
| End to end | 14.23 s against 294.79 s seeded: **0.048** (unseeded 156.07 s: 0.091) | 281.09 s; Python without UMAP is already 72 s, and its UMAP did not finish in 94 minutes on the Mac | **met** at 100k |
| Exact HDBSCAN at 30,000 x 5 (S6) | exact 3.62 s against hdbscan 0.56 s: 6.5; graph path 0.50 s: **0.9** | | the graph path, the default above 5,000 since S14: **met** |

**k-means on x86.** scikit-learn there runs on OpenBLAS, which has no matrix unit to use. Ours is 1.12
times scikit-learn at 1M (22.9 s against 20.7 s for 6 rounds) and 1.21 times at 100k. The Mac's 3.3 to 3.6
is Accelerate's matrix unit, not a weakness of the round itself.

**Spec 5.2 interim rule on x86: fails by more than on the Mac.** At 1M the 5-D layout takes 144.6 s
alone (138.6 s inside `topic_map`). The kNN step takes 58.7 s (59.7 s inside `topic_map`): 2.46 times.
The 2-D map, 62 s, is also just over the step. At 5M the 2-D layout takes 620 s and the 5-D layout
1,076 s, against 274 + 59 = 333 s for Neighbors and Refine (349 s with Partition). HDBSCAN, 234 s at 5M
and 19.8 s at 1M, is under the step. On x86 the kNN step is faster than on the M1, because the kernel
calibrates at 604 to 643 GFLOP/s against 334 to 484. The layout epochs are slower, because they are
random reads of other points' coordinates, which are limited by memory latency. Per node and epoch (8
cores):

| | M1 Pro (loaded) | x86 (quiet) |
|---|---|---|
| 1M, 2-D | 1.8e-6 | 2.3e-6 |
| 1M, 5-D | 3.8e-6 | 5.4e-6 |
| 5M, 2-D | — | 5.0e-6 |
| 5M, 5-D | — | 8.6e-6 |

**Planner estimate on x86.** It was close at 1M (275.9 s against 281.1 s) and 2 times low at 5M (1,199.5 s
against 2,312.6 s). The M1 constants are not what is wrong: at 1M they carried over. What is wrong is
that two terms grow faster than linearly with the number of rows.
- Layout epochs: the model gives 875 s at 5M against 1,696 s measured. The cost per node and epoch grows
  from 1M to 5M (2.3e-6 to 5.0e-6 for 2-D on x86) as the coordinate arrays and the graph fall out of the
  caches.
- kNN joins at 256 dimensions: the model gives about 185 s against 349 s. Neighbors reached about a third
  of the calibrated rate at 5M x 256, against about 0.6 at 1M x 768, because shorter rows give the kernel
  less work for each row gathered.
- Graph HDBSCAN: 125 s modelled against 234 s.

A fix would need an epoch cost that rises with the fitted rows once the arrays leave the cache, or a
memory-latency probe beside `calibrate`, and a kernel efficiency that depends on the dimension. That needs
a second large point measured on the M1, so the constants are not retuned here. No one-line change is
clearly right. Until then the estimate is reliable to 1M and low by about 2 times at 5M.

### Options for the spec 5.2 interim rule (for the owner; none implemented)

**Superseded (S20, ruling R19):** the interim rule is dropped and replaced by measured times per preset (S20
section below). Options 1 and 2 are now in the crate: `Draft` (the default) runs 80 layout epochs above
10,000 rows, and `TopicMapParams::skip_map` (opt-in) skips the 2-D map.

The rule fails because the kNN step became fast (the S14 fix) while the layouts stay memory-bound. The
spec 5.4 bars hold by a wide margin: the layouts take under 0.05 of seeded umap-learn's time, and under
0.08 of unseeded. Options, with
measured costs where they exist:

1. **Fewer epochs for the clustering space.** Epoch time is linear in the epoch count. At 1M on x86, 200
   epochs of the 5-D layout take 134 s, so about 80 epochs would bring it under the 58.7 s kNN step. On
   the M1 about 155 would (93.9 s for 200, against 75.6 s). Not measured: how many clusters change, which
   needs the E-series quality checks. umap-learn's own default is 200 for large inputs.
2. **Skip the 2-D map when only clusters are needed** (an option on `topic_map`). It saves 62.7 s at 1M
   and 635 s at 5M on x86, 47.6 s at 1M on the Mac. It shortens the run, but it does not change the 5-D
   layout's ratio to the kNN step.
3. **Share neighbour work.** HDBSCAN builds its own kNN graph on the 5-D layout: Partition, Neighbors and
   Refine take 13.0 s at 1M and 188 s at 5M on x86. Using the input-space graph instead would save that,
   but it changes the method, because it gives neighbours in a different space.
4. **Fit on a sample and place the rest** (planner rule 6, `fit_cap`). Layout time scales with the fitted
   rows. At 5M a 1M fit would cut the layouts from 1,727 s to about the 1M figures (62.7 and 138.6 s on
   x86), plus placement. The default `fit_cap` is already 1M; the 5M run here fitted all rows on purpose.
5. **Make the epochs cheaper without changing results.** Two such changes were tried on the Mac under
   load and did not show a reliable gain (S5 re-check above). A quiet x86 run could settle the
   per-dimension compiled loop. Reordering nodes for locality could also help; that has not been measured.
6. **Restate the rule** against umap-learn's layout time (met by 13 to 58 times) or as a share of end-to-end
   time, instead of against the kNN step, which this story made faster.

## S17: Accelerate decision (spec 4.2)

**Outcome: not triggered. Apple Accelerate stays out of v1.**

Spec 4.2 names one condition that would reopen the decision: a full build at 1M by 768 on Apple silicon falls in
a slower order-of-magnitude class than the owner accepts, *and* the kernel is where the time goes. S14's numbers
show neither part holds.

- **The class is right.** The 1M by 768 `topic_map` took 237.5 s on the M1 Pro and 281.1 s on the x86 cx43.
  The Python pipeline on the same data took more than 5,720 s on the M1 Pro. Its seeded umap-learn was stopped
  after 94 minutes, so that figure is a lower bound. Ours is under 0.042 of it.
- **The kernel is not where the time goes.** On the M1 Pro at 1M, the kernel-bound stages (the kNN step's
  Partition and Neighbors) take 54.0 s of 237.5 s, about 23%. The rest is memory-bound: refinement, the fuzzy
  graphs, the layout epochs and HDBSCAN. Accelerate on the M1's matrix unit reached 975 GFLOP/s on the k-means
  shape, against 334 to 484 for `matrixmultiply`. Even if every kernel stage ran 3 times faster, the 1M build
  would drop from about 238 s to about 200 s. That is the same class.
- **The one step that is over 2 times is k-means.** It runs 3.3 to 3.6 times scikit-learn at 100k and 1.75 times
  at 1M on the M1 Pro, against the Accelerate BLAS. That is inside the owner's 2 to 4 times range (ruling R6) and
  is reported, not failed. On x86, with no matrix unit on either side, it is 1.12 times at 1M and 1.21 times at
  100k. So the gap is Accelerate's hardware, not the k-means round.

**What would reopen it:** the layout fix (spec 5.2's interim rule) makes the memory-bound stages several times
faster, so the kernel becomes most of the 1M time. Or a k-means-heavy workload, such as large `fit_cap` training
of cells, becomes the owner's main use. The seam is still `linalg::dots`.

## S19: kNN by NN-Descent (x86 server, 10 Dec 2026)

The partitioned kNN step now runs a 2-probe cell search for lists of `pool` neighbours (default 64), then
NN-Descent's local joins on the block kernel until a round changes under 0.1% of the entries
(`docs/ALGORITHMS.md`, part 4). Real-data numbers against pynndescent are in `docs/BENCHMARKS.md`, section S19.
Here: S14's synthetic row rerun at the new defaults, memory, and the planner's constants. Hetzner cx43 (the S18
box), every job alone, rustc 1.100.0, release.

### 1,000,000 x 768 (S14's synthetic topics, cosine)

`cargo bench --bench pipeline -- knn 1000000 768 2:10,2:0` (probes : refine rounds, pool 64); recall at 15 on
2,000 sampled rows against brute force.

| Run | Time | Working heap GB | Recall at 15 | Load |
|---|---|---|---|---|
| S14, defaults then (8 probes, 1 refinement pass) | 59.64 s | | 0.9994 | 6.6 |
| S19 defaults (2 probes, descent, pool 64) | 70.21 s | 1.058 | 0.9991 | 7.5 |
| S19, cell search only (2 probes, `refine` 0) | 22.30 s | 0.335 | 0.9918 | 8.1 |

On these well-separated synthetic topics the new defaults are **18% slower than S14's at about the same recall**
(70.2 s at 0.9991 against 59.6 s at 0.9994): the 2-probe search alone already reaches 0.992, so the descent's
rounds buy little here. They are tuned for real embeddings, where S14's 8 probes and one pass gave 0.927 on
DBpedia (`docs/BENCHMARKS.md`).

**The stopping share (NN-Descent's δ) does not fix this without a cost on real data.** The descent stops when a
round changes fewer than δ of all list entries; the default is pynndescent's 0.001. Here the three rounds change
0.79%, 0.18% and 0.02% of the entries (joins 18.5, 16.4 and 2.9 s). Measured with δ raised:

| δ | Synthetic 1M x 768 | DBpedia 1M x 1,536 |
|---|---|---|
| 0.001 (default) | 70.1 s, 0.9991 (3 rounds) | 184.6 to 192.8 s, 0.9843 |
| 0.003 | | 179.6 s, 0.9824 (6 rounds) |
| 0.01 | 47.2 s, 0.9971 (1 round) | 170.2 s, 0.9798 (5 rounds) |

On DBpedia the late rounds are cheap (4.5 to 7.7 s) and carry recall, so δ stays at 0.001.

### Memory (spec 5.3)

The step's working heap at 1M by 1,536 (DBpedia, counting allocator, input excluded) is 18.6 to 20.2 bytes per
row and pool entry between pools 40 and 80: 0.809 GB at 40, 0.912 at 48, 1.079 at 56, **1.190 at 64**, 1.444 at
72, 1.572 at 80 (the step alone, `public graph`, before `51885b1` took 12 MB more off). Spec 5.3's target at 1M
is 1.2 GB (700 bytes per row + 0.5 GB), so 64 is the largest pool that meets it, and the default; the whole
`topic_map` run's working peak at 64 is 1.194 GB (below). Before the memory work in S19 the same step took
1.284 GB at pool 48 and 1.605 GB at 64: it kept a copy of the forward entries, joined each round's candidate
lists into one array (holding them twice while copying) and grew its buffers by doubling.

Planner rule 2 now counts, per fitted row of a partitioned fit, the larger of `bytes_per_row` (600, S14) and
`pool_bytes` (21) times the pool: 1,344 bytes per row at the default against 1,190 measured. 21 is the smallest
whole figure above every measured pool, since the curve is not smooth (64 to 72 adds 254 MB, 72 to 80 128 MB).
`topic_map` passes its `KnnParams::pool` to the planner, so a caller who raises the pool is planned with its
memory, and rule 2's note names the pool.

### Planner time constant (rule 8)

`refine_value_core_seconds` is now core-seconds of the descent per row, value and squared pool entry: the kNN
step less its cell search (`refine` 0), times 8 cores, over rows x dimension x pool squared.

| Set, pool | Descent s | Constant |
|---|---|---|
| DBpedia 1M x 1,536, 48 | 141.9 - 38.1 = 103.8 | 2.35e-10 |
| DBpedia 1M x 1,536, 64 | 188 - 38.1 = 150 | 1.91e-10 |
| DBpedia 1M x 1,536, 80 | 246.1 - 38.1 = 208 | 1.69e-10 |
| arXiv 200k x 768, 48 | 15.0 - 2.8 = 12.2 | 2.76e-10 |
| arXiv 200k x 768, 64 | 19.7 - 2.8 = 16.9 | 2.14e-10 |

The default 2.1e-10 fits pool 64; smaller pools are estimated short (pool 48: 11% at 1M, 24% at 200k), larger
ones long. The plan for
DBpedia and the `topic_map` run it estimates:

```
rule 1: 1000000 fitted rows, above 30000: partitioned kNN with 2 probes
rule 2: peak 1.7 GB within 14.4 GB available (16.4 GB RAM less 2.0 GB reserve); 1344 bytes per fitted row (the kNN step's: 21 per entry of its pool of 64, measured in S19)
rule 3: full dimension 1536: no reduction (it fits)
rule 7: 1000000 fitted rows, above 5000: graph HDBSCAN
rule 8: estimated 416.2 s at 639 GFLOP/s (time constants measured in S14 on an M1 Pro)
```

`public map dbpedia.f32` at `51885b1`: **374.8 s** (368.2 s in a run at `8b4241f`; S18: 349.7 and 376.2 s), so the
estimate is 11% long. kNN step 183.4 s (Partition 10.5, Neighbors 29.6, Refine 143.3), 2-D map 47.9 s, 5-D
layout 118.8 s, HDBSCAN 9.9 s. **Working peak 1.194 GB, 1,194 bytes per row, scratch included: inside the 1.2 GB
target** (the run at `8b4241f` was 1.206 GB; `51885b1` frees each row's probe-cell list before the descent).
997 clusters and 45.6% noise, against S18's 1,015 to 1,018 and 44.2%, from the different kNN graph.

### HDBSCAN graph path

HDBSCAN's graph path builds its own kNN graph of the 5-D layout (k 20 at `min_samples` 10). With the new
`KnnParams` defaults it would run the descent at pool 64, so `src/hdbscan/graph.rs` now pins its own settings:
2 probes and the descent on lists of k. S18's saved DBpedia 5-D layout, `min_cluster_size` 100, `min_samples` 10
(`cargo bench --bench pipeline -- hdbscan /work/runs/dbp_full_s1/layout5.f32 graph 100 10`), two runs each:

| kNN of the points | Seconds | Heap GB | Clusters | Noise |
|---|---|---|---|---|
| S18: 8 probes, 1 refinement pass (`public graph --layout5`) | 18.73, 18.38 | 0.429 | 1,015 | 418,527 |
| S19 kNN defaults (2 probes, pool 64) | 29.85, 29.26 | 1.109 | 1,014 | 418,387 |
| **S19 as committed: 2 probes, descent on lists of 20** | **9.80, 9.59** | 0.420 | 1,014 | 418,410 |
| 2 probes, no descent | 6.88, 6.64 | 0.420 | 1,014 | 418,429 |

Without the descent `graph_path_bar` (the graph path against exact HDBSCAN on the fixtures) fails, so the
committed setting is the cheapest that passes. The graph path is now about half S18's time.

## S20: presets (x86 server, 11 Dec 2026)

Ruling R19 replaces spec 5.2's interim rule (no layout or HDBSCAN stage longer than the kNN step) with measured
times per preset. Whole `topic_map` on the S18 public sets, on a cx43 about 1.5 times slower than the S19 box
(`calibrate()` 305 to 364 GFLOP/s here against 602 to 639 there); details, recall and agreement in
`docs/BENCHMARKS.md`, S20.

Layouts: both layouts' epochs together (the 2-D map runs 80 epochs in `Draft` and 200 otherwise; the clustering
space runs 200 in every preset, ruling R19a). Working heap: above the input. Plan: the planner's time estimate
(rule 8). "Before" is `main` at `4dc19c8` (S19 defaults), run on the same box.

| Set | Preset | `topic_map` (s) | kNN (s) | Layouts (s) | Plan (s) | Clusters | Noise | Working heap (GB) |
|---|---|---|---|---|---|---|---|---|
| DBpedia 1M x 1,536 | Before | 597.2 | 273.7 | 282.0 | 451.1 | 997 | 45.6% | 1.194 |
| | **Draft** | **288.0** | 41.4 | 207.0 | 188.8 | 1,049 | 43.9% | 0.930 |
| | **Standard** | **393.6** | 67.1 | 284.3 | 245.6 | 1,008 | 45.2% | 1.190 |
| | **Thorough** | **496.0** | 185.6 | 269.2 | 380.2 | 1,018 | 48.4% | 3.188 |
| arXiv 200k x 768 | Before | 67.1 | 29.1 | 33.2 | 61.4 | 321 | 57.5% | 0.315 |
| | **Draft** | **41.8** (35.0, 34.3 at seeds 2, 3) | 8.8 | 28.3 | 29.2 | 324 | 53.9% | 0.207 |
| | **Standard** | **46.6** | 11.6 | 30.8 | 47.7 | 305 | 56.1% | 0.207 |
| | **Thorough** | **61.7** | 24.5 | 32.6 | 56.5 | 303 | 57.0% | 0.618 |

- `Draft` is 2.1 times faster than before on DBpedia and 1.6 to 2.0 times on arXiv; `Standard` 1.5 and 1.4 times.
  The layouts are now most of every run: 72% of `Draft` on DBpedia.
- The planner underestimates the whole run by 23 to 38% on DBpedia and by up to 30% on arXiv (`Draft`); its
  estimates are not used to choose anything but the fallback, and were not refitted on this box.
- `Thorough`'s heap is over spec 5.3 at 1M, as ruling R17 allows; the planner counts it (3,224 bytes per row).
