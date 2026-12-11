# rzn_cluster v1 rewrite spec (final, after round 2)

Date: 10 Dec 2026. Round 1 was written from `docs/FABLE-BRIEF.md`, the code and the other docs, without reading
`docs/SPEC-v1.md`. Round 2 read `docs/SPEC-v1.md`, the coordinator's findings and the owner's rulings and questions;
section 10 lists what changed and what was refuted.

How to read the numbers:

- **measured** = run for this spec on 10 Dec 2026 on an Apple M1 Pro (8 cores: 6 performance, 2 efficiency; 32 GB), using
  `probe/gemm`. The brief names a 10-core laptop; no 10-core or x86 measurement exists yet.
- **computed** = exact arithmetic from sizes. Not a timing.
- **derived** = a computed operation count divided by a measured rate. A lower bound on a step, not a measurement of it.
- **published** = from the named paper or library documentation. Web sources were read on 10 Dec 2026 and are listed in
  section 11.

File and line references are to this repository at commit `41fd4d6`. References into dependency source are to the
versions in `Cargo.lock`, under `~/.cargo/registry/src/*/`.

## 0. Summary of decisions

| Topic | Decision |
|---|---|
| Shape | One crate, rewritten from scratch. Input is a borrowed row-major `&[f32]`. No `ndarray`, no `Vec<Vec<f64>>`. |
| Dependencies | Three: `matrixmultiply` (single-threaded kernel), `rayon`, `tracing`. About a dozen crates in total, against 153 today. No system libraries, no `build.rs`, no feature flags. |
| Matrix multiply | The kernel is always called single-threaded on one block; all parallelism is the crate's own Rayon loop over blocks. `matrixmultiply` is first choice, `gemm` is the fallback, decided by one measurement in story S1. |
| Apple Accelerate | Not in v1. The gain is inside the owner's "2 to 4 times" tolerance and Accelerate does not fit the block-parallel design. One function is the seam if this is revisited. |
| Input guards | Bad rows are excluded and reported, never fatal: non-finite, zero norm, constant. Exact duplicates are collapsed onto one row with a weight. Near duplicates are collapsed the same way once an eval sets the threshold. Only a buffer whose length is not a multiple of `dim` is an error. |
| Scale | Full precision when it fits. Otherwise reduce the dimension first (Matryoshka truncation if the model supports it, else PCA) in one sequential pass, so a memory-mapped input works. Fit on a sample and place the rest only when that is still not enough. No quantisation in v1. |
| Planner | A pure function from (n, d, RAM, cores, kernel rate, time budget) to a plan with reasons. Memory rules are arithmetic; quality thresholds come from evals E1 to E5, which this spec defines. |
| kNN graph | Exact for small n. For large n: partition with k-means, then exact search inside nearby cells. Replaces `hnsw_rs`. A caller may also supply its own graph. |
| Layout | UMAP written in the crate: PCA start, per-point updates applied once per epoch so the result does not depend on thread count. Replaces `annembed`. |
| Clustering | HDBSCAN written in the crate, run on a low-dimensional layout. Exact for small n; over a kNN graph for large n. Replaces `petal-clustering`. K-means kept and rewritten. GMM dropped. |
| Tree | Ward agglomeration of cluster centroids, cut at the requested counts, so levels are nested by construction. |
| Describe | Representatives by closeness to the centroid with a diversity penalty, plus optional random members. Keywords by class TF-IDF over term ids. |
| Segments | TextTiling depth scores over passage embeddings. |
| Placing new items | `place`: neighbours among the fitted rows, weighted start, a few epochs with fitted rows fixed; cluster by neighbour vote with a noise rule; category from the tree. A placement is a pure function of (model, vector, seed), so daily batches can arrive in any order. Drift measures say when to rebuild. |
| Stability | Adjusted Rand index plus per-cluster best Jaccard match. |
| Control | Every long function takes one `Control`: seed, cancel flag, progress callback. Same seed gives the same bytes at any thread count on one machine. |

## 1. What is wrong with the current crate

### 1.1 It can kill or hang the host process

| Problem | Where |
|---|---|
| `max_connections` is passed to HNSW unchecked. Above 256, `hnsw_rs` prints a line and calls `std::process::exit(1)`. | `src/dimensionality_reduction.rs:218-221`, `:471-477`; `hnsw_rs-0.3.3/src/hnsw.rs:779-782` |
| `annembed` exits the process when a point ends up with no neighbour, and in two other places. Noisy data with duplicates can reach the first. | `annembed-0.1.3/src/embedder.rs:1052`, `:392`, `:512` |
| `hnsw_rs` panics on a NaN distance. | `hnsw_rs-0.3.3/src/hnsw.rs:293` |
| HDBSCAN with `boruvka(false)` on one row hits `assert!(nrows >= 2)`. Parameter validation allows it. | `src/clustering.rs:143`, `:287-320`; `petal-clustering-0.8.0/src/hdbscan.rs:109-112` |
| `petal-clustering` uses `expect` throughout its ordinary path, for example on the ball-tree build, each neighbour query and the sort of the spanning tree. | `petal-clustering-0.8.0/src/hdbscan.rs:59`, `:74`, `:87` |
| For n = 2 the layer count is `ln(2)` truncated to 0, and 0 layers are passed to HNSW. Validation accepts n = 2. No test runs it. | `src/dimensionality_reduction.rs:358`, `:466-469` |
| `k_neighbors`, `ef_construction`, `nb_layers`, `beta`, `grad_step` are not validated at all. | `src/dimensionality_reduction.rs:327-366` |

### 1.2 It is not deterministic

| Problem | Where |
|---|---|
| The layout seed only seeds row sampling. | `src/dimensionality_reduction.rs:368-381` |
| HNSW draws its levels from the operating system's random source. | `hnsw_rs-0.3.3/src/hnsw.rs:328`, `:343` |
| `annembed` uses `thread_rng()` for its start position, edge sampling and negative sampling. | `annembed-0.1.3/src/embedder.rs:189`, `:362`, `:888`, `:941` |
| Insertion into HNSW is parallel, so the graph depends on thread timing. | `src/dimensionality_reduction.rs:484` |
| Results are `HashMap`s, so the order of clusters differs between runs. | `src/clustering.rs:271-278`, `:282-285` |
| `seed: None` silently means 42. | `src/clustering.rs:565`, `:675` |

### 1.3 Wrong or dead behaviour

| Problem | Where |
|---|---|
| HDBSCAN `epsilon` is documented, validated and passed on, but `petal-clustering` never reads the field. It has no effect. | `src/clustering.rs:90`, `:307`, `:390`, `:503`; `petal-clustering-0.8.0/src/hdbscan.rs:20`, `:54-93` |
| HDBSCAN `alpha` is only read on the non-Boruvka path, and Boruvka is the default. So it has no effect by default. | `src/clustering.rs:104`; `petal-clustering-0.8.0/src/hdbscan.rs:82`, `:140-142` |
| Cosine "distance" (1 minus cosine) is handed to a ball tree. It does not satisfy the triangle inequality, which ball-tree pruning assumes, so neighbours can be wrong. | `src/metrics.rs:10-52`; `petal-clustering-0.8.0/src/hdbscan.rs:59` |
| The layout always uses Euclidean distance, while the docs recommend cosine for embeddings. | `src/dimensionality_reduction.rs:471-477`; `docs/TOPIC_MINING.md:22` |
| `sample_size` returns coordinates for the sample only. There is no way to place the other rows. | `src/dimensionality_reduction.rs:440-443`, `:520-523` |
| K-means runs 10 full restarts, because `linfa`'s default `n_runs` is 10 and the wrapper never sets it. | `src/clustering.rs:730-733`; `linfa-clustering-0.7.1/src/k_means/hyperparams.rs:71` |
| GMM fits full covariance: a d by d matrix and a Cholesky factorisation per cluster. At d = 768 that is 590,000 numbers per cluster, more than most clusters have points. | `src/clustering.rs:620-630`; `linfa-clustering-0.7.1/src/gaussian_mixture/algorithm.rs:257-265` |
| One zero vector fails a whole cosine run. | `src/validation.rs:78-96`; `src/clustering.rs:478-480` |
| `vec_to_array2` accepts empty input; every other function rejects it. | `src/utils.rs:84-87` against `src/validation.rs:25-27` |

### 1.4 The data model cannot reach the stated scale

| Problem | Where |
|---|---|
| The API takes `&[Vec<f64>]`: one heap allocation per row and twice the bytes of the engine's `f32`. | `src/clustering.rs:429`, `:555`, `:665`; `src/dimensionality_reduction.rs:394` |
| Each clustering call copies the data twice more (to an array, then `to_owned`). At 5M by 768 in `f64` one copy is 30.7 GB (computed). | `src/utils.rs:103-111`; `src/clustering.rs:482`, `:617`, `:727` |
| The array entry point for layout copies every row into its own `Vec`. | `src/dimensionality_reduction.rs:454` |
| HNSW is fed `f64` and returns `f32` distances, so the extra width buys nothing. | `annembed-0.1.3/src/fromhnsw/kgraph.rs:401` |
| The non-Boruvka HDBSCAN path is a dense O(n squared) loop over the raw vectors. | `petal-clustering-0.8.0/src/hdbscan.rs:95-177` |
| Results store membership three times and the layout as `Vec<Vec<f64>>`. | `src/clustering.rs:271-278`; `src/dimensionality_reduction.rs:68-73` |

### 1.5 Build and dependencies

| Problem | Where |
|---|---|
| 153 crates in the normal dependency tree, 7 of them procedural macros (`cargo tree -e normal`). `annembed` alone brings a command-line parser, CSV, BSON, a logger and a histogram library for its own binary. | `Cargo.toml:33-48`; `annembed-0.1.3/Cargo.toml` |
| Every kept dependency is behind: `annembed` pinned `=0.1.3` (now 0.1.6), `petal-clustering` 0.8 (0.14.0), `petal-neighbors` 0.10 (0.19.0), `linfa` 0.7 (0.9.0), `ndarray` 0.15 (0.17.2), `rand` 0.8 (0.10.5), `rand_xoshiro` 0.6 (0.8.2), `thiserror` 1 (2.0.21). Two `rand` major versions are already in the lock file. | `Cargo.toml:33-48`; `cargo search`, 10 Dec 2026 |
| A LAPACK library is required (`annembed` uses `ndarray-linalg`), but default features choose none. CI only ever builds with a BLAS feature, so the default build is untested, and on Linux nothing provides the symbols. | `Cargo.toml:42`, `:60-66`; `.github/workflows/ci.yml:15`, `:18` |
| `build.rs` uses `cfg!(target_os)`, which in a build script describes the host, not the target. Cross-compiling links the wrong thing. It also links Accelerate whether or not the feature is on. | `build.rs:4-6` |
| A linker flag for macOS lives in `.cargo/config.toml`, which Cargo does not apply to crates that depend on this one. | `.cargo/config.toml:3-7` |
| `ndarray-linalg` is a direct dependency that the source never uses; it exists to forward features. | `Cargo.toml:42`; no use in `src/` |
| `rust-version = "1.70"` is not checked anywhere. The repository URL does not match the git remote (`srv1n/rzn_cluster`). | `Cargo.toml:5`, `:14-15` |

### 1.6 Missing against the brief

| Brief item | State today |
|---|---|
| kNN graph as a reusable value | Built inside the layout call and thrown away (`src/dimensionality_reduction.rs:486`). |
| Topic tree, categories, representatives, keywords, segments, stability | None exist. `docs/TOPIC_MINING.md:40-46` says labelling is out of scope. |
| Progress, cancel | None. No function takes a callback or a flag. |
| `tracing` | None. Dependencies log through `log` and `println!` (`annembed-0.1.3/src/fromhnsw/kgraph.rs:331-336`; `hnsw_rs-0.3.3/src/hnsw.rs:780`). |
| Proof of correctness | 13 integration tests, all for error paths and grouping (`tests/validation_tests.rs:13-278`). No test checks a clustering or a layout against anything. The layout doc examples are `no_run` (`src/dimensionality_reduction.rs:10`, `:27`). |
| Speed proof | `examples/performance_test.rs` uses points on a straight line (`:5-15`), at most 10,000 by 200 (`:22`), and samples the layout down to 1,000 rows (`:49`). `PERFORMANCE.md` has no numbers. |

### 1.7 API and docs

- Three error enums with the same variants and hand-written conversions between them (`src/clustering.rs:18-73`,
  `src/dimensionality_reduction.rs:279-325`, `src/utils.rs:4-22`); failures from dependencies become strings
  (`src/clustering.rs:46-47`).
- Three entry points per algorithm (positional, params, array) and four builder types, about 250 lines of boilerplate
  (`src/clustering.rs:115-267`, `src/dimensionality_reduction.rs:181-275`).
- Every public item is exported twice, from its module and from the root (`src/lib.rs:63-84`).
- `src/utils.rs` is 943 lines, most of it doc comments, for helpers the pipeline does not need (Manhattan, Minkowski,
  z-scores: `:544`, `:676`, `:805`).
- Nine Markdown files at the root repeat each other. `API.md` copies signatures by hand. `OPEN_SOURCE_REVIEW.md` is an
  internal review.

## 2. Parts, algorithms and papers

### 2.1 Layout of the crate

One crate; each file under 1,000 lines.

| File | Holds |
|---|---|
| `data.rs` | `Vectors` (borrowed n by d `f32`), `Metric`, row norms, input checks. |
| `control.rs` | `Control`, `Progress`, `Stage`. |
| `error.rs` | One `Error` enum. |
| `rng.rs` | SplitMix64 and xoshiro256++; a stream per (seed, stage, index). |
| `linalg.rs` | The only `unsafe` in the crate: the checked wrapper around the matrix-multiply kernel. Block distance and top-k helpers. |
| `kmeans.rs` | K-means. |
| `knn.rs` | `KnnGraph`; exact and partitioned builds. |
| `layout.rs` | UMAP. |
| `hdbscan/` | `mst.rs` (spanning tree, two paths), `tree.rs` (condense, stability, selection). |
| `tree.rs` | Ward agglomeration into a `TopicTree`. |
| `describe.rs` | Representatives and keywords. |
| `segment.rs` | Topic segments. |
| `compare.rs` | Stability of two runs. |
| `guard.rs` | Input guards and the `InputReport`. |
| `reduce.rs` | Truncation and PCA into an owned working copy. |
| `place.rs` | `MapModel`, `place`, drift measures. |
| `plan.rs` | The planner. |
| `topic_map.rs` | The one-call pipeline. |

### 2.2 Matrix-multiply kernel (`linalg.rs`)

Everything heavy in high dimensions is "dot products of a block of rows against a block of rows": k-means assignment,
exact kNN, kNN inside cells, PCA start, centroids. One function does it:

`dots(a: block of rows, b: block of rows, out)`, then distances from dots and stored norms.

**Design:** the kernel is called single-threaded on one block of at most 1,024 rows; the crate's own Rayon loop runs
blocks in parallel.

Why, measured on the M1 Pro with `probe/gemm` (100k by 768 against 1,000, `f32`):

| Threads | Hand loop | `matrixmultiply` 0.3.11 | `gemm` 0.18.2 | numpy on Accelerate |
|---|---|---|---|---|
| 1 | 24 GFLOP/s | 85 | 94 | not run |
| 4 | 83 | 166 | 297 | not run |
| 8 (default) | 151 | 273 | 537 | 1,683 to 2,132 |

- The 8-thread row reproduces the brief's table. The 1-thread row is new: per thread, `gemm` and `matrixmultiply` are
  within 10%. The gap at 8 threads is `matrixmultiply` capping its own pool at 4 threads
  (`matrixmultiply-0.3.11/src/threading.rs:57`), not a slower kernel. The 4-thread row was noisy (one 6-thread `gemm`
  run gave 257, below the 4-thread figure), so read it as rough.
- The hand loop is 3.5 to 3.9 times slower per thread. That is at the edge of the owner's tolerance, and the ruling
  already says a pure-Rust multiply crate is the default, so the hand loop stays as the test oracle only.
- Block-level parallelism gives one threading model for the crate, results that do not depend on thread count, and a
  cancel and progress check between blocks. A kernel that threads itself gives none of these.

**Simpler alternative it beat:** one big multi-threaded call per step (what the probe does). Simpler to write, but ties
the result bits to the thread count, cannot be cancelled mid-call, and makes the 4-thread cap matter.

**Not yet measured:** the rate of 8 single-threaded kernels running side by side, and anything on x86. Story S1 measures
both and fixes the kernel choice (section 4.2). One 6-thread `gemm` run measured below the 4-thread run on a machine
that was not idle, so S1 measures on a quiet machine.

### 2.3 K-means (`kmeans.rs`)

- Lloyd's algorithm (Lloyd 1982) with k-means++ seeding (Arthur and Vassilvitskii 2007). For `Metric::Cosine` the
  centroids are re-normalised each round (spherical k-means, Dhillon and Modha 2001).
- Assignment is one `dots` call per block. Sums are accumulated per fixed-size chunk in `f64` and combined in chunk
  order, so the result does not depend on thread count.
- One run by default (`n_init = 1`). Empty clusters are re-seeded with the point farthest from its centroid.
- For partitioning (2.4) it trains on a seeded sample and runs a fixed small number of rounds.

**Simpler alternative it beat:** keeping `linfa-clustering`. It needs `ndarray`, `f64` copies and runs 10 restarts by
default; the algorithm itself is about 200 lines here.
**Not chosen:** mini-batch k-means (Sculley 2010). Sampling for training gives the same saving with less code.

### 2.4 kNN graph (`knn.rs`)

`KnnGraph` is n rows of k neighbour ids (`u32`) and distances (`f32`), sorted by (distance, id). Every later step takes
a `&KnnGraph`. A caller that already has neighbours (the search engine has its own index) builds one with
`KnnGraph::from_parts` and skips this step.

| n | Method |
|---|---|
| up to `exact_below` (default 30,000) | Exact: blocked `dots` of all rows against all rows, top-k per row. 2·n²·d operations: 1.4e12 at 30k by 768 (computed), 2.6 s at 537 GFLOP/s (derived). |
| above | Partitioned: (1) k-means into about √n cells on a sample; (2) split any cell over 4 times the mean size with 2-means, so one dense blob of near-duplicates cannot make the join quadratic; (3) each cell is searched exactly against itself and its `probes` nearest cells by centroid; (4) keep the top k per point. |

- One Rayon task owns one cell's points, so there is no shared state and no locking, and ties break on id. The result is
  independent of thread count.
- The cell assignment is kept in the graph value and reused by HDBSCAN on large n.
- Self-join inside cells is exact; error comes only from true neighbours in cells that were not probed.

**Simpler alternatives it beat:**

- Keep `hnsw_rs`. Unseeded, exits the process on bad parameters (1.1, 1.2), and builds a search index that the crate
  then only uses once.
- NN-Descent (Dong, Charikar and Li 2011), which is what `umap-learn` uses. It works for any metric and needs no
  k-means, but its inner loop is scattered single dot products (the hand-loop speed class above), and making its
  parallel updates deterministic is fiddly. The partitioned join reuses two parts the crate needs anyway.

**Published precedent:** cuML's UMAP uses brute-force kNN up to 50,000 rows, and for data larger than device memory
partitions it into clusters for the kNN step ("higher values reduce memory usage at the cost of accuracy"). It also
states that NN-Descent "produces non-deterministic KNN graphs" (cuML UMAP documentation).

**Fallback if the recall bar (6.2) is not met with `probes` up to 16:** add one NN-Descent refinement pass (compare each
point with its neighbours' neighbours). This is an open question (9.1), not part of the base design.

### 2.5 Layout (`layout.rs`)

UMAP (McInnes, Healy and Melville 2018), written in the crate.

1. **Fuzzy graph.** Per point, find the bandwidth by binary search so the neighbour weights sum to log2(k), with the
   nearest-neighbour distance subtracted. Symmetrise with `w + wᵀ − w∘wᵀ`. Same as `umap-learn`'s
   `fuzzy_simplicial_set`.
2. **Curve.** Fit the two curve parameters from `min_dist` and `spread` with a small damped least-squares loop in the
   crate (about 40 lines).
3. **Start position.** The top `dim` principal components, by randomised subspace iteration (Halko, Martinsson and
   Tropp 2011) using `dots`, scaled as `umap-learn` scales its start.
4. **Optimise.** Each epoch, in parallel over points: a point reads all positions from the previous epoch's snapshot,
   sums the pull from its sampled edges and the push from its negative samples, and writes only its own position. Random
   numbers come from the stream for (seed, epoch, point). Learning rate decays linearly. Defaults follow `umap-learn`:
   15 neighbours, `min_dist` 0.1, 5 negative samples, 500 epochs up to 10,000 points and 200 above (published defaults).

Reasons and alternatives:

| Choice | Simpler or usual alternative | Why not |
|---|---|---|
| PCA start | Random start | Kobak and Linderman (2021) show an informative start is what preserves global structure, and that PCA does as well as the spectral start. |
| PCA start | Spectral start (the `umap-learn` default) | Needs a sparse eigen-solver, which would be a new dependency or several hundred lines; `umap-learn` itself falls back from it on large or disconnected graphs. |
| Updates applied once per epoch, each point owning its own write | Lock-free in-place updates from all threads (the `umap-learn` default) | Not reproducible with more than one thread; `umap-learn` drops to one thread when a seed is set. The per-epoch scheme is what `uwot` documents as `batch = TRUE` for reproducible multi-threaded runs. |
| Written here | Keep `annembed` | Unseeded, exits the process (1.1, 1.2), needs LAPACK, brings most of the dependency tree. |

Whether plain gradient steps are enough in the per-epoch scheme, or whether it needs Adam as `uwot` recommends for batch
mode, is open (9.3).

### 2.6 HDBSCAN (`hdbscan/`)

HDBSCAN* (Campello, Moulavi and Sander 2013), required by the owner's ruling.

**Where it runs.** On a low-dimensional layout, not on the raw vectors. The pipeline default is a second layout from the
same kNN graph with `dim = 5`, `min_dist = 0` (the published BERTopic defaults, Grootendorst 2022, and the `umap-learn`
clustering guide), then Euclidean HDBSCAN on it. The function takes any `Vectors`, so clustering the 2-D map itself, or
other points, is the caller's choice.

- **Simpler alternative it beat:** cluster the 2-D map (one layout, clusters always look contiguous on the map). A 2-D
  layout with `min_dist = 0.1` tears and merges groups to fit the page. Which is better on the owner's data is not
  measured: open question 9.2, settled in story S7.
- **Not chosen:** HDBSCAN on the raw 768-d vectors, as the current crate does. Density from distances is weak at that
  dimension, and no exact method reaches 5M there.

**Steps.**

| Step | Small n (up to `exact_below`, default 30,000) | Large n |
|---|---|---|
| Core distance | Distance to the `min_samples`-th neighbour, from an exact kNN (2.4). | Same, from the partitioned kNN on the layout. |
| Spanning tree of mutual-reachability distance | Prim's algorithm over all pairs: O(n²) time, O(n) memory, exact. | Kruskal over the kNN graph's edges only (sort, then union-find). Components left unjoined are joined at infinite distance. |
| Hierarchy | Sort tree edges, union-find to a single-linkage tree, condense with `min_cluster_size`. | Same code. |
| Selection | Excess of mass (default) or leaf. | Same code. |
| Output | Label per point, membership strength per point, persistence per cluster. | Same. |

- Joining leftover components at infinite distance means they split at the root. A component smaller than
  `min_cluster_size` becomes noise, which is the right reading of a tiny isolated island.
- Building the spanning tree from a kNN graph is the approach of cuSLINK (Nolet and others 2023). Its extra
  component-joining search is not copied here; see below.
- Defaults: `min_cluster_size = 10` (BERTopic's published default), `min_samples = min_cluster_size` (the `hdbscan`
  library's rule).

**Simpler alternatives it beat:**

- Prim only: exact everywhere, about 40 lines, but 2.5e13 pair distances at 5M (computed).
- Graph path only: one path, but small inputs would not match the reference implementations exactly, and the exact path
  is the oracle the graph path is tested against.
- Dual-tree Boruvka over a k-d tree (McInnes and Healy 2017): exact at scale in low dimensions, but it is the largest
  piece of code in any HDBSCAN (about a third of `petal-clustering`'s 1,167-line `hdbscan.rs`) and reuses nothing else in this crate.
- Nearest-neighbour search across components (cuSLINK): more code, and it only changes merges that are farther apart
  than every kNN edge.
- Keep `petal-clustering`: panics, dead parameters, a ball tree on a non-metric (1.1, 1.3), `ndarray` in the API.

**Weights.** Each row carries a weight: 1, or the number of rows collapsed onto it by the duplicate guard (2.11). Core
distance counts neighbours by weight, and cluster sizes in the condensed tree are sums of weights. This gives the result
exact HDBSCAN would give on the uncollapsed rows, without k identical rows filling every neighbour list.

**Is the k-d tree route the safer bet at 5M in 5-D?** (the coordinator's question)

- On exactness, yes. Dual-tree Boruvka returns the true spanning tree; `fast_hdbscan` states it has "specific
  optimizations for data that is Euclidean and low dimensional". A spanning tree built from kNN edges only is not
  guaranteed to equal it: a sparse bridge between two dense regions can be missing from every neighbour list, which
  changes the top of the hierarchy and can change what excess-of-mass selects.
- On code and schedule, no: it is the largest single piece, it reuses nothing, and it has its own parallel-determinism
  work.
- The question matters less after the owner's ruling on placing new items. The planner fits on at most `fit_cap` rows
  and places the rest (2.14), so HDBSCAN need not run at 5M at all.
- **Decision:** keep Kruskal over kNN edges. The graph-path bar (6.2) is the gate. If it fails with the layout kNN at up
  to 4 times `min_samples` neighbours, build the k-d tree Boruvka in S7 instead of loosening the bar.

**Dropped parameters:** `epsilon`, `alpha`, `boruvka`. None has an effect today by default (1.3).

### 2.7 Topic tree and categories (`tree.rs`)

- Compute one centroid per cluster in the original vector space (mean; re-normalised for cosine).
- Agglomerate the centroids with Ward's criterion (Ward 1963), weighted by cluster size, using the
  nearest-neighbour-chain algorithm (Murtagh 1983): O(m²) time and memory for m clusters.
- Cut the dendrogram at each requested count, for example `[50, 10]`. Cuts of one dendrogram are nested, so the result
  is a tree: clusters, then groups, then categories.

**Simpler alternatives it beat:**

- K-means with k = 10 on the centroids: a second independent run for the middle level would not nest inside it.
- HDBSCAN's own condensed tree: free, but ragged, carries noise at every level and cannot give "about 10" on request.

Ward against average linkage is open (9.5). m is hundreds in the brief; the m² matrix is 400 MB at m = 10,000
(computed), and the function returns an error above a stated limit instead of allocating more.

### 2.8 Representatives and keywords (`describe.rs`)

**Representatives.** Per cluster, pick `per_cluster` items greedily by "similarity to the centroid minus `diversity`
times the highest similarity to an item already picked" (maximal marginal relevance, Carbonell and Goldstein 1998).

- **Simpler alternative it beat:** the items nearest the centroid. On Reddit data these are often near-identical posts,
  which gives a naming model one example repeated.
- `random` further members can be requested per cluster, drawn with the seed. The other draft uses them for intruder
  checks on cluster names; it is three lines here.

**Keywords.** Class TF-IDF (Grootendorst 2022): weight of term t in cluster c = (count of t in c, divided by the total
count in c) × ln(1 + A / count of t overall), with A the average token count per cluster. Noise is not a class.

- Input is term ids: one `&[u32]` per document. The search engine already tokenises; the crate does not second-guess it.
  A small helper turns `&str` documents into term ids (lower-case, split on non-alphanumerics, optional caller stop
  list) for public users.
- Two passes, one reusable count array per thread; no cluster-by-term matrix is built.
- **Simpler alternative it beat:** most frequent terms per cluster (returns stop words). **Not chosen:** embedding the
  candidate words (KeyBERT), which needs the embedding model inside the crate.

### 2.9 Topic segments (`segment.rs`)

TextTiling (Hearst 1997) on passage embeddings instead of word counts:

1. For each gap between consecutive passages, similarity = cosine between the mean of the `window` passages before and
   the mean of the `window` after.
2. Depth of a gap = (nearest peak to the left − its similarity) + (nearest peak to the right − its similarity).
3. A gap is a boundary when its depth exceeds mean − `cutoff` × standard deviation of the depths (Hearst's two settings
   are `cutoff` 1 and 0.5).
4. Enforce `min_len`; split anything over `max_len` at its deepest gap.

O(n·d) per transcript, one pass, and it does not need the number of segments.

**Simpler alternatives it beat:** fixed-size windows (ignore topic); a threshold on the similarity of adjacent passages
(one off-topic sentence in a transcript splits a segment).
**Not chosen:** optimal segmentation by dynamic programming (as in Alemi and Ginsparg 2015) and change-point methods:
both need a segment count or a penalty to be tuned per corpus. Whether TextTiling is good enough on podcasts is open
(9.7).

### 2.10 Stability of two runs (`compare.rs`)

- Adjusted Rand index (Hubert and Arabie 1985) over all points, with noise as one class, and again over points that are
  not noise in either run.
- For each cluster in run A: the cluster in run B with the highest Jaccard overlap, and that overlap. This tells the
  caller which topics survived.
- Noise fraction of each run.

The two label lists must be aligned by the caller. **Simpler alternative it beat:** ARI alone, which gives one number
and cannot say which topics moved. **Not chosen:** optimal one-to-one matching (Hungarian algorithm): more code, and
splits and merges are better reported as they are.

### 2.11 Input guards (`guard.rs`)

Owner's ruling: bad vectors are excluded and reported; they do not fail the run. One parallel pass over the input before
anything else.

| Reason | Test | Applies to | Treatment |
|---|---|---|---|
| `NonFinite` | Any NaN or infinity in the row. | Always | Excluded. |
| `ZeroNorm` | Norm at most `f32::EPSILON` times the median row norm. Covers all-zero and near-zero rows without a hand-picked constant. | `Metric::Cosine` | Excluded. |
| `Constant` | Largest minus smallest component at most `f32::EPSILON` times the largest magnitude (all ones, all equal). The signature of a failed embedding call. | `Metric::Cosine`, dim at least 2 | Excluded. |
| `ExactDuplicate` | Bytes equal to an earlier kept row (hash, then compare). | Always | Collapsed onto the first occurrence, which gains weight 1. |
| `NearDuplicate` | Distance to an earlier kept row at most `dup_eps`, read off the kNN graph. | When `dup_eps > 0` | Collapsed the same way, then neighbour lists that lost entries are searched again against kept rows only. |

`ZeroNorm` and `Constant` are not applied to Euclidean input, because the origin and the diagonal are ordinary points
there (a 2-D layout passed to HDBSCAN, for example).

**Why duplicates are collapsed with weights, not kept and not dropped.**

- Kept as they are, more than k identical rows fill each other's neighbour lists. `umap-learn` documents this for its
  own `unique` option: "If you have more duplicates than you have `n_neighbors` you can have the identical data points
  lying in different regions of your space. It also violates the definition of a metric." In HDBSCAN their core
  distance is 0 and they form a clique cut off from everything else in a kNN graph.
- Dropped, a real topic made of reposts would lose its mass and could fall under `min_cluster_size`.
- Collapsed with a weight, one row stands for the group in the graph and the layout, and its weight counts in k-means
  sums, centroids, HDBSCAN core distances and cluster sizes (2.6). scikit-learn gives the same advice for DBSCAN:
  compress the data "by removing exact duplicates".

**Near duplicates.** Posts that differ by a few characters are not byte-equal but have the same effect once there are
more than k of them. The mechanism above handles them; the threshold `dup_eps` has no measured or published value, so it
ships as 0 (exact duplicates only) until eval E4 sets it. The report still counts neighbours at distance 0 after
rounding, so the size of the problem is visible from the first run.

**Two cases that are not row exclusions.**

- **Dimension mismatch.** The input is one flat buffer, so a wrong length cannot be attributed to a row. `Vectors::new`
  returns `Error::Shape`. This is the one data condition that still fails; "exclude and report" has no meaning for it.
  A model built at one dimension and vectors placed at another is the same kind of error (`ModelMismatch`).
- **Degenerate input.** Fewer than k + 1 distinct kept rows, or a single distinct point. Step functions return
  `Error::TooFewPoints`. `topic_map` and `place` do not fail: they return every kept row as `Noise` at coordinates
  (0, 0), an empty tree, and `report.degenerate` set to the reason.

**What each row gets in every output.**

| Output | Excluded row | Collapsed duplicate |
|---|---|---|
| Label | `Label::Excluded` (distinct from `Noise`). | Its representative's label. |
| Map coordinates | NaN in the raw array; `Layout::get(i)` returns `None`. | Its representative's coordinates. |
| Strength | 0. | Its representative's strength. |
| Cluster size, centroid | Not counted. | Counted through the weight. |
| Representatives | Never chosen. | Never chosen (the representative row may be). |
| Keywords | Its tokens are not counted. | Its tokens are counted in its cluster. |
| Segments | Skipped when computing similarities; it stays inside the segment of the previous kept passage and never starts one. | Not collapsed: order matters in a transcript, so the duplicate guard is off in `segment`. |
| Compare | Dropped from both runs before scoring. | Scored with its label. |
| `place` | Same rules for new rows. | A new row equal to a fitted row takes that row's coordinates and label. |

**Report shape.**

```rust
pub struct InputReport {
    pub rows: u32, pub kept: u32,
    pub counts: ReasonCounts,                 // one count per Reason
    pub excluded: Vec<(u32, Reason)>,         // row id, reason; sorted by row
    pub duplicate_of: Vec<(u32, u32)>,        // row id, representative row id; sorted by row
    pub degenerate: Option<Degenerate>,
}
```

**Simpler alternative it beat:** round 1's strict error on the first bad row. Simpler, but one empty document fails a
5M build, and the owner has ruled against it.

### 2.12 Reduction for scale (`reduce.rs`)

The owner asked whether algorithms exist for input that does not fit. They do; this section is the survey and the
decision. Sizes are computed for 5M rows; quality figures are published, and say so where they are for retrieval, not
for clustering.

| Technique | Published effect on quality | Memory at 5M (computed) | Time | Decision |
|---|---|---|---|---|
| **Matryoshka truncation** (keep the first m values, re-normalise) | EmbeddingGemma model card, MTEB Multilingual v2 mean: 768d 61.15, 512d 60.71, 256d 59.68, 128d 58.23. English v2: 69.67, 69.18, 68.37, 66.66. These are task scores, not map quality. | 768: 15.4 GB. 512: 10.2 GB. 256: 5.1 GB. 128: 2.6 GB. | Kernel work falls in proportion to m. One sequential copy pass. | **First choice** when the caller declares the model's supported sizes. |
| **PCA** to 50 to 256 | Published as practice, without quality numbers for sentence embeddings: the `umap-learn` FAQ gives "high-dimensional embedding (300+) => PCA to reduce to 50 dimensions => UMAP" as a typical pipeline; scikit-learn's k-means guide says PCA first "can alleviate" inflated distances "and speed up the computations"; the openTSNE large-data example runs 1,306,127 rows on 50 principal components. | 64: 1.3 GB. 50: 1.0 GB. | Fit on a sample; project in one sequential pass: 4.9e11 operations for 768 to 64, about 1 to 2 s (derived). | **Second choice**, for models without Matryoshka sizes. |
| **Scalar quantisation** (`int8`) | Hugging Face "Binary and Scalar Embedding Quantization": about 99.3% of retrieval score retained with rescoring; without rescoring it depends on the model (97% for mxbai-embed-large, 94.68% for e5-base-v2, 90.79% for all-MiniLM-L6-v2). Retrieval only. | 768: 3.8 GB (4 times smaller). | 3.0 to 4.8 times faster exact search in that article. | **Not in v1.** Needs a second kernel (`matrixmultiply` is float only) and a rescoring pass; reduction already makes the input fit. |
| **Binary codes with re-ranking** | Same article: 92.53% retained without rescoring, 96.45% with; model-dependent (74.77% for e5-base-v2). | 768 bits: 0.48 GB (32 times smaller). | 15 to 46 times faster search in that article. | **Not in v1.** Same reasons, and the largest quality spread. |
| **`f16` storage** | None found. | 7.7 GB. | No stable `f16` kernel. | **No.** Halving is not enough at 5M by 1,024 (10.2 GB), and the engine holds `f32`. |
| **Product quantisation** | None found for clustering or layout. | Tens of bytes per row. | Needs codebook training and asymmetric distance code. | **No.** A search-index technique; the engine may use it for its own neighbours and hand them over with `KnnGraph::from_parts`. |
| **Memory-mapped input** | No effect on quality. | Input is not resident. | Fine for a sequential pass; the cell join reads rows in scattered order and would page. | **Yes, for the reduction pass only.** After it, every step works on the reduced copy in RAM. |
| **Chunked kNN** | cuML partitions into clusters for data larger than device memory, "at the cost of accuracy". | Scratch per thread only. | See 5.1. | **Already the design** (2.4). |
| **Mini-batch k-means** | scikit-learn: "generally only slightly worse than the standard algorithm". | No saving here. | Fewer passes. | **No.** Partition training already runs on a sample. |
| **Fit on a sample, place the rest** | openTSNE's large-data example embeds 25,000 of 1,306,127 rows first and adds the rest from their neighbours in the sample; note that it then optimises all rows again, so it is a start, not the final map. `hdbscan`'s prediction guide advises to "retrain your model periodically to avoid drift". No published loss figures for topic maps. | Fit memory is bounded by the sample. | Fit cost is bounded by the sample; placing is one kNN query per row. | **Third choice** (2.13), after reduction. |

**How the reduction works.**

1. `Reduction::None`, `Truncate(m)` or `Pca(m)`.
2. PCA is fitted on a seeded sample (mean, then the top m components by the same subspace iteration as the layout
   start), then every row is projected in blocks with the kernel.
3. The result is an owned n by m `f32` working copy. For cosine it is re-normalised. All later steps, and `place`, use
   the working copy. The reduction is stored in the model, so new rows go through the same projection.

**Why reduce before sampling.** A sample drops rows, and with them the small topics: a topic of 50 rows in 5M has about
5 rows in a 10% sample, below any useful `min_cluster_size`, so it becomes noise in the fit and its other 45 rows are
then placed as noise. Reduction keeps every row. Sampling is used only when the reduced data still does not fit, or the
time budget requires it.

**What is not known.** Whether a map and clusters built at 256 or 128 dimensions match those built at 768 on the owner's
data. The published numbers are retrieval and task scores. Eval E1 measures it against the owner's gold standard.

**Worked case (computed).** 5M by 768 on the 16 GB server, input memory-mapped: a 256-dimension working copy is 5.1 GB,
working memory about 3.1 GB, scratch 0.5 GB; 8.7 GB in total. A full fit fits in memory without sampling.

### 2.13 Placing new items (`place.rs`)

Owner's ruling: indexes gain items every day, so new rows must be placed without a rebuild; and placing is also the
route to scale (fit on a sample, place the rest).

**The model.** `topic_map` returns a `MapModel`: the reduction, the cell centroids and cell membership, the map
coordinates, the curve parameters, labels, strengths, the tree, and the fit statistics used for drift. It is plain
arrays with `into_parts` and `from_parts`, so the engine stores it in its own format. The fitted working vectors are
passed back in by the caller (`fitted: &Vectors`); `reduce` rebuilds them from the raw input when the engine did not
keep them.

**`place`, per new row** (after the guards of 2.11 and the model's reduction):

1. **Neighbours among fitted rows.** Search the `probes` nearest cells exactly; keep k. New rows are never neighbours of
   each other.
2. **Same as a fitted row** (distance 0): take that row's coordinates, label and strength. `umap-learn` does the same:
   "If a point is in our original data set it embeds at the original points coordinates."
3. **Weights.** The same bandwidth search as the fit, on the new row's k distances (`umap-learn` calls this the
   bipartite membership strengths).
4. **Start position.** The weighted mean of the neighbours' coordinates (`umap-learn`'s `init_graph_transform`).
5. **Optimise.** One third of the fit's epoch count (`umap-learn`'s rule when the epoch count is set). The new row is
   pulled toward its fitted neighbours and pushed from fitted rows drawn as negative samples; fitted rows do not move.
6. **Cluster.** Sum the weights of the neighbours by label. The row takes the label with the largest sum. It is `Noise`
   if that label is `Noise`, or if its nearest fitted neighbour is farther than the `far_quantile` of fit-time
   nearest-neighbour distances inside the winning cluster. Strength is the winning share.
7. **Category.** The tree parents of the assigned cluster. No extra work.

Random numbers for a row come from the stream for (seed, hash of the row's bytes). Together with step 1 this makes a
placement a pure function of (model, vector, seed): placing batch A then batch B gives the same bytes as placing them
together, at any thread count.

**Alternatives.**

| Choice | Alternative | Why not |
|---|---|---|
| Cluster by neighbour vote | Nearest cluster centroid | HDBSCAN clusters are not round; a point beside a long cluster can be nearer another centroid. The vote uses neighbours already found and needs no second layout. |
| Cluster by neighbour vote | Insert into the condensed tree (`hdbscan.approximate_predict`) | Needs the new row in the 5-D clustering layout, so a second placement per row, and the condensed tree kept in the model. |
| New rows independent of each other | Let a batch attract and repel itself, as a fit does | The result would depend on which rows arrive together; daily placement would not be reproducible. |
| Epochs fixed by the model | `umap-learn`'s default of 100 epochs for up to 10,000 new rows and 30 above | It makes the result depend on batch size. |

**Fit on a sample.** When the plan says so (2.14), `topic_map` draws a seeded sample, fits on it, then calls the same
`place` for the other rows. Outputs cover all n rows; the report says which were fitted and which placed.

**When a map is stale.** `place` returns additive drift counts; the engine sums them across batches and calls
`staleness`. A rebuild is recommended when any of these holds:

| Measure | Meaning | Threshold |
|---|---|---|
| Placed share | Placed rows divided by all rows on the map. | `max_placed_share` |
| Noise gap | Noise share among placed rows minus noise share at fit time. New material that fits no cluster shows up here first. | `max_noise_gap` |
| Distance ratio | Mean distance from placed rows to their nearest fitted neighbour, divided by the fit-time mean nearest-neighbour distance. Rises when new rows land in empty regions. | `max_distance_ratio` |
| Hard conditions | The embedding model, the metric, the dimension or the reduction changed. | Always rebuild. |

None of the three thresholds has a measured or published value. Eval E5 sets them. Until then `staleness` returns the
three measures and the hard conditions, and `rebuild_recommended` is only set by thresholds the caller supplies.

### 2.14 Planner (`plan.rs`)

The owner asked for a machine check that picks the best-suited method. `plan` is a pure function:

```rust
pub fn plan(n: usize, d: usize, m: &Machine, b: &Budget, h: &Hints) -> Plan;
pub struct Machine { pub ram_bytes: u64, pub cores: usize, pub kernel_gflops: f32, pub input_in_ram: bool }
pub struct Budget  { pub seconds: Option<u32> }
pub struct Hints   { pub matryoshka_dims: Vec<usize>, pub has_neighbors: bool }
pub struct Plan {
    pub reduction: Reduction, pub knn: KnnMethod, pub probes: usize,
    pub fit_rows: usize, pub hdbscan: HdbscanPath,
    pub peak_bytes: u64, pub seconds: Option<f32>, pub notes: Vec<PlanNote>,
}
pub fn calibrate() -> f32;   // times the kernel for a fraction of a second; the only part that touches the machine
```

It reads no clock and probes nothing, so the same inputs give the same plan and it is tested from a table of cases.
`Machine::ram_bytes` is supplied by the caller: the standard library cannot report it, and a dependency for one number
is not worth it. `topic_map` runs `plan` unless the caller passes a `Plan`.

Rules, in order:

| # | Rule | Source of the threshold |
|---|---|---|
| 1 | Neighbours supplied: no kNN step. Else n at most `exact_below`: exact. Else partitioned with `probes`. | `exact_below` and `probes` from S3 (cuML publishes 50,000 for its own switch). |
| 2 | Peak memory = working copy (0 if no reduction and the input is in RAM) + 700 bytes per fitted row + scratch. Must be at most `ram_bytes` less a fixed reserve. | Arithmetic (5.3). The 700 is replaced by the measured figure from S14. |
| 3 | No reduction if rule 2 and the time budget both hold at full dimension. This is the gold-standard configuration. | None. |
| 4 | Otherwise the largest Matryoshka size in `Hints` that satisfies rule 2 and the budget, but not below `min_dim`. | `min_dim` from E1. |
| 5 | Otherwise PCA to the largest of a fixed ladder (256, 128, 64) that satisfies them, not below `min_dim`. | Ladder fixed here; `min_dim` and whether PCA passes at all from E1. |
| 6 | If nothing satisfies them, or n exceeds `fit_cap`: fit on the largest sample that does, place the rest. | `fit_cap` and the smallest acceptable sample share from E3. |
| 7 | HDBSCAN: exact up to `hdbscan_exact_below` fitted rows, graph path above. | S6 and S7. |
| 8 | Estimated seconds = each step's operation count divided by its rate: `kernel_gflops` for kernel-bound steps, recorded constants for the others. With no budget, time plays no part. | Constants from S14; none exist yet. |

Each rule that fires adds a `PlanNote` with the rule number and the two numbers it compared, for example "rule 4:
full dimension needs 19.0 GB, 14.0 GB available; truncated to 256". The notes are returned in the `TopicMap` report and
logged.

There is no quantisation choice in the plan, because v1 has no quantised path (2.12).

**Default per scale band**, as the rules produce it (memory side computed; quality side pending E1 and E3):

| Band | Plan |
|---|---|
| n up to `exact_below` | Full precision, exact kNN, exact HDBSCAN. |
| Larger, and input plus working memory fit | Full precision, partitioned kNN. The gold standard. |
| Does not fit, or over budget, at full dimension | Truncate (Matryoshka) or PCA, then as above. |
| Still does not fit, or n above `fit_cap` | Reduce, fit on a sample, place the rest. |

### 2.15 What is dropped

| Dropped | Why |
|---|---|
| GMM | Full covariance is meaningless at d = 768 (1.3); no step of the pipeline uses it. |
| `Vec<Vec<f64>>` and `ndarray` entry points | The engine holds one `f32` buffer (1.4). |
| `utils` distances, `standardize_features`, `normalize_vectors`, `group_by_cluster` | Not used by the pipeline; `Labels` gives members directly. |
| `sample_size` | Returns a partial layout (1.3). Replaced by fit-on-a-sample with `place`, which covers every row (2.13). |
| HNSW parameters, `annembed` parameters | The parts are gone. |
| Builders and positional functions | Replaced by plain parameter structs (3). |
| All BLAS features, `build.rs`, `.cargo/config.toml` | No system library is linked. |
| `plotters` examples | A font and image stack (`font-kit`, `core-text`, `gif` are in the lock file) to draw four pictures; examples write TSV. |
| Quantised input (`int8`, binary, `f16`, product quantisation) | 2.12: reduction makes the input fit with one kernel; quantisation needs a second kernel and rescoring. |

## 3. Public API

Free functions over a few value types. No traits to implement, no generics over float type.

```rust
// data.rs, guard.rs
pub enum Metric { Cosine, Euclidean }
pub struct Vectors<'a> { /* &'a [f32], n, dim, metric, row norms, weights, InputReport */ }
impl<'a> Vectors<'a> {
    /// Fails only on shape. Runs the guards once, in parallel; never copies data.
    pub fn new(data: &'a [f32], dim: usize, metric: Metric) -> Result<Self>;
    pub fn len(&self) -> usize;
    pub fn dim(&self) -> usize;
    pub fn report(&self) -> &InputReport;
}
pub enum Label { Cluster(u32), Noise, Excluded }

// control.rs
#[derive(Default, Clone, Copy)]
pub struct Control<'a> {
    pub seed: u64,
    pub cancel: Option<&'a AtomicBool>,
    pub progress: Option<&'a (dyn Fn(Progress) + Sync)>,
}
pub struct Progress { pub stage: Stage, pub done: u64, pub total: u64 }
#[non_exhaustive] pub enum Stage { Guard, Reduce, Partition, Neighbors, FuzzyGraph, LayoutInit, Layout,
                                   SpanningTree, Condense, Place, /* ... */ }

// steps
pub fn reduce(v: &Vectors, r: &Reduction, c: &Control) -> Result<Reduced>;        // owned working copy
pub fn knn_graph(v: &Vectors, p: &KnnParams, c: &Control) -> Result<KnnGraph>;
pub fn layout(v: &Vectors, g: &KnnGraph, p: &LayoutParams, c: &Control) -> Result<Layout>;
pub fn hdbscan(points: &Vectors, p: &HdbscanParams, c: &Control) -> Result<Clustering>;
pub fn kmeans(v: &Vectors, p: &KMeansParams, c: &Control) -> Result<KMeansFit>;
pub fn centroids(v: &Vectors, labels: &Labels) -> Result<Centroids>;
pub fn topic_tree(centroids: &Centroids, level_sizes: &[usize]) -> Result<TopicTree>;
pub fn representatives(v: &Vectors, labels: &Labels, p: &RepresentativeParams, c: &Control) -> Result<Vec<Vec<u32>>>;
pub fn keywords(docs: &TermDocs, labels: &Labels, p: &KeywordParams) -> Result<Vec<Vec<Keyword>>>;
pub fn segment(passages: &Vectors, p: &SegmentParams) -> Result<Vec<usize>>;   // start index of each segment
pub fn compare(a: &Labels, b: &Labels) -> Result<Stability>;

// one call, and what follows it
pub fn plan(n: usize, d: usize, m: &Machine, b: &Budget, h: &Hints) -> Plan;
pub fn topic_map(v: &Vectors, p: &TopicMapParams, c: &Control) -> Result<TopicMap>;
pub struct TopicMap {
    pub model: MapModel,                    // what `place` needs; plain arrays
    pub map: Layout, pub clustering: Clustering, pub tree: TopicTree,
    pub representatives: Vec<Vec<u32>>,
    pub report: MapReport,                  // InputReport, the Plan with its notes, fitted or placed per row
}
pub fn place(model: &MapModel, fitted: &Vectors, new: &Vectors, p: &PlaceParams, c: &Control) -> Result<Placement>;
pub struct Placement { pub map: Layout, pub labels: Labels, pub strength: Vec<f32>, pub report: InputReport, pub drift: Drift }
pub fn staleness(model: &MapModel, total: &Drift, t: &StalenessThresholds) -> Staleness;
```

Values:

| Type | Content |
|---|---|
| `KnnGraph` | `len()`, `k()`, `neighbors(i) -> &[u32]`, `distances(i) -> &[f32]`, `from_parts(...)`. |
| `Layout` | `dim`, `coords: Vec<f32>` row-major, `get(i) -> Option<&[f32]>` (`None` for excluded rows), `as_vectors() -> Vectors` (Euclidean). |
| `Labels` | `get(i) -> Label`, `n_clusters()`, `members(c) -> &[u32]`, `noise() -> &[u32]`. Ids are 0..n_clusters in order of each cluster's smallest member, so they are stable. Built once; no `HashMap`. |
| `Clustering` | `labels`, `strength: Vec<f32>`, `persistence: Vec<f32>`. |
| `TopicTree` | Per level: the parent of each node of the level below, and node sizes. Level 0 is the clusters. |
| `MapModel` | Reduction, cells, coordinates, curve parameters, labels, tree, fit statistics. `into_parts`, `from_parts`. |
| `Drift` | Counts and sums behind the three measures of 2.13; `merge` adds two. |
| `Staleness` | `placed_share`, `noise_gap`, `distance_ratio`, `hard: Option<HardReason>`, `rebuild_recommended`. |
| `Stability` | `ari`, `ari_without_noise`, `matches: Vec<(u32, Option<u32>, f32)>`, `noise_a`, `noise_b`. |

Rules:

- **Parameters** are plain structs with public fields and `Default`; callers write
  `LayoutParams { dim: 5, min_dist: 0.0, ..Default::default() }`. This beat builders (the other draft keeps them): the
  four today are about 250 lines that add nothing a struct literal lacks.
- **One label type.** `Label` is the other draft's enum with a third case. It replaced round 1's `Option<u32>` because
  an excluded row is not noise.
- **One error type**, `#[non_exhaustive]`, with `Display` and `std::error::Error` written by hand: `Shape`, `Empty`,
  `InvalidParam { name, reason }`, `TooFewPoints { need, got }`, `LengthMismatch`, `ModelMismatch`, `TooLarge`,
  `Alloc { bytes }`, `Cancelled`. Bad rows are not errors (2.11).
- **No panics.** `unwrap`, `expect` and `panic!` are denied by lint outside tests. `unsafe` exists only in `linalg.rs`,
  behind length checks. Large buffers use `try_reserve_exact` and return `Alloc`. Every parameter is validated before
  work starts.
- **Cancel.** The flag is read between blocks, cells and epochs; the function then returns `Error::Cancelled` and frees
  its work. **Progress** is called from the same points, at most once per block. A flag plus a callback beat a single
  callback returning "stop": the engine can cancel from another thread without waiting to be called.
- **Threads.** Functions run on the Rayon pool they are called from; a caller limits threads with its own
  `pool.install`. No thread-count parameter and no pool parameter.
- **Determinism.** Same input, parameters and seed on the same machine give the same bytes at any thread count. Across
  CPU families the kernel's instruction set differs, so only the quality bars of section 6 are promised (9.6).
- **Logging.** One `tracing` span per stage at `info` with n, d, k and elapsed time; per-epoch and per-round detail at
  `debug`. Nothing is printed.
- **No `serde` feature.** Every result and the model are plain arrays with `into_parts` and `from_parts`; the engine
  stores them in its own format. A feature can be added later without breaking anything.

## 4. Dependency decisions

### 4.1 Current dependencies

| Dependency (locked) | Verdict | Reason |
|---|---|---|
| `annembed` =0.1.3 | Replace with `layout.rs` | 1.1, 1.2; needs LAPACK; brings most of the 153 crates. |
| `hnsw_rs` 0.3.3 | Replace with `knn.rs` | 1.1, 1.2; an index built to be used once. |
| `petal-clustering` 0.8, `petal-neighbors` 0.10 | Replace with `hdbscan/` | 1.1, 1.3. |
| `linfa` 0.7, `linfa-clustering` 0.7 | Replace with `kmeans.rs`; GMM dropped | 1.3; `f64` and `ndarray` only. |
| `ndarray` 0.15, `ndarray-linalg` 0.16, `blas-src` 0.8 | Remove | The input is a slice; nothing needs LAPACK once `annembed` is gone. |
| `rand` 0.8, `rand_xoshiro` 0.6 | Replace with `rng.rs` (about 40 lines) | The crate promises seeded results across its own releases. `rand` has had two breaking releases since 0.8 (0.9, 0.10) and does not promise stable output from `StdRng`. Both generators have published test vectors. |
| `thiserror` 1 | Remove | One enum; a hand-written `Display` is about 30 lines and removes a procedural macro. |
| `num-traits` 0.2 | Remove | Only used by the cosine metric for the ball tree (`src/metrics.rs:2`). |
| `approx`, `plotters`, `rand_distr` (development) | Remove | Tests use the crate's own generator; examples write TSV. |

### 4.2 New dependencies

| Dependency | Version (10 Dec 2026) | Why it earns its place |
|---|---|---|
| `matrixmultiply` | 0.3.11, default features (no `threading`) | The kernel. Two crates in total (`matrixmultiply`, `rawpointer`). 85 GFLOP/s on one thread against 24 for the hand loop (measured). |
| `rayon` | 1.12.0 | All parallelism. Six crates. |
| `tracing` | 0.1.44, `default-features = false`, `std` | Required by the brief. No procedural macro without the `attributes` feature. |

**`matrixmultiply` against `gemm`.** The ruling allows either.

| | `matrixmultiply` 0.3.11 | `gemm` 0.18.2 (0.19.0 is current, not measured) |
|---|---|---|
| One thread, M1 Pro (measured) | 85 GFLOP/s | 94 GFLOP/s |
| Its own threading, 8 threads (measured) | 273 (capped at 4 threads) | 537 |
| Crates added, without Rayon | 2 | 37, of them 8 procedural macros |
| Describes itself as | "General matrix multiplication" | "Playground for matrix multiplication algorithms" |

With the kernel called on one thread (2.2), the only row that matters is the first, and there the two are within 10%.
So the simplest dependency story wins: `matrixmultiply`.

**The check that can reverse this (story S1):** eight single-threaded kernels side by side must reach at least half of
`gemm`'s own 8-thread rate on the probe shape, on the M1 Pro and on the 8-vCPU x86 server. If `matrixmultiply` fails
that on either machine and `gemm` passes, switch to `gemm` with `default-features = false, features = ["std",
"rayon"]`. The change is one function in `linalg.rs`.

**Where a numerical library helps and where it does not.**

| Step | Helps? | Why |
|---|---|---|
| K-means assignment, exact kNN, kNN inside cells, PCA start, centroids | Yes | Large block-against-block dot products at d = 64 to 1,024; 3.5 to 3.9 times over the hand loop per thread (measured). |
| Layout optimisation | No | Sparse edges, 2 to 5 dimensions per point. |
| HDBSCAN tree, condense, selection | No | Sorting and union-find. |
| kNN and Prim on the 2-D or 5-D layout | No | Rows are too short for a blocked kernel to pay; a plain loop is used. |
| Ward, keywords, segments, compare | No | Small or sparse. |

**Apple Accelerate: not in v1.**

- The gain on the kernel is 3.1 to 4.0 times over `gemm` at 8 threads (measured: 1,683 to 2,132 against 537). The
  owner's ruling puts "the last 2 to 4 times" below a simple dependency story.
- The FFI declaration itself would be about 15 lines. The cost is elsewhere: Accelerate threads inside one big call,
  which is the opposite of this crate's block-parallel design, so it needs a second driver, not a second kernel. Calling
  it from eight Rayon workers at once is not something it is known to scale under, and nothing here measured it.
- It would make macOS results differ from Linux results on the same seed by more than rounding in the kernel.
- The seam is `linalg::dots`. **What would change the answer:** story S14 shows that a full build at 1M by 768 on Apple
  silicon is in a slower order-of-magnitude class than the owner accepts, and the kernel is where the time goes.

## 5. Speed and memory targets

The owner's rule: only order-of-magnitude losses matter. So targets are classes, and the fail line is the next class up.
No full step has been measured yet; S14 records real numbers and they replace this table.

### 5.1 Kernel-bound steps

Operation counts are computed. Times are derived at the two measured 8-thread rates on the M1 Pro (537 and 273
GFLOP/s); the block-parallel rate this design will actually get is not measured (S1).

| Step | Shape | Operations | Derived time | Target class |
|---|---|---|---|---|
| K-means, one round | 100k by 768, k = 1,000 | 1.5e11 | 0.3 to 0.6 s | under a second per round |
| Exact kNN | 30k by 768 | 1.4e12 | 2.6 to 5.1 s | seconds |
| Partitioned kNN, join | 1M by 768, 1,000 cells, 8 probes | 1.2e13 | 23 to 45 s | under a few minutes |
| Partitioned kNN, assign to cells | 1M by 768, 1,000 cells | 1.5e12 | 2.9 to 5.6 s | seconds |
| Partitioned kNN, join | 5M by 256, 2,236 cells, 8 probes | 4.6e13 | 85 to 168 s | minutes |

The cell count and probe count are tuned in S3; more cells move work from the join to the assignment.

### 5.2 Steps with no basis for a number yet

Layout optimisation, the spanning tree, condensing and the kNN on the layout have no measured or published rate that
applies to this design. Their targets are set by their first measurement (S5, S6, S7) and then held as a regression
line. The acceptance rule until then: at 1M points none of them may take longer than the kNN step on the same machine.

### 5.3 Memory

The input is borrowed and never copied, unless the plan reduces it; then one working copy of n by m `f32` is made
(2.12) and the input need not stay in RAM. Input sizes (computed):

| n by d | Bytes |
|---|---|
| 1M by 768 | 3.1 GB |
| 5M by 256 | 5.1 GB |
| 5M by 768 | 15.4 GB |
| 5M by 1,024 | 20.5 GB |

The last two do not fit a 16 GB server next to anything else at full dimension. Section 2.12 is the answer: a
256-dimension working copy of 5M rows is 5.1 GB.

Working memory of the full pipeline, per point, at k = 15 (computed):

| Structure | Bytes per point |
|---|---|
| kNN graph (ids and distances) | 120 |
| Fuzzy graph (symmetrised, at most 2k edges, plus offsets) | 248 |
| 2-D map, current and snapshot | 16 |
| 5-D layout, current and snapshot | 40 |
| Row norms, cell ids | 8 |
| kNN on the 5-D layout | 120 |
| Core distances, spanning tree, union-find, condensed tree, labels, strengths | about 65 |
| **Sum** | **about 620** |

- 1M points: about 0.6 GB. 5M points: about 3.1 GB. Both are upper bounds, because the fuzzy graph and the two kNN
  graphs need not be alive together.
- Scratch per thread at d = 768 is at most about 45 MB (a gathered 1,024-row block, a gathered cell of up to 4,096 rows
  and one output block), so at most about 0.45 GB at 10 threads (computed).
- **Target:** peak working memory at most 700 bytes per point plus 0.5 GB, checked in S14 with a counting allocator in
  the benchmark binary.

### 5.4 Parity with the Python reference tools

The coordinator's bar: on the same machine and the same 100k and 1M real embeddings, no step slower than the Python
reference at equal quality. The coordinator's topic-map experiment measures the Python side first. Accepted, with three
conditions that keep the comparison fair and inside the owner's speed ruling:

| Step | Reference | Bar |
|---|---|---|
| kNN graph | `pynndescent` | No slower, compared at the recall this crate reaches (at least the 6.2 bar). |
| Layout | `umap-learn` with `random_state` set | No slower. A seeded `umap-learn` run is the equal-quality comparison, because this crate's result is reproducible; the `umap-learn` FAQ says it uses its multithreaded path only when "run without a random seed". The unseeded time is recorded beside it. |
| HDBSCAN | `hdbscan` and `fast_hdbscan` on the same layout | No slower than `hdbscan`. Against `fast_hdbscan`: recorded, and within the owner's tolerance below. |
| K-means | `sklearn.cluster.KMeans` | Within the owner's tolerance below, not strict parity. |

- **Why k-means is not strict.** scikit-learn's k-means assignment is a BLAS matrix multiply (`_k_means_lloyd.pyx` calls `_gemm`). The owner ruled
  that a pure-Rust kernel is the default and that the simplest dependency story beats the last 2 to 4 times. A strict
  "no slower" bar on a kernel-bound step would overturn that ruling through the back door.
- **Tolerance.** A step slower than its reference by more than 2 times is reported to the owner; by more than 4 times
  it fails. Both figures are the owner's own range.
- **End to end.** The whole pipeline at 100k and 1M must be no slower than the Python pipeline run the same way. This
  is the bar that matters to the engine.

## 6. Proof of correctness against references

### 6.1 Method

- `reference/` holds pinned Python scripts (`numpy`, `scipy`, `scikit-learn`, `umap-learn`, `hdbscan`, `bertopic`) that
  write fixtures: raw little-endian `f32`/`u32` files with a one-line text header, read with the standard library.
- Small fixtures are committed. Larger ones are regenerated by script and cached.
- Data sets: Gaussian blobs and two-moons (synthetic); scikit-learn digits (1,797 by 64, labelled); 20 Newsgroups
  embedded with a sentence-embedding model (about 18,800 documents, labelled); and a private sample of the engine's
  Reddit and podcast vectors for the noisy-data checks, kept out of the public repository.
- Bars marked "initial" are acceptance lines chosen here, not measurements; the first run records the real value and the
  bar is tightened to it.

### 6.2 Bars

| Part | Reference | Bar |
|---|---|---|
| Kernel wrapper | Hand loop in `f64` | Relative error at most 1e-5 on random blocks, all block shapes including 1 row and 1 column. |
| Random generators | Published test vectors for SplitMix64 and xoshiro256++ | Exact. |
| K-means | `sklearn.cluster.KMeans(n_init=1)` | Inertia at most 1.02 times scikit-learn's median over 5 seeds (initial). ARI 1.0 against truth on separated blobs. |
| Exact kNN | `sklearn.neighbors.NearestNeighbors(algorithm="brute")` | Same neighbour sets; recall at least 0.999 (allows distance ties). |
| Partitioned kNN | The crate's exact kNN | Recall at k = 15 at least 0.90 on every fixture (initial), and the two downstream bars below still hold when the layout and HDBSCAN are fed the partitioned graph. |
| Fuzzy graph | `umap.umap_.fuzzy_simplicial_set` on the same kNN input | Edge weights within 1e-4. This step is deterministic, so the match is exact up to rounding. |
| Curve fit | `umap.umap_.find_ab_params` | Both parameters within 1e-3 over a grid of `min_dist` and `spread`. |
| Layout | `umap-learn`, same parameters | Trustworthiness at 15 neighbours (Venna and Kaski 2001; `sklearn.manifold.trustworthiness`) at least `umap-learn`'s minus 0.02. Accuracy of a 15-nearest-neighbour classifier on the 2-D map of digits and 20 Newsgroups at least `umap-learn`'s minus 0.02 (both initial). |
| Spanning tree, exact | `scipy.sparse.csgraph.minimum_spanning_tree` on the mutual-reachability matrix | Total weight within 1e-4 relative. |
| HDBSCAN, exact | `sklearn.cluster.HDBSCAN`, same parameters | Same number of clusters; ARI at least 0.99 on tie-free fixtures. |
| HDBSCAN, graph path | The crate's exact path, fixtures up to 30,000 points | ARI at least 0.95; spanning-tree weight at most 1.01 times exact (both initial). |
| Ward tree | `scipy.cluster.hierarchy.linkage(method="ward")` | Merge heights within 1e-4 relative; identical partitions at every cut. |
| Keywords | `bertopic.vectorizers.ClassTfidfTransformer` | Scores within 1e-5; same top 10 terms per cluster. |
| Stability | `sklearn.metrics.adjusted_rand_score` | Within 1e-9. |
| Segments | A NumPy version of the same algorithm in `reference/` | Identical boundaries. Quality bar is set in S10 (9.7). |

Added in round 2:

| Part | Reference | Bar |
|---|---|---|
| Guards | Hand-built inputs, one per reason and mixes | Counts and row ids exact; every output follows the table in 2.11. |
| Duplicate weights | The crate's exact HDBSCAN on the uncollapsed rows | Identical labels for every row. |
| Reduction, PCA | `sklearn.decomposition.PCA` | Subspace angle between the two component sets below 1e-3 radians; explained variance within 1e-3 relative. |
| Placement, layout | `umap-learn` `transform` on the same split | Trustworthiness at 15 neighbours of the placed rows at least `umap-learn`'s minus 0.02 (initial). |
| Placement, labels | A full refit on fitted plus new rows | ARI is recorded in eval E3; no bar until E3 gives the seed floor. |
| Planner | A table of (inputs, expected plan) cases, including every rule boundary | Exact. |

### 6.3 Properties tested without a reference

- **Determinism:** each public function, same seed, 1 thread against 8 threads: identical output bytes.
- **Bad input:** generated cases (empty, one row, n below k, NaN, infinities, zero rows, constant rows, all rows
  identical, half the rows duplicated, `dim` not dividing the length, every parameter at 0 and at its maximum) never
  panic. Bad rows are excluded and reported (2.11); a bad shape or parameter returns an `Error`. Run under the test
  profile with overflow checks on.
- **Cancel:** with the flag already set, every long function returns `Cancelled` without doing a full block. With the
  flag set mid-run, it returns after at most one further block, cell or epoch.
- **Progress:** `done` never decreases and ends equal to `total` for every stage.
- **Placement is a pure function:** placing A then B gives the same bytes as placing A and B together, and the same at
  1 and 8 threads. Placing a fitted row returns its fitted coordinates and label.
- **Bad rows never fail a run:** `topic_map` and `place` return `Ok` for every generated input whose length is a
  multiple of `dim`.

### 6.4 Evals that set the planner's and the guards' thresholds

These do not exist yet. They are run on the owner's noisy data (Reddit threads, podcast transcripts) at 100k and 1M
rows of raw 768-dimension `f32`, with 20 Newsgroups as the public stand-in.

**Gold standard** (the owner's definition): full-precision raw embeddings, exact kNN, the full pipeline at default
parameters. Exact kNN at 100k is 1.5e13 operations, 29 to 56 s; at 1M it is 1.5e15, 48 to 94 minutes, run once and
kept (derived).

**Seed floor.** The gold run is repeated with 5 seeds. The spread of ARI between gold runs, of trustworthiness and of
noise share is the floor: a variant cannot be asked to agree with gold better than gold agrees with itself.

**Measures for every variant, against gold:**

| Measure | Definition |
|---|---|
| kNN recall at 15 | Share of gold's exact raw-space neighbours that the variant's graph contains. |
| Trustworthiness at 15 | Of the variant's 2-D map, judged against raw-space neighbours. |
| ARI | Variant labels against gold labels, on rows both keep. |
| Noise share | Difference from gold. |
| Small-topic recall | Share of gold clusters below 4 times `min_cluster_size` that have a variant cluster with Jaccard at least 0.5. |
| Time and peak memory | From the benchmark harness. |

**Pass rule:** ARI and small-topic recall inside the seed floor's range, trustworthiness within 0.02 of gold, noise
share inside the floor's range.

| Eval | Variants | Sets |
|---|---|---|
| E1 Reduction | Truncation to 512, 256, 128. PCA to 256, 128, 64, 50. | `min_dim`; whether truncation and PCA are allowed at all (planner rules 4, 5). |
| E2 Approximate kNN | `probes` 2 to 16; cell count at 1, 2 and 4 times √n. | `probes`, cell count (S3 runs this on fixtures; E2 repeats it on the owner's data). |
| E3 Fit on a sample | Sample share 50%, 25%, 10%, 5%, rest placed. | `fit_cap`, the smallest acceptable share (rule 6), `far_quantile`, the placement-label bar of 6.2. |
| E4 Duplicates | Real data with planted groups of exact and near copies at rising rates; `dup_eps` swept. | `dup_eps` default. |
| E5 Staleness | Fit on the oldest 50%, place the rest in time order in steps of 5%; at each step compare with a full rebuild. | The three thresholds of 2.13, from where ARI against the rebuild leaves the seed floor. |

Quantisation has no eval in v1. If E1 shows that no reduction passes, an `int8` eval on the same measures is the next
step.

## 7. Docs and examples

| File | Content |
|---|---|
| `README.md` | What it is, a 20-line quickstart that is also a doc test, the pipeline in one diagram, "no system libraries", link to docs.rs. |
| rustdoc | The API reference. Every public function has an example that runs as a doc test. |
| `docs/ALGORITHMS.md` | One section per part: the paper, where this differs from the reference implementation and why, the parameters. |
| `docs/TOPIC_MAPS.md` | The guide for the engine's use: the eight steps, what to persist, placing daily items and when to rebuild, the input report, advice for noisy data. Replaces `docs/TOPIC_MINING.md`. |
| `docs/SCALE.md` | The survey of 2.12, the planner's rules, and the eval results as they arrive. |
| `docs/PERFORMANCE.md` | Measured tables only: machine, commit, date, command. Replaces the two performance files, which hold no numbers. |
| `CHANGELOG.md`, `CONTRIBUTING.md`, `LICENSE`, `CODE_OF_CONDUCT.md` | Kept. `DEVELOPING.md` folds into `CONTRIBUTING.md`. |
| Deleted | `API.md`, `ALGORITHMS.md` (root), `PERFORMANCE.md`, `PERFORMANCE_OPTIMIZATIONS.md`, `VALIDATION_SUMMARY.md`, `OPEN_SOURCE_REVIEW.md`, `docs/ARCHITECTURE.md`, `hnsw_embedding_demo.png`. |

Examples, each under 100 lines, no extra dependencies:

| Example | Shows |
|---|---|
| `quickstart.rs` | Synthetic vectors to labels with `topic_map`. |
| `topic_map.rs` | Reads a raw `f32` file and a text file; writes the map, labels, tree, representatives and keywords as TSV. A 20-line plotting script sits beside it. |
| `segments.rs` | One transcript's passage vectors to segments. |
| `stability.rs` | Two seeds, then `compare`. |
| `place.rs` | Fit on the first half of a file, place the second half, print the drift measures. |
| `plan.rs` | Prints the plan and its notes for a given n, d, RAM and budget. |
| `progress_cancel.rs` | A progress bar on standard error and cancel on Ctrl-C through a flag. |
| `benches/pipeline.rs` | Plain `std::time` harness; prints one line per stage and peak allocation. No Criterion. |

## 8. Build stories

Each story lands with its tests and reference fixtures. `Control` and the guards are in from S1, not added at the end.
After S1, the stories S2, S3, S9, S10 and S11 touch separate files and can run side by side; the rest follow their
inputs. CI adds `missing_docs` and `cargo deny` from the other draft.

| # | Story | Done when |
|---|---|---|
| S0 | **Clean slate.** Delete the old source, dependencies, `build.rs`, `.cargo/config.toml` and the docs listed in 7. New `Cargo.toml` (edition 2024, checked minimum Rust version, correct repository URL), lints, CI on Linux, macOS and Windows with default features. | `cargo tree -e normal` lists the three dependencies of 4.2 and nothing that links a system library; the exact crate count is recorded. CI is green on three systems with no packages installed. |
| S1 | **Foundations, guards and the kernel decision.** `data.rs`, `guard.rs`, `error.rs`, `control.rs`, `rng.rs`, `linalg.rs`. Extend the probe: single-threaded kernel inside a Rayon loop over blocks, for `matrixmultiply` and `gemm` 0.19, on the M1 Pro and the x86 server. | Kernel, generator and guard bars of 6 pass. The block-parallel rates for both machines are in `docs/PERFORMANCE.md`, and the kernel is chosen by the rule in 4.2. |
| S2 | **K-means**, weighted. | K-means bars pass; determinism at 1 and 8 threads; one round at 100k by 768, k = 1,000 is timed and recorded. |
| S3 | **kNN graph.** Exact, partitioned, `from_parts`, the near-duplicate collapse and repair. Tune cell count and `probes`. | Both kNN bars pass on all fixtures; the chosen defaults and the recall they give are recorded; 1M by 768 is timed on both machines. If no setting up to 16 probes passes, the refinement pass of 2.4 is added and re-measured. |
| S4 | **Reduction.** Truncation and PCA. | PCA bar passes; 5M by 768 from a memory-mapped file is reduced to 256 with peak memory at most the working copy plus scratch, measured. |
| S5 | **Layout.** Fuzzy graph, curve fit, PCA start, optimiser. | Fuzzy-graph, curve and layout bars pass; identical bytes at 1 and 8 threads; 100k and 1M are timed. Question 9.3 is answered with numbers. |
| S6 | **HDBSCAN, exact path**, weighted. Prim, hierarchy, condense, selection, strengths. | Spanning-tree, exact HDBSCAN and duplicate-weight bars pass on blobs, moons and the digits layout. |
| S7 | **HDBSCAN, graph path, and the clustering space.** | Graph-path bar passes, or the k-d tree Boruvka is built instead (2.6). On the private noisy sample, clustering the 5-D layout and clustering the 2-D map are compared on noise share, cluster count and seed-to-seed ARI; the pipeline default is fixed from that and written into `docs/ALGORITHMS.md`. |
| S8 | **Centroids, topic tree, representatives.** | Ward bar passes; cuts are nested (tested); representative ids are members of their cluster and distinct; the default `diversity` is chosen from the private sample and recorded. |
| S9 | **Keywords.** | Keyword bar passes; 1M documents run without building a cluster-by-term matrix (checked by the allocation counter). |
| S10 | **Segments.** | Boundaries match the NumPy reference; excluded passages follow 2.11; on a labelled transcript set the method beats equal-length splitting on Pk (Beeferman and others 1999) and WindowDiff (Pevzner and Hearst 2002); defaults for `window`, `cutoff`, `min_len` are fixed from that run. |
| S11 | **Compare.** | ARI bar passes; a run compared with itself gives ARI 1 and all Jaccard 1; a relabelled copy gives the same. |
| S12 | **Place and staleness.** `MapModel`, `place`, `Drift`, `staleness`. | Placement layout bar and the pure-function property pass; a model survives `into_parts` and `from_parts` with identical placements; drift counts from two batches merge to the counts of one. |
| S13 | **Planner, `topic_map`, and the control audit.** Fit-on-a-sample goes through `place`. | The planner table passes; one call produces every output for all n rows, with the report; the cancel, progress and determinism properties of 6.3 pass for every public function; a `tracing` test subscriber sees one span per stage and no output on standard out. |
| S14 | **Scale and parity run.** 100k and 1M by 768, and 5M by 768 reduced to 256, on both machines, beside the Python timings from the coordinator's experiment. | Per-stage times and peak memory are in `docs/PERFORMANCE.md`; the memory target of 5.3 and the bars of 5.4 hold, or the stage is fixed and re-run; the planner's time constants and the 700 bytes per row are replaced by measured values. |
| S15 | **Evals E1 to E5** on the owner's data. | Each eval's table is in `docs/SCALE.md` with the seed floor; `min_dim`, `fit_cap`, `dup_eps`, `probes` and the staleness thresholds are set from them, or the owner is told which variant failed. |
| S16 | **Docs and examples.** | Every file in 7 exists; all examples and doc tests run in CI; `cargo publish --dry-run` passes. |
| S17 | **Accelerate decision (only if S14 triggers it).** | The condition in 4.2 is checked against S14's numbers and the outcome is written down either way. |

## 9. Open questions

Settled since round 1: the kernel decision rule (S1), bad rows (2.11), input that does not fit (2.12), engine-supplied
neighbours (`from_parts`).

**Technical, answered by a story or an eval:**

1. **Recall of cell-level probing.** Each cell shares one probe list, weakest for rows near a cell edge. If 0.90 is not
   reached cheaply, the choice is per-row probe lists or a refinement pass (S3, E2).
2. **Which space HDBSCAN runs on.** The 5-D layout (published practice), the 2-D map, or the high-dimensional kNN graph
   directly (S7).
3. **Optimiser for the per-epoch layout.** Plain steps or Adam; whether 200 epochs is enough at 1M; how long it takes.
   No number exists (S5).
4. **Getting "hundreds of small clusters".** Excess-of-mass or leaf selection, and whether `min_cluster_size` should
   scale with n (S7).
5. **Ward or average linkage for categories** (S8).
6. **Determinism across machines.** Same bytes across thread counts on one machine is the promise. Across Apple silicon
   and x86 only the quality bars hold.
7. **Segmentation quality.** No labelled transcript set is named (S10).
8. **Every eval threshold:** `min_dim`, `fit_cap`, `dup_eps`, `far_quantile`, the three staleness thresholds (S15).

**For the owner:**

1. **Parity bar wording (5.4).** Strict "no slower" on k-means conflicts with the pure-Rust kernel ruling. This spec
   uses the owner's own 2 to 4 times range there and strict parity elsewhere and end to end. Confirm or overrule.
2. **Small topics under sampling (2.12).** Fitting on a sample loses topics smaller than about `min_cluster_size`
   divided by the sample share. The plan therefore reduces dimension before it samples. If losing small topics at 5M is
   acceptable, sampling could come first and builds would be faster.
3. **Near duplicates before E4.** v1 ships collapsing exact duplicates only. If Reddit reposts already hurt today, E4
   should run before S7, not in S15.
4. **Excluded rows on the map.** They get NaN coordinates in the raw array (and `None` from the accessor). The
   alternative is (0, 0), which draws a false dot. Say if the engine's storage cannot hold NaN.
5. **RAM for the planner.** The caller passes it. Say if the crate should detect it itself, which means platform code
   or a dependency.
6. **Time budget.** The planner can only honour one after S14 records per-step constants. Until then a budget is
   ignored and the plan says so in its notes.
7. **Where the engine keeps the fitted working vectors.** `place` needs them. Either the engine stores the reduced copy
   (5.1 GB at 5M by 256) or it re-reduces from raw on each placement run (seconds, derived).
8. **Keywords boundary.** Term ids from the engine's tokeniser (this spec and the other draft agree), with a small text
   helper for public users. Stop list and languages are still the owner's call.
9. **The 16 GB server at full dimension.** 5M by 768 can only be the gold standard on a machine with more RAM; on the
   server it is always reduced. Confirm that gold runs at 100k and 1M are enough for E1.

## 10. Round 2: what changed and what I refuted

### 10.1 Accepted and changed

| Item | Change |
|---|---|
| Owner: keep placing new items | Round 1 dropped it; that was wrong for a daily-synced index. New 2.13: `MapModel`, `place`, neighbour-vote labels with a noise rule, categories from the tree, drift measures and the rebuild rule. |
| Owner: bad vectors are excluded and reported | Round 1 failed on the first bad row. New 2.11: five reasons, what every output gives an excluded or collapsed row, the report shape. |
| Owner question A | New 2.12: survey with published numbers and a decision per technique. |
| Owner question B | Answered in 10.3 and folded into 2.4, 2.12 and 2.13. |
| Owner question C | New 2.14: the planner; 6.4: the evals that set its thresholds. |
| Coordinator 7: parity bar | New 5.4, with one exception (below). |
| From the other draft | `Label` enum (extended with `Excluded`); random representatives for intruder checks; `missing_docs` and `cargo deny` in CI; the list of stories that can run in parallel. |
| Coordinator 1 to 5 | No change needed; the round 1 designs stand. |

### 10.2 Refuted or narrowed

| Claim | Position | Evidence |
|---|---|---|
| "Exclude and report" covers dimension mismatch. | Refuted for this one case. It stays an error. | The input is one flat buffer; a length that is not a multiple of `dim` cannot be pinned on a row, so there is nothing to exclude. |
| Each step no slower than the Python reference. | Narrowed. Strict for kNN, layout (seeded against seeded), HDBSCAN against `hdbscan`, and end to end. K-means is held to the owner's 2 to 4 times range. | scikit-learn's k-means runs on a tuned BLAS; the owner ruled a pure-Rust kernel and "simplest dependency story over the last 2 to 4 times". The `umap-learn` FAQ: multithreaded only "without a random seed". |
| The planner picks a quantisation. | Refuted for v1. No quantised path exists, so there is nothing to pick. | Published retention is for retrieval and varies by model: `int8` 90.79% to 100%, binary 74.77% to 96.45% (Hugging Face article). It needs a second kernel. Truncation to 256 already brings 5M by 768 to 5.1 GB. |
| `umap-learn`'s docs recommend PCA before UMAP. | Narrowed. The FAQ shows it as "a typical pipeline" and lists PCA "for very large or high dimensional datasets"; it gives no quality figures. | `umap-learn` FAQ. For EmbeddingGemma, truncation has published scores and needs no fit, so it comes before PCA. |
| Fit on a sample is the natural route to scale. | Narrowed. It is the third choice, after reduction. | Sampling removes small topics (2.12, arithmetic). The openTSNE example that samples 25,000 of 1.3M re-optimises all rows afterwards; it is a start position, not a finished map. |
| The k-d tree route for HDBSCAN. | Not adopted, but named as the fallback, and it is the safer route on exactness (2.6). | `fast_hdbscan` README; the kNN-edge spanning tree has no exactness guarantee. With fit-on-a-sample the 5M case need not arise. |
| Other draft: exact kNN up to about 200k. | Not adopted as a number. The threshold is set by S3. | 2·n²·d at 200k by 768 is 6.1e13 operations, 114 to 225 s (derived); cuML switches at 50,000. |
| Other draft: peak memory at most 1.5 times the input. | Not adopted. | Working memory does not scale with d: about 620 bytes per row (computed). At d = 64 that is 2.4 times the input; at d = 768 it is 0.2 times. A per-row bound is the right shape. |
| Other draft: `serde` feature, caller-passed thread pool, k-means‖, mini-batch mode, GLOSH, silhouette, NMI, average and complete linkage. | Not adopted. | None is needed by the eight steps of the brief or by the owner's rulings; each can be added later without breaking the API. Chapter boundaries passing through `segment` unchanged is the caller not calling it. |

### 10.3 Answers to the owner's questions, in short

- **A. Are there algorithms for 5M?** Yes, and the cheapest is not exotic: reduce the dimension first. Truncation to 256
  costs 1.5 points of MTEB on EmbeddingGemma (61.15 to 59.68, published) and turns 15.4 GB into 5.1 GB; PCA is the same
  idea for other models; sampling with placement is the fallback; quantisation is left out of v1. What it does to map
  and cluster quality on the owner's data is not published anywhere and is eval E1.
- **B. What does reference practice do at scale?** Three things, and none of them is quantisation.
  - **PCA first:** the `umap-learn` FAQ's typical pipeline (300+ dimensions to 50, then UMAP); openTSNE on 1,306,127
    rows by 50 components.
  - **Partition or sample:** cuML partitions the kNN step into clusters for data larger than device memory, and uses
    brute force below 50,000 rows; openTSNE embeds a 25,000-row sample and adds the rest; BERTopic's FAQ points to
    `low_memory`, to online topic modelling in chunks, and says "sufficient RAM is necessary" for millions of documents.
  - **A GPU:** `umap-learn` and BERTopic both send large jobs to cuML. cuML itself notes that a fixed `random_state`
    costs speed and memory and that NN-Descent is not reproducible.
  - At about 5,800 abstracts (the Alammar map the owner studied) none of this is needed, and the plan's first band is
    exact everything.
- **C. Can a machine check pick the method?** Yes: 2.14. Memory rules are arithmetic and can ship at once. The quality
  thresholds (`min_dim`, `fit_cap`, `probes`, `dup_eps`, staleness) come from evals E1 to E5, which do not exist yet and
  are specified in 6.4 against the owner's gold standard.

## 11. Sources read on 10 Dec 2026

| Source | Used for |
|---|---|
| EmbeddingGemma model card, `huggingface.co/google/embeddinggemma-300m` | Matryoshka sizes and MTEB scores by dimension. |
| "Binary and Scalar Embedding Quantization", `huggingface.co/blog/embedding-quantization` | Retention, memory and speed of `int8` and binary vectors. |
| `umap-learn` FAQ and `transform` page, `umap-learn.readthedocs.io`; `umap/umap_.py` on GitHub (master) | PCA as typical pipeline; seeded runs are single-threaded; the `unique` option; `transform` start position and epoch rule (lines 2313 to 2320, 4574 to 4582); fit epochs (lines 1902 to 1905). |
| cuML UMAP documentation, `docs.nvidia.com/cuml` | Brute force up to 50,000 rows; partitioned kNN for large data; reproducibility notes. |
| BERTopic FAQ and tips, `maartengr.github.io/BERTopic` | Memory advice, online topic modelling, cuML, PCA start for UMAP. |
| openTSNE "Embedding large data sets" example, `opentsne.readthedocs.io` | 1,306,127 rows by 50 components; 25,000-row sample, rest added from neighbours. |
| `hdbscan` prediction tutorial, `hdbscan.readthedocs.io` | Holding a clustering fixed for new points; "retrain your model periodically to avoid drift". |
| `fast_hdbscan` README, GitHub | Optimised for low-dimensional Euclidean data. |
| scikit-learn clustering guide, `scikit-learn.org`; `sklearn/cluster/_k_means_lloyd.pyx` on GitHub (main) | Mini-batch k-means quality; PCA before k-means; duplicates in DBSCAN; k-means assignment through BLAS `gemm` (line 201). |

Not reachable: Kobak and Berens 2019 (the paper behind the openTSNE example) returned a login redirect, so only the
openTSNE page is cited for the sampling figures.

## 12. Round 3: owner rulings of 10 Dec 2026 (afternoon), recorded by the coordinator

These override anything above that disagrees. "Owner" means Sarav said it; "coordinator" means it was recommended and
the owner did not object, and can still be overruled.

| # | Ruling | Source | Changes |
|---|---|---|---|
| R1 | The embedding model is **EmbeddingGemma 2** (`google/embeddinggemma-2`, 768 native, Matryoshka 512/256/128, text, image, video and audio in one vector space). New product indexes store 512. | Owner; backend `knowledge-indexing/findings.md` | Every eval runs on EmbeddingGemma 2 vectors. The first E1 run used EmbeddingGemma 1 by mistake and is void. |
| R2 | **Matryoshka truncation is the reduction. PCA reduction is dropped from v1**; v1 supports Matryoshka models only. | Owner ("if Matryoshka already provides that, why do we need that") | 2.12: `Reduction::Pca` goes; S4 is truncation only. The PCA *start* of the layout (2.5) stays, it is a different thing. On the void EmbeddingGemma 1 run, truncation beat PCA at every size anyway. |
| R3 | **The crate measures the machine itself** (total RAM, cores); the caller may pass a lower cap. | Owner | Open question 5 closed. Small per-platform code (sysctl on macOS, /proc/meminfo on Linux, GlobalMemoryStatusEx on Windows), no new dependency. |
| R4 | **Sampling only above a threshold**: below it every row is used. Order of fallbacks when the input does not fit: full, then the cheapest reduction that stays inside the seed floor in E1, sampling last. | Owner (agreed with 2.12) | Open question 2 closed: reduce first, sample last. |
| R5 | **Excluded rows** have no coordinates (NaN in the raw array, `None` from the accessor, null in Lance) and the `Excluded` label. | Owner ("null at least can be excluded") | Open question 4 closed. |
| R6 | K-means is held to the 2 to 4 times range, not strict parity with scikit-learn. | Coordinator | Open question 1. |
| R7 | Exact duplicates are collapsed in v1; E4 (near duplicates) runs early. Parenting questions are 3.6% exact duplicates ("what am I doing wrong?" 137 copies). | Coordinator, from data | Open question 3. |
| R8 | `place` does not need a stored reduced copy: truncation is a prefix of the stored vectors. | Coordinator, follows from R2 | Open question 7 closed. |
| P1 | **Pending: int8 working copy.** On the void EmbeddingGemma 1 run, per-dimension int8 stayed inside the seed floor (kNN recall 0.906 vs 0.908; ARI 0.56/0.80 vs floor 0.57-0.61/0.79-0.87) while truncation to 256 fell outside it (0.43/0.74), at a quarter of f32's memory. Being re-measured on EmbeddingGemma 2. If it holds, int8 enters v1 as the first fallback before truncation. It needs no second kernel: blocks are de-quantised into the f32 scratch and go through the same matrix multiply. | Coordinator, pending E1 on EmbeddingGemma 2 | 2.12's "Not in v1" for int8 is reopened. Build int8 last (after S13) so the decision can land first. |
| R9 | **P1 settled: int8 is in v1.** E1 on EmbeddingGemma 2 (parenting questions, scored against the full-vector run; yardstick = full vectors across seeds 1 to 4: kNN recall 0.909, ARI 0.58 to 0.59 all points, 0.93 to 0.95 clustered): int8 0.906 / 0.587 / 0.947 inside; f16 inside; Matryoshka 512 0.866 / 0.556 / 0.949 at the edge; 256 and 128 outside. 2-D map quality flat (0.89 to 0.90). | Owner, 10 Dec 2026 (evening); evidence `docs/system/knowledge-packs/topic-map-reduction-e1-gemma2-20261210.md` in the backend repo (commit e011a4d2e) | Planner fallback order when the input does not fit: **full, then int8, then Matryoshka 512, then sampling.** `min_dim` = **512**. CLU-T-0016 leaves the backlog. S15 reuses this E1 instead of rerunning it. |
| R10 | Stored vectors embedded with the **Document** prompt cluster as well as or better than the Clustering prompt (Lex podcasts). | Owner, same evidence | The engine clusters stored vectors without re-embedding. |
| R11 | An x86 machine is approved: one Hetzner cx43 through the backend's build-slot route (`make build-slot-up SLOT=clu-x86`), about EUR 0.03 an hour, USD 5 cap; run the S1 and S14 timings there; delete it about 5 minutes before an hour boundary when done, never because a command failed. | Owner, 10 Dec 2026 (evening) | Gate CLU-G-0001 resolved. |

| R12 | **HDBSCAN `min_cluster_size` defaults to a value that scales with n** (about n / 3,000, clamped to 10..100, so 50 at 163k), with `min_samples` 10; callers can override both. | Owner, 10 Dec 2026 (night) | The crate at 50 / 10 gives 501 clusters and 30.1% noise on the parenting questions, against about 550 in the Python pipeline at the same settings; at the old default of 10 it gave 1,871. S15 runs its evals at these settings. |
| R13 | **S15 runs on the 163k parenting set** (E2 to E5; E5 in post-time order from `questions.jsonl`) and reuses the owner's E1 (R9). The absence of a 1M owner dataset is recorded, not waited for. | Owner, same night | Open question 9 (gold at 100k and 1M) narrows to the 163k set. |
| R14 | **int8 scales are fixed at fit time and stored in the model**: per-dimension symmetric scales as in E1; rows placed later are quantised with the stored scales, so placement stays a pure function of (model, vector, seed). | Owner, same night | CLU-T-0016 design. |
| R15 | Overnight the lead may delete merged `clu-s*` branches and push local `main` to origin once the night's work is merged and tested. | Owner, same night | Housekeeping. |
| R16 | **Speed/quality presets: `Draft`, `Standard`, `Thorough`**, modelled on the search backend's recall mode. Targets: Draft about 0.85 to 0.90 kNN recall, Standard 0.95 to 0.98, Thorough 0.99 or more. **The default is `Draft`**: a first look at a large dataset should be fast; callers ask for more when they need it. Every preset's knobs stay overridable. | Owner, 11 Dec 2026 (morning) | Spec 5.4's single recall bar becomes a bar per preset. S15 found clusters stay inside the seed floor only at about 0.99 recall on the owner's data, so the default's clusters will be rougher; the per-preset agreement with the seed floor is measured and reported. |
| R17 | **`Thorough` may exceed the 5.3 memory target** (about 1,600 bytes per row on DBpedia for 0.99). The planner counts the real cost and says so in its notes; if the machine cannot fit it, it falls back to `Standard`. Draft and Standard stay inside 700 bytes per row + 0.5 GB. | Owner, same morning | 5.3 applies to Draft and Standard. |
| R18 | **Compressed codes in the neighbour search, both kinds as options**: 1-bit codes (the RaBitQ idea behind the backend's IVF_RQ; 192 bytes per row at 1,536 values, inside the memory target) for candidate generation in Draft and Standard, and an int8 copy for Thorough; candidates are re-ranked on the full vectors. Pure Rust, no new dependency. Goal: faster than `pynndescent` at matching recall. | Owner, same morning | Extends 2.x kNN; pynndescent's own speed comes from an 8-bit working copy. |
| R19 | **The preset also controls the layouts, and the interim layout rule of 5.2 is dropped.** Draft uses fewer epochs (about 80 instead of 200) and may skip the 2-D map when the caller asks; Standard and Thorough keep today's layouts. Measured times per preset replace the rule. | Owner, same morning | 5.2's "no slower than kNN at 1M" interim rule is withdrawn. |
| R19a | **Draft's epoch cut applies to the 2-D map only; its 5-D clustering space keeps 200 epochs.** The collapse at low epochs is a threshold in HDBSCAN's excess-of-mass selection, not a layout bug: on arXiv 200k a 191-point island splits off the root first, and once the remaining 199,809 rows' own stability exceeds the best selection inside them (between about 90 and 100 epochs) the whole set is kept as one cluster. Python hdbscan 0.8 does the same on the same layouts. 125 epochs collapsed at seed 3. Draft's saving comes from the kNN codes and the 2-D map at 80. A guard against one cluster taking most rows (like hdbscan's `max_cluster_size`) is a change of method left to the owner. | Lead, 11 Dec 2026, within R19's intent; the owner can overrule | S20. |
| R20 | Merged branch `clu-p1` deleted. | Owner, same morning | Housekeeping. |
| R21 | **HDBSCAN cluster selection gets full parity with the `hdbscan` library**: `max_cluster_size`, `cluster_selection_epsilon`, `allow_single_cluster` and `alpha`, with the library's semantics, checked against `hdbscan` 0.8 on fixtures. `topic_map` gets a default guard so one cluster cannot swallow most of the rows (the arXiv EOM flip of R19a), chosen by measurement. | Owner, 11 Dec 2026 ("implement that thing so that we have a max cluster size. Let's have a full parity") | S21. |
| R22 | **The goal is clusters people can use, not algorithmic efficiency.** Speed matters only as far as it keeps the tool usable; when a choice trades cluster usefulness for speed, usefulness wins. Defaults are judged by whether the clusters are meaningful (agreement with human labels, stability across seeds, no giant catch-all cluster) before time. | Owner, same day | Guides every later default, including S20's presets and S21's guard. |
| R23 | **The product calls the crate with `Quality::Standard`**; the crate's own default stays `Draft` for quick exploration. Standard's clusters sit at the seed floor on DBpedia and arXiv (S20). **Wrap-up**: after S21 and the 768 + 1-bit row land, merge, test, push `main`, delete the box and tag 0.4.0 (presets and the Draft default change behaviour); then integrate into the product and let real use drive further tuning. | Owner, 11 Dec 2026 | Polishing items (planner time constants, arXiv rerun on new code, stop-word scan, fmt) wait for product needs. |
