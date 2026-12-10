# rzn_cluster v1 rewrite spec (independent draft)

Date: 10 Dec 2026. Written from `docs/FABLE-BRIEF.md`, the code and the other docs. `docs/SPEC-v1.md` was not read.

How to read the numbers:

- **measured** = run for this spec on 10 Dec 2026 on an Apple M1 Pro (8 cores: 6 performance, 2 efficiency; 32 GB), using
  `probe/gemm`. The brief names a 10-core laptop; no 10-core or x86 measurement exists yet.
- **computed** = exact arithmetic from sizes. Not a timing.
- **derived** = a computed operation count divided by a measured rate. A lower bound on a step, not a measurement of it.
- **published** = from the named paper or library documentation.

File and line references are to this repository at commit `41fd4d6`. References into dependency source are to the
versions in `Cargo.lock`, under `~/.cargo/registry/src/*/`.

## 0. Summary of decisions

| Topic | Decision |
|---|---|
| Shape | One crate, rewritten from scratch. Input is a borrowed row-major `&[f32]`. No `ndarray`, no `Vec<Vec<f64>>`. |
| Dependencies | Three: `matrixmultiply` (single-threaded kernel), `rayon`, `tracing`. About a dozen crates in total, against 153 today. No system libraries, no `build.rs`, no feature flags. |
| Matrix multiply | The kernel is always called single-threaded on one block; all parallelism is the crate's own Rayon loop over blocks. `matrixmultiply` is first choice, `gemm` is the fallback, decided by one measurement in story S1. |
| Apple Accelerate | Not in v1. The gain is inside the owner's "2 to 4 times" tolerance and Accelerate does not fit the block-parallel design. One function is the seam if this is revisited. |
| kNN graph | Exact for small n. For large n: partition with k-means, then exact search inside nearby cells. Replaces `hnsw_rs`. A caller may also supply its own graph. |
| Layout | UMAP written in the crate: PCA start, per-point updates applied once per epoch so the result does not depend on thread count. Replaces `annembed`. |
| Clustering | HDBSCAN written in the crate, run on a low-dimensional layout. Exact for small n; over a kNN graph for large n. Replaces `petal-clustering`. K-means kept and rewritten. GMM dropped. |
| Tree | Ward agglomeration of cluster centroids, cut at the requested counts, so levels are nested by construction. |
| Describe | Representatives by closeness to the centroid with a diversity penalty. Keywords by class TF-IDF over term ids. |
| Segments | TextTiling depth scores over passage embeddings. |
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
both and fixes the kernel choice (section 4.2).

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

**Fallback if the recall bar (6.2) is not met with `probes` up to 16:** add one NN-Descent refinement pass (compare each
point with its neighbours' neighbours). This is an open question (9.3), not part of the base design.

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
mode, is open (9.5).

### 2.6 HDBSCAN (`hdbscan/`)

HDBSCAN* (Campello, Moulavi and Sander 2013), required by the owner's ruling.

**Where it runs.** On a low-dimensional layout, not on the raw vectors. The pipeline default is a second layout from the
same kNN graph with `dim = 5`, `min_dist = 0` (the published BERTopic defaults, Grootendorst 2022, and the `umap-learn`
clustering guide), then Euclidean HDBSCAN on it. The function takes any `Vectors`, so clustering the 2-D map itself, or
other points, is the caller's choice.

- **Simpler alternative it beat:** cluster the 2-D map (one layout, clusters always look contiguous on the map). A 2-D
  layout with `min_dist = 0.1` tears and merges groups to fit the page. Which is better on the owner's data is not
  measured: open question 9.4, settled in story S6.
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

Ward against average linkage is open (9.7). m is hundreds in the brief; the m² matrix is 400 MB at m = 10,000
(computed), and the function returns an error above a stated limit instead of allocating more.

### 2.8 Representatives and keywords (`describe.rs`)

**Representatives.** Per cluster, pick `per_cluster` items greedily by "similarity to the centroid minus `diversity`
times the highest similarity to an item already picked" (maximal marginal relevance, Carbonell and Goldstein 1998).

- **Simpler alternative it beat:** the items nearest the centroid. On Reddit data these are often near-identical posts,
  which gives a naming model one example repeated.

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
(9.9).

### 2.10 Stability of two runs (`compare.rs`)

- Adjusted Rand index (Hubert and Arabie 1985) over all points, with noise as one class, and again over points that are
  not noise in either run.
- For each cluster in run A: the cluster in run B with the highest Jaccard overlap, and that overlap. This tells the
  caller which topics survived.
- Noise fraction of each run.

The two label lists must be aligned by the caller. **Simpler alternative it beat:** ARI alone, which gives one number
and cannot say which topics moved. **Not chosen:** optimal one-to-one matching (Hungarian algorithm): more code, and
splits and merges are better reported as they are.

### 2.11 What is dropped

| Dropped | Why |
|---|---|
| GMM | Full covariance is meaningless at d = 768 (1.3); no step of the pipeline uses it. |
| `Vec<Vec<f64>>` and `ndarray` entry points | The engine holds one `f32` buffer (1.4). |
| `utils` distances, `standardize_features`, `normalize_vectors`, `group_by_cluster` | Not used by the pipeline; `Labels` gives members directly. |
| `sample_size` | Returns a partial layout (1.3). The full layout is the product. |
| HNSW parameters, `annembed` parameters | The parts are gone. |
| Builders and positional functions | Replaced by plain parameter structs (3). |
| All BLAS features, `build.rs`, `.cargo/config.toml` | No system library is linked. |
| `plotters` examples | A font and image stack (`font-kit`, `core-text`, `gif` are in the lock file) to draw four pictures; examples write TSV. |
| Placing new points into an existing layout | Clustering runs once per index build (owner's ruling); a rebuild reruns it. |

## 3. Public API

Free functions over three value types. No traits to implement, no generics over float type.

```rust
// data.rs
pub enum Metric { Cosine, Euclidean }
pub struct Vectors<'a> { /* &'a [f32], n, dim, metric, row norms */ }
impl<'a> Vectors<'a> {
    /// Checks length, finiteness and (for cosine) zero rows once, in parallel. Computes row norms; never copies data.
    pub fn new(data: &'a [f32], dim: usize, metric: Metric) -> Result<Self>;
    pub fn len(&self) -> usize;
    pub fn dim(&self) -> usize;
}

// control.rs
#[derive(Default, Clone, Copy)]
pub struct Control<'a> {
    pub seed: u64,
    pub cancel: Option<&'a AtomicBool>,
    pub progress: Option<&'a (dyn Fn(Progress) + Sync)>,
}
pub struct Progress { pub stage: Stage, pub done: u64, pub total: u64 }
#[non_exhaustive] pub enum Stage { Partition, Neighbors, FuzzyGraph, LayoutInit, Layout, SpanningTree, Condense, /* ... */ }

// steps
pub fn knn_graph(v: &Vectors, p: &KnnParams, c: &Control) -> Result<KnnGraph>;
pub fn layout(v: &Vectors, g: &KnnGraph, p: &LayoutParams, c: &Control) -> Result<Layout>;
pub fn hdbscan(points: &Vectors, p: &HdbscanParams, c: &Control) -> Result<Clustering>;
pub fn kmeans(v: &Vectors, p: &KMeansParams, c: &Control) -> Result<KMeansFit>;
pub fn centroids(v: &Vectors, labels: &Labels) -> Result<Centroids>;
pub fn topic_tree(centroids: &Centroids, level_sizes: &[usize]) -> Result<TopicTree>;
pub fn representatives(v: &Vectors, labels: &Labels, p: &RepresentativeParams) -> Result<Vec<Vec<u32>>>;
pub fn keywords(docs: &TermDocs, labels: &Labels, p: &KeywordParams) -> Result<Vec<Vec<Keyword>>>;
pub fn segment(passages: &Vectors, p: &SegmentParams) -> Result<Vec<usize>>;   // start index of each segment
pub fn compare(a: &Labels, b: &Labels) -> Result<Stability>;

// one call: steps 1 to 5 of the brief
pub fn topic_map(v: &Vectors, p: &TopicMapParams, c: &Control) -> Result<TopicMap>;
pub struct TopicMap {
    pub graph: KnnGraph, pub map: Layout, pub clustering: Clustering,
    pub tree: TopicTree, pub representatives: Vec<Vec<u32>>,
}
```

Values:

| Type | Content |
|---|---|
| `KnnGraph` | `len()`, `k()`, `neighbors(i) -> &[u32]`, `distances(i) -> &[f32]`, `from_parts(...)`. |
| `Layout` | `dim`, `coords: Vec<f32>` row-major, `as_vectors() -> Vectors` (Euclidean). |
| `Labels` | `get(i) -> Option<u32>` (`None` is noise), `n_clusters()`, `members(c) -> &[u32]`, `noise() -> &[u32]`. Ids are 0..n_clusters in order of each cluster's smallest member, so they are stable. Built once; no `HashMap`. |
| `Clustering` | `labels`, `strength: Vec<f32>`, `persistence: Vec<f32>`. |
| `TopicTree` | Per level: the parent of each node of the level below, and node sizes. Level 0 is the clusters. |
| `Stability` | `ari`, `ari_without_noise`, `matches: Vec<(u32, Option<u32>, f32)>`, `noise_a`, `noise_b`. |

Rules:

- **Parameters** are plain structs with public fields and `Default`; callers write
  `LayoutParams { dim: 5, min_dist: 0.0, ..Default::default() }`. This beat builders: the four today are about 250 lines
  that add nothing a struct literal lacks.
- **One error type**, `#[non_exhaustive]`, with `Display` and `std::error::Error` written by hand: `Shape`, `Empty`,
  `NonFinite { row, col }`, `ZeroVector { row }`, `InvalidParam { name, reason }`, `TooFewPoints { need, got }`,
  `LengthMismatch`, `TooLarge`, `Alloc { bytes }`, `Cancelled`.
- **No panics.** `unwrap`, `expect` and `panic!` are denied by lint outside tests. `unsafe` exists only in `linalg.rs`,
  behind length checks. Large buffers use `try_reserve_exact` and return `Alloc`. Every parameter is validated before
  work starts.
- **Cancel.** The flag is read between blocks, cells and epochs; the function then returns `Error::Cancelled` and frees
  its work. **Progress** is called from the same points, at most once per block. A flag plus a callback beat a single
  callback returning "stop": the engine can cancel from another thread without waiting to be called.
- **Threads.** Functions run on the Rayon pool they are called from; a caller limits threads with its own
  `pool.install`. No thread-count parameter.
- **Determinism.** Same input, parameters and seed on the same machine give the same bytes at any thread count. Across
  CPU families the kernel's instruction set differs, so only the quality bars of section 6 are promised (9.10).
- **Logging.** One `tracing` span per stage at `info` with n, d, k and elapsed time; per-epoch and per-round detail at
  `debug`. Nothing is printed.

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
- The seam is `linalg::dots`. **What would change the answer:** story S12 shows that a full build at 1M by 768 on Apple
  silicon is in a slower order-of-magnitude class than the owner accepts, and the kernel is where the time goes.

## 5. Speed and memory targets

The owner's rule: only order-of-magnitude losses matter. So targets are classes, and the fail line is the next class up.
No full step has been measured yet; S12 records real numbers and they replace this table.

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
applies to this design. Their targets are set by their first measurement (S4, S5, S6) and then held as a regression
line. The acceptance rule until then: at 1M points none of them may take longer than the kNN step on the same machine.

### 5.3 Memory

The input is borrowed and never copied. Input sizes (computed):

| n by d | Bytes |
|---|---|
| 1M by 768 | 3.1 GB |
| 5M by 256 | 5.1 GB |
| 5M by 768 | 15.4 GB |
| 5M by 1,024 | 20.5 GB |

The last two do not fit a 16 GB server next to anything else. That is a limit of the brief's scale, not of this design;
see 9.2.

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
- **Target:** peak working memory at most 700 bytes per point plus 0.5 GB, checked in S12 with a counting allocator in
  the benchmark binary.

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
| Segments | A NumPy version of the same algorithm in `reference/` | Identical boundaries. Quality bar is set in S9 (9.9). |

### 6.3 Properties tested without a reference

- **Determinism:** each public function, same seed, 1 thread against 8 threads: identical output bytes.
- **Bad input:** generated cases (empty, one row, n below k, NaN, infinities, zero rows, all rows identical, half the
  rows duplicated, `dim` not dividing the length, every parameter at 0 and at its maximum) return an `Error` and never
  panic. Run under the test profile with overflow checks on.
- **Cancel:** with the flag already set, every long function returns `Cancelled` without doing a full block. With the
  flag set mid-run, it returns after at most one further block, cell or epoch.
- **Progress:** `done` never decreases and ends equal to `total` for every stage.

## 7. Docs and examples

| File | Content |
|---|---|
| `README.md` | What it is, a 20-line quickstart that is also a doc test, the pipeline in one diagram, "no system libraries", link to docs.rs. |
| rustdoc | The API reference. Every public function has an example that runs as a doc test. |
| `docs/ALGORITHMS.md` | One section per part: the paper, where this differs from the reference implementation and why, the parameters. |
| `docs/TOPIC_MAPS.md` | The guide for the engine's use: the eight steps, what to persist, advice for noisy data (noise rate, `min_cluster_size`, duplicates). Replaces `docs/TOPIC_MINING.md`. |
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
| `progress_cancel.rs` | A progress bar on standard error and cancel on Ctrl-C through a flag. |
| `benches/pipeline.rs` | Plain `std::time` harness; prints one line per stage and peak allocation. No Criterion. |

## 8. Build stories

Each story lands with its tests and reference fixtures. `Control` is threaded through from S1, not added at the end.

| # | Story | Done when |
|---|---|---|
| S0 | **Clean slate.** Delete the old source, dependencies, `build.rs`, `.cargo/config.toml` and the docs listed in 7. New `Cargo.toml` (edition 2024, checked minimum Rust version, correct repository URL), lints, CI on Linux, macOS and Windows with default features. | `cargo tree -e normal` lists the three dependencies of 4.2 and nothing that links a system library; the exact crate count is recorded. CI is green on three systems with no packages installed. |
| S1 | **Foundations and the kernel decision.** `data.rs`, `error.rs`, `control.rs`, `rng.rs`, `linalg.rs`. Extend the probe: single-threaded kernel inside a Rayon loop over blocks, for `matrixmultiply` and `gemm` 0.19, on the M1 Pro and the x86 server. | Kernel, generator and bad-input bars of 6 pass. The block-parallel rates for both machines are in `docs/PERFORMANCE.md`, and the kernel is chosen by the rule in 4.2. |
| S2 | **K-means.** | K-means bars pass; determinism at 1 and 8 threads; one round at 100k by 768, k = 1,000 is timed and recorded. |
| S3 | **kNN graph.** Exact, partitioned, `from_parts`. Tune cell count and `probes`. | Both kNN bars pass on all fixtures; the chosen defaults and the recall they give are recorded; 1M by 768 is timed on both machines. If no setting up to 16 probes passes, the refinement pass of 2.4 is added and re-measured. |
| S4 | **Layout.** Fuzzy graph, curve fit, PCA start, optimiser. | Fuzzy-graph, curve and layout bars pass; identical bytes at 1 and 8 threads; 100k and 1M are timed. Question 9.5 is answered with numbers. |
| S5 | **HDBSCAN, exact path.** Prim, hierarchy, condense, selection, strengths. | Spanning-tree and exact HDBSCAN bars pass on blobs, moons and the digits layout. |
| S6 | **HDBSCAN, graph path, and the clustering space.** | Graph-path bar passes. On the private noisy sample, clustering the 5-D layout and clustering the 2-D map are compared on noise fraction, cluster count and seed-to-seed ARI; the pipeline default is fixed from that and written into `docs/ALGORITHMS.md`. |
| S7 | **Centroids, topic tree, representatives.** | Ward bar passes; cuts are nested (tested); representative ids are members of their cluster and distinct; the default `diversity` is chosen from the private sample and recorded. |
| S8 | **Keywords.** | Keyword bar passes; 1M documents run without building a cluster-by-term matrix (checked by the allocation counter). |
| S9 | **Segments.** | Boundaries match the NumPy reference; on a labelled transcript set the method beats equal-length splitting on Pk (Beeferman and others 1999) and WindowDiff (Pevzner and Hearst 2002); defaults for `window`, `cutoff`, `min_len` are fixed from that run. |
| S10 | **Compare.** | ARI bar passes; a run compared with itself gives ARI 1 and all Jaccard 1; a relabelled copy gives the same. |
| S11 | **`topic_map` and the control audit.** | One call produces all five outputs; the cancel, progress and determinism properties of 6.3 pass for every public function; a `tracing` test subscriber sees one span per stage and no output on standard out. |
| S12 | **Scale run.** 100k and 1M by 768, and 5M by 256, on both machines. | Per-stage times and peak memory are in `docs/PERFORMANCE.md`; the memory target of 5.3 holds; no stage is in a worse class than 5.1 and 5.2 allow, or the stage is fixed and re-run. |
| S13 | **Docs and examples.** | Every file in 7 exists; all examples and doc tests run in CI; `cargo publish --dry-run` passes. |
| S14 | **Accelerate decision (only if S12 triggers it).** | The condition in 4.2 is checked against S12's numbers and the outcome is written down either way. |

## 9. Open questions

1. **Kernel rate under block parallelism.** Not measured: eight single-threaded `matrixmultiply` kernels side by side,
   and anything at all on the x86 server. S1 decides `matrixmultiply` or `gemm`. `gemm` 0.19.0 is also unmeasured.
2. **The top corner does not fit.** 5M by 768 is 15.4 GB and 5M by 1,024 is 20.5 GB of input on a 16 GB server. Options:
   the engine passes a memory-mapped slice (the API allows it, but the cell join reads rows in scattered order and will
   page); the engine passes shortened vectors; or the server corner is capped at about 5M by 256. Owner's call.
3. **Recall of cell-level probing.** Each cell shares one probe list, which is weakest for points near a cell edge. If
   0.90 is not reached cheaply, the choice is per-point probe lists or a refinement pass. Also open: whether 0.90 is the
   right bar, or whether only the downstream bars should count.
4. **Which space HDBSCAN runs on.** The 5-D layout (published practice), the 2-D map (one layout fewer, clusters match
   the picture), or directly on the high-dimensional kNN graph (no layout at all). Not measured on the owner's data; S6.
5. **Optimiser for the per-epoch layout.** Plain steps or Adam; whether 200 epochs is enough in this scheme at 1M and
   more; how long it takes. No number exists for any of these.
6. **Getting "hundreds of small clusters".** Excess-of-mass selection tends to keep large clusters; leaf selection gives
   small ones. Whether `min_cluster_size` should scale with n, and how much noise the owner's data produces, are
   unknown. A helper that assigns noise points to the nearest cluster above a similarity floor is left out of v1 until
   the noise rate is seen.
7. **Ward or average linkage for categories**, and whether "about 10" should be balanced in size.
8. **Keywords boundary.** Term ids from the engine's tokeniser, or text in and tokenising here. Whether to ship a stop
   list, which languages, and whether two-word terms are wanted.
9. **Segmentation quality.** No labelled transcript set is named. Candidates: podcast chapters, video chapters. If
   TextTiling does not beat the baseline clearly, the dynamic-programming method is the next candidate.
10. **Determinism across machines.** Same bytes across thread counts on one machine is the promise. Same bytes between
    Apple silicon and x86 would need a kernel without fused multiply-add differences; not proposed, but the engine
    should say if a server-built map must equal a laptop-built one.
11. **Bad rows.** v1 returns an error naming the first zero or non-finite row. For a 5M build the engine may prefer
    "exclude and report" so one empty document does not fail the run; that needs a rule for what an excluded row gets
    in each output.
12. **Does the engine supply its own neighbours?** If its search index can return k neighbours per row, step 1 is
    `KnnGraph::from_parts` and the largest stage disappears for that user.
13. **Thread-scaling oddity.** One 6-thread `gemm` run measured below the 4-thread run (257 against 297 GFLOP/s) on a
    machine that was not idle. S1 should measure on a quiet machine before any scaling figure is quoted.
