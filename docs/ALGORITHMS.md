# Algorithms

One section per part of the engine. Each has the paper (or the technique's source), where this crate differs from the
reference implementation and why, the parameters (with defaults), and the measurements that fixed them. Section
numbers `2.x` and `6.x` refer to `docs/SPEC-v1-fable.md`; its section 12 (owner rulings) overrides earlier text.
Timings and memory tables are in `docs/PERFORMANCE.md`; input that does not fit in memory is in `docs/SCALE.md`.

| # | Part | Code |
|---|---|---|
| 1 | Input guards | `src/guard.rs`, `src/data.rs` |
| 2 | Matrix-multiply kernel | `src/linalg.rs` |
| 3 | K-means | `src/kmeans.rs` |
| 4 | kNN graph | `src/knn.rs` |
| 5 | Reduction | `src/reduce.rs` |
| 6 | Layout | `src/layout/` |
| 7 | HDBSCAN | `src/hdbscan/` |
| 8 | Centroids and topic tree | `src/tree.rs` |
| 9 | Representatives | `src/describe.rs` |
| 10 | Keywords | `src/keywords.rs` |
| 11 | Topic segments | `src/segment.rs` |
| 12 | Compare two runs | `src/compare.rs` |
| 13 | Placing new rows and staleness | `src/place/` |
| 14 | Planner, `topic_map` and the control audit | `src/plan.rs`, `src/topic_map.rs` |

Every long function takes a `Control` (seed, cancel flag, progress callback). The same input, parameters and seed give
the same bytes at any thread count on one machine; every part below says how it keeps that.

## 1. Input guards (`guard.rs`, spec 2.11)

### Paper

None; the rules follow documented advice. `umap-learn` on its own `unique` option: more duplicates than `n_neighbors`
"can have the identical data points lying in different regions of your space. It also violates the definition of a
metric". scikit-learn on DBSCAN: compress the data "by removing exact duplicates".

### Where it differs from the reference implementation, and why

The references fail or silently proceed on bad rows; this crate excludes and reports them (owner's ruling: bad
vectors do not fail the run). One parallel pass before anything else.

| Reason | Test | Applies to | Treatment |
|---|---|---|---|
| `NonFinite` | Any NaN or infinity in the row, or a norm too large for `f32`. | Always | Excluded. |
| `ZeroNorm` | Norm at most `f32::EPSILON` times the median row norm. | Cosine | Excluded. |
| `Constant` | Largest minus smallest component at most `f32::EPSILON` times the largest magnitude (the signature of a failed embedding call). | Cosine, dim at least 2 | Excluded. |
| `ExactDuplicate` | Bytes equal to an earlier kept row (hash, then compare). | Always | Collapsed onto the first occurrence, which gains weight 1. |
| `NearDuplicate` | Distance to an earlier kept row at most `dup_eps`, read off the kNN graph. | `dup_eps > 0` | Collapsed the same way, then neighbour lists that lost entries are searched again against kept rows only. |

`ZeroNorm` and `Constant` are not applied to Euclidean input (the origin and the diagonal are ordinary points there).
Duplicates are collapsed with a weight rather than kept (more than k identical rows fill each other's neighbour lists;
in HDBSCAN their core distance is 0 and they form a clique cut off from everything else) or dropped (a topic made of
reposts would lose its mass). The weight counts in k-means sums, centroids, HDBSCAN core distances and cluster sizes,
not in the layout (part 6). The wrong flat-buffer length is `Error::Shape`, the one data condition that still fails.
Fewer than k + 1 distinct kept rows is degenerate: `topic_map` and `place` return every kept row as `Noise` at (0, 0).

What each row gets in every output: an excluded row is `Label::Excluded`, NaN coordinates (`Layout::get` is `None`),
strength 0, never counted, never a representative, skipped by `segment`, dropped from both runs by `compare`; a
collapsed duplicate takes its representative's label, coordinates and strength and counts through the weight.

### Parameters

`dup_eps` of `KnnParams`: default 0 (exact duplicates only) until eval E4 sets it; the report still counts neighbours
at distance 0 after rounding, so the size of the problem is visible from the first run (ruling R7: exact duplicates
are collapsed in v1). `InputReport` holds `rows`, `kept`, per-reason counts, the excluded rows with reasons, the
`duplicate_of` pairs and `degenerate`.

## 2. Matrix-multiply kernel (`linalg.rs`, spec 2.2)

### Paper

None. Everything heavy in high dimensions is dot products of a block of rows against a block of rows (k-means
assignment, exact kNN, kNN inside cells, the layout's start, centroids); one function does it, then distances come
from dots and stored norms.

### Where it differs from the reference implementation, and why

The kernel is `matrixmultiply` 0.3.11 called single-threaded on one block of at most 1,024 rows; the crate's own Rayon
loop runs blocks in parallel. Measured on the M1 Pro with `probe/gemm` (100k by 768 against 1,000, `f32`):

| Threads | Hand loop | `matrixmultiply` 0.3.11 | `gemm` 0.18.2 | numpy on Accelerate |
|---|---|---|---|---|
| 1 | 24 GFLOP/s | 85 | 94 | not run |
| 4 | 83 | 166 | 297 | not run |
| 8 (default) | 151 | 273 | 537 | 1,683 to 2,132 |

Per thread `gemm` and `matrixmultiply` are within 10%; the gap at 8 threads is `matrixmultiply` capping its own pool
at 4 threads, not a slower kernel. The hand loop is 3.5 to 3.9 times slower per thread and stays as the test oracle.
Block-level parallelism gives one threading model, results that do not depend on thread count, and a cancel and
progress check between blocks; one big multi-threaded call per step would tie the result bits to the thread count and
cannot be cancelled mid-call. `unsafe` is confined to this file.

### Parameters

None; block sizes are constants (1,024-row blocks, 4,096-row candidate cells).

## 3. K-means (`kmeans.rs`, spec 2.3)

### Paper

Lloyd (1982); greedy k-means++ seeding (Arthur and Vassilvitskii 2007; scikit-learn's variant with `2 + ln k` trials
per centroid); spherical k-means under cosine (Dhillon and Modha 2001).

### Where it differs from the reference implementation, and why

- Assignment is one kernel call per block. Centroid sums are taken in `f64`, one Rayon task per slice of dimensions,
  each summing rows in a fixed order, so the result does not depend on thread count.
- Weighted by duplicate counts. One run by default (`n_init` 1, scikit-learn's 10 would only add time); empty
  clusters are re-seeded with the point farthest from its centroid. For partitioning (part 4) it trains on a seeded
  sample for a fixed small number of rounds with cheap random seeding.
- Held to the 2 to 4 times range of scikit-learn's speed, not strict parity (ruling R6). Not chosen: `linfa-clustering`
  (needs `ndarray`, `f64` copies, 10 restarts) and mini-batch k-means (Sculley 2010; sampling for training saves the
  same with less code).

### Parameters

`KMeansParams { k: 8, max_iter: 300, tol: 1e-4 (times the mean per-dimension variance, scikit-learn's rule),
n_init: 1, init: None }`.

## 4. kNN graph (`knn.rs`, spec 2.4)

### Paper

Exact search by blocked dot products. Above `exact_below`, a partitioned join gives every row a first list: k-means
cells (part 3), each row searched exactly against its own cell and its 2 nearest other cells. NN-Descent (Dong,
Charikar and Li 2011) then improves the lists to convergence: each round, every node's neighbours and reverse
neighbours are joined with each other, on the idea that a neighbour of a neighbour is likely a neighbour.
Published precedent: cuML's UMAP uses brute-force kNN up to 50,000 rows and partitions larger data "at the cost of
accuracy"; `umap-learn` builds the whole graph with NN-Descent (pynndescent) from random-projection trees.

### Where it differs from the reference implementation, and why

pynndescent's local join is scattered single dot products (the hand-loop speed class of part 2), its parallel
updates are non-deterministic (cuML's documentation says so), and for vectors of 512 dimensions or more it runs its
early descent phases on an 8-bit copy of the rows (`progressive_build`), which our memory budget (spec 5.3) does not
allow beside the caller's input. The crate's version (`src/knn/descent.rs`, S19):

- **Start.** The partitioned join, not random-projection trees: it reuses the kernel and the k-means the crate
  needs anyway, and gives lists of `pool` entries (64 in S19; the preset's since S20) that are a good start (S18: 0.70 recall at 15
  on 1,536-d DBpedia with 2 probes and no refinement). Each row's probe cells come from the same pass that
  assigns it to its cell. Cells over 4 times the mean size are split with 2-means so one dense blob of
  near-duplicates cannot make the join quadratic.
- **Sampling, as pynndescent.** Each list entry `u -> j` gets a priority hashed from the pair and the round, and is
  a candidate of both `u` and `j` (forward and reverse). Each node keeps the `pool` candidates of lowest priority
  among its new entries (not joined yet) and, separately, among its old ones. A new forward entry that is kept
  becomes old; one not kept stays new for a later round.
- **Local join on the kernel.** The rows of a node's new and old candidates are gathered once into a block and one
  small kernel call computes new against new and new against old (a new set of 16 or more is split in two halves
  so the kernel computes each pair once). Every pair closer than the worse end's current last entry is proposed to
  both ends. This turns the scattered per-distance reads of the S3 to S15 refinement pass (and their per-distance
  de-quantisation of the int8 copy) into contiguous blocks.
- **Determinism.** Nodes are joined in batches of 32,768 in cell order. Within a batch every join reads the lists as
  they were at the batch's start; the proposals are then sorted by target and merged in parallel over disjoint
  lists. A list keeps the best `pool` ids it has seen, each at its smallest distance, ranked by (distance, id), so
  the result of a merge does not depend on the order proposals arrive in: same bytes at any thread count.
- **Stopping.** At most `refine` rounds (default 10), or earlier when a round changes fewer than 0.1% of all
  entries (pynndescent's `delta` 0.001).
- **The result.** The nearest `k` of each `pool`-long list, distances recomputed exactly from row differences.
  With near-duplicate collapse, a list that lost an entry is refilled from its own pool's kept nodes and searched
  again only when too few remain.

Cost: about `pool`² dot products per row over all rounds, so time grows a little slower than the square of
`pool`, and about 19 to 20 bytes per row and pool entry of working memory (the lists, one round's candidate sets
and the proposals); recall rises with it. In S19, 64 was the largest pool inside spec 5.3's memory target at
1M rows (numbers in `docs/BENCHMARKS.md`, S19), and against pynndescent at equal recall the step was slower (1.2
to 1.9 times), largely because the joins gathered full rows. S20's codes (below) shrink what is gathered. `refine: 0` returns
the partitioned join's own lists (`k` long).
The cell assignment is kept in the graph value (and its centroids, for `place`). `KnnGraph::from_parts` takes a
caller's own neighbours and skips this step.

### Compressed codes and the partition sketch (S20, rulings R16 to R18)

From S20 the cell search and the descent can compare compressed codes of the rows instead of the rows
(`KnnParams::codes`, `src/knn/codes.rs`); the lists are then re-ranked on the full rows, so the graph's
distances stay exact.

- **The map.** Every row (or its first `code_dims` values) is centred on the mean row, then put through
  three rounds of random signs, a random permutation and Walsh-Hadamard transforms on blocks of a power of
  two (up to 1,024; the width is padded to a multiple of 64). The map is orthogonal, so it keeps distances,
  and it spreads each row's energy evenly over its values, which a sign code and a single per-row scale
  need. Seeded from `Control::seed`; the mean is summed in `f64` over fixed chunks.
- **1-bit codes** (`KnnCodes::Bits`, Draft and Standard): the sign of each mapped value and the norm of the
  centred row. The angle between two centred rows is estimated from the bits that differ, `pi * h / B`
  (Charikar 2002; RaBitQ, Gao and Long 2024, uses the same sign code with an asymmetric estimator), and the
  distance from the two norms and that angle. A comparison is a popcount over `B / 64` words: 196 bytes per
  row at 1,536 values against 6,144 for the row. Before S20, the descent spent its time gathering rows from
  all over the input; with codes the gathered block is 32 times smaller.
- **int8 codes** (`KnnCodes::Int8`, Thorough): the mapped values as signed bytes with one scale per row,
  compared by `i8 x i8 -> i32` dot products (`linalg::dots_i8`). Decoding each gathered block into `f32` for
  the block kernel instead measured the same on arXiv (23.2 against 23.3 s), so only the integer path is kept.
- **Re-rank.** After the descent, the first `rerank` entries of each list (Draft and Standard: the whole
  pool) get their distances from row differences on the full rows and are sorted again; the nearest `k`
  are kept. A neighbour the codes ranked outside the pool is not recovered, so recall is set by the pool.
- **Partition sketch.** For rows of 256 values or more, the k-means cells are trained and assigned on the
  first 128 mapped values (a random projection of the centred rows) instead of the rows, then each cell's
  centroid is recomputed as the mean of its members' full rows, which `place` needs. On DBpedia 1M with
  1-bit codes at pool 32 this cut the partition from 17.8 to 2.5 s, and recall went from 0.8905 to 0.8974.
  Twice the cells (`cell_factor` 2, Draft and Standard) cost 5.6 s of partition but halve the cell search
  (14.4 to 7.9 s): 46.1 s in all against 50.7 s. If the guards would drop or merge a sketch row, the cells
  are trained on the rows instead.
- **Kernels.** `linalg::hamming` and `linalg::dots_i8` pick an AVX2 (or POPCNT) version at run time on x86
  and a plain loop elsewhere; all are integer sums, so every version gives the same bytes, and a unit test
  runs the plain loop beside the dispatched one on every architecture.
- **Determinism.** The codes are a function of the row, the mean and the seed; distances from codes are
  integer counts or integer dots turned into `f32` in a fixed order. Same bytes at 1 and 8 threads
  (`tests/presets.rs`).

**When 1-bit codes are used (`KnnParams::bits_min_dim`, 1,024 in every preset).** Fewer bits rank close
neighbours more coarsely, and the descent then stops on lists it cannot improve. Measured on this box
(`docs/BENCHMARKS.md`, S20), kNN seconds and recall at 15 against exact search at the same width:

| Data, width | 1-bit, pool 32 | 1-bit, pool 48 | Full rows, pool 24 | Full rows, pool 32 |
|---|---|---|---|---|
| arXiv 200k, 768 | | 9.9 s, 0.865 | 11.2 s, 0.956 | 13.6 s, 0.976 |
| DBpedia 1M cut to 768 | 36.3 s, 0.813 | 52.4 s, 0.887 | 68.9 s, 0.934 | 89.7 s, 0.957 |
| DBpedia 1M cut to 1,024 | 42.4 s, 0.851 | 56.4 s, 0.920 | 86.9 s, 0.933 | 105.2 s, 0.958 |
| DBpedia 1M, 1,536 | 48.2 s, 0.893 | 61.9 s, 0.949 | 108.3 s, 0.935 | 132.3 s, 0.957 |

At 768 values the codes stall: on arXiv the 48-entry pool reaches 0.865 in 9.9 s, where full rows reach
0.956 in 11.2 s; on DBpedia cut to 768 they are no faster than full rows at matching recall. From 1,024 the
codes reach a recall the full rows need about 1.5 times the time for (0.920 in 56 s against about 0.92 in
about 80 s), and at 1,536 about 2 times. So the presets use 1-bit codes from 1,024 values and full rows
below; `bits_min_dim` moves the cut (never below 256).

### Parameters

`KnnParams::default()` is `KnnParams::preset(Quality::Draft)` (S20): `{ k: 15, method: Auto, exact_below: 30,000,
cells: None (cell_factor 2 times sqrt of the kept rows), probes: 2, dup_eps: 0.0, refine: 10, pool: 16, bits_pool: 32,
codes: Bits, rerank: 0 (the whole pool), bits_min_dim: 1,024, code_dims: 0 }`. `Standard` sets `pool` 24 and
`bits_pool` 50; `Thorough` sets `codes: Int8`, `pool` 80 and `rerank` 32. The recall bar (at k = 15, at least 0.90
against the exact graph) is in `docs/PERFORMANCE.md`, S3; eval E2 set the target at about 0.99, and ruling R16 sets
one per preset (Draft 0.85 to 0.90, Standard 0.95 to 0.98, Thorough 0.99 or more); the presets are measured in
`docs/BENCHMARKS.md` (S20).

## 5. Reduction (`reduce.rs`, spec 2.12 and rulings R2, R4, P1)

### Paper

Matryoshka representation learning (Kusupati and others 2022): the first m values of the embedding are themselves an
embedding. The survey of options and the decision are in `docs/SCALE.md`.

### Where it differs from the reference implementation, and why

There is no reference. `Reduction::Truncate(m)` keeps the first m values of each row and re-normalises under cosine
(ruling R2: truncation is the reduction; PCA is not in v1). It is one sequential copy pass, the same at any thread
count; excluded rows stay excluded and row ids are those of the original input. `place` needs no stored reduced copy
(ruling R8): truncation is a prefix of the stored vectors, and new rows go through the model's reduction.

### Parameters

`Reduction::None`, `Int8` (part P1 below) or `Truncate(m)` with `1 <= m <= dim`. The planner chooses (rule 4: int8
first, then m not below `min_dim` 512, set by eval E1, ruling R9).

## 6. Layout (`src/layout/`, spec 2.5)

### Paper

UMAP (McInnes, Healy and Melville 2018); the PCA start by randomised subspace iteration (Halko, Martinsson and Tropp
2011); Adam (Kingma and Ba 2015) as the optional optimiser.

### Where it differs from the reference implementation, and why

Four parts; reference `umap-learn` 0.6.0 (its default
`compatibility_layout` path), fixtures from `tests/reference/layout/make_layout_fixtures.py`.

| Part | File | Same as `umap-learn` | Different, and why |
|---|---|---|---|
| Fuzzy graph | `fuzzy.rs` | `smooth_knn_dist` (binary search to `log2` of the neighbour count, 64 steps, tolerance 1e-5, `sigma` floor 1e-3 of the mean distance, `local_connectivity` 1) and `compute_membership_strengths`; symmetrised with `w + wᵀ − w∘wᵀ` in `f32`. | A `KnnGraph` does not list the point itself; `umap-learn` does. So the crate's `k = 15` is `umap-learn`'s `n_neighbors = 16`, and the target is `log2(k + 1)`. Means include the point at distance 0, as there. |
| Curve | `curve.rs` | Same target (300 points on `[0, 3 spread]`), least squares from (1, 1). | Levenberg-Marquardt with the exact Jacobian instead of scipy's `curve_fit`; about 40 lines, no dependency. |
| Start | `init.rs` | Scaled as a PCA start there: largest coordinate 10, Gaussian noise 1e-4, each axis mapped to [0, 10]. | Top components by randomised subspace iteration (Halko, Martinsson and Tropp 2011; 8 extra vectors, 4 iterations) on the block kernel; not the spectral start (spec 2.5 table). Components beyond the input's rank or dimension start as noise. |
| Optimiser | `optimize.rs` | Attraction and repulsion gradients, clip at 4, 5 negative samples per sampled edge, edges below `max / epochs` never sampled, linear step decay, 500 epochs up to 10,000 nodes and 200 above. | One epoch at a time: each point reads the previous epoch's positions and writes only its own (`uwot`'s `batch = TRUE`); an undirected edge pulls each end once per sample (both directions are in the graph), where `umap-learn` moves both ends for each direction. The sampling schedule is a function of the epoch (`floor((n + 1) w / max) > floor(n w / max)`), not a stored counter, so an edge costs 8 bytes. Random numbers come from the stream for (seed, stage, point, epoch). Same bytes at 1 and 8 threads. |

**Optimiser (open question 9.3).** Both plain steps (`Optimizer::Sgd`, `umap-learn`'s gradients, clip and
linear decay) and Adam (`Optimizer::Adam`, `umap-learn` 0.6's constants, step schedule and soft-clipped
repulsion) are implemented; plain steps are the default. Plain steps are stable under the per-epoch scheme
and pass every bar; Adam is neither clearly better nor clearly worse (better trustworthiness at 200 epochs
on 1M overlapping topics and on breast cancer, worse on digits, at 100k and at 500 epochs on 1M), at the
same cost per epoch. 200 epochs at 1M are not converged: 500 plain epochs raise sampled trustworthiness
by 0.013. Numbers in `docs/PERFORMANCE.md`, section S5.

**Weights of collapsed duplicates are not used by the layout.** The map shows distinct points. The fuzzy
graph is a per-point local metric and a copy of a point adds no distance to it; pulling a node's neighbours
harder because it stands for many rows would drag them into it, so a topic of reposts would shrink to a dot.
Weights count where mass matters (k-means, HDBSCAN core distances and cluster sizes). The PCA start is
unweighted for the same reason. Collapsed rows take their representative's coordinates; excluded rows get
NaN (ruling R5).

**For later stories (crate-internal).** `fuzzy::bandwidth(dists, k, global_mean)` and `fuzzy::membership`
give a new row's weights from its k distances (S12, `place`); `curve::fit(min_dist, spread)` the curve;
`optimize::run(Problem { head, tail: Some(fitted), graph, max_weight, keys, dim }, ...)` runs epochs with
the reference points fixed, negatives drawn from them, and each moving point's random stream keyed by
`keys` (a hash of the row's bytes for `place`).

### Parameters

`LayoutParams { dim: 2, min_dist: 0.1, spread: 1.0, epochs: None (500 up to 10,000 nodes, large_epochs above),
large_epochs: 80, learning_rate: 1.0, repulsion: 1.0, negative_samples: 5, optimizer: Sgd }`. The clustering space
uses `dim: 5, min_dist: 0.0` (part 7). `large_epochs` is the preset's (rulings R19 and R19a): the 2-D map runs 80
in `Draft` (the default) and 200 in `Standard` and `Thorough`; the 5-D clustering space runs 200 in every
preset. Epoch time is linear in the epoch count. `TopicMapParams::skip_map` (opt-in, off in every preset) skips
the 2-D map's epochs and returns its PCA start as the map.

**Why the clustering space keeps 200 epochs in Draft (S20, ruling R19a).** R19 first gave `Draft` 80
epochs for both layouts. On the 200,000-row arXiv sample (InstructorXL, 768 values) the 5-D layout at 80 epochs
gave HDBSCAN **2 clusters and 0% noise**, against 305 clusters and 56% noise for `Standard`. It repeated with seed
2, with `Standard`'s kNN graph (recall 0.951) at 80 epochs, and with a larger pool: the epoch count caused it,
not the graph. DBpedia 1M at 80 epochs did not collapse (936 clusters, against 1,008 for `Standard`).

The drop from about 290 clusters to 2 is a threshold in excess-of-mass selection, not in the layout. Nothing in
the optimiser switches on the epoch count: the step size decays linearly to 0 over the epochs, the negative
samples per edge are fixed, and the one epoch-dependent cut (edges lighter than `max_weight / epochs` are never
sampled, as in `umap-learn`) moves smoothly. The layouts at 80, 90, 100, 125 and 200 epochs look alike (spread
per dimension 3.4 to 1.3, median core distance 0.128 at 80 and 0.123 at 90). What they share is a **191-point
island**: in every layout the root of the condensed tree splits first into those 191 points and the other 199,809
(nothing falls out before), so the 199,809 become an ordinary cluster that selection may keep whole; the root
itself is never selected, its large child can be. That child is kept when its own stability beats the best
selection inside it. Python `hdbscan` 0.8 on the same saved layouts (`min_cluster_size` 67, `min_samples` 10):

| Clustering-space epochs | 80 | 90 | 100 | 125 | 200 |
|---|---|---|---|---|---|
| Large child: own stability | 307,264 | 291,939 | 264,995 | 239,049 | 165,309 |
| Large child: best selection inside it | 257,458 | 276,409 | 290,718 | 338,629 | 418,175 |
| Python `hdbscan` clusters | **2** | **2** | 291 | 273 | 319 |
| This crate's clusters (graph path) | **2** | 264 | 259 | 271 | 319 |

Both stabilities move smoothly with the epochs; the comparison between them flips between 90 and 100 epochs
for this seed (this crate's graph-path tree, which differs slightly from the exact one, keeps the clusters at 90).
With more epochs the topics inside the large child separate, so the stability below it grows while its own
shrinks. Where the flip falls depends on the seed, and the same comparison lower in the tree keeps one cluster of
about 7% of the rows that `Thorough` splits into many. `topic_map` at `Draft`'s kNN settings with the map at 80
(clusters; share of the rows in the largest cluster; ARI all / clustered against `Thorough`):

| Clustering-space epochs | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| 80 | **2; 99.9%** | **2; 99.9%** | |
| 100 | 288; 1.4% | | |
| 120 | 275; 6.8% | | |
| 125 | 278; 6.8%; 0.551 / 0.658 | 296; 1.3%; 0.597 / 0.932 | **2; 99.9%** |
| 150 | 261; 6.8%; 0.533 / 0.613 | 282; 7.0%; 0.550 / 0.640 | |
| 200 | 324; 1.5%; 0.646 / 0.940 | 317; 1.3%; 0.593 / 0.896 | 290; 7.3%; 0.553 / 0.670 |

(`Standard`: 305; 1.6%; 0.709 / 0.954. `Thorough` seed 2 against seed 1: 0.695 / 0.950.) So R19a's rule (the
fewest epochs that do not collapse, plus at least a quarter) gives 200: 125 collapsed with seed 3 and 150 kept
the 7% cluster with both seeds. `Draft`'s clustering space therefore runs `Standard`'s 200, and `Draft` saves
time only in the kNN step and the 2-D map. The partial flip still happened once at 200 (seed 3 above); how often
it reaches the 200-epoch runs of every preset is counted in `docs/BENCHMARKS.md` (S20). DBpedia 1M did not
collapse at any epoch count measured (80, 125, 200). Neither HDBSCAN implementation has a bug here. S21 (ruling
R21) added that guard: `topic_map` caps clusters at 50% of the rows (`max_cluster_size`, part 7), which ends the
collapse at every seed and epoch count tried (80 to 200) and keeps the 7% cluster where a seed finds it
(`docs/BENCHMARKS.md`, S21). The 200 epochs stay: with the guard, 80 to 125 epochs no longer collapse, but the
clusters agree less between seeds (0.68 to 0.71 on rows clustered in both, against 0.93 at 200). `tests/presets.rs` runs a 12,000-row synthetic
set at `Draft`'s settings and checks that it keeps many clusters; it cannot reproduce the arXiv collapse, which
needed real data.

### Measurements


**Bars (spec 6.2)**, `cargo test --release` (`tests/layout.rs`, `src/layout/tests.rs`):

| Bar | Result |
|---|---|
| Fuzzy graph within 1e-4 of `fuzzy_simplicial_set` on the same kNN | digits (36,614 edges) and cosine (95,286 edges): identical edge sets, every weight bit-identical (difference 0). |
| Curve within 1e-3 of `find_ab_params` | 36 pairs (`min_dist` 0 to 0.99 `spread`, `spread` 0.5 to 3): worst difference 3.2e-6 in `a`, 4.6e-6 in `b`. |
| Trustworthiness at 15 and 15-NN accuracy on the 2-D map at least `umap-learn`'s minus 0.02 (medians over seeds 0 to 4; each seed at least `umap-learn`'s worst minus 0.02) | See the table below. |

| Data (rows by dims, metric) | Trustworthiness, ours (Sgd / Adam) | `umap-learn` (spectral; PCA start) | 15-NN accuracy, ours (Sgd / Adam) | `umap-learn` (spectral; PCA start) |
|---|---|---|---|---|
| digits (1,797 by 64, Euclidean) | 0.9874 / 0.9865 | 0.9872; 0.9873 | 0.9878 / 0.9866 | 0.9872; 0.9878 |
| cosine (4,000 by 128, cosine, 12 directions) | 0.9658 / 0.9661 | 0.9657; 0.9656 | 1.0000 / 1.0000 | 1.0000; 1.0000 |
| breast cancer (569 by 30, standardised, Euclidean) | 0.9259 / 0.9286 | 0.9200; 0.9221 | 0.9561 / 0.9543 | 0.9578; 0.9578 |

20 Newsgroups needs a sentence-embedding model; neither the model nor the data set is cached on this
machine (no network download was made), so the second public data set is scikit-learn's bundled breast
cancer set, beside the synthetic cosine set. Trustworthiness is computed in Rust; it matches
`sklearn.manifold.trustworthiness` on `umap-learn`'s digits map to 1e-6 (`trustworthiness_matches_sklearn`).
15-NN accuracy is leave-one-out on the map, vote ties to the smallest label, the same in both languages.


## 7. HDBSCAN (`hdbscan/`, spec 2.6)

### Paper

Campello, Moulavi and Sander 2013 (the hierarchy, level sets, stability); McInnes and Healy 2017 (the accelerated
implementation, excess of mass and leaf selection); the graph path follows the idea of running the same tree code on a
kNN graph, with the exact cross-piece search of cuSLINK (Sao and Chung).

### Where it differs from the reference implementation, and why

The exact path (formerly S6):


- Layout: `mst.rs` (weighted core distances, Prim over all pairs), `tree.rs` (edges to clusters: hierarchy,
  condensed tree, stability, selection, strengths, persistence), `mod.rs` (parameters, `hdbscan`, mapping
  nodes back to rows). The seam for the graph path (S7) is `tree::clusters_from_edges(weights, core, edges,
  min_cluster_size, selection, control)`: any edge list (a spanning tree, a forest, or a whole graph; edges
  that would close a cycle are skipped as in Kruskal), components left unjoined are joined at infinite
  distance. `mst::core_of` gives a weighted core distance from a sorted neighbour list, and `finish` maps
  node results to rows.
- Same definitions as `sklearn.cluster.HDBSCAN`: `min_samples` counts the point itself (the `hdbscan`
  library's value plus 1) and defaults to `min_cluster_size` when that is given (ruling R12 sets both defaults
  otherwise; see Parameters); excess of mass keeps a cluster
  unless its children's summed stability is strictly larger; leaf selection takes the leaves of the
  condensed tree; the root is selected only with `allow_single_cluster`. The `hdbscan` library's other
  selection options are ported with its semantics (S21, below).
- Weights: core distance is the first distance at which the cumulative weight, the node's own included,
  reaches `min_samples`; cluster sizes and stability use weights. A node of weight w stands for w rows at
  mutual-reachability distance equal to its core distance from each other, so it counts as a group of w
  only between its core distance and the distance at which it joins anything else; joined exactly at its
  core distance it falls apart into single rows there.
- **Equal distances merge together.** All spanning-tree edges of one distance are applied as one step and
  every component they join becomes a child of one node (the level-set definition of Campello and others
  2013). scikit-learn's binary tree orders such merges by their position in the edge list. Mutual-
  reachability distances tie often (every edge dominated by a point's core distance takes that value: 209
  to 683 tied merges per fixture at `min_samples` 5 or 10, none at `min_samples` 1). The rule is needed for
  the duplicate-weight bar (copies of a row tie with each other and with their neighbours) and makes the
  hierarchy a function of the distances alone, whichever spanning tree was found. Measured effect against
  scikit-learn 1.9.0 (`tests/hdbscan.rs`, fixtures from `tests/reference/hdbscan/make_hdbscan.py`):

  | Setting | blobs | moons | digits 2-D | digits 5-D |
  |---|---|---|---|---|
  | EOM, defaults (ties) | ARI 0.9968, 7 = 7 clusters | 0.9987, 2 = 2 | 0.9971, 25 = 25 | 0.9991, 20 = 20 |
  | EOM, `min_cluster_size` 25, `min_samples` 5 (ties) | 0.9981, 6 = 6 | 1.0000, 2 = 2 | 0.9995, 15 = 15 | 0.9997, 12 = 12 |
  | EOM and leaf, `min_samples` 1 (tie-free) | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
  | Leaf, defaults (ties) | 0.8311, 17 against 18 | 0.9797, 25 = 25 | 0.9191, 57 against 59 | 0.9555, 53 = 53 |

  Leaf selection with ties is where scikit-learn's ordering shows: a tied merge of two small pieces can form
  a cluster that is born and dies at the same level (zero stability), which leaf selection then keeps (one
  such cluster in blobs). A NumPy reimplementation of the equal-distance rule applied to scikit-learn's own
  single-linkage tree gives the crate's partition exactly on all 20 fixture runs (`levelset_reference`).
- Strength: (density level at which the row left, capped at its cluster's highest level) divided by that
  highest level, where the highest level is the largest finite level among the cluster's own rows (points
  leaving it and children born from it); rows leaving at infinite density (copies with core distance 0) get
  1. scikit-learn's `max_lambdas` reads only the last contiguous run of a cluster's rows, and an infinite
  level would give every other member 0; the `hdbscan` library sorts first, as done here.
- Persistence: the `hdbscan` library's `cluster_persistence_`, stability divided by size times the largest
  finite density level of the tree, in [0, 1] (1 for infinite stability).
- **Many copies of one row.** A row with at least `min_samples` identical copies has core distance 0, its
  copies leave at infinite density and its cluster has infinite stability; excess of mass then prefers it
  and every sibling over their parents, and the clustering fragments. This is exact HDBSCAN: scikit-learn on
  the uncollapsed rows does the same (blobs with every 150th row repeated 12 times: 25 clusters and 1,551
  noise of 2,365 rows, against 7 and 127 without copies), and the crate matches its own uncollapsed run row
  for row. With 137-copy groups in real data (ruling R7) this will matter; the remedy (for example counting
  a node's own weight at most `min_samples` - 1 in its core distance) breaks equality with exact HDBSCAN on
  the uncollapsed rows and is a decision for the owner or S7.
- Determinism: Prim's next node is the smallest (distance, id); the parallel scan reduces by that key, and
  edges are sorted by (distance, a, b), so the result is the same at any thread count (tested at 1 and 8).


The graph path (formerly S7):


- `HdbscanParams::path`: `Auto` (default) clusters exactly up to `exact_below` kept rows (default 30,000,
  planner rule 7) and over a kNN graph above; `Exact` and `Graph` force one. `graph_neighbors` (default 2 times
  `min_samples`, at least `min_samples - 1`) and `graph_knn` (default `Auto`: the kNN step's own exact or
  partitioned choice) set the graph. The partitioned graph here uses 2 probes and NN-Descent on lists of k, not
  the kNN step's default pool: in a 5-D layout the cell search is already close (S19: the same clusters on
  DBpedia's 1M layout in 9.6 s instead of 29.9 s with the pool of 64; with no descent at all a graph-path bar
  fails).
- Steps (`graph.rs`): `knn_graph` of the points; core distance of each node from its sorted list
  (`mst::core_of`, weighted); mutual-reachability weight `max(core a, core b, d)` on every kNN edge; Kruskal
  (sort by (weight, a, b), union-find); the tree goes to the S6 code (`tree::clusters_from_edges`) unchanged.
  Same bytes at 1 and 8 threads (tested with the partitioned kNN).
- **Pieces are joined at their exact distance, not at infinite distance (a change from spec 2.6).** Spec 2.6
  joined the pieces a kNN graph leaves apart at infinite distance, on the reasoning that this only changes
  merges farther apart than every kNN edge. Measured, it changes the selection: a piece joined at infinity is
  a child of the root born at density 0, so its stability gains its size times the density at which exact
  HDBSCAN would have joined it, and excess of mass keeps the whole piece instead of the clusters inside it.
  On the 30,000-point 5-D mixture (2 pieces at every k from 10 to 40) it gave 2 clusters against the exact
  path's 38, ARI 0.005; on digits 2-D (`min_cluster_size` 25, `min_samples` 5) ARI 0.9475. More neighbours
  do not help (the pieces are real gaps), so the bar failed at up to 4 times `min_samples` neighbours.
  `join_experiment` (`src/hdbscan/graph_tests.rs`) compared three joins on every fixture: at infinity
  (spec), at the true nearest cross-piece edges (the kNN edges plus the exact tree), and every piece at the
  forest's largest edge (a cheap guess). Only the true edges gave ARI 1.0000 everywhere; the guess gave 0.83
  on digits 2-D. So `join.rs` finds them: Boruvka's algorithm over pieces, each round taking every piece's
  lightest mutual-reachability edge to any other piece, found by a branch-and-bound nearest-neighbour search
  in a k-d tree (leaves of 16, split at the median of the widest axis) that skips subtrees lying wholly in
  the searching node's piece and subtrees whose box, or smallest core distance, is already farther than the
  piece's best edge. The edges are exact, so with an exact kNN graph only edges inside a piece can differ
  from the exact tree. About 270 lines; it runs only when the graph has more than one piece; in high
  dimensions the box bound prunes little and the search approaches all pairs per round. This is the
  cuSLINK cross-component search the spec set aside as "more code"; the spec's other fallback, dual-tree
  Boruvka over the whole input, was not needed because the kNN edges inside pieces already meet the bar.
- **Bar (spec 6.2)**, `graph_path_bar` in `src/hdbscan/graph_tests.rs` (`cargo test --release`), at the default
  2 times `min_samples` neighbours, with both the exact and the partitioned kNN graph, three settings each
  (defaults; `min_cluster_size` 25 with `min_samples` 5; leaf), on blobs (2,200), moons (1,600), digits
  2-D and 5-D (1,797), a 30,000-point 5-D mixture of 40 Gaussians and a 20,000-point 5-D layout (`min_dist`
  0) of a 32-D mixture of 40 topics: worst ARI against the exact path **0.9998** (mixture, `min_samples` 5),
  every other run 1.0000; worst spanning-tree weight **1.000153** times exact (digits 2-D). Pieces joined:
  1 (blobs, moons), 11 to 16 (digits), 2 (mixture), 40 (layout). The same through the public function on the
  four S6 fixtures: `graph_path_matches_exact` in `tests/hdbscan_graph.rs`.
- **Neighbour count** (`neighbor_sweep`, exact kNN, worst over the fixtures and settings above):

  | Neighbours | Worst ARI | Worst weight ratio |
  |---|---|---|
  | 1 times `min_samples` | 0.9762 (digits 2-D leaf) | 1.00090 |
  | **2 times (default)** | **0.9998** | **1.00015** |
  | 3 times | 1.0000 | 1.00000 |
  | 4 times | 1.0000 | 1.00000 |

- **On real data**: the parenting questions' 5-D layout (160,837 nodes, below) clustered both ways at
  defaults (`CoreWeights::All`): exact 39.3 s, graph path 1.2 s (both under load 15 to 40); 1,912 clusters
  each, noise 60,952 against 60,932 rows, **ARI 0.9996, weight ratio 1.000367**; its 20-NN graph had 98
  pieces. The 2-D map: exact 33.4 s, 1,535 clusters each, ARI 0.9999, weight ratio 1.000104 (16 pieces).
- Cost: the layout kNN dominates. Neighbours scale with `min_samples`, and the kNN step's refinement pass
  (S3) is quadratic in k per row, so on the 160,837-node layout the whole call took 1.2 to 2.4 s at
  `min_cluster_size` 10 (k = 20), about 5 s at 25, 14 to 23 s at 50 and 46 to 54 s at 100 (k = 200).


#### Selection options of the `hdbscan` library (S21, ruling R21)

`HdbscanParams` has the library's (0.8.44) selection options, with its semantics under both rules; `tree.rs`
(`select`, `epsilon_search`) follows `get_clusters`, `_epsilon_search_fast` and `do_labelling` in
`hdbscan/_hdbscan_tree.pyx`:

- **`max_cluster_size`** (`None` = the library's 0, no limit): excess of mass, walking the condensed tree from
  the leaves up, keeps no cluster whose size at birth exceeds it; such a cluster takes its children's summed
  stability, as if they had won. Leaf selection ignores it, as the library does. With
  `allow_single_cluster` the root's size is the sum of its child clusters (the library's rule), not all rows.
- **`cluster_selection_epsilon`** (0 = none; Malzer and Baum 2020): after either rule, each selected
  cluster born at a distance below epsilon is replaced by its nearest ancestor born above it; a child of the
  root stays itself, or becomes the root with `allow_single_cluster`; clusters under a replacement are not
  searched again. It merges fine clusters; it never splits one.
- **`cluster_selection_epsilon_max`** (infinite = none; the library's newest option): excess of mass keeps no
  cluster born above this distance.
- **`allow_single_cluster`**: the root takes part in excess of mass (its "distance at birth" is the tree's
  largest distance, as in the library). When the root is the only cluster, it keeps only the rows that left
  it at its densest level, or at `1 / epsilon` or denser when epsilon is set; beside other clusters its own
  rows are noise. Both are the library's `do_labelling`.
- **`alpha`** (robust single linkage, Chaudhuri and Dasgupta 2010): mutual reachability
  `max(core(a), core(b), d(a, b) / alpha)` with core distances unscaled, as in the library's Prim, Boruvka and
  generic paths. The crate builds every edge at alpha times that scale, `max(alpha core(a), alpha core(b), d)`
  (same spanning tree; the exact and graph paths and the cross-piece join unchanged), then scales the tree back;
  an edge its core distances decided gets the core distance exactly, so ties with core distances survive.
- Not ported: `match_reference_implementation` and `cluster_selection_persistence` (which simplifies a binary
  condensed tree; the crate's merges at one distance are multi-way). The library sums children's stability in
  single precision (`cdef float subtree_stability`); the crate keeps double, so a cluster whose stability
  equals its children's within about 1e-7 may be decided differently.

**Parity check.** `tests/reference/hdbscan/make_selection.py` builds the condensed tree the crate builds
(mutual reachability with `min_samples` counting the point, scipy's spanning tree, merges at one distance
together) in the library's format and runs the library's own `compute_stability` and `get_clusters` on it with
the options. Where there are no ties (`min_samples` 1) it asserts that this tree equals the library's own
`condense_tree` of scipy's single linkage, so there the reference is the library end to end. 28 settings per
fixture (each option alone, the pairs that interact, all together, both rules, alpha 0.7 and 1.5, epsilon and
the size limit picked from the fixture's own tree so that each one changes the result) on blobs, digits 5-D,
a giant-child case (8 touching blobs and a far island: excess of mass keeps the large blob whole, 2 clusters,
96.8% in one, and splits it into 11 at a limit of 20% of rows) and one blob in noise (for
`allow_single_cluster`): **all 112 runs match the library label for label** on the exact path, and the alpha
and size-limit runs also on the graph path (`tests/hdbscan_select.rs`). The library run end to end
(`hdbscan.HDBSCAN(algorithm="generic")` with `min_samples` one lower) differs only by its tie order (ARI 0.83
to 1.0, recorded in `selection_expected.txt`), as scikit-learn's does above.

#### Duplicate weights in core distances (`CoreWeights`)

S6 left one question open: a node with at least `min_samples` copies has core distance 0, so its cluster has
infinite stability and excess of mass breaks up every cluster above it. Three rules, all with cluster sizes
and stability counting every row:

- `All`: copies count in every core distance, the node's own included. Equal to exact HDBSCAN on the
  uncollapsed rows (the duplicate-weight bar of 6.2 tests this rule explicitly).
- `OwnOnce` (**default**): a node's own copies count as one row for its own core distance; its neighbours'
  copies count in full.
- `Distinct`: no copies count in core distances (density over distinct points).

| Data | `All` | `OwnOnce` | `Distinct` |
|---|---|---|---|
| blobs + 11 copies of every 150th row (2,365 rows; 7 clusters, 132 noise without copies) | 24 clusters, 1,557 noise, ARI 0.105 against no copies | 7 clusters, 144 noise, ARI 0.9998 | 7, 143, ARI 1.0000 |
| Parenting 5-D, EOM, mean of 3 seeds | 1,918 clusters, noise 37.9%, seed ARI 0.621 (0.947 without noise) | 1,890, 37.5%, 0.622 (0.945) | 1,873, 37.1%, 0.624 (0.939) |
| Parenting 2-D, EOM, mean of 3 seeds | 1,587, 35.5%, 0.247 (0.769) | 1,558, 35.2%, 0.244 (0.770) | 1,543, 35.0%, 0.251 (0.803) |

On the parenting vectors 1,814 rows collapse onto 1,045 nodes, the heaviest of weight 48 (the 137 copies of
one title are not all byte-identical vectors), and only 13 nodes reach `min_samples` 10, so the rule moves
1.5% of the clusters and 0.4 points of noise; on the blobs case it decides whether the clustering survives.
`OwnOnce` is the default: it removes the infinite-stability spike (a repeated row is as dense as its
surroundings) while the copies still weigh as neighbours in other rows' density and in cluster sizes, which
`Distinct` drops; the two are within seed noise of each other on the parenting runs. Consequence: a group of
identical rows with no other neighbours is not a cluster by itself under `OwnOnce` (it is under `All`), and
the result no longer equals HDBSCAN on the uncollapsed rows; callers who need that set `All`.

### Parameters

`HdbscanParams { min_cluster_size: None, min_samples: None, selection: ExcessOfMass, path: Auto,
exact_below: 5,000, graph_neighbors: None (2 times min_samples, at least min_samples - 1), graph_knn: Auto,
core_weights: OwnOnce, max_cluster_size: None, cluster_selection_epsilon: 0, cluster_selection_epsilon_max:
infinite, allow_single_cluster: false, alpha: 1 }` (the selection options at the library's defaults). `topic_map` sets
`max_cluster_size` to `TopicMapParams::max_cluster_share` of the clustered rows, 50% in every preset (S21, ruling
R21): the guard against excess of mass keeping one cluster for nearly all rows (R19a). Measured in
`docs/BENCHMARKS.md`, S21: every share from 5 to 50% ends arXiv 200k's collapse at every seed and epoch count
tried, and 20% changed no other run (DBpedia 1M, the parenting set, arXiv samples of 20k and 5k); 20% removed every cluster of the README's three equal groups of 30 rows; 5% and 10%
broke up a cluster that every seed keeps at 5,000 rows. `cluster_selection_epsilon` cannot be the guard: it
only merges clusters upward, so a collapsed run stays collapsed. Unset sizes follow ruling R12 (`HdbscanParams::resolve`): `min_cluster_size` is
`round(n / 3,000)` clamped to 10..=100, n the clustered rows with duplicates counted (10 up to 31,499 rows, 54
at 162,651, 100 from 298,500), and `min_samples` is 10; an explicit `min_cluster_size` with no `min_samples`
keeps the library rule (`min_samples` = `min_cluster_size`); an explicit value always wins. In `topic_map` n
is the fitted rows (the sample, when the plan samples). The owner's measurement behind R12: at 50 / 10 the
crate gives 501 clusters and 30.1% noise on the 163k parenting questions, against about 550 in the Python
pipeline at the same settings; at the old default of 10 it gave 1,871. The choices of the clustering space, of
excess of mass, of `min_cluster_size` and of `CoreWeights` are measured below.

### Measurements


#### The clustering space (question 9.2): 5-D layout against the 2-D map

Data: the parenting questions, 162,651 by 768, EmbeddingGemma 2, cosine (private; only aggregates here).
Pipeline: `knn_graph` (defaults, k 15, partitioned; one graph with seed 0, 20.8 s) then `layout` with seed 0,
1 or 2 into either a 5-D layout with `min_dist` 0 or the 2-D map with defaults (`min_dist` 0.1), then
`hdbscan` on the layout's points (graph path, `min_cluster_size` 10). Seed ARI is `compare` between each pair
of seeds (three pairs), noise as one class and then over rows clustered in both. Input-space neighbour
agreement: of the clustered rows' 15 nearest neighbours in the original 768-D space, the share in the same
cluster (a check against the vectors themselves, independent of the space clustered). Command:
`RZN_S7_DATA=<questions.f32> cargo test --release --test hdbscan_graph -- --ignored --nocapture
clustering_space` (10 Dec 2026, M1 Pro, load 6 to 40).

| `OwnOnce`, `min_cluster_size` 10 | Clusters (3 seeds) | Noise | Largest cluster | Neighbour agreement | Seed ARI | Seed ARI without noise |
|---|---|---|---|---|---|---|
| **5-D, `min_dist` 0, EOM** | 1,883 / 1,889 / 1,899 | 37.0 / 37.6 / 37.9% | 1.1% | 0.714 / 0.710 / 0.709 | **0.613 / 0.631 / 0.621** | **0.934 / 0.950 / 0.952** |
| 5-D, leaf | 2,392 / 2,376 / 2,379 | 54.0 / 54.1 / 54.3% | 0.2% | 0.596 / 0.593 / 0.590 | 0.576 / 0.571 / 0.582 | 0.962 / 0.964 / 0.961 |
| 2-D, `min_dist` 0.1, EOM | 1,501 / 1,596 / 1,576 | 33.4 / 36.4 / 35.8% | 2.1% | 0.662 / 0.637 / 0.639 | 0.240 / 0.242 / 0.251 | 0.787 / 0.744 / 0.779 |
| 2-D, leaf | 2,324 / 2,350 / 2,342 | 58.5 / 59.2 / 59.0% | 0.1% | 0.409 / 0.405 / 0.407 | 0.225 / 0.226 / 0.223 | 0.810 / 0.819 / 0.817 |

**Default: the 5-D layout with `min_dist` 0** (spec 2.6 as written; the 2-D map stays for display). Clustering
the 2-D map is two and a half times less reproducible across seeds (ARI 0.24 against 0.62; 0.74 to 0.79
against 0.93 to 0.95 on rows clustered in both runs) and agrees less with the original vectors (0.64 to 0.66
against 0.71). It has about 2 points less noise and about 330 fewer clusters, with a largest cluster twice as
big: the map's tearing and merging decides which rows group, and it does so differently each seed. The 5-D
layout's 20-NN graph has 92 to 98 pieces, the map's 16 to 27; the graph path joins them exactly (above).

#### Excess of mass or leaf, and `min_cluster_size` (question 9.4)

Same pipeline, 5-D layout, `OwnOnce`, 3 seeds:

| `min_cluster_size` | EOM clusters | EOM noise | EOM seed ARI (without noise) | Leaf clusters | Leaf noise | Leaf seed ARI (without noise) | Agreement EOM / leaf |
|---|---|---|---|---|---|---|---|
| 10 | 1,883 to 1,899 | 37.0 to 37.9% | 0.61 to 0.63 (0.93 to 0.95) | 2,376 to 2,392 | 54.0 to 54.3% | 0.57 to 0.58 (0.96) | 0.71 / 0.59 |
| 25 | 739 to 759 | 29.7 to 31.3% | 0.69 to 0.72 (0.97 to 0.99) | 958 to 975 | 52.0 to 52.5% | 0.69 (0.98) | 0.81 / 0.72 |
| 50 | 381 to 405 | 29.9 to 33.9% | 0.70 to 0.79 (0.90 to 0.98) | 495 to 503 | 50.3 to 53.1% | 0.74 to 0.76 (0.98) | 0.83 / 0.77 |
| 100 | 194 to 204 | 32.4 to 34.0% | 0.76 to 0.82 (0.90 to 0.97) | 257 to 259 | 51.6 to 52.2% | 0.78 to 0.81 (0.99) | 0.85 / 0.79 |

- "Hundreds of small clusters" needs no special selection: excess of mass at `min_cluster_size` 10 already
  gives about 1,900 clusters on 160,837 rows. The count follows `min_cluster_size` closely: rows per cluster
  are 8.0 to 8.6 times `min_cluster_size` at every setting (85, 214, 412, 804), so a caller who wants about m
  clusters from n rows can set `min_cluster_size` near n / (8 m); a rule like this belongs in the planner
  (S13) and should be re-measured on the other corpora (E-evals) before it is fixed.
- Leaf selection gives 25 to 30% more clusters but leaves half of the rows as noise at every size, and
  agrees less with the original vectors; its clustered rows are slightly more reproducible. **Excess of mass
  stays the default.**
- Larger `min_cluster_size` is more reproducible and agrees more with the original vectors, with the least
  noise near 25. S7 kept 10 as the default (BERTopic's, spec 2.6); ruling R12 has since made it scale with n
  (Parameters above).


## 8. Centroids and topic tree (`tree.rs`, spec 2.7)

### Paper

Ward (1963); the nearest-neighbour chain algorithm (Murtagh 1983); the Lance-Williams recurrence (Lance and Williams
1967); scipy's `linkage` conventions for heights.

### Where it differs from the reference implementation, and why

Code: `src/tree.rs`, `src/describe.rs`; tests: `tests/tree.rs` (representative tests are there too);
reference: `tests/reference/tree/`.


**Centroids.** Per cluster, the mean of its kept rows in `f64`, each row weighted by its duplicate count
(spec 2.11), rows normalised first and the mean re-normalised under cosine. A collapsed duplicate is not
visited itself (its mass is in the weight of the row that stands for it) and excluded rows are skipped, so
`sizes()` is the weighted cluster size. One Rayon task per cluster, so the bytes do not depend on threads.

**Topic tree.** Ward's criterion on the centroids, weighted by size, by the nearest-neighbour chain
(Murtagh 1983) on a condensed `f64` matrix of Ward costs `S = 2 n_i n_j / (n_i + n_j) |c_i - c_j|^2`, updated
by the Lance-Williams recurrence `S(k, ij) = ((n_k + n_i) S(k,i) + (n_k + n_j) S(k,j) - n_k S(i,j)) / (n_k + n_i + n_j)`;
height `sqrt(S)`, scipy's convention. Each height is clamped to at least its children's, so a parent never
sorts before a child through rounding; each cut is "apply the first `m - c` merges", so cuts are nested by
construction (tested: every node's parent equals the cut above, and sizes add up). Memory is
`m (m - 1) / 2 * 8` bytes: **limit `MAX_TREE_CLUSTERS` = 10,000 clusters (400 MB)**; more returns
`Error::TooLarge` before any allocation. `level_sizes` must be strictly decreasing; entries not below the
number of clusters are dropped, so a small map gives fewer levels, not an error.

**Ward bar (spec 6.2), `cargo test --release --test tree`.** scipy's `linkage(method="ward")` takes
observations, not weighted centroids, so the reference (`make_tree_fixtures.py`) does two things:

- unit weights: scipy on the 150 points themselves;
- weights 1 to 5 (120 centroids): scipy on the points with centroid i repeated `w_i` times. Coincident points
  merge first at height 0; those `sum(w_i - 1)` zero-height merges are dropped and the rest are exactly the
  weighted Ward heights. Cuts come from `cut_tree` on the repeated set, read at each centroid's first copy.
- A brute-force numpy Lance-Williams on the weighted centroids (O(m^3), from the recurrence, no scipy) is
  asserted equal to scipy in the script (heights to 1e-9, partitions identical), so the fixture is checked
  two ways.

| Case | Worst relative height difference to scipy (bar 1e-4) | ARI of the cuts at 50, 10, 3 |
|---|---|---|
| unit, 150 centroids | 5.7e-8 | 1, 1, 1 |
| weighted, 120 centroids | 5.4e-8 | 1, 1, 1 |

(The fixtures store heights as `f32`, which is the 5e-8 floor.)

### Parameters

`centroids(v, labels)`; `topic_tree(centroids, level_sizes)` with `level_sizes` strictly decreasing (default in
`TopicMapParams`: `[50, 10]`); `MAX_TREE_CLUSTERS` 10,000.

## 9. Representatives (`describe.rs`, spec 2.8)

### Paper

Maximal marginal relevance (Carbonell and Goldstein 1998).

### Where it differs from the reference implementation, and why

There is no reference implementation of this selection; it is the greedy MMR rule as described below.


Greedy per cluster: first
pick = nearest the centroid, then `sim(x, centroid) - diversity * max sim(x, picked)`, ties to the lowest
row id. Candidates are the kept rows themselves: never an excluded row, never a collapsed duplicate (the row
standing for a group may be picked). `random` further members come from the cluster's remaining candidates
by a partial Fisher-Yates with the stream `(seed, Describe, cluster)`. Under Euclidean the similarity is
`-distance / r` with `r` the mean distance to the centroid. Tests: picks distinct, members, never excluded or
collapsed (cosine and Euclidean); `diversity` 0 equals the brute-force nearest-to-centroid list; seeded and
distinct random members; identical bytes at 1 and 8 threads; cancel; progress. A new `Stage::Describe`
(id 13) was added to `control.rs` for progress.

**Default `diversity` = 0.5 (A2).** Chosen on the private parenting-questions sample (162,651 rows by 768,
cosine, 160,837 kept after exact duplicates). HDBSCAN labels for it were not available, so the clusters are
the crate's k-means (cosine, 50 rounds, seed 1) at k = 100, 300 and 1,000. Ignored test:
`RZN_SAMPLE_VECTORS=... RZN_SAMPLE_TITLES=... RZN_SAMPLE_K=300 cargo test --release --test tree -- --ignored --nocapture diversity_sweep`.
Five picks per cluster; per diversity, averaged over clusters (all have at least 5 rows). "Dup-title picks" is
the share of picks whose title, after lower-casing and replacing every non-alphanumeric run by one space,
equals another pick's in the same cluster. "Coverage" is the mean, over up to 400 sampled cluster rows, of the
best cosine to a pick. Load average 5 to 16 during the runs.

| k | diversity | sim to centroid | pairwise sim | coverage | dup-title picks | clusters with a dup title |
|---|---|---|---|---|---|---|
| 300 | 0 | 0.9838 | 0.9790 | 0.9512 | 11.1% | 32.0% |
| 300 | 0.1 | 0.9837 | 0.9756 | 0.9520 | 6.1% | 17.7% |
| 300 | 0.2 | 0.9832 | 0.9722 | 0.9527 | 2.3% | 6.0% |
| 300 | 0.3 | 0.9827 | 0.9694 | 0.9530 | 1.2% | 2.7% |
| 300 | 0.5 | 0.9804 | 0.9618 | 0.9530 | 0.4% | 0.7% |
| 300 | 0.7 | 0.9735 | 0.9463 | 0.9516 | 0.0% | 0.0% |
| 100 | 0 / 0.3 / 0.5 / 0.7 | 0.9824 / 0.9812 / 0.9782 / 0.9700 | 0.9781 / 0.9673 / 0.9575 / 0.9396 | 0.9448 / 0.9468 / 0.9467 / 0.9448 | 10.4% / 0.4% / 0.0% / 0.0% | 34% / 2% / 0% / 0% |
| 1,000 | 0 / 0.3 / 0.5 / 0.7 | 0.9844 / 0.9835 / 0.9814 / 0.9759 | 0.9776 / 0.9698 / 0.9630 / 0.9504 | 0.9573 / 0.9588 / 0.9590 / 0.9582 | 10.9% / 2.3% / 0.4% / 0.1% | 29.3% / 6.0% / 1.1% / 0.2% |

Rule: the smallest diversity that keeps near-identical titles among the picks at or under 1% at every k
while coverage stays within 0.0002 of its maximum. Coverage peaks at 0.3 to 0.5 and falls at 0.7, where the
similarity to the centroid also drops by 0.01. At 0.3 the k = 1,000 run still shows 2.3% duplicate titles; at
0.5 it is 0.4%, at a cost of 0.003 of cosine to the centroid against diversity 0. The embeddings are
concentrated (the five nearest rows already have pairwise cosine 0.98), so the useful range of the penalty is
narrow. Re-check when S7's HDBSCAN labels are available; the sweep is one run per k.


### Parameters

`RepresentativeParams { per_cluster: 5, diversity: 0.5, random: 0 }`.

## 10. Keywords (`keywords.rs`, spec 2.8)

### Paper

Class-based TF-IDF (Grootendorst 2022, BERTopic).

### Where it differs from the reference implementation, and why


- Class TF-IDF as in BERTopic's `ClassTfidfTransformer` with default settings: score of term t in cluster c =
  (count of t in c / tokens in c) x ln(1 + A / count of t over all clusters), with A the mean token count per
  cluster. Noise and excluded rows are not a class and are not counted. Ties go to the lower term id.
- Input is term ids in a borrowed CSR (`TermDocs`). `TermIds::from_texts` is the helper for `&str` documents
  (lower-case, split on non-alphanumerics, stop list; ids by first appearance).
- No cluster-by-term matrix: one pass for per-term totals and per-cluster token counts, then each cluster is
  counted in a per-thread `u64` array of vocabulary size and cleared through the list of terms it touched. Memory
  is O(vocabulary x threads) plus the output.
- Reference: `bertopic` is not installed, so `tests/reference/keywords/make_keywords.py` reimplements its
  published `ClassTfidfTransformer` formula in numpy. Top 10 ids identical; all 3,093 non-zero scores agree.
- 1M documents x 20 tokens, 1,000 clusters, 50,000 terms, 8 threads: 0.19 s, peak extra heap 5.9 MB against
  195 MB for a matrix of `u32` counts (M1 Pro, load average 70 to 110 from other jobs).


### Parameters

`KeywordParams { top_k: 10 }`.

## 11. Topic segments (`segment.rs`, spec 2.9)

### Paper

TextTiling (Hearst 1997) on passage embeddings; evaluation by Pk (Beeferman and others 1999) and WindowDiff (Pevzner
and Hearst 2002).

### Where it differs from the reference implementation, and why


Implementation: `src/segment.rs`. Reference: an independent NumPy version in `tests/reference/segment/make_reference.py` (float64, direct window means). `tests/segment.rs::boundaries_match_numpy_reference` compares 4 transcripts times 8 parameter sets (32 runs; bad rows, exact duplicates, bad first and last rows, `max_len` splits included) and requires identical boundaries.

Choices the spec left open: windows are cut short at the ends of the transcript; "nearest peak" stops where the walk stops rising (strictly); the standard deviation is the population one; a gap needs depth above 1e-9 as well as above the cutoff rule (identical passages otherwise give rounding noise as depth); `min_len` and `max_len` count kept passages; when two candidate boundaries are closer than `min_len` the deeper one wins (ties to the earlier gap), and a boundary closer than `min_len` to either end is dropped. Excluded rows (2.11) are skipped and never start a segment; exact duplicates are kept in place. Rows are compared as unit vectors under either metric.

### Parameters

`SegmentParams { window: 1, cutoff: -1.0, min_len: 2, max_len: None }`, fixed on the evaluation below.

### Measurements


Data: 126 Lex Fridman episodes, 10,622 passages (about 340 words each, packed inside creator chapters, so a passage never straddles a chapter), 18.8 creator chapters per episode on average (episodes under 6 passages dropped; none was). 768-dimension EmbeddingGemma 2 vectors, two sets: the "Clustering" prompt and the "Document" prompt. Truth: a boundary wherever the creator chapter changes between consecutive passages. This data is private; only aggregate numbers are recorded here. Reproduce with `cargo test --release --test segment -- --ignored --nocapture quality` (reads `RZN_SEGMENT_DATA`, default the path of the experiment folder).

Metrics: Pk (Beeferman and others 1999) and WindowDiff (Pevzner and Hearst 2002), both with k = half the mean true segment length of the episode (floored at 1 passage), averaged over episodes; lower is better. Baselines: equal-length splitting into the same number of segments the method produced (the fair comparison), into the true number of segments, and one segment.

Protocol: even-numbered episodes tune, odd-numbered episodes are held out. Sweep: window 1, 2, 3, 4, 6; cutoff -2 to 1 in steps of 0.5; min_len 1, 2, 3, 4, 6; score = mean of Pk and WindowDiff averaged over both embedding sets on the tuning half.

Best setting per window (score, lower is better): window 1 0.2634 (cutoff -1, min_len 2); window 2 0.2800; window 3 0.2820; window 4 0.2936; window 6 0.2976. Larger windows lose here because the passages are already long (340 words) and chapters are short (about 4.5 passages); window 1 still uses the depth rule against both neighbouring peaks, so it is not a plain threshold on adjacent similarity.

Fixed from this run: `window` 1, `cutoff` -1.0 (a gap must be one standard deviation deeper than the mean depth), `min_len` 2, no `max_len`. The method then produces about 13 segments per episode against 18.8 true chapters.

| Embeddings | Set | Segments per episode | Method Pk | Method WindowDiff | Equal-length, same count Pk / WD | Equal-length, true count Pk / WD | One segment Pk / WD |
|---|---|---|---|---|---|---|---|
| Document | tuning half | 14.2 | 0.256 | 0.264 | 0.444 / 0.447 | 0.458 / 0.460 | 0.352 / 0.352 |
| Document | held out | 13.7 | 0.252 | 0.260 | 0.436 / 0.437 | 0.462 / 0.467 | 0.361 / 0.361 |
| Clustering | tuning half | 13.2 | 0.263 | 0.270 | 0.439 / 0.442 | 0.458 / 0.460 | 0.352 / 0.352 |
| Clustering | held out | 12.7 | 0.289 | 0.296 | 0.432 / 0.433 | 0.462 / 0.467 | 0.361 / 0.361 |

Result: on held-out episodes the method beats equal-length splitting on both metrics, by 0.14 to 0.18 absolute (about 34 to 42 percent lower error), and beats the single-segment baseline by 0.07 to 0.11. The earlier spec default (window 3, cutoff 0.5, min_len 3) was clearly worse (held-out Pk 0.334 to 0.343, about 20 segments per episode), so the fixed defaults matter. Absolute error is moderate (Pk about 0.25 to 0.29): chapters are short and creator chapter cuts are not always where the embedding changes. Document-prompt vectors segment a little better than Clustering-prompt vectors. Timing context: the sweep ran on a machine at load average 60 to 70.


## 12. Compare two runs (`compare.rs`, spec 2.10)

### Paper

Adjusted Rand index (Hubert and Arabie 1985); Jaccard overlap.

### Where it differs from the reference implementation, and why


- Adjusted Rand index (Hubert and Arabie 1985) from the sorted list of (class in A, class in B) pairs, so the
  contingency table is never built as a matrix and no hash map is used. Noise is one class of its own in
  each run; a second index drops rows that are noise in either run. Sums are exact integers (`u128`).
- Rows excluded in either run are dropped from both before anything is scored; noise fractions and cluster
  sizes are over the scored rows.
- For each cluster of A: the cluster of B with the highest Jaccard overlap, ties to the lowest id, `None`
  when no cluster of B shares a row. No one-to-one matching, so splits and merges show as they are.
- `Labels::from_labels` (in `data.rs`) builds `Labels` from stored `Label`s so callers can compare runs
  they kept from earlier.
- Reference: `sklearn.metrics.adjusted_rand_score`, fixtures in `tests/reference/compare/`; the largest
  difference over five cases is 5.6e-17 (bar 1e-9).


### Parameters

None: `compare(a, b)`.

## 13. Placing new rows and staleness (`src/place/`, spec 2.13)

### Paper

UMAP's `transform` (McInnes and others 2018, as implemented in `umap-learn` 0.6.0); the retraining advice of
`hdbscan`'s prediction guide ("retrain your model periodically to avoid drift").

### Where it differs from the reference implementation, and why


`place(model, fitted, new, params, control)` puts new rows on a fitted map without a rebuild; reference
`umap-learn` 0.6.0 `transform`, fixtures from `tests/reference/place/make_place_fixtures.py`.

**The model.** `MapModel::new(fitted, graph, map, labels, strength, ModelParams, control)` takes the fit's
working vectors, kNN graph, layout and labels; `ModelParams` adds the layout parameters, the reduction and
input dimension, the caller's name for the embedding model, the graph's `dup_eps` and the topic tree as plain
parent arrays (`tree[0][c]` is the level-1 parent of cluster `c`; S13 fills it). Everything is plain arrays in
`ModelParts` (`into_parts` / `from_parts`, which checks every length and range): per graph node its fitted
row, weight, map coordinates, label, strength and fit-time nearest-neighbour distance; the cells; the curve;
the fit's epochs, step size, repulsion, negative samples and optimiser; `k` and the graph's mean neighbour
distance (the bandwidth floor). The fitted working vectors are not stored: the caller passes them back
(`reduce` rebuilds them from the stored input, ruling R8).

**Cells, and fits without them.** A partitioned graph now keeps its cell centroids (`KnnGraph` holds them
beside `cells()`; crate-internal `cell_centroids()`). A graph without cells (the exact path, or the caller's
own neighbours through `from_parts`) of at most 30,000 nodes gives a model without cells, and `place`
searches every fitted row exactly: at 30,000 by 768 that is 46 MFLOP per new row, about three times the
search of a new row in a 1M-row model at 8 probes (9 cells of 1,000 rows, 14 MFLOP). Above 30,000 nodes `MapModel::new` builds √n cells with the partitioned graph's k-means
(crate-internal `knn::partition`), seeded by the control, so placing never scans a large fit row by row.

| Step | Here | `umap-learn` `transform` | Why |
|---|---|---|---|
| Neighbours | Per new row: its `probes + 1` nearest cells by centroid (default `probes` 8, as the fit), searched exactly; or all rows without cells. Candidates ranked by the block kernel keeping `k + 8`, then recomputed from the row difference and cut to `k`. No refinement pass (the model does not hold the fit's graph). | Its NN-Descent index, or all pairs for small data. | Each row's list depends on that row alone (spec 2.13 step 1). The recomputation makes the final list independent of how rows were grouped into kernel blocks and gives exact zeros for equal rows. |
| Same as a fitted row | Nearest distance at most the model's `dup_eps` (0: equal rows): fitted coordinates, label, strength. | Distance 0 gives weight 1 and the fitted coordinates. | Spec 2.11; with `dup_eps > 0` a row the fit collapsed as a near duplicate also lands on its representative. |
| Weights | The fit's bandwidth search (`rho` = nearest distance, target `log2(k + 1)`). | `local_connectivity - 1 = 0` (no `rho`), target `log2(n_neighbors)`, first neighbour left out of the sum. | Spec 2.13 step 3 says the fit's search. With `rho` the nearest neighbour has weight 1, so the largest weight is 1 for every batch: the sampling schedule (`max_weight` 1) does not depend on the batch. `umap-learn` divides by the batch's largest weight. |
| Start | Weighted mean of the neighbours' coordinates. | Same (`init_graph_transform`). | |
| Epochs, step | A third of the fit's epochs (166 for a fit of up to 10,000 rows, 66 above); a quarter of the fit's step size; the fit's optimiser. | 100 epochs up to 10,000 new rows, 30 above; a quarter of the step size. | The epoch count must not depend on the batch (spec 2.13 table). |
| Updates | Per-epoch summed gradients, fitted rows fixed, negatives drawn from all fitted rows, the random stream keyed by a hash of the row's working bytes. | Sequential updates, one seeded stream for the batch. | Same scheme as the fit (S5); the key makes a row's placement independent of its batch. |
| Cluster | Membership weights summed per label of the neighbours (duplicates' weights not counted, as in the layout); the largest sum wins, ties to the smaller cluster id, noise last. `Noise` when noise wins or the nearest fitted distance exceeds the `far_quantile` (nearest rank) of the winning cluster's fit-time nearest-neighbour distances. Strength: the winning share (0 for noise). | None (`hdbscan.approximate_predict` is the library route). | Spec 2.13 alternatives table. `far_quantile` defaults to 1 (the cluster's largest distance), provisional until eval E3. |
| Category | `MapModel::category(label, level)`: level 0 the cluster, level 1 its tree parent, and so on. | | No extra work per row. |

**S5's caution** (summed gradients can push a row out of a tight cluster): checked by
`rows_next_to_a_tight_cluster_stay_in_it`: four clusters of 300 rows at spread 0.01 in 16-D among 600
background rows, 200 new rows drawn from the clusters; the worst placed row lies 0.004 of the cluster's size
outside its cluster's box on the map (bar 0.1). The quarter step size keeps the summed pull of `k`
neighbours from overshooting.

**Pure function.** Neighbours, weights, start, random stream and epoch count depend only on (model, row,
parameters, seed), so placing A then B gives the same bytes as A and B together, in any row order, at any
thread count (`placement_is_a_pure_function`, with and without cells). Duplicate new rows collapse onto one
(identical bytes give identical placements anyway). The one batch dependence left is the cosine `ZeroNorm`
guard (spec 2.11), which is relative to the batch's median norm: a row within `f32::EPSILON` of that median's
scale from zero may be excluded in one batch and kept in another.

**Reduction.** New rows come at the model's input dimension and go through the model's reduction here
(`reduce`, then the guards again). The report keeps the original reasons of rows excluded before the
reduction and adds rows excluded by it (a prefix of zeros is `ZeroNorm`).

**Drift and staleness.** `Drift` holds integers only: rows placed, excluded and labelled noise, and the
sum of nearest-fitted distances in fixed point (units of 2^-32, each row rounded down), so `merge` is exact
and order-free and two batches merge to the drift of one (`placement_is_a_pure_function`). `staleness`
returns the placed share, the noise gap (placed noise share minus the fit's, per row, duplicates counted)
and the distance ratio (placed mean nearest-fitted distance over the fit's mean nearest-neighbour distance,
per row, a collapsed duplicate counting 0). None of the three thresholds has a default (eval E5):
`rebuild_recommended` is set only by thresholds the caller supplies, or by a hard reason. Hard reasons
(embedder, metric, input dimension, reduction) compare `StalenessThresholds::current`, the setup new rows
come from now, with `MapModel::setup()`.

**Neighbour recall without refinement** (`place::tests::cell_search_recall`, 20,000 fitted and 2,000 new
rows of 200 overlapping topics, 32-D cosine, 141 cells, against the same model searched exactly; recorded,
no spec bar): probes 2: 0.649, 4: 0.748, 8: 0.844, 16: 0.925, 32: 0.977. The fit's graph reaches 0.90 by its
refinement pass, which placement cannot run without storing the fit's graph in the model (60 bytes per row
at k = 15). On the real vectors of S3, per-row probe lists without refinement gave 0.929 at 8 probes. If E2
or E3 shows placed rows suffer, raise `PlaceParams::probes` (cost grows linearly, see `docs/PERFORMANCE.md`
S12) or store the graph and refine.

**Bars**, `cargo test --release --test place`:

| Bar | Result |
|---|---|
| Spec 6.2 placement layout: trustworthiness at 15 of the placed rows (rows `i % 3 == 2`, the others fitted) at least `umap-learn` `transform`'s minus 0.02; medians over seeds 0 to 4, every seed at least `umap-learn`'s worst minus 0.02 | digits: ours 0.9841 (fit and place), 0.9824 placed into `umap-learn`'s own fitted map; `umap-learn` 0.9842. Cosine: 0.9647, 0.9631; `umap-learn` 0.9631. Breast cancer: 0.9198, 0.9022; `umap-learn` 0.9048. |
| Spec 6.3 pure function | Batch A then B equals A and B together and the reversed row order, byte for byte (coordinates, labels, strengths), at 1, 4 and 8 threads, with cells and exact; drift of A merged with B equals drift of A and B. |
| Spec 6.3 fitted rows | Every fitted row of 2,500 (a duplicate included) placed back has its fitted coordinates, label and strength, with cells and exact. |
| S12 parts | `from_parts(into_parts(model))` equals the model and places identically; inconsistent parts are refused. |

The trustworthiness of placed rows uses only placed rows as queries and ranks among all rows; the Rust
function matches the fixture script's on `umap-learn`'s maps to 1e-5.


### Parameters

`PlaceParams { probes: 8, far_quantile: 1.0 (provisional until eval E3), epochs: None (a third of the fit's) }`;
`ModelParams` (layout parameters, reduction, input dimension, embedder name, `dup_eps`, tree parents);
`StalenessThresholds` (no defaults until eval E5).

## 14. Planner, `topic_map` and the control audit (`src/plan.rs`, `src/topic_map.rs`, spec 2.14, 3, 6.3)

### Paper

None; the planner is a set of rules over memory and operation counts. The reasoning for each is in `docs/SCALE.md`.

### Where it differs from the reference implementation, and why

No reference implementation exists for the whole pipeline (BERTopic is the closest: embed, UMAP, HDBSCAN, class
TF-IDF). Here it is one call that follows a plan, with every decision reported as a note.


**Machine (ruling R3).** `Machine::detect(ram_cap)` measures total RAM and cores with no dependency and no
`unsafe`: cores from `std::thread::available_parallelism` (it honours affinity and cgroup CPU quotas on Linux,
and does not change with the Rayon pool, so a plan is the same at 1 and 8 threads); RAM from `MemTotal` in
`/proc/meminfo`, lowered to the process's cgroup limit (v2 `memory.max` of the group named in
`/proc/self/cgroup`, then the root `memory.max`, then v1 `memory.limit_in_bytes`) on Linux, from
`/usr/sbin/sysctl -n hw.memsize` on macOS, and from PowerShell's `Win32_ComputerSystem.TotalPhysicalMemory`
on Windows (R3 names Windows; `GlobalMemoryStatusEx` would need `unsafe` FFI, so a child process it is;
untested here, no Windows machine). Elsewhere `total_ram()` is `None` and `detect` asks for a cap. A caller's
cap always wins when lower. `calibrate()` times the kernel as the crate uses it (single-threaded 1,024 by 768
blocks in parallel on the current pool, best of 3 rounds after a warm-up, about 0.2 s): 450 to 457 GFLOP/s on
the M1 Pro at load 7 to 10.

**Planner.** `plan(n, d, machine, budget, hints)` is a pure function (no clock, no probe; same inputs give the
same plan, notes included). Rules as spec 2.14 with R2 (no PCA: candidates are the full dimension, then the
Matryoshka sizes of `Hints` from the largest, not below `min_dim`) and R4 (sampling only above `fit_cap`;
at or below it every row is fitted even when nothing fits, and rule 6's note says so):

| Rule | Implemented as | Threshold (default) |
|---|---|---|
| 1 | Supplied neighbours: `knn: None` (and no reduction or sampling: the graph fixes the rows). Else fitted rows at most `exact_below`: `Exact`, else `Partitioned` with `probes`. | 30,000 and 8 (S3) |
| 2 | peak = working copy + `bytes_per_row` x fitted rows + cores x (gathered 1,024-row block + 4,096-row cell + one 1,024 x 4,096 output block) x 4 bytes, plus one placement chunk (32,768 rows: raw and reduced values, neighbour lists) when sampling. Working copy: the sample (fit x m x 4) when sampling; else n x m x 4 when truncating or when the input is not in RAM (`Machine::input_in_ram = false`, a memory-mapped file); else 0. Must be at most RAM less `reserve_bytes`. | 700 bytes per row, 2 GB reserve: **provisional** (S14) |
| 3 | Full dimension when rule 2 and the budget hold. | |
| 4 | Else the int8 working copy (part P1), then the largest allowed Matryoshka size, whichever first satisfies both (ruling R9); the note compares the full dimension's need with the limit. | `min_dim` 512 (E1, R9) |
| 6 | Above `fit_cap`: fit on `fit_cap` rows at the first size that fits; if none fits, the candidate (int8 or a size) that allows the largest sample (binary search, at least `k + 1`). | `fit_cap` 1,000,000: **provisional** (E3) |
| 7 | Fitted rows at most `hdbscan_exact_below`: `HdbscanPath::Exact`, else `Graph` (S7's `HdbscanPath`). | 30,000 (S6, S7) |
| 8 | Seconds from operation counts: kNN (exact `2 f^2 m`; partitioned: training, assignment, join over `probes + 1` cells, refinement at a quarter of the kernel rate) and the layout starts at `kernel_gflops`; two layouts at `epoch_core_seconds` per node and epoch; HDBSCAN at `pair_core_seconds` per pair (exact) or `graph_row_core_seconds` per row; one pass over the input at `copy_bytes_per_second`; placing the rest (search and a third of the epochs). `None` without a kernel rate; a budget without a rate is ignored with a note. | 1e-6, 4e-9, 1e-5, 5e9: **provisional** (S14) |

Every rule that fires adds a `PlanNote { rule, value, limit, text }` with the two numbers it compared, for
example `rule 4: full dimension needs 3.9 GB, 3.9 GB available; int8 working copy at 768 values (ruling R9),
1.6 GB`; a threshold at its provisional default says so in the note. With the input in RAM, truncation
costs memory (a copy where the full dimension needs none), so only time can make it worth it; with a mapped
input it shrinks the copy. A sampled fit at full dimension needs no copy of all rows (the rest are placed
chunk by chunk, read in row order), so above `fit_cap` the plan usually keeps full precision.

**`topic_map`.** Validate every parameter; plan (unless a `Plan` is given; the machine is measured unless
given; with a budget and no kernel rate, `calibrate` runs first); reduce or copy when the plan says so; draw
the sample when `fit_rows` is below the non-excluded rows (seeded partial Fisher-Yates over those rows,
stream `(seed, Place, u64::MAX)`, sorted, copied and truncated chunk by chunk through `reduce`, exactly as
`place` reduces new rows); then on the fitted vectors: `knn_graph` (the plan's method and probes), the 2-D
map, the clustering space (default `ClusterSpace::Layout` 5-D, `min_dist` 0, its seed mixed from the
control's; or `ClusterSpace::Map`), `hdbscan` with the plan's path (the one call, in `cluster`), centroids,
the topic tree, representatives and `MapModel::new` with the tree as parent arrays. A sampled fit then places
every other non-excluded row with `place` in chunks of 32,768 rows in row order (a placement depends on its
row alone, so chunking changes nothing) and merges coordinates, labels and strengths; representatives come
from fitted rows. `TopicMap::report` (`MapReport`) holds the input report (rows the reduction excluded added,
original reasons kept), the plan with its notes, `Origin::{Fitted, Placed, Excluded}` per row and the build's
own placement `Drift`.

- Degenerate input (fewer than `k + 1` distinct kept fitted rows, spec 2.11): every kept row `Noise` at
  (0, 0), excluded rows NaN, `TopicTree::default()` (no levels), no representatives, a model with no node
  (it places every new row as noise at the origin), `report.input.degenerate` = `NoRows`, `SinglePoint` or
  the new `TooFewRows { need, got }`. A fit step that still returns `TooFewPoints` (a near-duplicate
  collapse that leaves too few rows) takes the same path. Too little weight for `min_samples` or
  `min_cluster_size` is not degenerate: the map is built and every row is noise.
- Cluster ids run in the order of each cluster's smallest fitted row (with sampling a placed row can come
  first); the model, tree and representatives use the same ids.
- The model's fitted vectors for later `place` calls: `v` itself (no reduction, no sampling), else the rows
  marked `Origin::Fitted`, in row order, reduced with the plan's reduction (tested in
  `fit_on_a_sample_places_the_rest`: placing every row again reproduces the build's coordinates and labels).
- A caller graph (`TopicMapParams::neighbors`) skips the kNN step and is refused with a plan that reduces or
  samples.
- Progress: a stage that runs more than once (the two layouts' fuzzy graph, start and epochs; `Partition`
  when the model builds cells) is relayed cumulatively, so `done` never decreases and its total grows when
  the next run starts. Copying the sample reports `Reduce`, placing the rest reports `Place` in rows.
- S7's note on the layout kNN's refinement pass (quadratic in k): left as is. `HdbscanParams` has no knob for
  the graph path's `refine`, changing it means editing `hdbscan/` and re-running the graph-path bar, and at
  the S7 pipeline default (`min_cluster_size` 10, k = 20) the whole call took 1.2 s on 160,837 rows in S7
  (ruling R12's default at that size, 54 / 10, also gives k = 20).

**Control audit (spec 6.3), `tests/audit.rs`.** Every public function that takes a `Control` (k-means, both
kNN paths and the near-duplicate repair, `reduce`, `layout` with both optimisers, both HDBSCAN paths,
`representatives`, `place`, `MapModel::new` building cells, `topic_map` plain and sampled-and-reduced):
identical `Debug` bytes at 1 and 8 threads; progress at 8 threads never decreases per stage and ends at its
total; with the flag already set, `Cancelled` and no report with `done > 0`; with the flag set from the
progress callback at reports 1, 1/4, 1/2, 3/4 and the second-to-last, `Cancelled` with at most one further
unit of progress at 1 thread (0 for all but HDBSCAN, 1 there). The functions without a `Control`
(`Vectors::new`, `KnnGraph::from_parts`, `centroids`, `topic_tree`, `keywords`, `segment`, `compare`,
`staleness`, `plan`): identical bytes at 1 and 8 threads. 192 generated inputs (n 0 to 300 around k, d 1, 2
and 8, NaN, infinities, zero, constant and huge rows, half duplicated, all identical) under both metrics:
`topic_map` and `place` (13 inputs of the same dimension placed on each model) always `Ok`, excluded rows NaN, degenerate
ones noise at the origin. Every parameter at 0 and at its maximum (loop counts excepted; `tests/audit_params.rs`) through
`topic_map` and through each step: an error or a result, never a panic, also under the test profile with
overflow checks. A `tracing::Subscriber` written in the test, run alone in a child process (callsite interest
is global), sees exactly one info span per stage for a plain build (`topic_map`, `plan`, `guard` for the
input and the clustering space's points, `knn`, `fuzzy_graph`, `layout_init` and `layout` twice (map and
clustering space), `hdbscan` with `core_distances`, `spanning_tree` and `condense`, `centroids`,
`topic_tree`, `representatives`), plus `sample`, `place_rest` and `place` for a sampled build. A child
process running every public function prints nothing on standard output or error, and no print macro
appears in library code.

**Fixed in other modules by the audit:** `reduce` did one full block before reading a pre-set cancel flag
(added the check after the tracker starts); the near-duplicate repair search reported a second `Neighbors`
run within `knn_graph`, so `done` went back to 0 (new `Stage::Repair`, id 14); integer overflow with a
parameter at `usize::MAX` in `knn_graph` (`k + 1`), `hdbscan` (`graph_neighbors + 1`, `2 x min_samples`),
`representatives` (`per_cluster + random` capacity), `segment` (`g + window`, `2 x min_len`), `place`
(`probes + 1`) and `staleness` (`fit_rows + placed`): saturating arithmetic. Shared files: `Degenerate::TooFewRows`
(`guard.rs`), `TopicTree: Default` (`tree.rs`), `LayoutParams::validate` and `place::merged_report` made
crate-visible.


### Parameters

`TopicMapParams` (every field is documented in rustdoc): `knn`, `map`, `cluster_space` (default a 5-D layout with
`min_dist` 0), `hdbscan`, `level_sizes: [50, 10]`, `representatives`, `place`, `embedder`, `plan`, `machine`,
`ram_cap`, `budget`, `hints`, `neighbors`. `PlanLimits` holds the planner's thresholds (listed in `docs/SCALE.md`).

## S14: the partitioned kNN search, organised by the cell searched (`src/knn/join.rs`)

The S14 parity run found the partitioned kNN step 2 times slower than `pynndescent` at 100k by 768
(`docs/PERFORMANCE.md`, S14). A profile of the step showed a third of its time gathering rows, a third in the
per-search distance recomputation, and the kernel running small, masked blocks. The search was organised by
home cell: each home cell gathered, for every cell any of its rows probed, that whole cell again, and joined
it with the few of its rows that probed it (tens of rows against hundreds), then recomputed the found
distances after every such join. Same algorithm (spec 2.4 with S3's per-row probe lists), now organised by
the cell searched:

- Each row's `probes` nearest other cells are found first (one kernel pass of the rows against the
  centroids), then inverted: per cell, the rows that probe it, ascending.
- Each cell is gathered once and joined in one pass with every row that searches it (its own rows and the
  rows probing it), in blocks of 1,024 rows; a row's list from each cell is merged into its list by
  (distance, id). That order is total, so the merged lists do not depend on the order cells finish in.
  Cells run in parallel in batches of at most 2^18 (row, cell) pairs, which bounds the results held
  before the merge.
- Lists are ranked by the kernel's distances throughout; each final list's distances are recomputed once
  from the row differences (`polish`, eight-lane sums, the same formula as the refinement pass) and
  re-sorted. Before, they were recomputed after every join, with a sequential sum.
- The refinement pass visits rows cell by cell (rows that share neighbours one after another, so their
  rows are read close together in time) and puts the lists back in node order; each row still reads only
  the previous lists, so the result is unchanged by the order.

Sampled recall on the S14 set at 100k is 0.9902 before and after (0.9994 at 1M after), and every
bar of `cargo test --release` passes; the bytes still do not depend on the thread count (`tests/audit.rs`).
Scratch per thread: one gathered cell (at most four times the mean cell size), one gathered block of
1,024 rows and one output block, as spec 5.3 assumed.

## S14: other changes from the parity run

- **Exact HDBSCAN threshold 5,000 (was 30,000).** `HdbscanParams::exact_below` and
  `PlanLimits::hdbscan_exact_below` default to 5,000. On S6's 5-D blobs the exact path (O(n²) Prim) took
  1.8 times the hdbscan library at 5,000 points, 5 times at 10,000 and 18 to 22 times at 20,000 to 30,000.
  The graph path took 0.7 to 1.4 times the library at those sizes and found the same 37 clusters
  (`docs/PERFORMANCE.md`, S14). This supersedes the 30,000 given for rule 7 and `exact_below` above. The
  kNN step's own `exact_below` (rule 1, 30,000) is unchanged.
- **Planner constants.** Rule 2 uses 600 bytes per fitted row, measured. Rule 8's time estimate counts
  the kNN step's kernel work (centroid training, assignment, the joins) at `kernel_efficiency` (0.7) of
  the calibrated rate, plus the refinement pass, the layouts' fuzzy graph and start, the layout epochs and
  HDBSCAN. Each term uses a constant measured at 1M (`docs/PERFORMANCE.md`, S14).
- **Layout start.** The subspace iteration's transpose runs in 32 by 32 tiles. The 1M profile had the plain
  loop, which writes with a stride of the block length, as most of the start's time. The values are
  unchanged.

## P1: int8 working copy (`reduce.rs`, `data.rs`, `linalg.rs`, spec 12 rulings R9 and R14)

### Paper

Scalar quantisation of embeddings, as surveyed in Hugging Face's "Binary and Scalar Embedding Quantization" (retrieval
figures). The case for topic maps is the owner's eval E1 on EmbeddingGemma 2: per-dimension int8 stays inside the
seed-to-seed floor of the full vectors on every measure (kNN recall@15 0.906 against 0.909; ARI 0.587 and 0.947
against floors of 0.583 to 0.593 and 0.933 to 0.951). Numbers and source are in `docs/SCALE.md`, section 2.

### Where it differs from the reference implementation, and why

- **Symmetric, per dimension, max-abs.** `scale_j = max |x_j| / 127` over the kept rows; codes -127..=127; per
  dimension and symmetric as in E1 (ruling R14). Max-abs never clips a fitted row, so the worst error of a fitted value
  is half a step. Under cosine rows are unit-normalised before quantising (E1's vectors were unit length), so the
  scales describe directions, not norms.
- **Scales fixed at fit time** (R14) and stored in the model (`ModelParts::int8_scales`, format version 2). New rows
  are quantised with them (`quantise`), not with scales of their own batch, so a placement does not depend on what else
  arrived with it. Values past a stored scale's range clamp to ±127.
- **No int8 kernel.** Rows are de-quantised a block at a time into the `f32` scratch that `gather` already fills, and
  the block goes through the same `matrixmultiply` call (`linalg::dequantise`, `Vectors::gather`). The article's
  speed-ups come from int8 arithmetic; here int8 is for memory only, and the code path after the gather is the `f32`
  one. Rows read one at a time (centroid sums, distance refinement, representatives) are de-quantised into a small
  per-task buffer.
- **Excluded rows** are stored as code -128, which reads as NaN, so the guards exclude them on the copy exactly as the
  `f32` copy's NaN rows; the input report keeps the original reasons.

### Parameters

`Reduction::Int8` (no parameter). `PlanLimits::int8` (default on) lets the planner choose it. `quantise(v, scales, c)`
quantises with given scales; `MapModel::int8_scales()` returns a model's. Rule 8's estimate counts two passes over
the input for int8 (one for the scales, one for the codes) at S14's `copy_bytes_per_second`.

## S15: defaults set by evals E2 to E5 (`docs/SCALE.md`, section 4)

The evals ran on the owner's 162,651 parenting questions (EmbeddingGemma 2, 768-d). Each was scored against an
exact-kNN gold pipeline, with the seed-to-seed spread of gold as the floor. The parts' algorithms are unchanged. These
defaults changed:

- **`KnnParams::probes` and `PlanLimits::probes`: 8 to 16.** At 8 probes the graph's recall at 15 is 0.980, and every
  pipeline seed fell below the floor on ARI (mean 0.612 against 0.662 to 0.692). At 16 (recall 0.991) the mean ARI is
  0.671, inside the floor. The kNN step costs about a third more. The recall bar of spec 6.2 (0.90) is far too low
  for clusters to stay inside the floor; about 0.99 is needed on this data. `PlaceParams::probes` stays 8 (not
  measured).
- **`StalenessThresholds::default()`: `max_placed_share` 0.02** (previously no threshold had a default). A map built
  on the oldest half and fed newer questions in time order left the floor of a full rebuild between 2.0% and 3.9%
  placed rows. The noise gap and distance ratio did not move with it, so they keep no default.

Measured and kept:
- `dup_eps` 0: every value tried lowered small-topic recall on real data.
- `far_quantile` 1: lower quantiles were never better by more than 0.002 ARI.
- `fit_cap` 1,000,000: no sampled fit, down to 50%, stayed inside the floor, so E3 gives no other value; sampling
  stays a last resort.

`min_dim` 512 came from E1 through P1. The eval harness is `benches/evals.rs` (runs, labels and maps) with
`benches/evals.py` (scores).
