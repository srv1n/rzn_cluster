# Algorithm notes and measurements

## S10: Topic segments

Implementation: `src/segment.rs` (TextTiling on passage embeddings, spec 2.9). Reference: an independent NumPy version in `tests/reference/segment/make_reference.py` (float64, direct window means). `tests/segment.rs::boundaries_match_numpy_reference` compares 4 transcripts times 8 parameter sets (32 runs; bad rows, exact duplicates, bad first and last rows, `max_len` splits included) and requires identical boundaries.

Choices the spec left open: windows are cut short at the ends of the transcript; "nearest peak" stops where the walk stops rising (strictly); the standard deviation is the population one; a gap needs depth above 1e-9 as well as above the cutoff rule (identical passages otherwise give rounding noise as depth); `min_len` and `max_len` count kept passages; when two candidate boundaries are closer than `min_len` the deeper one wins (ties to the earlier gap), and a boundary closer than `min_len` to either end is dropped. Excluded rows (2.11) are skipped and never start a segment; exact duplicates are kept in place. Rows are compared as unit vectors under either metric.

### Quality evaluation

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

## S11: compare two runs (`compare.rs`, spec 2.10)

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

## S9: keywords (`keywords.rs`, spec 2.8)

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

## S6: exact HDBSCAN, weighted (`hdbscan/`, spec 2.6)

- Layout: `mst.rs` (weighted core distances, Prim over all pairs), `tree.rs` (edges to clusters: hierarchy,
  condensed tree, stability, selection, strengths, persistence), `mod.rs` (parameters, `hdbscan`, mapping
  nodes back to rows). The seam for the graph path (S7) is `tree::clusters_from_edges(weights, core, edges,
  min_cluster_size, selection, control)`: any edge list (a spanning tree, a forest, or a whole graph; edges
  that would close a cycle are skipped as in Kruskal), components left unjoined are joined at infinite
  distance. `mst::core_of` gives a weighted core distance from a sorted neighbour list, and `finish` maps
  node results to rows.
- Same definitions as `sklearn.cluster.HDBSCAN`: `min_samples` counts the point itself (the `hdbscan`
  library's value plus 1) and defaults to `min_cluster_size` (default 10); excess of mass keeps a cluster
  unless its children's summed stability is strictly larger; leaf selection takes the leaves of the
  condensed tree; the root is never selected (no `allow_single_cluster`, no `cluster_selection_epsilon`).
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

## S5: layout (`src/layout/`, spec 2.5)

UMAP (McInnes, Healy and Melville 2018) in four parts; reference `umap-learn` 0.6.0 (its default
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

## S8: centroids, topic tree, representatives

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

**Representatives.** Greedy maximal marginal relevance (Carbonell and Goldstein 1998) per cluster: first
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

## S12: placing new rows and staleness (`src/place/`, spec 2.13)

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
