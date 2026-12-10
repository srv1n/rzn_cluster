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
