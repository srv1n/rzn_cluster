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
