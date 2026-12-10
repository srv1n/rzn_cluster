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
