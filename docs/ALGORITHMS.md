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
