# Input Validation Summary

This crate validates inputs for all public APIs to ensure clear errors and predictable behavior.

## Clustering

- Validates non-empty data and consistent column counts.
- Rejects NaN / infinite values.
- HDBSCAN validates parameters (`min_cluster_size`, `min_samples`, `epsilon`, `alpha`).
- Cosine HDBSCAN rejects zero-norm vectors.

## Dimensionality reduction

- Validates non-empty data and consistent column counts.
- Rejects NaN / infinite values.
- Ensures `output_dim` is within bounds and at least 1.
- Ensures enough points are provided (>= 2).

## Grouping

`group_by_cluster` now accepts `Vec<Option<usize>>` and returns a `GroupedItems<T>` with:

- `clusters`: `HashMap<usize, Vec<T>>`
- `outliers`: `Vec<T>`

This prevents collisions between outliers and valid cluster IDs.
