# Changelog

All notable changes to this project will be documented in this file.

## Unreleased

- Added HDBSCAN/K-means/GMM parameter structs and builders.
- Added cosine distance support for HDBSCAN.
- Changed cluster assignments to `Option<usize>` to avoid outlier collisions.
- Added `GroupedItems` for grouping with explicit outliers.
- Added ndarray-based APIs for clustering and reduction.
- Added topic mining example and docs.
- Added CI, LICENSE, CONTRIBUTING, CODE_OF_CONDUCT, and docs.
