# Performance Optimizations

This document summarizes concrete optimizations applied in the library.

## Clustering

- `vec_to_array2` now validates row lengths and pre-allocates a single flat buffer.
- `group_by_cluster` pre-allocates cluster buckets based on observed sizes.

## Dimensionality reduction

- Sampling path avoids cloning entire datasets.
- HNSW insertion uses references to the original vectors to avoid extra copies.
- Embedding conversion uses `as_slice` when possible to avoid intermediate allocations.

## Utilities

- `normalize_vectors` and distance functions compute in a single pass.
- `slice_to_array2` provides a direct path for contiguous input.

## Future ideas

- `f32` support for embeddings (memory reduction)
- SIMD-accelerated distance kernels
- Criterion benchmarks to track regressions
