# Performance Notes

This document provides practical guidance for performance tuning.

## Key levers

### HDBSCAN
- Increase `min_cluster_size` or `min_samples` for faster runs on noisy data.
- Use cosine distance only with normalized embeddings.

### K-means
- Runtime scales with `n_clusters`, `n_dims`, and `n_iters`.
- Use fewer clusters and fewer iterations for quick previews.

### GMM
- More expensive than K-means because of covariance estimation.
- Consider reducing dimensionality first for large embeddings.

### Dimensionality reduction (HNSW + annembed)
- `ef_construction` and `max_connections` trade quality vs time.
- `k_neighbors` affects graph size and embedding quality.
- `nb_grad_batch` and `nb_sampling_by_edge` trade quality vs speed.

## Suggested presets

- **fast_preview**: low `k_neighbors`, low `ef_construction`, fewer gradient batches.
- **balanced**: defaults.
- **high_quality**: higher `ef_construction`, more neighbors, smaller `grad_step`.

## Memory tips

- Prefer contiguous storage when possible (`Array2` inputs).
- Avoid duplicating large embedding arrays.
- Use sampling for large corpora to explore parameters quickly.
