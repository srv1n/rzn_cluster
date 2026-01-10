# Algorithms Guide

This document describes the algorithms exposed by `rzn_cluster` and how to choose between them.

## Clustering

### HDBSCAN

Hierarchical Density-Based Spatial Clustering of Applications with Noise.

**Use when:**
- The number of clusters is unknown.
- Clusters have irregular shapes or varying densities.
- You want explicit outlier detection.

**Key parameters:**
- `min_cluster_size` (min points per cluster)
- `min_samples` (density threshold for core points)
- `epsilon` (distance threshold; usually keep default)
- `alpha` (cluster stability factor)
- `metric` (`Euclidean` or `Cosine`)

### K-means

Classic centroid-based clustering.

**Use when:**
- You know the number of clusters.
- Clusters are roughly spherical and similar in size.
- You need speed and simplicity.

**Key parameters:**
- `n_clusters`
- `max_iterations`
- `tolerance`
- `seed`

### GMM (Gaussian Mixture Model)

Probabilistic clustering via a mixture of Gaussians.

**Use when:**
- You want soft assignments (probabilities).
- Clusters are ellipsoidal / Gaussian-like.

**Key parameters:**
- `n_clusters`
- `n_runs`
- `tolerance`
- `seed`

## Dimensionality reduction

### HNSW + annembed (UMAP-like)

The reduction pipeline:

1. Build a k-NN graph using HNSW (`hnsw_rs`).
2. Optimize a low-dimensional embedding with `annembed`.

This produces a UMAP-like embedding (graph-based manifold learning) but is **not** the exact reference UMAP implementation.

**Key parameters:**
- `k_neighbors` (graph construction)
- `ef_construction` / `max_connections` (HNSW quality vs speed)
- `nb_grad_batch`, `grad_step`, `nb_sampling_by_edge` (optimizer)

## Decision guide

- Use **HDBSCAN** for topic discovery and unknown cluster counts.
- Use **K-means** for fast baselines with known `k`.
- Use **GMM** when you need soft assignments.
- Use **dimensionality reduction** before clustering to stabilize high-dimensional embeddings or for visualization.
