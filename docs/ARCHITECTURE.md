# Architecture and Platform Notes

## High-level flow

rzn_cluster focuses on **precomputed vectors** (e.g., sentence embeddings). Typical flow:

1. Collect text (documents, posts, chunks).
2. Generate embeddings outside this crate.
3. Optional: normalize embeddings for cosine similarity.
4. Optional: dimensionality reduction (HNSW k-NN + annembed).
5. Cluster with HDBSCAN/K-means/GMM.

## Module layout

- `src/clustering.rs`
  - HDBSCAN via `petal-clustering`
  - K-means + GMM via `linfa`
  - Convenience grouping helpers

- `src/dimensionality_reduction.rs`
  - HNSW graph construction (`hnsw_rs`)
  - Embedding optimization (`annembed`)

- `src/utils.rs`
  - Vector distances and preprocessing

## Data model

Public APIs primarily accept `&[Vec<f64>]` for convenience. This is easy to use but memory-heavy for large embedding collections. For large-scale workloads, prefer:

- converting embeddings to contiguous `ndarray::Array2<f64>` and
- using the `*_array` functions (where available).

## Platform and BLAS/LAPACK

Some dependencies rely on BLAS/LAPACK for linear algebra. Backends differ by platform:

### macOS
- Use the Accelerate framework:
  - `features = ["macos-accelerate"]`
- The build script links Accelerate on macOS automatically.

### Linux
Pick a backend and install system libraries:

- OpenBLAS (system):
  - `features = ["openblas-system"]`
  - install `libopenblas-dev` (Debian/Ubuntu) or equivalent.

- OpenBLAS (static):
  - `features = ["openblas-static"]`
  - useful for container builds.

### Intel MKL (optional)
- `features = ["intel-mkl"]`
- Requires MKL installed and properly configured. Note licensing considerations.

## MSRV

The crate currently targets Rust 1.70+. CI should enforce the MSRV if this is a requirement.
