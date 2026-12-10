# Brief: write a rewrite spec for rzn_cluster

You are writing a spec, independently. Do not read `docs/SPEC-v1.md`: another spec exists, and yours is
meant to be compared with it unbiased. Read the code in `src/`, `Cargo.toml` and the existing docs.

## The job this crate must do

- **What it is:** a Rust library for clustering and dimensionality reduction over precomputed embedding vectors.
- **Two users:**
  1. A search engine's index build. It runs on servers and on a desktop app, and makes topic maps of
     everything in an index: a 2-D map, a topic tree two or three levels deep, noise, topic segments within long
     transcripts, and keywords per cluster.
  2. The public, as an MIT crate.
- **Scale:**
  - n from 1k to 5M vectors; d from 64 to 1,024; `f32`.
  - The engine holds vectors as one row-major buffer.
  - Hardware: a 10-core Apple-silicon laptop and an 8-vCPU, 16 GB Linux server.
- **The pipeline it serves:**
  1. Build a kNN graph.
  2. Make a UMAP-style 2-D layout.
  3. Cluster into hundreds of small clusters.
  4. Group those clusters into about 10 categories.
  5. Pick representative items per cluster (for model-written names, which happen outside the crate).
  6. Find keywords per cluster.
  7. Split ordered passage sequences (transcripts) into topic segments.
  8. Compare two runs for stability.
- **Requirements:**
  - Long steps must report progress and be cancellable.
  - Logging through `tracing`.
  - Deterministic with a seed.
  - No panics on bad input.
  - An ergonomic API.
- **Dependencies:**
  - Upgrade everything kept.
  - Where a dependency is poorly written or heavy, prefer writing the algorithm in the crate.
  - Numerical libraries (BLAS, Apple Accelerate, pure-Rust matrix multiply crates) are allowed where they earn
    their cost. Say where they help and where they do not, with measurements or published numbers.
  - The data is noisy (Reddit threads, podcast transcripts), not curated papers.
  - Say for each one whether it is kept or replaced, and why.
- **Compatibility:** there are no users of the current API, so it may break freely.
- **Rulings already made by the owner (10 Dec 2026); design within them:**
  - Platforms:
    - the server is Linux x86-64;
    - the desktop app is mainly macOS (Apple silicon), with a little Windows and Linux.
  - Clustering runs rarely, once per index build. A step taking one or two seconds instead of a fraction of a second
    is fine; only order-of-magnitude losses matter (seconds to minutes). Prefer the simplest dependency story over
    the last 2 to 4 times of speed.
  - Measured on an M1 Pro, 100k x 768 against 1,000 centroids, f32:

    | Backend | Speed |
    |---|---|
    | Apple Accelerate | about 2,000 GFLOP/s |
    | `gemm` crate (pure Rust) | 541 GFLOP/s |
    | `matrixmultiply` | 282 GFLOP/s |
    | hand-written Rayon dot loop | 151 GFLOP/s |

    The probe is in `probe/gemm/`.
  - Matrix multiply: a pure-Rust crate (`gemm` or `matrixmultiply`) is the default on every platform. Apple Accelerate
    may be picked automatically on macOS at compile time (`cfg(target_os = "macos")`, direct FFI to `cblas_sgemm`, no
    wrapper crate). Only do this if it stays a few lines; say whether it is worth it.
  - HDBSCAN is required in v1: the data is noisy, unlike curated papers.

## What the spec must contain

1. What is wrong with the current crate, with file and line references.
2. The parts, the algorithms and the papers, and what is dropped.
3. The public API.
4. The dependency decisions.
5. Speed and memory targets.
6. How correctness is proven against reference implementations (with bars).
7. Docs and examples.
8. An ordered list of build stories with "done when".
9. Open questions.

Write it to `docs/SPEC-v1-fable.md`.
