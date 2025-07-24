# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

`rzn_cluster` is a Rust library for dimensionality reduction and clustering, providing easy-to-use implementations of HDBSCAN, GMM, K-means, and UMAP-inspired algorithms.

## Essential Commands

```bash
# Build and check
cargo build                      # Debug build
cargo build --release           # Optimized build
cargo check                     # Quick type checking
cargo clippy                    # Run linter
cargo fmt                       # Format code

# Testing and examples
cargo test                      # Run tests
cargo run --example hdbscan_demo   # Run HDBSCAN example
cargo run --example gmm_demo       # Run GMM example
cargo run --example kmeans_demo    # Run K-means example
cargo run --example umap_demo      # Run UMAP example
cargo run --example lancedb_demo   # Run LanceDB integration example

# Documentation
cargo doc --open               # Generate and view docs
```

## Architecture

The library has a flat module structure with three main components:

1. **src/clustering.rs** - Contains clustering algorithms:
   - `hdbscan_clustering()` - HDBSCAN implementation
   - `gmm_clustering()` - Gaussian Mixture Model
   - `kmeans_clustering()` - K-means clustering

2. **src/dimensionality_reduction.rs** - Contains:
   - `umap_embed()` - UMAP-inspired dimensionality reduction

3. **src/utils.rs** - Utility functions for data processing

All modules are re-exported through `src/lib.rs` for a clean public API.

## Key Design Patterns

- **Input format**: All functions accept `&[Vec<f64>]` for data points
- **Result types**: Functions return structured results (`ClusteringResult`, `EmbeddingResult`)
- **Error handling**: Uses `anyhow::Result` throughout
- **Optional parameters**: Most algorithms use `Option<T>` for configurable parameters with sensible defaults

## Platform-Specific Notes

- The project includes optional macOS Accelerate framework support via the `macos-accelerate` feature
- `.cargo/config` contains platform-specific linker settings for macOS (both ARM64 and x86_64)

## Development Workflow

When modifying algorithms:
1. Update the implementation in the respective module
2. Run `cargo clippy` to check for common issues
3. Run `cargo fmt` to ensure consistent formatting
4. Test changes using the relevant example program
5. Update documentation if API changes are made