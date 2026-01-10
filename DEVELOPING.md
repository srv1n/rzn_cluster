# Developing

This document describes local development workflows for `rzn_cluster`.

## Common commands

```bash
cargo build
cargo build --release
cargo check
cargo fmt
cargo clippy --all-targets
cargo test
```

## Examples

```bash
cargo run --example hdbscan_demo
cargo run --example gmm_demo
cargo run --example kmeans_demo
cargo run --example umap_demo
cargo run --example topic_mining_demo
```

Example PNGs are written to `examples/output/`.

## Project structure

- `src/clustering.rs` - clustering algorithms
- `src/dimensionality_reduction.rs` - graph-based reduction
- `src/utils.rs` - vector helpers
- `docs/` - architecture and topic mining notes
