# rzn_cluster

Topic maps from embedding vectors: a kNN graph, a UMAP layout, HDBSCAN clusters, k-means and a topic tree, written in
pure Rust. No system libraries, no BLAS, no `build.rs`.

**Status: v1 rewrite in progress.** The old API (HNSW + annembed + petal-clustering + linfa) has been removed. The
design is `docs/SPEC-v1-fable.md`; parts land story by story (section 8 of the spec). Measured numbers are in
`docs/PERFORMANCE.md`.

## Install

```toml
[dependencies]
rzn_cluster = { git = "https://github.com/srv1n/rzn_cluster" }
```

## License

MIT
