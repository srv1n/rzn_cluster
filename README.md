# rzn_cluster

Lightweight Rust library for clustering and graph-based dimensionality reduction on **precomputed vectors** (e.g., sentence embeddings). It is designed for topic discovery workflows where you embed documents/posts, then cluster them to uncover themes.

- Clustering: HDBSCAN, K-means, GMM
- Dimensionality reduction: HNSW k-NN graph + annembed optimizer (UMAP-like)
- Utilities: vector distances, normalization, standardization

If you are looking for an end-to-end topic model (embedding + clustering + labeling), this crate is the **clustering + reduction core**. You bring embeddings; it groups them.

## Install

```toml
[dependencies]
rzn_cluster = { git = "https://github.com/sarav/rzn_cluster" }
```

### Optional BLAS/LAPACK features

On macOS, Accelerate is the easiest path:

```toml
rzn_cluster = { git = "https://github.com/sarav/rzn_cluster", features = ["macos-accelerate"] }
```

On Linux you can enable a backend (requires system libraries):

```toml
rzn_cluster = { git = "https://github.com/sarav/rzn_cluster", features = ["openblas-system"] }
```

See `docs/ARCHITECTURE.md` for platform notes.

## Quickstart

```rust
use rzn_cluster::{
    hdbscan_clustering,
    perform_dimension_reduction,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Example data: 2D points
    let data = vec![
        vec![1.0, 2.0],
        vec![1.5, 1.8],
        vec![5.0, 8.0],
        vec![8.0, 8.0],
        vec![1.0, 0.6],
        vec![9.0, 11.0],
    ];

    let result = hdbscan_clustering(&data, 2, 2, None, None)?;
    println!("Found {} clusters", result.clusters.len());

    let high_dim = vec![vec![1.0; 100]; 50];
    let reduced = perform_dimension_reduction(&high_dim, 2, None)?;
    println!("Reduced to {} dimensions", reduced.embeddings[0].len());

    Ok(())
}
```

## Topic discovery workflow (embeddings -> clusters)

A typical pipeline for text topics:

1. Embed text with a sentence embedding model (outside this crate).
2. Normalize embeddings (recommended for cosine distance).
3. Cluster with HDBSCAN (unknown number of topics).
4. Label clusters with keywords or representative samples.

See `examples/topic_mining_demo.rs` and `docs/TOPIC_MINING.md` for a concrete walkthrough.

## API highlights

Clustering (new parameter structs are recommended):

```rust
use rzn_cluster::clustering::{
    HdbscanMetric, HdbscanParamsBuilder, hdbscan_clustering_with_params,
    KMeansParamsBuilder, kmeans_clustering_with_params,
    GmmParamsBuilder, gmm_clustering_with_params,
};

# fn main() -> Result<(), Box<dyn std::error::Error>> {
let data = vec![
    vec![1.0, 2.0],
    vec![1.1, 2.1],
    vec![10.0, 20.0],
    vec![10.1, 20.1],
];

let hdbscan_params = HdbscanParamsBuilder::new(2, 1)
    .metric(HdbscanMetric::Euclidean)
    .build();
let hdbscan = hdbscan_clustering_with_params(&data, &hdbscan_params)?;

let kmeans_params = KMeansParamsBuilder::new(2).build();
let kmeans = kmeans_clustering_with_params(&data, &kmeans_params)?;

let gmm_params = GmmParamsBuilder::new(2).build();
let gmm = gmm_clustering_with_params(&data, &gmm_params)?;
# Ok(())
# }
```

Dimensionality reduction:

```rust
use rzn_cluster::dimensionality_reduction::{
    DimensionReductionParamsBuilder,
    perform_dimension_reduction_with_params,
};

# fn main() -> Result<(), Box<dyn std::error::Error>> {
let data = vec![
    vec![1.0, 2.0, 3.0, 4.0, 5.0],
    vec![2.0, 3.0, 4.0, 5.0, 6.0],
];

let params = DimensionReductionParamsBuilder::new()
    .output_dim(2)
    .k_neighbors(10)
    .build();

let embedding = perform_dimension_reduction_with_params(&data, params)?;
# Ok(())
# }
```

## Examples

- `cargo run --example hdbscan_demo`
- `cargo run --example gmm_demo`
- `cargo run --example kmeans_demo`
- `cargo run --example umap_demo`
- `cargo run --example topic_mining_demo`

PNG outputs are written to `examples/output/`.

## Documentation

- `docs/ARCHITECTURE.md` - architecture, data flow, and platform notes
- `docs/TOPIC_MINING.md` - topic discovery workflow
- `API.md` - API overview (kept in sync with code)
- `ALGORITHMS.md` - algorithm descriptions and trade-offs
- `PERFORMANCE.md` - performance notes and tuning tips

## Contributing

See `CONTRIBUTING.md`.

## License

MIT. See `LICENSE`.
