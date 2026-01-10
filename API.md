# rzn_cluster API Reference

This document summarizes the public API surface. For executable examples, see rustdoc and `examples/`.

## Module structure

```rust
pub mod clustering;
pub mod dimensionality_reduction;
pub mod utils;
```

All public items are re-exported at the crate root for convenience.

## Clustering module

### Types

#### `ClusteringResult`

```rust
pub struct ClusteringResult {
    pub clusters: HashMap<usize, Vec<usize>>,
    pub outliers: Vec<usize>,
    pub assignments: Vec<Option<usize>>,
}
```

- `assignments[i] == None` indicates an outlier.

#### `GroupedItems<T>`

```rust
pub struct GroupedItems<T> {
    pub clusters: HashMap<usize, Vec<T>>,
    pub outliers: Vec<T>,
}
```

#### `HdbscanParams`, `KMeansParams`, `GmmParams`

Parameter structs for algorithm configuration. Builders are provided for each:

- `HdbscanParamsBuilder`
- `KMeansParamsBuilder`
- `GmmParamsBuilder`

#### `HdbscanMetric`

```rust
pub enum HdbscanMetric {
    Euclidean,
    Cosine,
}
```

### Errors

- `ClusteringError`
- `DimensionalityReductionError`
- `UtilsError`

### Functions

#### HDBSCAN

```rust
pub fn hdbscan_clustering(
    data: &[Vec<f64>],
    min_cluster_size: usize,
    min_samples: usize,
    epsilon: Option<f64>,
    alpha: Option<f64>,
) -> Result<ClusteringResult, ClusteringError>
```

```rust
pub fn hdbscan_clustering_with_params(
    data: &[Vec<f64>],
    params: &HdbscanParams,
) -> Result<ClusteringResult, ClusteringError>
```

```rust
pub fn hdbscan_clustering_array(
    data: ndarray::ArrayView2<f64>,
    params: &HdbscanParams,
) -> Result<ClusteringResult, ClusteringError>
```

#### K-means

```rust
pub fn kmeans_clustering(
    data: &[Vec<f64>],
    n_clusters: usize,
    max_iterations: Option<usize>,
    tolerance: Option<f64>,
    seed: Option<u64>,
) -> Result<ClusteringResult, ClusteringError>
```

```rust
pub fn kmeans_clustering_with_params(
    data: &[Vec<f64>],
    params: &KMeansParams,
) -> Result<ClusteringResult, ClusteringError>
```

```rust
pub fn kmeans_clustering_array(
    data: ndarray::ArrayView2<f64>,
    params: &KMeansParams,
) -> Result<ClusteringResult, ClusteringError>
```

#### GMM

```rust
pub fn gmm_clustering(
    data: &[Vec<f64>],
    n_clusters: usize,
    n_runs: Option<usize>,
    tolerance: Option<f64>,
    seed: Option<u64>,
) -> Result<ClusteringResult, ClusteringError>
```

```rust
pub fn gmm_clustering_with_params(
    data: &[Vec<f64>],
    params: &GmmParams,
) -> Result<ClusteringResult, ClusteringError>
```

```rust
pub fn gmm_clustering_array(
    data: ndarray::ArrayView2<f64>,
    params: &GmmParams,
) -> Result<ClusteringResult, ClusteringError>
```

#### Grouping

```rust
pub fn group_by_cluster<T: Clone>(
    cluster_assignments: &[Option<usize>],
    items: &[T],
) -> Result<GroupedItems<T>, ClusteringError>
```

## Dimensionality reduction module

### Types

- `EmbeddingResult`
- `DimensionReductionParams`
- `DimensionReductionParamsBuilder`
- `HnswParams`
- `EmbeddingParams`
- `DimensionalityReductionError`

### Functions

```rust
pub fn perform_dimension_reduction(
    input_data: &[Vec<f64>],
    output_dim: usize,
    sample_size: Option<usize>,
) -> Result<EmbeddingResult, DimensionalityReductionError>
```

```rust
pub fn perform_dimension_reduction_with_params(
    input_data: &[Vec<f64>],
    params: DimensionReductionParams,
) -> Result<EmbeddingResult, DimensionalityReductionError>
```

```rust
pub fn perform_dimension_reduction_array(
    input_data: ndarray::ArrayView2<f64>,
    output_dim: usize,
    sample_size: Option<usize>,
) -> Result<EmbeddingResult, DimensionalityReductionError>
```

```rust
pub fn perform_dimension_reduction_array_with_params(
    input_data: ndarray::ArrayView2<f64>,
    params: DimensionReductionParams,
) -> Result<EmbeddingResult, DimensionalityReductionError>
```

## Utils module

Key utilities:

- `vec_to_array2`
- `slice_to_array2`
- `euclidean_distance`
- `manhattan_distance`
- `minkowski_distance`
- `cosine_similarity`
- `normalize_vectors`
- `standardize_features`
