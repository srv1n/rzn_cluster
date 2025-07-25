# rzn_cluster API Reference

A comprehensive guide to all public types, functions, and modules in the rzn_cluster library.

## Table of Contents

1. [Module Structure](#module-structure)
2. [Clustering Module](#clustering-module)
   - [Types](#clustering-types)
   - [Functions](#clustering-functions)
3. [Dimensionality Reduction Module](#dimensionality-reduction-module)
   - [Types](#dimensionality-reduction-types)
   - [Builder Pattern](#dimensionality-reduction-builder)
   - [Functions](#dimensionality-reduction-functions)
4. [Utils Module](#utils-module)
   - [Error Types](#utils-error-types)
   - [Conversion Functions](#conversion-functions)
   - [Distance Functions](#distance-functions)
   - [Vector Operations](#vector-operations)
5. [Error Handling](#error-handling)
6. [Feature Flags](#feature-flags)

## Module Structure

The library is organized into three main modules:

```rust
pub mod clustering;              // Clustering algorithms
pub mod dimensionality_reduction; // Dimension reduction techniques
pub mod utils;                   // Utility functions
```

All public items are re-exported at the crate root for convenience.

## Clustering Module

### Clustering Types

#### `ClusteringResult`

The result of any clustering operation.

```rust
#[derive(Debug, Clone)]
pub struct ClusteringResult {
    /// Mapping of cluster IDs to the indices of data points in that cluster
    pub clusters: HashMap<usize, Vec<usize>>,
    
    /// Indices of data points considered as outliers
    pub outliers: Vec<usize>,
    
    /// Flattened representation of cluster assignments 
    /// (index = data point, value = cluster ID)
    pub assignments: Vec<usize>,
}
```

**Field Details:**
- `clusters`: A HashMap where keys are cluster IDs and values are vectors of data point indices belonging to that cluster
- `outliers`: Indices of points that don't belong to any cluster (only populated by HDBSCAN)
- `assignments`: A vector where the index corresponds to the data point index and the value is the assigned cluster ID (0 for outliers)

#### `ClusteringError`

Custom error type for clustering operations.

```rust
#[derive(Error, Debug)]
pub enum ClusteringError {
    #[error("Empty input data provided for clustering")]
    EmptyData,
    
    #[error("Invalid clustering parameter: {0}")]
    InvalidParameter(String),
    
    #[error("Data shape error: {0}")]
    DataShapeError(String),
    
    #[error("Clustering algorithm failed: {0}")]
    AlgorithmError(String),
    
    #[error("Inconsistent data dimensions: expected {expected} columns, found {found}")]
    InconsistentDimensions { expected: usize, found: usize },
    
    #[error("Invalid cluster configuration: {0}")]
    InvalidConfiguration(String),
}
```

### Clustering Functions

#### `hdbscan_clustering`

Performs HDBSCAN (Hierarchical Density-Based Spatial Clustering of Applications with Noise) clustering.

```rust
pub fn hdbscan_clustering(
    data: &[Vec<f64>],
    min_cluster_size: usize,
    min_samples: usize,
    epsilon: Option<f64>,
    alpha: Option<f64>,
) -> Result<ClusteringResult>
```

**Parameters:**
- `data`: A 2D array of data points to cluster (each inner Vec is a data point)
- `min_cluster_size`: Minimum number of points to form a cluster (must be ≥ 2)
- `min_samples`: Minimum number of neighbors required for a point to be considered a core point (must be ≥ 1)
- `epsilon`: Optional distance threshold for connecting points (default: 0.0001)
- `alpha`: Optional factor for determining cluster prominence (default: 1.0)

**Returns:**
- `Ok(ClusteringResult)`: Successful clustering result
- `Err`: Various errors including empty data, invalid parameters, or dimension mismatches

**Error Conditions:**
- Empty input data
- `min_cluster_size < 2`
- `min_samples < 1` or `min_samples > number of data points`
- Negative epsilon value
- Non-positive alpha value
- Inconsistent data dimensions
- Non-finite values (NaN or infinity) in data

**Example:**
```rust
use rzn_cluster::{hdbscan_clustering, ClusteringResult};

let data = vec![
    vec![0.0, 0.0], vec![0.1, 0.1], vec![0.2, 0.0],
    vec![5.0, 5.0], vec![5.1, 5.1], vec![5.2, 5.0],
];

let result = hdbscan_clustering(&data, 3, 2, None, None)?;
println!("Found {} clusters", result.clusters.len());
println!("Found {} outliers", result.outliers.len());
```

#### `gmm_clustering`

Performs Gaussian Mixture Model clustering.

```rust
pub fn gmm_clustering(
    data: &[Vec<f64>],
    n_clusters: usize,
    n_runs: Option<usize>,
    tolerance: Option<f64>,
    seed: Option<u64>,
) -> Result<ClusteringResult>
```

**Parameters:**
- `data`: A 2D array of data points to cluster
- `n_clusters`: Number of clusters to create (must be > 0 and ≤ number of data points)
- `n_runs`: Optional number of runs to perform (default: 10)
- `tolerance`: Optional convergence tolerance (default: 1e-4)
- `seed`: Optional random seed for reproducibility (default: 42)

**Returns:**
- `Ok(ClusteringResult)`: Successful clustering result (no outliers in GMM)
- `Err`: Various errors including invalid parameters

**Error Conditions:**
- Empty input data
- `n_clusters == 0` or `n_clusters > number of data points`
- `n_runs == 0`
- Non-positive tolerance value
- Inconsistent data dimensions
- Algorithm convergence failure

**Example:**
```rust
use rzn_cluster::{gmm_clustering, ClusteringResult};

let data = vec![
    vec![1.0, 1.0], vec![1.5, 1.5],
    vec![5.0, 5.0], vec![5.5, 5.5],
];

// Cluster into 2 groups with custom parameters
let result = gmm_clustering(
    &data,
    2,              // n_clusters
    Some(5),        // n_runs
    Some(1e-6),     // tolerance
    Some(12345),    // seed for reproducibility
)?;
```

#### `kmeans_clustering`

Performs K-means clustering.

```rust
pub fn kmeans_clustering(
    data: &[Vec<f64>],
    n_clusters: usize,
    max_iterations: Option<usize>,
    tolerance: Option<f64>,
    seed: Option<u64>,
) -> Result<ClusteringResult>
```

**Parameters:**
- `data`: A 2D array of data points to cluster
- `n_clusters`: Number of clusters to create (must be > 0 and ≤ number of data points)
- `max_iterations`: Optional maximum number of iterations (default: 100)
- `tolerance`: Optional convergence tolerance (default: 1e-4)
- `seed`: Optional random seed for reproducibility (default: 42)

**Returns:**
- `Ok(ClusteringResult)`: Successful clustering result (no outliers in K-means)
- `Err`: Various errors including invalid parameters

**Error Conditions:**
- Empty input data
- `n_clusters == 0` or `n_clusters > number of data points`
- `max_iterations == 0`
- Non-positive tolerance value
- Inconsistent data dimensions
- Algorithm convergence failure

**Example:**
```rust
use rzn_cluster::{kmeans_clustering, ClusteringResult};

let data = vec![
    vec![0.0, 0.0], vec![0.5, 0.5],
    vec![5.0, 5.0], vec![5.5, 5.5],
    vec![10.0, 0.0], vec![10.5, 0.5],
];

let result = kmeans_clustering(&data, 3, None, None, None)?;
assert_eq!(result.clusters.len(), 3);
```

#### `group_by_cluster`

Groups items by their cluster assignment.

```rust
pub fn group_by_cluster<T: Clone>(
    cluster_assignments: &[usize],
    items: &[T],
) -> Result<HashMap<usize, Vec<T>>>
```

**Type Parameters:**
- `T`: The type of items to group (must implement `Clone`)

**Parameters:**
- `cluster_assignments`: Vector of cluster assignments (from `ClusteringResult.assignments`)
- `items`: Vector of items to group

**Returns:**
- `Ok(HashMap<usize, Vec<T>>)`: Mapping of cluster IDs to vectors of items
- `Err`: If inputs are empty or have mismatched lengths

**Error Conditions:**
- Empty cluster assignments
- Empty items vector
- Length mismatch between assignments and items

**Example:**
```rust
use rzn_cluster::{kmeans_clustering, group_by_cluster};

let data = vec![
    vec![1.0, 1.0], vec![1.5, 1.5],
    vec![5.0, 5.0], vec![5.5, 5.5],
];
let labels = vec!["A", "B", "C", "D"];

let result = kmeans_clustering(&data, 2, None, None, None)?;
let grouped_labels = group_by_cluster(&result.assignments, &labels)?;

for (cluster_id, cluster_labels) in grouped_labels {
    println!("Cluster {}: {:?}", cluster_id, cluster_labels);
}
```

## Dimensionality Reduction Module

### Dimensionality Reduction Types

#### `EmbeddingResult`

Result structure for dimensionality reduction operations.

```rust
#[derive(Clone, Debug)]
pub struct EmbeddingResult {
    /// The reduced-dimension embeddings
    pub embeddings: Vec<Vec<f64>>,
    
    /// Original indices of the data points (used when sampling)
    pub original_indices: Vec<usize>,
}
```

**Field Details:**
- `embeddings`: Each inner Vec represents a data point in the reduced dimensional space
- `original_indices`: Maps embedding indices to original data indices (important when sampling is used)

#### `DimensionReductionParams`

Parameters for configuring the dimensionality reduction process.

```rust
#[derive(Debug, Clone)]
pub struct DimensionReductionParams {
    /// Target dimensionality for the reduced embeddings
    pub output_dim: usize,
    
    /// Optional: Use only a subset of data for faster computation
    pub sample_size: Option<usize>,
    
    /// Random seed for reproducible sampling
    pub random_seed: u64,
    
    /// HNSW Parameters
    pub hnsw_params: HnswParams,
    
    /// Embedding Parameters  
    pub embedding_params: EmbeddingParams,
}
```

#### `HnswParams`

HNSW (Hierarchical Navigable Small World) index parameters.

```rust
#[derive(Debug, Clone)]
pub struct HnswParams {
    /// Construction time parameter (default: 50)
    pub ef_construction: usize,
    
    /// Maximum number of bi-directional links (default: 70)
    pub max_connections: usize,
    
    /// Number of layers in hierarchy (default: min(16, ln(num_points)))
    pub nb_layers: Option<usize>,
}
```

**Field Details:**
- `ef_construction`: Controls trade-off between construction time and index quality. Higher values = better quality but slower construction
- `max_connections`: Controls memory consumption and search performance
- `nb_layers`: Hierarchical structure depth (auto-calculated if None)

#### `EmbeddingParams`

Parameters for the embedding algorithm.

```rust
#[derive(Debug, Clone)]
pub struct EmbeddingParams {
    /// Number of nearest neighbors in k-NN graph (default: 6)
    pub k_neighbors: usize,
    
    /// Number of gradient batches for optimization (default: 30)
    pub nb_grad_batch: usize,
    
    /// Scaling factor for distance function (default: 1.0)
    pub scale_rho: f64,
    
    /// Temperature parameter for probability distribution (default: 1.0)
    pub beta: f64,
    
    /// Gradient descent step size (default: 1.0)
    pub grad_step: f64,
    
    /// Number of negative samples per edge (default: 10)
    pub nb_sampling_by_edge: usize,
    
    /// Whether to initialize with diffusion maps (default: true)
    pub dmap_init: bool,
}
```

### Dimensionality Reduction Builder

#### `DimensionReductionParamsBuilder`

Builder pattern for creating `DimensionReductionParams`.

```rust
#[derive(Default)]
pub struct DimensionReductionParamsBuilder {
    // ... internal fields
}
```

**Methods:**

```rust
impl DimensionReductionParamsBuilder {
    /// Creates a new builder with default parameters
    pub fn new() -> Self
    
    /// Set the target output dimensionality
    pub fn output_dim(self, dim: usize) -> Self
    
    /// Set the sample size for faster computation
    pub fn sample_size(self, size: usize) -> Self
    
    /// Set the random seed for reproducible sampling
    pub fn random_seed(self, seed: u64) -> Self
    
    /// Configure HNSW ef_construction parameter
    pub fn ef_construction(self, ef_c: usize) -> Self
    
    /// Configure HNSW max_connections parameter
    pub fn max_connections(self, max_conn: usize) -> Self
    
    /// Configure HNSW nb_layers parameter
    pub fn nb_layers(self, layers: usize) -> Self
    
    /// Configure k_neighbors for k-NN graph construction
    pub fn k_neighbors(self, k: usize) -> Self
    
    /// Configure number of gradient batches
    pub fn nb_grad_batch(self, batches: usize) -> Self
    
    /// Configure scale_rho parameter
    pub fn scale_rho(self, scale: f64) -> Self
    
    /// Configure beta (temperature) parameter
    pub fn beta(self, beta: f64) -> Self
    
    /// Configure gradient step size
    pub fn grad_step(self, step: f64) -> Self
    
    /// Configure number of negative samples per edge
    pub fn nb_sampling_by_edge(self, samples: usize) -> Self
    
    /// Configure whether to use diffusion map initialization
    pub fn dmap_init(self, use_dmap: bool) -> Self
    
    /// Build the final DimensionReductionParams
    pub fn build(self) -> DimensionReductionParams
}
```

**Example:**
```rust
use rzn_cluster::dimensionality_reduction::DimensionReductionParamsBuilder;

let params = DimensionReductionParamsBuilder::new()
    .output_dim(3)
    .sample_size(5000)
    .random_seed(12345)
    .ef_construction(100)
    .max_connections(150)
    .k_neighbors(10)
    .nb_grad_batch(50)
    .scale_rho(0.5)
    .beta(2.0)
    .grad_step(0.1)
    .nb_sampling_by_edge(20)
    .dmap_init(true)
    .build();
```

### Dimensionality Reduction Functions

#### `perform_dimension_reduction`

Convenience function for dimensionality reduction with default parameters.

```rust
pub fn perform_dimension_reduction(
    input_data: &[Vec<f64>],
    output_dim: usize,
    sample_size: Option<usize>,
) -> Result<EmbeddingResult>
```

**Parameters:**
- `input_data`: High-dimensional data points
- `output_dim`: Target dimensionality (must be > 0 and ≤ input dimensions)
- `sample_size`: Optional subset size for faster computation

**Returns:**
- `Ok(EmbeddingResult)`: Reduced embeddings and original indices
- `Err`: Various errors including invalid dimensions or empty data

**Error Conditions:**
- Empty input data
- `output_dim == 0` or `output_dim > input dimensions`
- `sample_size == 0` or `sample_size < 2`
- Fewer than 2 data points
- Non-finite values in data
- Inconsistent data dimensions

**Example:**
```rust
use rzn_cluster::{perform_dimension_reduction, EmbeddingResult};

let high_dim_data = vec![
    vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
    vec![2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
    // ... more data points
];

// Reduce to 2D
let result = perform_dimension_reduction(&high_dim_data, 2, None)?;
assert_eq!(result.embeddings[0].len(), 2);
```

#### `perform_dimension_reduction_with_params`

Full control over dimensionality reduction with custom parameters.

```rust
pub fn perform_dimension_reduction_with_params(
    input_data: &[Vec<f64>],
    params: DimensionReductionParams,
) -> Result<EmbeddingResult>
```

**Parameters:**
- `input_data`: High-dimensional data points
- `params`: Configuration parameters built with `DimensionReductionParamsBuilder`

**Returns:**
- `Ok(EmbeddingResult)`: Reduced embeddings and original indices
- `Err`: Various errors including invalid parameters

**Example:**
```rust
use rzn_cluster::dimensionality_reduction::{
    DimensionReductionParamsBuilder,
    perform_dimension_reduction_with_params
};

let params = DimensionReductionParamsBuilder::new()
    .output_dim(2)
    .ef_construction(200)
    .k_neighbors(15)
    .nb_grad_batch(100)
    .build();

let result = perform_dimension_reduction_with_params(&data, params)?;
```

## Utils Module

### Utils Error Types

#### `UtilsError`

Custom error type for utility functions.

```rust
#[derive(Error, Debug)]
pub enum UtilsError {
    #[error("Failed to create ndarray from vector: {0}")]
    NdarrayCreationError(String),
    
    #[error("Vector dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch { expected: usize, actual: usize },
    
    #[error("Division by zero error in vector calculation")]
    DivisionByZero,
    
    #[error("Empty vector provided")]
    EmptyVector,
    
    #[error("Invalid parameter: {0}")]
    InvalidParameter(String),
}
```

### Conversion Functions

#### `vec_to_array2`

Converts a 2D vector to ndarray Array2<f64>.

```rust
pub fn vec_to_array2(data: &[Vec<f64>]) -> Result<Array2<f64>, UtilsError>
```

**Parameters:**
- `data`: The 2D vector to convert

**Returns:**
- `Ok(Array2<f64>)`: The resulting 2D array
- `Err(UtilsError)`: If data has inconsistent dimensions

**Example:**
```rust
use rzn_cluster::utils::vec_to_array2;

let data = vec![
    vec![1.0, 2.0, 3.0],
    vec![4.0, 5.0, 6.0],
];

let array = vec_to_array2(&data)?;
assert_eq!(array.shape(), &[2, 3]);
```

### Distance Functions

#### `euclidean_distance`

Computes Euclidean distance (L2 norm) between two vectors.

```rust
pub fn euclidean_distance(v1: &[f64], v2: &[f64]) -> Result<f64, UtilsError>
```

**Parameters:**
- `v1`: First vector
- `v2`: Second vector

**Returns:**
- `Ok(f64)`: The Euclidean distance
- `Err(UtilsError::DimensionMismatch)`: If vectors have different lengths

**Example:**
```rust
use rzn_cluster::utils::euclidean_distance;

let v1 = vec![0.0, 0.0];
let v2 = vec![3.0, 4.0];

let distance = euclidean_distance(&v1, &v2)?;
assert_eq!(distance, 5.0); // 3-4-5 triangle
```

#### `manhattan_distance`

Computes Manhattan distance (L1 norm) between two vectors.

```rust
pub fn manhattan_distance(v1: &[f64], v2: &[f64]) -> Result<f64, UtilsError>
```

**Parameters:**
- `v1`: First vector
- `v2`: Second vector

**Returns:**
- `Ok(f64)`: The Manhattan distance
- `Err(UtilsError::DimensionMismatch)`: If vectors have different lengths

**Example:**
```rust
use rzn_cluster::utils::manhattan_distance;

let v1 = vec![0.0, 0.0];
let v2 = vec![3.0, 4.0];

let distance = manhattan_distance(&v1, &v2)?;
assert_eq!(distance, 7.0); // |3-0| + |4-0| = 7
```

#### `minkowski_distance`

Computes Minkowski distance (generalized distance metric).

```rust
pub fn minkowski_distance(
    v1: &[f64], 
    v2: &[f64], 
    p: f64
) -> Result<f64, UtilsError>
```

**Parameters:**
- `v1`: First vector
- `v2`: Second vector
- `p`: The order parameter (p=1 for Manhattan, p=2 for Euclidean, p=∞ for Chebyshev)

**Returns:**
- `Ok(f64)`: The Minkowski distance
- `Err`: If vectors have different lengths or p ≤ 0

**Special Cases:**
- `p = 1`: Manhattan distance
- `p = 2`: Euclidean distance
- `p = f64::INFINITY`: Chebyshev distance (maximum coordinate difference)

**Example:**
```rust
use rzn_cluster::utils::minkowski_distance;

let v1 = vec![0.0, 0.0];
let v2 = vec![3.0, 4.0];

let manhattan = minkowski_distance(&v1, &v2, 1.0)?;     // 7.0
let euclidean = minkowski_distance(&v1, &v2, 2.0)?;     // 5.0
let chebyshev = minkowski_distance(&v1, &v2, f64::INFINITY)?; // 4.0
```

#### `cosine_similarity`

Computes cosine similarity between two vectors.

```rust
pub fn cosine_similarity(v1: &[f64], v2: &[f64]) -> Result<f64, UtilsError>
```

**Parameters:**
- `v1`: First vector
- `v2`: Second vector

**Returns:**
- `Ok(f64)`: Cosine similarity in range [-1, 1] where 1 means identical direction
- `Err`: If vectors have different lengths or either has zero magnitude

**Example:**
```rust
use rzn_cluster::utils::cosine_similarity;

let v1 = vec![1.0, 0.0];
let v2 = vec![0.0, 1.0];

let similarity = cosine_similarity(&v1, &v2)?;
assert_eq!(similarity, 0.0); // Orthogonal vectors
```

### Vector Operations

#### `normalize_vectors`

Normalizes vectors to unit length.

```rust
pub fn normalize_vectors(vectors: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, UtilsError>
```

**Parameters:**
- `vectors`: The vectors to normalize

**Returns:**
- `Ok(Vec<Vec<f64>>)`: Normalized vectors with magnitude 1
- `Err`: If input is empty, contains empty vectors, or has zero-magnitude vectors

**Example:**
```rust
use rzn_cluster::utils::normalize_vectors;

let vectors = vec![
    vec![3.0, 4.0],      // Magnitude: 5
    vec![5.0, 12.0],     // Magnitude: 13
];

let normalized = normalize_vectors(&vectors)?;
// First vector: [0.6, 0.8]
// Second vector: [5/13, 12/13]
```

#### `standardize_features`

Standardizes features using z-score standardization (zero mean, unit variance).

```rust
pub fn standardize_features(features: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, UtilsError>
```

**Parameters:**
- `features`: Feature vectors where each inner Vec is a sample

**Returns:**
- `Ok(Vec<Vec<f64>>)`: Standardized features with mean=0 and std=1 for each dimension
- `Err`: If input is empty, has inconsistent dimensions, or contains empty vectors

**Notes:**
- Each feature dimension is standardized independently
- Constant features (same value across all samples) are set to 0

**Example:**
```rust
use rzn_cluster::utils::standardize_features;

let features = vec![
    vec![1.0, 100.0],
    vec![2.0, 200.0],
    vec![3.0, 0.0],
];

let standardized = standardize_features(&features)?;
// Each feature now has mean ≈ 0 and variance ≈ 1
```

## Error Handling

All functions in rzn_cluster return `Result<T>` or `Result<T, E>` where:
- Success cases return the expected data structure
- Error cases return detailed error messages through custom error types

The library uses:
- `anyhow::Result` for top-level API functions
- Custom error types (`ClusteringError`, `UtilsError`) for specific error conditions
- The `thiserror` crate for ergonomic error definitions

## Feature Flags

The library supports the following feature flags:

```toml
[features]
default = []
accelerate = ["blas-src", "ndarray/blas"]
macos-accelerate = ["accelerate"]  # Alias for better clarity
```

**Features:**
- `accelerate`: Enables BLAS acceleration for linear algebra operations
- `macos-accelerate`: Alias for `accelerate`, specifically for macOS Accelerate framework

To enable acceleration:
```toml
[dependencies]
rzn_cluster = { version = "0.1.0", features = ["accelerate"] }
```

## Performance Considerations

1. **Data Validation**: All functions validate input data for consistency and finite values
2. **Memory Efficiency**: Functions pre-allocate memory where possible to avoid reallocations
3. **Parallel Processing**: HNSW index construction uses parallel insertion for better performance
4. **Sampling**: For large datasets, use the `sample_size` parameter in dimensionality reduction
5. **Parameter Tuning**: 
   - Higher `ef_construction` and `max_connections` improve quality but increase computation time
   - More `nb_grad_batch` iterations improve embedding quality but take longer
   - Adjust `k_neighbors` based on your data's local structure

## Thread Safety

- All functions are thread-safe for read operations
- The library uses `rand_xoshiro::Xoshiro256Plus` for reproducible random number generation
- Parallel operations are handled internally by the `hnsw_rs` library