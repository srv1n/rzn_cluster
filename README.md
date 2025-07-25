# RZN Cluster Library

A lightweight, high-performance Rust library for dimensionality reduction and clustering of high-dimensional data. RZN Cluster provides efficient implementations of popular machine learning algorithms with a focus on simplicity, performance, and ease of integration.

## Table of Contents

- [Project Description](#project-description)
- [Features](#features)
- [Installation](#installation)
- [Quick Start Guide](#quick-start-guide)
- [Detailed Usage Examples](#detailed-usage-examples)
- [Configuration Options](#configuration-options)
- [Performance Considerations](#performance-considerations)
- [Error Handling](#error-handling)
- [Contributing Guidelines](#contributing-guidelines)
- [License](#license)

## Project Description

RZN Cluster is designed to provide data scientists and machine learning practitioners with a robust toolkit for analyzing high-dimensional data. The library focuses on two primary tasks:

1. **Dimensionality Reduction**: Transform high-dimensional data into lower-dimensional representations while preserving meaningful structure
2. **Clustering**: Group similar data points together using various algorithmic approaches

The library is built with Rust's performance and safety guarantees, making it suitable for both research and production environments. It integrates seamlessly with existing Rust ecosystems and provides straightforward APIs that work with standard Rust data structures.

## Features

### Dimensionality Reduction

- **UMAP-inspired Algorithm**: A fast approximation of Uniform Manifold Approximation and Projection for dimensionality reduction
  - Preserves both local and global data structure
  - Configurable parameters for different use cases
  - Supports reduction to arbitrary target dimensions

### Clustering Algorithms

1. **HDBSCAN (Hierarchical Density-Based Spatial Clustering of Applications with Noise)**
   - Density-based clustering that finds clusters of varying shapes and densities
   - Automatically determines the number of clusters
   - Identifies outliers as noise points
   - Robust to parameter selection

2. **GMM (Gaussian Mixture Models)**
   - Probabilistic clustering using expectation-maximization
   - Provides soft cluster assignments with probability scores
   - Suitable for elliptical cluster shapes
   - Configurable number of components and convergence criteria

3. **K-means**
   - Classic centroid-based clustering algorithm
   - Fast and efficient for well-separated spherical clusters
   - Configurable initialization methods
   - Supports multiple random restarts for stability

### Additional Features

- **Type Safety**: Leverages Rust's type system for compile-time guarantees
- **Memory Efficiency**: Optimized memory usage for large datasets
- **Platform Optimization**: Optional BLAS acceleration on macOS
- **Error Handling**: Comprehensive error types with descriptive messages
- **Integration Ready**: Works with standard Rust vectors and arrays

## Installation

### Basic Installation

Add RZN Cluster to your project by including it in your `Cargo.toml`:

```toml
[dependencies]
rzn_cluster = { git = "https://github.com/srv1n/rzn_cluster" }
```

### Installation with macOS Acceleration

For improved performance on macOS systems using the Accelerate framework:

```toml
[dependencies]
rzn_cluster = { git = "https://github.com/srv1n/rzn_cluster", features = ["macos-accelerate"] }
```

### Development Installation

To work with the library source code:

```bash
git clone https://github.com/srv1n/rzn_cluster
cd rzn_cluster
cargo build --release
```

### Running Tests

```bash
cargo test
```

## Quick Start Guide

Here's a simple example that demonstrates the core functionality:

```rust
use rzn_cluster::{
    dimensionality_reduction::perform_dimension_reduction,
    clustering::{hdbscan_clustering, gmm_clustering, kmeans_clustering},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Generate sample data
    let data = vec![
        vec![1.0, 2.0, 3.0, 4.0, 5.0],
        vec![1.1, 2.1, 3.1, 4.1, 5.1],
        vec![10.0, 11.0, 12.0, 13.0, 14.0],
        vec![10.1, 11.1, 12.1, 13.1, 14.1],
    ];
    
    // Step 1: Reduce dimensions
    let reduced = perform_dimension_reduction(&data, 2, None)?;
    println!("Reduced data shape: {} x {}", reduced.embeddings.len(), 2);
    
    // Step 2: Apply clustering
    let clusters = hdbscan_clustering(&reduced.embeddings, 2, 1, None, None)?;
    println!("Found {} clusters", clusters.clusters.iter().max().unwrap_or(&0) + 1);
    
    Ok(())
}
```

## Detailed Usage Examples

### Dimensionality Reduction

#### Basic Usage

```rust
use rzn_cluster::dimensionality_reduction::{perform_dimension_reduction, UMAPParams};

fn reduce_dimensions() -> Result<(), Box<dyn std::error::Error>> {
    // High-dimensional data (e.g., 100 features)
    let data = generate_high_dim_data(); // Your data generation function
    
    // Reduce to 2D for visualization
    let result = perform_dimension_reduction(&data, 2, None)?;
    
    // Access the reduced embeddings
    for (i, embedding) in result.embeddings.iter().enumerate() {
        println!("Point {}: [{:.3}, {:.3}]", i, embedding[0], embedding[1]);
    }
    
    Ok(())
}
```

#### Advanced Configuration

```rust
use rzn_cluster::dimensionality_reduction::{perform_dimension_reduction, UMAPParams};

fn reduce_with_params() -> Result<(), Box<dyn std::error::Error>> {
    let data = load_data()?;
    
    // Custom UMAP parameters
    let params = UMAPParams {
        n_neighbors: 30,        // Number of nearest neighbors
        min_dist: 0.1,         // Minimum distance between points
        n_epochs: 500,         // Training epochs
        learning_rate: 1.0,    // Learning rate
        random_state: Some(42), // For reproducibility
    };
    
    let result = perform_dimension_reduction(&data, 2, Some(params))?;
    
    Ok(())
}
```

### HDBSCAN Clustering

#### Basic Usage

```rust
use rzn_cluster::clustering::{hdbscan_clustering, HDBSCANParams};

fn cluster_with_hdbscan() -> Result<(), Box<dyn std::error::Error>> {
    let data = vec![
        // Cluster 1
        vec![0.0, 0.0], vec![0.1, 0.1], vec![0.2, 0.0],
        // Cluster 2
        vec![5.0, 5.0], vec![5.1, 5.1], vec![5.2, 5.0],
        // Outlier
        vec![10.0, 10.0],
    ];
    
    let result = hdbscan_clustering(
        &data,
        2,    // min_cluster_size
        1,    // min_samples
        None, // default epsilon
        None, // default params
    )?;
    
    println!("Cluster assignments: {:?}", result.clusters);
    println!("Outliers: {:?}", result.outliers);
    println!("Probabilities: {:?}", result.probabilities);
    
    Ok(())
}
```

#### Advanced Configuration

```rust
use rzn_cluster::clustering::{hdbscan_clustering, HDBSCANParams};

fn advanced_hdbscan() -> Result<(), Box<dyn std::error::Error>> {
    let data = load_complex_data()?;
    
    let params = HDBSCANParams {
        metric: "euclidean",           // Distance metric
        cluster_selection_method: "eom", // Excess of Mass
        allow_single_cluster: false,    // Prevent single cluster
        prediction_data: false,         // Don't store prediction data
    };
    
    let result = hdbscan_clustering(
        &data,
        5,          // Larger min_cluster_size for bigger clusters
        3,          // More conservative min_samples
        Some(0.5),  // Custom epsilon
        Some(params),
    )?;
    
    // Analyze results
    let n_clusters = result.clusters.iter().filter(|&&c| c != -1).collect::<Vec<_>>().len();
    let n_outliers = result.outliers.len();
    
    println!("Found {} clusters with {} outliers", n_clusters, n_outliers);
    
    Ok(())
}
```

### Gaussian Mixture Model (GMM) Clustering

#### Basic Usage

```rust
use rzn_cluster::clustering::{gmm_clustering, GMMParams};

fn cluster_with_gmm() -> Result<(), Box<dyn std::error::Error>> {
    let data = generate_gaussian_data()?;
    
    let result = gmm_clustering(
        &data,
        3,    // Number of components
        None, // Default parameters
        None, // Default max iterations
        None, // Default tolerance
    )?;
    
    // GMM provides soft assignments
    for (i, &cluster) in result.clusters.iter().enumerate() {
        println!("Point {} assigned to cluster {} with probability {:.3}", 
                 i, cluster, result.probabilities[i]);
    }
    
    Ok(())
}
```

#### Advanced Configuration

```rust
use rzn_cluster::clustering::{gmm_clustering, GMMParams};

fn advanced_gmm() -> Result<(), Box<dyn std::error::Error>> {
    let data = load_data()?;
    
    let params = GMMParams {
        covariance_type: "full",     // Full covariance matrices
        init_params: "kmeans",       // Initialize with k-means
        n_init: 10,                  // Number of initializations
        random_state: Some(42),      // Reproducibility
    };
    
    let result = gmm_clustering(
        &data,
        5,          // 5 components
        Some(params),
        Some(200),  // Max 200 iterations
        Some(1e-4), // Convergence tolerance
    )?;
    
    // Access model parameters
    println!("Converged: {}", result.converged);
    println!("Log-likelihood: {}", result.log_likelihood);
    
    Ok(())
}
```

### K-means Clustering

#### Basic Usage

```rust
use rzn_cluster::clustering::{kmeans_clustering, KMeansParams};

fn cluster_with_kmeans() -> Result<(), Box<dyn std::error::Error>> {
    let data = vec![
        vec![1.0, 1.0], vec![1.5, 2.0],
        vec![3.0, 4.0], vec![5.0, 7.0],
        vec![3.5, 5.0], vec![4.5, 5.0],
    ];
    
    let result = kmeans_clustering(
        &data,
        2,    // Number of clusters
        None, // Default parameters
        None, // Default max iterations
        None, // Default tolerance
    )?;
    
    println!("Cluster centers: {:?}", result.centers);
    println!("Inertia: {}", result.inertia);
    
    Ok(())
}
```

#### Advanced Configuration

```rust
use rzn_cluster::clustering::{kmeans_clustering, KMeansParams};

fn advanced_kmeans() -> Result<(), Box<dyn std::error::Error>> {
    let data = load_data()?;
    
    let params = KMeansParams {
        init: "k-means++",      // Smart initialization
        n_init: 10,             // Multiple runs
        algorithm: "elkan",     // Faster algorithm for well-separated clusters
        random_state: Some(42), // Reproducibility
    };
    
    let result = kmeans_clustering(
        &data,
        8,          // 8 clusters
        Some(params),
        Some(300),  // Max iterations
        Some(1e-4), // Tolerance
    )?;
    
    // Evaluate clustering quality
    println!("Final inertia: {}", result.inertia);
    println!("Iterations to converge: {}", result.n_iter);
    
    Ok(())
}
```

## Configuration Options

### Dimensionality Reduction Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_neighbors` | usize | 15 | Number of nearest neighbors for manifold approximation |
| `min_dist` | f64 | 0.1 | Minimum distance between points in the embedded space |
| `n_epochs` | usize | 200 | Number of optimization epochs |
| `learning_rate` | f64 | 1.0 | Initial learning rate for optimization |
| `random_state` | Option<u64> | None | Seed for reproducibility |

### HDBSCAN Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `min_cluster_size` | usize | 5 | Minimum number of points to form a cluster |
| `min_samples` | usize | min_cluster_size | Points needed to form a dense region |
| `epsilon` | Option<f64> | None | Maximum distance between points |
| `metric` | &str | "euclidean" | Distance metric to use |
| `cluster_selection_method` | &str | "eom" | Method for selecting clusters |

### GMM Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_components` | usize | Required | Number of mixture components |
| `covariance_type` | &str | "full" | Type of covariance parameters |
| `max_iter` | usize | 100 | Maximum EM iterations |
| `tol` | f64 | 1e-3 | Convergence threshold |
| `init_params` | &str | "kmeans" | Method for initialization |

### K-means Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_clusters` | usize | Required | Number of clusters to form |
| `init` | &str | "k-means++" | Method for initialization |
| `max_iter` | usize | 300 | Maximum iterations |
| `tol` | f64 | 1e-4 | Convergence tolerance |
| `n_init` | usize | 10 | Number of runs with different seeds |

## Performance Considerations

### Memory Usage

- **Data Storage**: All algorithms work with `Vec<Vec<f64>>`, which provides flexibility but may not be optimal for very large datasets
- **Dimensionality Reduction**: Memory usage scales with O(n²) for distance computations
- **Clustering**: Memory requirements vary by algorithm:
  - HDBSCAN: O(n²) for distance matrix
  - GMM: O(n × k × d) for component parameters
  - K-means: O(n × k) for assignments

### Computational Complexity

- **Dimensionality Reduction**: O(n²) for neighbor graph construction
- **HDBSCAN**: O(n² log n) worst case
- **GMM**: O(n × k × d²) per iteration
- **K-means**: O(n × k × d) per iteration

### Optimization Tips

1. **Enable Platform-Specific Optimizations**
   ```toml
   [dependencies]
   rzn_cluster = { 
       git = "https://github.com/srv1n/rzn_cluster", 
       features = ["macos-accelerate"] 
   }
   ```

2. **Use Appropriate Algorithm Parameters**
   - Reduce `n_neighbors` for faster dimensionality reduction
   - Increase `min_cluster_size` for faster HDBSCAN
   - Use fewer `n_init` for faster but less stable results

3. **Preprocessing**
   - Normalize data when appropriate
   - Consider sampling for very large datasets
   - Remove redundant features before processing

## Error Handling

RZN Cluster uses Rust's `Result` type for comprehensive error handling:

```rust
use rzn_cluster::clustering::{ClusteringError, hdbscan_clustering};

fn handle_clustering_errors(data: &Vec<Vec<f64>>) {
    match hdbscan_clustering(data, 2, 1, None, None) {
        Ok(result) => {
            println!("Clustering successful: {} clusters found", 
                     result.clusters.iter().max().unwrap_or(&0) + 1);
        },
        Err(e) => {
            match e {
                ClusteringError::InvalidData(msg) => {
                    eprintln!("Data validation failed: {}", msg);
                },
                ClusteringError::InvalidParameters(msg) => {
                    eprintln!("Invalid parameters: {}", msg);
                },
                ClusteringError::ComputationError(msg) => {
                    eprintln!("Computation failed: {}", msg);
                },
                _ => {
                    eprintln!("Unexpected error: {}", e);
                }
            }
        }
    }
}
```

### Common Error Scenarios

1. **Empty Data**
   ```rust
   let empty_data: Vec<Vec<f64>> = vec![];
   // This will return InvalidData error
   ```

2. **Inconsistent Dimensions**
   ```rust
   let data = vec![
       vec![1.0, 2.0],
       vec![1.0, 2.0, 3.0], // Different dimension
   ];
   // This will return InvalidData error
   ```

3. **Invalid Parameters**
   ```rust
   // min_cluster_size > data points
   hdbscan_clustering(&small_data, 100, 1, None, None)?;
   // This will return InvalidParameters error
   ```

### Best Practices

1. Always validate data before processing
2. Use appropriate error types in your application
3. Provide meaningful error messages to users
4. Consider implementing retry logic for transient failures
5. Log errors for debugging in production

## Contributing Guidelines

We welcome contributions to RZN Cluster! Here's how you can help:

### Development Setup

1. Fork the repository
2. Clone your fork:
   ```bash
   git clone https://github.com/your-username/rzn_cluster
   cd rzn_cluster
   ```

3. Create a feature branch:
   ```bash
   git checkout -b feature/your-feature-name
   ```

### Code Standards

- Follow Rust naming conventions and idioms
- Use `cargo fmt` before committing
- Ensure `cargo clippy` passes without warnings
- Add tests for new functionality
- Document public APIs with doc comments

### Testing

- Unit tests go in the same file as the code
- Integration tests go in `tests/`
- Run all tests with `cargo test`
- Add benchmarks for performance-critical code

### Submitting Changes

1. Ensure all tests pass
2. Update documentation as needed
3. Create a pull request with:
   - Clear description of changes
   - Link to related issues
   - Test results
   - Benchmark comparisons (if applicable)

### Reporting Issues

When reporting issues, please include:
- Rust version (`rustc --version`)
- Operating system
- Minimal reproducible example
- Expected vs actual behavior
- Error messages or stack traces

## License

This project is licensed under the MIT License.

MIT License

Copyright (c) 2024 RZN Cluster Contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.