//! # rzn_cluster
//!
//! A Rust library for clustering and dimensionality reduction of high-dimensional data.
//!
//! This library provides efficient implementations of popular clustering algorithms
//! (HDBSCAN, K-means, GMM) and dimensionality reduction techniques using HNSW and Annembed.
//!
//! ## Features
//!
//! - **Clustering algorithms**:
//!   - HDBSCAN: Density-based clustering with automatic cluster detection
//!   - K-means: Classic centroid-based clustering
//!   - GMM: Gaussian Mixture Model for probabilistic clustering
//!
//! - **Dimensionality reduction**:
//!   - HNSW-based graph construction for efficient nearest neighbor search
//!   - Annembed for manifold learning and dimension reduction
//!
//! - **Utilities**:
//!   - Vector operations (Euclidean distance, cosine similarity)
//!   - Data format conversions
//!
//! ## Basic Usage
//!
//! ```rust
//! use rzn_cluster::{hdbscan_clustering, perform_dimension_reduction, ClusteringResult};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! // Example data: 2D points
//! let data = vec![
//!     vec![1.0, 2.0],
//!     vec![1.5, 1.8],
//!     vec![5.0, 8.0],
//!     vec![8.0, 8.0],
//!     vec![1.0, 0.6],
//!     vec![9.0, 11.0],
//! ];
//!
//! // Perform HDBSCAN clustering
//! let result = hdbscan_clustering(&data, 2, 2, None, None)?;
//! println!("Found {} clusters", result.clusters.len());
//!
//! // Reduce dimensions from high-dimensional data
//! let high_dim_data = vec![vec![1.0; 100]; 50]; // 50 points in 100D
//! let reduced = perform_dimension_reduction(&high_dim_data, 2, None)?;
//! println!("Reduced to {} dimensions", reduced.embeddings[0].len());
//! # Ok(())
//! # }
//! ```

mod metrics;
mod validation;

/// Clustering algorithms for grouping similar data points
pub mod clustering;

/// Dimensionality reduction techniques for high-dimensional data
pub mod dimensionality_reduction;

/// Utility functions for vector operations and data conversions
pub mod utils;

// Clustering exports
pub use clustering::{
    gmm_clustering, gmm_clustering_array, gmm_clustering_with_params, group_by_cluster,
    hdbscan_clustering, hdbscan_clustering_array, hdbscan_clustering_with_params,
    kmeans_clustering, kmeans_clustering_array, kmeans_clustering_with_params, ClusteringError,
    ClusteringResult, GmmParams, GmmParamsBuilder, GroupedItems, HdbscanMetric, HdbscanParams,
    HdbscanParamsBuilder, KMeansParams, KMeansParamsBuilder,
};

// Dimensionality reduction exports
pub use dimensionality_reduction::{
    perform_dimension_reduction, perform_dimension_reduction_array,
    perform_dimension_reduction_array_with_params, perform_dimension_reduction_with_params,
    DimensionReductionParams, DimensionReductionParamsBuilder, DimensionalityReductionError,
    EmbeddingParams, EmbeddingResult, HnswParams,
};

// Utils exports
pub use utils::{
    cosine_similarity, euclidean_distance, manhattan_distance, minkowski_distance,
    normalize_vectors, slice_to_array2, standardize_features, vec_to_array2, UtilsError,
};
