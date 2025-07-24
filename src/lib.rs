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
//! # fn main() -> anyhow::Result<()> {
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

/// Clustering algorithms for grouping similar data points
pub mod clustering;

/// Dimensionality reduction techniques for high-dimensional data
pub mod dimensionality_reduction;

/// Utility functions for vector operations and data conversions
pub mod utils;

// Clustering exports
pub use clustering::{
    ClusteringResult,
    ClusteringError,
    hdbscan_clustering,
    gmm_clustering,
    kmeans_clustering,
    group_by_cluster,
};

// Dimensionality reduction exports
pub use dimensionality_reduction::{
    EmbeddingResult,
    perform_dimension_reduction,
};

// Utils exports
pub use utils::{
    UtilsError,
    vec_to_array2,
    euclidean_distance,
    cosine_similarity,
    normalize_vectors,
    standardize_features,
    manhattan_distance,
    minkowski_distance,
}; 