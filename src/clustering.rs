use anyhow::{anyhow, Result};
// Array2 import removed - now using utils::vec_to_array2
use petal_clustering::{Fit as PetalFit, HDbscan};
use petal_neighbors::distance::Euclidean;
use std::collections::HashMap;
use linfa::prelude::*;
use linfa::DatasetBase;
use linfa_clustering::{GaussianMixtureModel, KMeans};
use rand_xoshiro::Xoshiro256Plus;
use rand::SeedableRng;
use thiserror::Error;

/// Custom error type for clustering operations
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

/// Validates that the input data is suitable for clustering
///
/// # Arguments
/// * `data` - The input data to validate
/// * `function_name` - Name of the function calling validation (for error messages)
///
/// # Returns
/// * `Result<(usize, usize)>` - Returns (num_rows, num_cols) if valid, otherwise an error
fn validate_data(data: &[Vec<f64>], function_name: &str) -> Result<(usize, usize)> {
    // Check if data is empty
    if data.is_empty() {
        return Err(anyhow!("{}: Input data is empty", function_name));
    }
    
    let nrows = data.len();
    let ncols = data[0].len();
    
    // Check if first row is empty
    if ncols == 0 {
        return Err(anyhow!("{}: Data contains empty rows", function_name));
    }
    
    // Check that all rows have the same number of columns
    for (i, row) in data.iter().enumerate() {
        if row.len() != ncols {
            return Err(anyhow!(
                "{}: Inconsistent number of columns. Row 0 has {} columns, but row {} has {} columns",
                function_name, ncols, i, row.len()
            ));
        }
        
        // Check for NaN or infinite values
        for (j, &value) in row.iter().enumerate() {
            if !value.is_finite() {
                return Err(anyhow!(
                    "{}: Invalid value (NaN or infinite) at row {}, column {}",
                    function_name, i, j
                ));
            }
        }
    }
    
    Ok((nrows, ncols))
}

/// Result of a clustering operation
#[derive(Debug, Clone)]
pub struct ClusteringResult {
    /// Mapping of cluster IDs to the indices of data points in that cluster
    pub clusters: HashMap<usize, Vec<usize>>,
    /// Indices of data points considered as outliers
    pub outliers: Vec<usize>,
    /// Flattened representation of cluster assignments (index = data point, value = cluster ID)
    pub assignments: Vec<usize>,
}

/// Performs HDBSCAN clustering on a dataset
///
/// HDBSCAN (Hierarchical Density-Based Spatial Clustering of Applications with Noise) is a 
/// density-based clustering algorithm that identifies clusters of varying densities and can 
/// detect outliers.
///
/// # Arguments
/// * `data` - A 2D array of data points to cluster
/// * `min_cluster_size` - Minimum number of points to form a cluster
/// * `min_samples` - Minimum number of neighbors required for a point to be considered a core point
/// * `epsilon` - Distance threshold for connecting points (default: 0.0001)
/// * `alpha` - Factor for determining cluster prominence (default: 1.0)
///
/// # Returns
/// * `Result<ClusteringResult>` - The clustering result or error
///
/// # Examples
///
/// ## Basic usage
/// ```
/// use rzn_cluster::clustering::{hdbscan_clustering, ClusteringResult};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// // Create sample 2D data with three clear clusters
/// let data = vec![
///     // Cluster 1: points around (0, 0)
///     vec![0.0, 0.0], vec![0.1, 0.1], vec![0.2, 0.0],
///     vec![0.0, 0.2], vec![0.1, 0.15],
///     // Cluster 2: points around (5, 5)
///     vec![5.0, 5.0], vec![5.1, 5.1], vec![5.2, 5.0],
///     vec![5.0, 5.2], vec![5.15, 5.15],
///     // Outlier points
///     vec![2.5, 2.5], vec![7.0, 1.0],
/// ];
///
/// let result = hdbscan_clustering(&data, 3, 2, None, None)?;
///
/// // Check the results
/// println!("Found {} clusters", result.clusters.len());
/// println!("Found {} outliers", result.outliers.len());
///
/// // Print cluster assignments
/// for (cluster_id, indices) in &result.clusters {
///     println!("Cluster {}: {:?}", cluster_id, indices);
/// }
/// # Ok(())
/// # }
/// ```
///
/// ## Using custom parameters
/// ```
/// use rzn_cluster::clustering::hdbscan_clustering;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let data = vec![
///     vec![1.0, 2.0, 3.0],
///     vec![1.1, 2.1, 3.1],
///     vec![10.0, 20.0, 30.0],
///     vec![10.1, 20.1, 30.1],
/// ];
///
/// // Custom parameters for more sensitive clustering
/// let result = hdbscan_clustering(
///     &data,
///     2,              // min_cluster_size
///     1,              // min_samples
///     Some(0.01),     // epsilon
///     Some(1.5),      // alpha
/// )?;
///
/// assert_eq!(result.clusters.len(), 2);
/// # Ok(())
/// # }
/// ```
///
/// ## Error handling
/// ```
/// use rzn_cluster::clustering::hdbscan_clustering;
///
/// # fn main() {
/// // Empty data
/// let empty_data: Vec<Vec<f64>> = vec![];
/// assert!(hdbscan_clustering(&empty_data, 3, 2, None, None).is_err());
///
/// // Invalid parameters
/// let data = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
/// assert!(hdbscan_clustering(&data, 0, 2, None, None).is_err()); // min_cluster_size too small
/// assert!(hdbscan_clustering(&data, 3, 5, None, None).is_err()); // min_samples > data points
/// # }
/// ```
pub fn hdbscan_clustering(
    data: &[Vec<f64>],
    min_cluster_size: usize,
    min_samples: usize,
    epsilon: Option<f64>,
    alpha: Option<f64>,
) -> Result<ClusteringResult> {
    // Validate input data
    let (nrows, _ncols) = validate_data(data, "hdbscan_clustering")?;
    
    // Validate parameters
    if min_cluster_size < 2 {
        return Err(anyhow!(
            "hdbscan_clustering: min_cluster_size must be at least 2, got {}",
            min_cluster_size
        ));
    }
    
    if min_samples < 1 {
        return Err(anyhow!(
            "hdbscan_clustering: min_samples must be at least 1, got {}",
            min_samples
        ));
    }
    
    if min_samples > nrows {
        return Err(anyhow!(
            "hdbscan_clustering: min_samples ({}) cannot be greater than the number of data points ({})",
            min_samples, nrows
        ));
    }
    
    if let Some(eps) = epsilon {
        if eps < 0.0 {
            return Err(anyhow!(
                "hdbscan_clustering: epsilon must be non-negative, got {}",
                eps
            ));
        }
    }
    
    if let Some(a) = alpha {
        if a <= 0.0 {
            return Err(anyhow!(
                "hdbscan_clustering: alpha must be positive, got {}",
                a
            ));
        }
    }
    
    // Convert data to ndarray format - use vec_to_array2 utility for better performance
    let data_array = crate::utils::vec_to_array2(data)
        .map_err(|e| anyhow!(ClusteringError::DataShapeError(
            format!("Failed to convert data to array: {}", e)
        )))?;
    
    // Create HDBSCAN algorithm with parameters
    let mut hdbscan = HDbscan {
        eps: epsilon.unwrap_or(0.0001),
        alpha: alpha.unwrap_or(1.0),
        min_samples,
        min_cluster_size,
        metric: Euclidean::default(),
        boruvka: true,
    };
    
    // Perform clustering
    let (clusters, outliers) = PetalFit::fit(&mut hdbscan, &data_array);
    
    // Create cluster assignments vector (0 is reserved for outliers)
    let mut assignments = vec![0; nrows];
    for (cluster_id, indices) in clusters.iter() {
        for &idx in indices {
            assignments[idx] = *cluster_id;
        }
    }
    
    Ok(ClusteringResult {
        clusters,
        outliers,
        assignments,
    })
}

/// Performs GMM (Gaussian Mixture Model) clustering on a dataset
///
/// GMM is a probabilistic model that assumes data points are generated from a mixture of a 
/// finite number of Gaussian distributions with unknown parameters. Unlike K-means, GMM can 
/// capture elliptical cluster shapes and provides soft cluster assignments.
///
/// # Arguments
/// * `data` - A 2D array of data points to cluster
/// * `n_clusters` - Number of clusters to create
/// * `n_runs` - Number of runs to perform (default: 10)
/// * `tolerance` - Convergence tolerance (default: 1e-4)
/// * `seed` - Random seed for reproducibility (default: 42)
///
/// # Returns
/// * `Result<ClusteringResult>` - The clustering result or error
///
/// # Examples
///
/// ## Basic usage
/// ```
/// use rzn_cluster::clustering::{gmm_clustering, ClusteringResult};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// // Create sample data with two overlapping clusters
/// let data = vec![
///     // Cluster 1
///     vec![1.0, 1.0], vec![1.5, 1.5], vec![2.0, 1.0],
///     vec![1.0, 2.0], vec![1.5, 2.5],
///     // Cluster 2
///     vec![4.0, 4.0], vec![4.5, 3.5], vec![5.0, 4.0],
///     vec![4.0, 5.0], vec![4.5, 4.5],
/// ];
///
/// let result = gmm_clustering(&data, 2, None, None, None)?;
///
/// // GMM assigns all points to clusters (no outliers)
/// assert_eq!(result.outliers.len(), 0);
/// assert_eq!(result.clusters.len(), 2);
///
/// // Each point has a cluster assignment
/// assert_eq!(result.assignments.len(), data.len());
/// # Ok(())
/// # }
/// ```
///
/// ## With custom parameters for reproducibility
/// ```
/// use rzn_cluster::clustering::gmm_clustering;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let data = vec![
///     vec![1.0, 2.0, 3.0],
///     vec![1.1, 2.1, 3.1],
///     vec![10.0, 20.0, 30.0],
///     vec![10.1, 20.1, 30.1],
///     vec![10.2, 20.2, 30.2],
/// ];
///
/// // Use custom parameters for deterministic results
/// let result1 = gmm_clustering(
///     &data,
///     2,              // n_clusters
///     Some(5),        // n_runs
///     Some(1e-6),     // tolerance
///     Some(12345),    // seed for reproducibility
/// )?;
///
/// // Same seed produces same results
/// let result2 = gmm_clustering(&data, 2, Some(5), Some(1e-6), Some(12345))?;
/// assert_eq!(result1.assignments, result2.assignments);
/// # Ok(())
/// # }
/// ```
///
/// ## Error handling
/// ```
/// use rzn_cluster::clustering::gmm_clustering;
///
/// # fn main() {
/// // Invalid number of clusters
/// let data = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
/// assert!(gmm_clustering(&data, 0, None, None, None).is_err());
/// assert!(gmm_clustering(&data, 5, None, None, None).is_err()); // More clusters than points
///
/// // Invalid parameters
/// assert!(gmm_clustering(&data, 2, Some(0), None, None).is_err()); // Invalid n_runs
/// assert!(gmm_clustering(&data, 2, None, Some(-1.0), None).is_err()); // Invalid tolerance
/// # }
/// ```
pub fn gmm_clustering(
    data: &[Vec<f64>],
    n_clusters: usize,
    n_runs: Option<usize>,
    tolerance: Option<f64>,
    seed: Option<u64>,
) -> Result<ClusteringResult> {
    // Validate input data
    let (nrows, _ncols) = validate_data(data, "gmm_clustering")?;
    
    // Validate parameters
    if n_clusters == 0 {
        return Err(anyhow!(ClusteringError::InvalidParameter(
            "n_clusters must be greater than 0".to_string()
        )));
    }
    
    if n_clusters > nrows {
        return Err(anyhow!(ClusteringError::InvalidConfiguration(
            format!("n_clusters ({}) cannot be greater than the number of data points ({})", n_clusters, nrows)
        )));
    }
    
    if let Some(runs) = n_runs {
        if runs == 0 {
            return Err(anyhow!(ClusteringError::InvalidParameter(
                format!("n_runs must be greater than 0, got {}", runs)
            )));
        }
    }
    
    if let Some(tol) = tolerance {
        if tol <= 0.0 {
            return Err(anyhow!(ClusteringError::InvalidParameter(
                format!("tolerance must be positive, got {}", tol)
            )));
        }
    }
    
    // Convert data to ndarray format for linfa - use vec_to_array2 utility for better performance
    let data_array = crate::utils::vec_to_array2(data)
        .map_err(|e| anyhow!(ClusteringError::DataShapeError(
            format!("Failed to convert data to array: {}", e)
        )))?;
    
    // Create dataset for GMM
    let dataset = DatasetBase::from(data_array);
    
    // Initialize random number generator
    let rng = Xoshiro256Plus::seed_from_u64(seed.unwrap_or(42));
    
    // Configure and run GMM
    let gmm = GaussianMixtureModel::params(n_clusters)
        .n_runs(n_runs.unwrap_or(10) as u64)
        .tolerance(tolerance.unwrap_or(1e-4))
        .with_rng(rng)
        .fit(&dataset)
        .map_err(|e| anyhow!(ClusteringError::AlgorithmError(
            format!("GMM fitting failed with {} clusters and {} runs: {}", n_clusters, n_runs.unwrap_or(10), e)
        )))?;
    
    // Get cluster assignments
    let clustered_data = gmm.predict(dataset);
    let targets = clustered_data.targets();
    
    // Convert to the ClusteringResult format
    let mut clusters: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut assignments = vec![0; nrows];
    
    for (idx, &cluster_id) in targets.iter().enumerate() {
        // Store assignment
        assignments[idx] = cluster_id;
        
        // Add to clusters map
        clusters.entry(cluster_id)
            .or_default()
            .push(idx);
    }
    
    // GMM assigns all points to clusters, so there are no outliers
    let outliers = Vec::new();
    
    Ok(ClusteringResult {
        clusters,
        outliers,
        assignments,
    })
}

/// Performs K-means clustering on a dataset
///
/// K-means is a centroid-based clustering algorithm that partitions data into k clusters by 
/// minimizing the within-cluster sum of squares. It's efficient but assumes spherical clusters 
/// and requires specifying the number of clusters in advance.
///
/// # Arguments
/// * `data` - A 2D array of data points to cluster
/// * `n_clusters` - Number of clusters to create
/// * `max_iterations` - Maximum number of iterations (default: 100)
/// * `tolerance` - Convergence tolerance (default: 1e-4)
/// * `seed` - Random seed for reproducibility (default: 42)
///
/// # Returns
/// * `Result<ClusteringResult>` - The clustering result or error
///
/// # Examples
///
/// ## Basic usage
/// ```
/// use rzn_cluster::clustering::{kmeans_clustering, ClusteringResult};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// // Create sample data with three well-separated clusters
/// let data = vec![
///     // Cluster 1: around origin
///     vec![0.0, 0.0], vec![0.5, 0.5], vec![1.0, 0.0],
///     // Cluster 2: around (5, 5)
///     vec![5.0, 5.0], vec![5.5, 5.5], vec![6.0, 5.0],
///     // Cluster 3: around (10, 0)
///     vec![10.0, 0.0], vec![10.5, 0.5], vec![11.0, 0.0],
/// ];
///
/// let result = kmeans_clustering(&data, 3, None, None, None)?;
///
/// // K-means assigns all points to clusters
/// assert_eq!(result.clusters.len(), 3);
/// assert_eq!(result.outliers.len(), 0);
/// assert_eq!(result.assignments.len(), data.len());
///
/// // Verify each cluster has 3 points
/// for (_, indices) in &result.clusters {
///     assert_eq!(indices.len(), 3);
/// }
/// # Ok(())
/// # }
/// ```
///
/// ## Fine-tuning convergence
/// ```
/// use rzn_cluster::clustering::kmeans_clustering;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let data = vec![
///     vec![1.0, 2.0, 3.0, 4.0],
///     vec![1.1, 2.1, 3.1, 4.1],
///     vec![10.0, 20.0, 30.0, 40.0],
///     vec![10.1, 20.1, 30.1, 40.1],
/// ];
///
/// // Use stricter convergence criteria
/// let result = kmeans_clustering(
///     &data,
///     2,                  // n_clusters
///     Some(50),           // max_iterations
///     Some(1e-8),         // tolerance (stricter)
///     Some(42),           // seed
/// )?;
///
/// // Verify two clusters found
/// assert_eq!(result.clusters.len(), 2);
/// # Ok(())
/// # }
/// ```
///
/// ## Reproducible clustering
/// ```
/// use rzn_cluster::clustering::kmeans_clustering;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let data = vec![
///     vec![1.0, 1.0],
///     vec![1.5, 1.5],
///     vec![5.0, 5.0],
///     vec![5.5, 5.5],
/// ];
///
/// // Using the same seed produces identical results
/// let result1 = kmeans_clustering(&data, 2, None, None, Some(12345))?;
/// let result2 = kmeans_clustering(&data, 2, None, None, Some(12345))?;
///
/// assert_eq!(result1.assignments, result2.assignments);
/// # Ok(())
/// # }
/// ```
///
/// ## Error handling
/// ```
/// use rzn_cluster::clustering::kmeans_clustering;
///
/// # fn main() {
/// let data = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
///
/// // Invalid number of clusters
/// assert!(kmeans_clustering(&data, 0, None, None, None).is_err());
/// assert!(kmeans_clustering(&data, 3, None, None, None).is_err()); // More clusters than points
///
/// // Invalid parameters
/// assert!(kmeans_clustering(&data, 2, Some(0), None, None).is_err()); // Invalid max_iterations
/// assert!(kmeans_clustering(&data, 2, None, Some(0.0), None).is_err()); // Invalid tolerance
///
/// // Inconsistent data dimensions
/// let bad_data = vec![vec![1.0, 2.0], vec![3.0]];
/// assert!(kmeans_clustering(&bad_data, 2, None, None, None).is_err());
/// # }
/// ```
pub fn kmeans_clustering(
    data: &[Vec<f64>],
    n_clusters: usize,
    max_iterations: Option<usize>,
    tolerance: Option<f64>,
    seed: Option<u64>,
) -> Result<ClusteringResult> {
    // Validate input data
    let (nrows, _ncols) = validate_data(data, "kmeans_clustering")?;
    
    // Validate parameters
    if n_clusters == 0 {
        return Err(anyhow!(ClusteringError::InvalidParameter(
            "n_clusters must be greater than 0".to_string()
        )));
    }
    
    if n_clusters > nrows {
        return Err(anyhow!(ClusteringError::InvalidConfiguration(
            format!("n_clusters ({}) cannot be greater than the number of data points ({})", n_clusters, nrows)
        )));
    }
    
    if let Some(max_iter) = max_iterations {
        if max_iter == 0 {
            return Err(anyhow!(ClusteringError::InvalidParameter(
                format!("max_iterations must be greater than 0, got {}", max_iter)
            )));
        }
    }
    
    if let Some(tol) = tolerance {
        if tol <= 0.0 {
            return Err(anyhow!(ClusteringError::InvalidParameter(
                format!("tolerance must be positive, got {}", tol)
            )));
        }
    }
    
    // Convert data to ndarray format for linfa - use vec_to_array2 utility for better performance
    let data_array = crate::utils::vec_to_array2(data)
        .map_err(|e| anyhow!(ClusteringError::DataShapeError(
            format!("Failed to convert data to array: {}", e)
        )))?;
    
    // Create dataset for KMeans
    let dataset = DatasetBase::from(data_array);
    
    // Initialize random number generator
    let rng = Xoshiro256Plus::seed_from_u64(seed.unwrap_or(42));
    
    // Configure and run KMeans
    let kmeans = KMeans::params_with_rng(n_clusters, rng)
        .max_n_iterations(max_iterations.unwrap_or(100) as u64)
        .tolerance(tolerance.unwrap_or(1e-4))
        .fit(&dataset)
        .map_err(|e| anyhow!(ClusteringError::AlgorithmError(
            format!("KMeans fitting failed with {} clusters and {} iterations: {}", n_clusters, max_iterations.unwrap_or(100), e)
        )))?;
    
    // Get cluster assignments
    let clustered_data = kmeans.predict(dataset);
    let targets = clustered_data.targets();
    
    // Convert to the ClusteringResult format
    let mut clusters: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut assignments = vec![0; nrows];
    
    for (idx, &cluster_id) in targets.iter().enumerate() {
        // Store assignment
        assignments[idx] = cluster_id;
        
        // Add to clusters map
        clusters.entry(cluster_id)
            .or_default()
            .push(idx);
    }
    
    // KMeans assigns all points to clusters, so there are no outliers
    let outliers = Vec::new();
    
    Ok(ClusteringResult {
        clusters,
        outliers,
        assignments,
    })
}

/// Group items by their cluster assignment
///
/// This utility function takes cluster assignments from any clustering algorithm and groups 
/// the original items according to their cluster membership. It's generic over the item type, 
/// allowing you to group any kind of data.
///
/// # Arguments
/// * `cluster_assignments` - Vector of cluster assignments (index = data point, value = cluster ID)
/// * `items` - Vector of items to group by cluster assignment
///
/// # Returns
/// * `Result<HashMap<usize, Vec<T>>>` - Mapping of cluster IDs to vectors of items, or an error
///
/// # Examples
///
/// ## Group strings by cluster
/// ```
/// use rzn_cluster::clustering::group_by_cluster;
/// use std::collections::HashMap;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// // Cluster assignments: [0, 1, 1, 0, 2]
/// let assignments = vec![0, 1, 1, 0, 2];
/// let items = vec!["apple", "banana", "berry", "apricot", "cherry"];
///
/// let grouped = group_by_cluster(&assignments, &items)?;
///
/// // Check the groupings
/// assert_eq!(grouped.get(&0).unwrap(), &vec!["apple", "apricot"]);
/// assert_eq!(grouped.get(&1).unwrap(), &vec!["banana", "berry"]);
/// assert_eq!(grouped.get(&2).unwrap(), &vec!["cherry"]);
/// # Ok(())
/// # }
/// ```
///
/// ## Group custom structs
/// ```
/// use rzn_cluster::clustering::group_by_cluster;
///
/// #[derive(Clone, Debug, PartialEq)]
/// struct DataPoint {
///     id: u32,
///     value: f64,
/// }
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let assignments = vec![0, 0, 1, 1, 1];
/// let items = vec![
///     DataPoint { id: 1, value: 10.0 },
///     DataPoint { id: 2, value: 11.0 },
///     DataPoint { id: 3, value: 20.0 },
///     DataPoint { id: 4, value: 21.0 },
///     DataPoint { id: 5, value: 22.0 },
/// ];
///
/// let grouped = group_by_cluster(&assignments, &items)?;
///
/// assert_eq!(grouped.get(&0).unwrap().len(), 2);
/// assert_eq!(grouped.get(&1).unwrap().len(), 3);
/// # Ok(())
/// # }
/// ```
///
/// ## Using with clustering results
/// ```
/// use rzn_cluster::clustering::{kmeans_clustering, group_by_cluster};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// // Original data
/// let data = vec![
///     vec![1.0, 1.0],
///     vec![1.5, 1.5],
///     vec![5.0, 5.0],
///     vec![5.5, 5.5],
/// ];
///
/// // Associated labels
/// let labels = vec!["A", "B", "C", "D"];
///
/// // Perform clustering
/// let result = kmeans_clustering(&data, 2, None, None, None)?;
///
/// // Group labels by cluster
/// let grouped_labels = group_by_cluster(&result.assignments, &labels)?;
///
/// // Each cluster now has its associated labels
/// for (cluster_id, cluster_labels) in grouped_labels {
///     println!("Cluster {}: {:?}", cluster_id, cluster_labels);
/// }
/// # Ok(())
/// # }
/// ```
///
/// ## Error handling
/// ```
/// use rzn_cluster::clustering::group_by_cluster;
///
/// # fn main() {
/// // Empty inputs
/// let empty_assignments: Vec<usize> = vec![];
/// let empty_items: Vec<&str> = vec![];
/// assert!(group_by_cluster(&empty_assignments, &vec!["item"]).is_err());
/// assert!(group_by_cluster(&vec![0], &empty_items).is_err());
///
/// // Mismatched lengths
/// let assignments = vec![0, 1, 0];
/// let items = vec!["a", "b"]; // Only 2 items for 3 assignments
/// assert!(group_by_cluster(&assignments, &items).is_err());
/// # }
/// ```
pub fn group_by_cluster<T: Clone>(
    cluster_assignments: &[usize],
    items: &[T],
) -> Result<HashMap<usize, Vec<T>>> {
    // Validate inputs
    if cluster_assignments.is_empty() {
        return Err(anyhow!("group_by_cluster: cluster_assignments is empty"));
    }
    
    if items.is_empty() {
        return Err(anyhow!("group_by_cluster: items is empty"));
    }
    
    if cluster_assignments.len() != items.len() {
        return Err(anyhow!(
            "group_by_cluster: cluster_assignments length ({}) does not match items length ({})",
            cluster_assignments.len(),
            items.len()
        ));
    }
    
    // Pre-allocate HashMap with estimated capacity for better performance
    let mut result: HashMap<usize, Vec<T>> = HashMap::with_capacity(
        cluster_assignments.iter().copied().max().unwrap_or(0) + 1
    );
    
    // Pre-calculate cluster sizes to allocate vectors with proper capacity
    let mut cluster_sizes: HashMap<usize, usize> = HashMap::new();
    for &cluster in cluster_assignments.iter() {
        *cluster_sizes.entry(cluster).or_insert(0) += 1;
    }
    
    // Pre-allocate vectors with known capacity
    for (&cluster, &size) in cluster_sizes.iter() {
        result.insert(cluster, Vec::with_capacity(size));
    }
    
    // Now populate without reallocations
    for (idx, &cluster) in cluster_assignments.iter().enumerate() {
        result.get_mut(&cluster)
            .unwrap()
            .push(items[idx].clone());
    }
    
    Ok(result)
} 