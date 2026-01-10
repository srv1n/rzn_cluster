use crate::metrics::CosineDistance;
use crate::validation::{
    validate_array2, validate_nonzero_norms_array, validate_nonzero_norms_vecs, validate_vecs,
};
use linfa::prelude::*;
use linfa::DatasetBase;
use linfa_clustering::{GaussianMixtureModel, KMeans};
use ndarray::ArrayView2;
use petal_clustering::{Fit as PetalFit, HDbscan};
use petal_neighbors::distance::Euclidean;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256Plus;
use std::collections::HashMap;
use thiserror::Error;

/// Custom error type for clustering operations
#[derive(Error, Debug)]
pub enum ClusteringError {
    #[error("Input data is empty")]
    EmptyData,

    #[error("Data contains empty rows")]
    EmptyRow,

    #[error(
        "Inconsistent number of columns: expected {expected} columns in row 0, found {found} columns in row {row}"
    )]
    InconsistentDimensions {
        expected: usize,
        found: usize,
        row: usize,
    },

    #[error("Invalid value (NaN or infinite) at row {row}, column {col}")]
    NonFinite { row: usize, col: usize },

    #[error("Zero-magnitude vector at row {row} is invalid for cosine distance")]
    ZeroNorm { row: usize },

    #[error("Invalid clustering parameter: {0}")]
    InvalidParameter(String),

    #[error("Data conversion error: {0}")]
    DataShapeError(String),

    #[error("Clustering algorithm failed: {0}")]
    AlgorithmError(String),

    #[error("Invalid cluster configuration: {0}")]
    InvalidConfiguration(String),
}

impl From<crate::validation::ValidationError> for ClusteringError {
    fn from(value: crate::validation::ValidationError) -> Self {
        match value {
            crate::validation::ValidationError::EmptyData => Self::EmptyData,
            crate::validation::ValidationError::EmptyRow => Self::EmptyRow,
            crate::validation::ValidationError::InconsistentDimensions {
                expected,
                found,
                row,
            } => Self::InconsistentDimensions {
                expected,
                found,
                row,
            },
            crate::validation::ValidationError::NonFinite { row, col } => {
                Self::NonFinite { row, col }
            }
            crate::validation::ValidationError::ZeroNorm { row } => Self::ZeroNorm { row },
        }
    }
}

/// Distance metrics supported by HDBSCAN.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Default)]
pub enum HdbscanMetric {
    /// Euclidean (L2) distance.
    #[default]
    Euclidean,
    /// Cosine distance (1 - cosine similarity). Requires non-zero vectors.
    Cosine,
}

/// Parameters for HDBSCAN clustering.
#[derive(Debug, Clone)]
pub struct HdbscanParams {
    pub min_cluster_size: usize,
    pub min_samples: usize,
    pub epsilon: f64,
    pub alpha: f64,
    pub metric: HdbscanMetric,
    pub boruvka: bool,
}

impl HdbscanParams {
    pub fn new(min_cluster_size: usize, min_samples: usize) -> Self {
        Self {
            min_cluster_size,
            min_samples,
            epsilon: 0.0001,
            alpha: 1.0,
            metric: HdbscanMetric::Euclidean,
            boruvka: true,
        }
    }
}

impl Default for HdbscanParams {
    fn default() -> Self {
        Self::new(5, 5)
    }
}

/// Builder for HdbscanParams.
#[derive(Default)]
pub struct HdbscanParamsBuilder {
    params: HdbscanParams,
}

impl HdbscanParamsBuilder {
    pub fn new(min_cluster_size: usize, min_samples: usize) -> Self {
        Self {
            params: HdbscanParams::new(min_cluster_size, min_samples),
        }
    }

    pub fn epsilon(mut self, epsilon: f64) -> Self {
        self.params.epsilon = epsilon;
        self
    }

    pub fn alpha(mut self, alpha: f64) -> Self {
        self.params.alpha = alpha;
        self
    }

    pub fn metric(mut self, metric: HdbscanMetric) -> Self {
        self.params.metric = metric;
        self
    }

    pub fn boruvka(mut self, boruvka: bool) -> Self {
        self.params.boruvka = boruvka;
        self
    }

    pub fn build(self) -> HdbscanParams {
        self.params
    }
}

/// Parameters for K-means clustering.
#[derive(Debug, Clone)]
pub struct KMeansParams {
    pub n_clusters: usize,
    pub max_iterations: usize,
    pub tolerance: f64,
    pub seed: Option<u64>,
}

impl KMeansParams {
    pub fn new(n_clusters: usize) -> Self {
        Self {
            n_clusters,
            max_iterations: 100,
            tolerance: 1e-4,
            seed: Some(42),
        }
    }
}

/// Builder for KMeansParams.
pub struct KMeansParamsBuilder {
    params: KMeansParams,
}

impl Default for KMeansParamsBuilder {
    fn default() -> Self {
        Self::new(2)
    }
}

impl KMeansParamsBuilder {
    pub fn new(n_clusters: usize) -> Self {
        Self {
            params: KMeansParams::new(n_clusters),
        }
    }

    pub fn max_iterations(mut self, max_iterations: usize) -> Self {
        self.params.max_iterations = max_iterations;
        self
    }

    pub fn tolerance(mut self, tolerance: f64) -> Self {
        self.params.tolerance = tolerance;
        self
    }

    pub fn seed(mut self, seed: Option<u64>) -> Self {
        self.params.seed = seed;
        self
    }

    pub fn build(self) -> KMeansParams {
        self.params
    }
}

/// Parameters for Gaussian Mixture Model (GMM) clustering.
#[derive(Debug, Clone)]
pub struct GmmParams {
    pub n_clusters: usize,
    pub n_runs: usize,
    pub tolerance: f64,
    pub seed: Option<u64>,
}

impl GmmParams {
    pub fn new(n_clusters: usize) -> Self {
        Self {
            n_clusters,
            n_runs: 10,
            tolerance: 1e-4,
            seed: Some(42),
        }
    }
}

/// Builder for GmmParams.
pub struct GmmParamsBuilder {
    params: GmmParams,
}

impl Default for GmmParamsBuilder {
    fn default() -> Self {
        Self::new(2)
    }
}

impl GmmParamsBuilder {
    pub fn new(n_clusters: usize) -> Self {
        Self {
            params: GmmParams::new(n_clusters),
        }
    }

    pub fn n_runs(mut self, n_runs: usize) -> Self {
        self.params.n_runs = n_runs;
        self
    }

    pub fn tolerance(mut self, tolerance: f64) -> Self {
        self.params.tolerance = tolerance;
        self
    }

    pub fn seed(mut self, seed: Option<u64>) -> Self {
        self.params.seed = seed;
        self
    }

    pub fn build(self) -> GmmParams {
        self.params
    }
}

/// Result of a clustering operation.
#[derive(Debug, Clone)]
pub struct ClusteringResult {
    /// Mapping of cluster IDs to the indices of data points in that cluster.
    pub clusters: HashMap<usize, Vec<usize>>,
    /// Indices of data points considered as outliers.
    pub outliers: Vec<usize>,
    /// Cluster assignment per data point (None indicates outlier).
    pub assignments: Vec<Option<usize>>,
}

/// Grouped items by cluster assignment.
#[derive(Debug, Clone)]
pub struct GroupedItems<T> {
    pub clusters: HashMap<usize, Vec<T>>,
    pub outliers: Vec<T>,
}

fn validate_hdbscan_params(params: &HdbscanParams, nrows: usize) -> Result<(), ClusteringError> {
    if params.min_cluster_size < 2 {
        return Err(ClusteringError::InvalidParameter(
            "min_cluster_size must be at least 2".to_string(),
        ));
    }

    if params.min_samples < 1 {
        return Err(ClusteringError::InvalidParameter(
            "min_samples must be at least 1".to_string(),
        ));
    }

    if params.min_samples > nrows {
        return Err(ClusteringError::InvalidConfiguration(format!(
            "min_samples ({}) cannot be greater than the number of data points ({})",
            params.min_samples, nrows
        )));
    }

    if params.epsilon < 0.0 {
        return Err(ClusteringError::InvalidParameter(
            "epsilon must be non-negative".to_string(),
        ));
    }

    if params.alpha <= 0.0 {
        return Err(ClusteringError::InvalidParameter(
            "alpha must be positive".to_string(),
        ));
    }

    Ok(())
}

fn validate_kmeans_params(params: &KMeansParams, nrows: usize) -> Result<(), ClusteringError> {
    if params.n_clusters == 0 {
        return Err(ClusteringError::InvalidParameter(
            "n_clusters must be greater than 0".to_string(),
        ));
    }

    if params.n_clusters > nrows {
        return Err(ClusteringError::InvalidConfiguration(format!(
            "n_clusters ({}) cannot be greater than the number of data points ({})",
            params.n_clusters, nrows
        )));
    }

    if params.max_iterations == 0 {
        return Err(ClusteringError::InvalidParameter(
            "max_iterations must be greater than 0".to_string(),
        ));
    }

    if params.tolerance <= 0.0 {
        return Err(ClusteringError::InvalidParameter(
            "tolerance must be positive".to_string(),
        ));
    }

    Ok(())
}

fn validate_gmm_params(params: &GmmParams, nrows: usize) -> Result<(), ClusteringError> {
    if params.n_clusters == 0 {
        return Err(ClusteringError::InvalidParameter(
            "n_clusters must be greater than 0".to_string(),
        ));
    }

    if params.n_clusters > nrows {
        return Err(ClusteringError::InvalidConfiguration(format!(
            "n_clusters ({}) cannot be greater than the number of data points ({})",
            params.n_clusters, nrows
        )));
    }

    if params.n_runs == 0 {
        return Err(ClusteringError::InvalidParameter(
            "n_runs must be greater than 0".to_string(),
        ));
    }

    if params.tolerance <= 0.0 {
        return Err(ClusteringError::InvalidParameter(
            "tolerance must be positive".to_string(),
        ));
    }

    Ok(())
}

/// Performs HDBSCAN clustering on a dataset.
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
pub fn hdbscan_clustering(
    data: &[Vec<f64>],
    min_cluster_size: usize,
    min_samples: usize,
    epsilon: Option<f64>,
    alpha: Option<f64>,
) -> Result<ClusteringResult, ClusteringError> {
    let mut params = HdbscanParams::new(min_cluster_size, min_samples);
    if let Some(value) = epsilon {
        params.epsilon = value;
    }
    if let Some(value) = alpha {
        params.alpha = value;
    }

    hdbscan_clustering_with_params(data, &params)
}

/// Performs HDBSCAN clustering with a parameter struct.
///
/// # Examples
/// ```
/// use rzn_cluster::clustering::{HdbscanMetric, HdbscanParamsBuilder, hdbscan_clustering_with_params};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let data = vec![
///     vec![1.0, 2.0],
///     vec![1.1, 2.1],
///     vec![10.0, 20.0],
///     vec![10.1, 20.1],
/// ];
///
/// let params = HdbscanParamsBuilder::new(2, 1)
///     .epsilon(0.01)
///     .alpha(1.5)
///     .metric(HdbscanMetric::Euclidean)
///     .build();
///
/// let result = hdbscan_clustering_with_params(&data, &params)?;
/// assert_eq!(result.clusters.len(), 2);
/// # Ok(())
/// # }
/// ```
pub fn hdbscan_clustering_with_params(
    data: &[Vec<f64>],
    params: &HdbscanParams,
) -> Result<ClusteringResult, ClusteringError> {
    let (nrows, _) = validate_vecs(data)?;
    validate_hdbscan_params(params, nrows)?;

    if params.metric == HdbscanMetric::Cosine {
        validate_nonzero_norms_vecs(data)?;
    }

    let data_array = crate::utils::vec_to_array2(data)
        .map_err(|e| ClusteringError::DataShapeError(e.to_string()))?;

    hdbscan_clustering_array(data_array.view(), params)
}

/// Performs HDBSCAN on an ndarray view without converting from Vec<Vec<f64>>.
pub fn hdbscan_clustering_array(
    data: ArrayView2<f64>,
    params: &HdbscanParams,
) -> Result<ClusteringResult, ClusteringError> {
    let (nrows, _) = validate_array2(data)?;
    validate_hdbscan_params(params, nrows)?;

    if params.metric == HdbscanMetric::Cosine {
        validate_nonzero_norms_array(data)?;
    }

    let (clusters, outliers) = match params.metric {
        HdbscanMetric::Euclidean => {
            let mut hdbscan = HDbscan {
                eps: params.epsilon,
                alpha: params.alpha,
                min_samples: params.min_samples,
                min_cluster_size: params.min_cluster_size,
                metric: Euclidean::default(),
                boruvka: params.boruvka,
            };
            PetalFit::fit(&mut hdbscan, &data)
        }
        HdbscanMetric::Cosine => {
            let mut hdbscan = HDbscan {
                eps: params.epsilon,
                alpha: params.alpha,
                min_samples: params.min_samples,
                min_cluster_size: params.min_cluster_size,
                metric: CosineDistance,
                boruvka: params.boruvka,
            };
            PetalFit::fit(&mut hdbscan, &data)
        }
    };

    let mut assignments = vec![None; nrows];
    for (cluster_id, indices) in clusters.iter() {
        for &idx in indices {
            assignments[idx] = Some(*cluster_id);
        }
    }

    Ok(ClusteringResult {
        clusters,
        outliers,
        assignments,
    })
}

/// Performs GMM (Gaussian Mixture Model) clustering on a dataset.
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
pub fn gmm_clustering(
    data: &[Vec<f64>],
    n_clusters: usize,
    n_runs: Option<usize>,
    tolerance: Option<f64>,
    seed: Option<u64>,
) -> Result<ClusteringResult, ClusteringError> {
    let params = GmmParams {
        n_clusters,
        n_runs: n_runs.unwrap_or(10),
        tolerance: tolerance.unwrap_or(1e-4),
        seed: seed.or(Some(42)),
    };

    gmm_clustering_with_params(data, &params)
}

/// Performs GMM clustering with a parameter struct.
///
/// # Examples
/// ```
/// use rzn_cluster::clustering::{gmm_clustering_with_params, GmmParamsBuilder};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let data = vec![
///     vec![1.0, 1.0],
///     vec![1.5, 1.5],
///     vec![4.0, 4.0],
///     vec![4.5, 4.5],
/// ];
///
/// let params = GmmParamsBuilder::new(2)
///     .n_runs(5)
///     .tolerance(1e-6)
///     .seed(Some(12345))
///     .build();
///
/// let result = gmm_clustering_with_params(&data, &params)?;
/// assert_eq!(result.clusters.len(), 2);
/// # Ok(())
/// # }
/// ```
pub fn gmm_clustering_with_params(
    data: &[Vec<f64>],
    params: &GmmParams,
) -> Result<ClusteringResult, ClusteringError> {
    let (nrows, _) = validate_vecs(data)?;
    validate_gmm_params(params, nrows)?;

    let data_array = crate::utils::vec_to_array2(data)
        .map_err(|e| ClusteringError::DataShapeError(e.to_string()))?;

    gmm_clustering_array(data_array.view(), params)
}

/// Performs GMM clustering on an ndarray view.
pub fn gmm_clustering_array(
    data: ArrayView2<f64>,
    params: &GmmParams,
) -> Result<ClusteringResult, ClusteringError> {
    let (nrows, _) = validate_array2(data)?;
    validate_gmm_params(params, nrows)?;

    let dataset = DatasetBase::from(data.to_owned());
    let rng = Xoshiro256Plus::seed_from_u64(params.seed.unwrap_or(42));

    let gmm = GaussianMixtureModel::params(params.n_clusters)
        .n_runs(params.n_runs as u64)
        .tolerance(params.tolerance)
        .with_rng(rng)
        .fit(&dataset)
        .map_err(|e| {
            ClusteringError::AlgorithmError(format!(
                "GMM fitting failed with {} clusters and {} runs: {}",
                params.n_clusters, params.n_runs, e
            ))
        })?;

    let clustered_data = gmm.predict(dataset);
    let targets = clustered_data.targets();

    let mut clusters: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut assignments = vec![None; nrows];

    for (idx, &cluster_id) in targets.iter().enumerate() {
        assignments[idx] = Some(cluster_id);
        clusters.entry(cluster_id).or_default().push(idx);
    }

    Ok(ClusteringResult {
        clusters,
        outliers: Vec::new(),
        assignments,
    })
}

/// Performs K-means clustering on a dataset.
///
/// K-means is a centroid-based clustering algorithm that partitions data into k clusters by
/// minimizing the within-cluster sum of squares.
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
pub fn kmeans_clustering(
    data: &[Vec<f64>],
    n_clusters: usize,
    max_iterations: Option<usize>,
    tolerance: Option<f64>,
    seed: Option<u64>,
) -> Result<ClusteringResult, ClusteringError> {
    let params = KMeansParams {
        n_clusters,
        max_iterations: max_iterations.unwrap_or(100),
        tolerance: tolerance.unwrap_or(1e-4),
        seed: seed.or(Some(42)),
    };

    kmeans_clustering_with_params(data, &params)
}

/// Performs K-means clustering with a parameter struct.
///
/// # Examples
/// ```
/// use rzn_cluster::clustering::{kmeans_clustering_with_params, KMeansParamsBuilder};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let data = vec![
///     vec![1.0, 1.0],
///     vec![1.5, 1.5],
///     vec![5.0, 5.0],
///     vec![5.5, 5.5],
/// ];
///
/// let params = KMeansParamsBuilder::new(2)
///     .max_iterations(50)
///     .tolerance(1e-8)
///     .seed(Some(12345))
///     .build();
///
/// let result = kmeans_clustering_with_params(&data, &params)?;
/// assert_eq!(result.clusters.len(), 2);
/// # Ok(())
/// # }
/// ```
pub fn kmeans_clustering_with_params(
    data: &[Vec<f64>],
    params: &KMeansParams,
) -> Result<ClusteringResult, ClusteringError> {
    let (nrows, _) = validate_vecs(data)?;
    validate_kmeans_params(params, nrows)?;

    let data_array = crate::utils::vec_to_array2(data)
        .map_err(|e| ClusteringError::DataShapeError(e.to_string()))?;

    kmeans_clustering_array(data_array.view(), params)
}

/// Performs K-means clustering on an ndarray view.
pub fn kmeans_clustering_array(
    data: ArrayView2<f64>,
    params: &KMeansParams,
) -> Result<ClusteringResult, ClusteringError> {
    let (nrows, _) = validate_array2(data)?;
    validate_kmeans_params(params, nrows)?;

    let dataset = DatasetBase::from(data.to_owned());
    let rng = Xoshiro256Plus::seed_from_u64(params.seed.unwrap_or(42));

    let kmeans = KMeans::params_with_rng(params.n_clusters, rng)
        .max_n_iterations(params.max_iterations as u64)
        .tolerance(params.tolerance)
        .fit(&dataset)
        .map_err(|e| {
            ClusteringError::AlgorithmError(format!(
                "KMeans fitting failed with {} clusters and {} iterations: {}",
                params.n_clusters, params.max_iterations, e
            ))
        })?;

    let clustered_data = kmeans.predict(dataset);
    let targets = clustered_data.targets();

    let mut clusters: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut assignments = vec![None; nrows];

    for (idx, &cluster_id) in targets.iter().enumerate() {
        assignments[idx] = Some(cluster_id);
        clusters.entry(cluster_id).or_default().push(idx);
    }

    Ok(ClusteringResult {
        clusters,
        outliers: Vec::new(),
        assignments,
    })
}

/// Group items by their cluster assignment.
///
/// This utility function takes cluster assignments and groups the original items
/// according to their cluster membership.
///
/// # Arguments
/// * `cluster_assignments` - Vector of cluster assignments (index = data point, value = cluster ID or None for outlier)
/// * `items` - Vector of items to group by cluster assignment
///
/// # Returns
/// * `Result<GroupedItems<T>>` - Grouped items and outliers
///
/// # Examples
///
/// ## Group strings by cluster
/// ```
/// use rzn_cluster::clustering::group_by_cluster;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let assignments = vec![Some(0), Some(1), Some(1), Some(0), None];
/// let items = vec!["apple", "banana", "berry", "apricot", "cherry"];
///
/// let grouped = group_by_cluster(&assignments, &items)?;
///
/// assert_eq!(grouped.clusters.get(&0), Some(&vec!["apple", "apricot"]));
/// assert_eq!(grouped.clusters.get(&1), Some(&vec!["banana", "berry"]));
/// assert_eq!(grouped.outliers, vec!["cherry"]);
/// # Ok(())
/// # }
/// ```
pub fn group_by_cluster<T: Clone>(
    cluster_assignments: &[Option<usize>],
    items: &[T],
) -> Result<GroupedItems<T>, ClusteringError> {
    if cluster_assignments.is_empty() {
        return Err(ClusteringError::InvalidParameter(
            "cluster_assignments is empty".to_string(),
        ));
    }

    if items.is_empty() {
        return Err(ClusteringError::InvalidParameter(
            "items is empty".to_string(),
        ));
    }

    if cluster_assignments.len() != items.len() {
        return Err(ClusteringError::InvalidParameter(format!(
            "cluster_assignments length ({}) does not match items length ({})",
            cluster_assignments.len(),
            items.len()
        )));
    }

    let mut cluster_sizes: HashMap<usize, usize> = HashMap::new();
    let mut outlier_count = 0usize;
    for &cluster in cluster_assignments {
        if let Some(cluster_id) = cluster {
            *cluster_sizes.entry(cluster_id).or_insert(0) += 1;
        } else {
            outlier_count += 1;
        }
    }

    let mut clusters: HashMap<usize, Vec<T>> = HashMap::with_capacity(cluster_sizes.len());
    for (cluster_id, size) in cluster_sizes {
        clusters.insert(cluster_id, Vec::with_capacity(size));
    }

    let mut outliers = Vec::with_capacity(outlier_count);

    for (idx, &cluster) in cluster_assignments.iter().enumerate() {
        match cluster {
            Some(cluster_id) => {
                if let Some(bucket) = clusters.get_mut(&cluster_id) {
                    bucket.push(items[idx].clone());
                } else {
                    clusters.insert(cluster_id, vec![items[idx].clone()]);
                }
            }
            None => outliers.push(items[idx].clone()),
        }
    }

    Ok(GroupedItems { clusters, outliers })
}
