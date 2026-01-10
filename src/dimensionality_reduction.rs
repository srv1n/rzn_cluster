//! Dimensionality reduction module for rzn_cluster
//!
//! This module provides flexible dimensionality reduction using HNSW (Hierarchical Navigable Small World)
//! graphs and Annembed for manifold learning. It allows you to reduce high-dimensional data to lower
//! dimensions while preserving the local structure of the data.
//!
//! # Examples
//!
//! ## Basic usage with default parameters
//! ```no_run
//! use rzn_cluster::dimensionality_reduction::perform_dimension_reduction;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let data = vec![
//!     vec![1.0, 2.0, 3.0, 4.0],
//!     vec![5.0, 6.0, 7.0, 8.0],
//!     vec![9.0, 10.0, 11.0, 12.0],
//! ];
//!
//! // Reduce to 2 dimensions
//! let result = perform_dimension_reduction(&data, 2, None)?;
//! # Ok(())
//! # }
//! ```
//!
//! ## Advanced usage with custom parameters
//! ```no_run
//! use rzn_cluster::dimensionality_reduction::{
//!     DimensionReductionParamsBuilder,
//!     perform_dimension_reduction_with_params
//! };
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let data = vec![/* your high-dimensional data */];
//!
//! let params = DimensionReductionParamsBuilder::new()
//!     .output_dim(3)                    // Target dimensions
//!     .sample_size(5000)                // Use only 5000 samples for speed
//!     .random_seed(12345)               // For reproducibility
//!     .ef_construction(100)             // Higher quality HNSW index
//!     .max_connections(150)             // More connections per node
//!     .k_neighbors(10)                  // More neighbors in k-NN graph
//!     .nb_grad_batch(50)                // More gradient batches
//!     .scale_rho(0.5)                   // Adjust distance scaling
//!     .beta(2.0)                        // Higher temperature
//!     .grad_step(0.1)                   // Smaller gradient steps
//!     .nb_sampling_by_edge(20)          // More negative samples
//!     .dmap_init(true)                  // Use diffusion map initialization
//!     .build();
//!
//! let result = perform_dimension_reduction_with_params(&data, params)?;
//! # Ok(())
//! # }
//! ```

use crate::validation::{validate_array2, validate_vecs, ValidationError};
use annembed::fromhnsw::kgraph::{kgraph_from_hnsw_all, KGraph};
use annembed::prelude::*;
use hnsw_rs::prelude::*;
use ndarray::ArrayView2;
use rand::seq::SliceRandom;
use rand_xoshiro::rand_core::SeedableRng;
use rand_xoshiro::Xoshiro256Plus;
use thiserror::Error;

/// Result structure returned by dimensionality reduction functions
#[derive(Clone, Debug)]
pub struct EmbeddingResult {
    /// The reduced-dimension embeddings
    pub embeddings: Vec<Vec<f64>>,
    /// Original indices of the data points (used when sampling)
    pub original_indices: Vec<usize>,
}

/// Parameters for configuring the dimensionality reduction process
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

/// HNSW (Hierarchical Navigable Small World) parameters
#[derive(Debug, Clone)]
pub struct HnswParams {
    /// Construction time parameter that controls the trade-off between
    /// construction time and index quality. Higher values lead to better
    /// quality but longer construction time.
    /// Default: 50
    pub ef_construction: usize,

    /// Maximum number of bi-directional links for each node.
    /// Controls memory consumption and search performance.
    /// Default: 70
    pub max_connections: usize,

    /// Number of layers in the hierarchical structure.
    /// Default: min(16, ln(num_points))
    pub nb_layers: Option<usize>,
}

/// Parameters for the embedding algorithm
#[derive(Debug, Clone)]
pub struct EmbeddingParams {
    /// Number of nearest neighbors to consider in the k-nearest neighbor graph
    /// Default: 6
    pub k_neighbors: usize,

    /// Number of gradient batches for optimization
    /// Default: 30
    pub nb_grad_batch: usize,

    /// Scaling factor for the distance function
    /// Default: 1.0
    pub scale_rho: f64,

    /// Temperature parameter for the probability distribution
    /// Default: 1.0
    pub beta: f64,

    /// Gradient descent step size
    /// Default: 1.0
    pub grad_step: f64,

    /// Number of negative samples per edge
    /// Default: 10
    pub nb_sampling_by_edge: usize,

    /// Whether to initialize with diffusion maps
    /// Default: true
    pub dmap_init: bool,
}

impl Default for HnswParams {
    fn default() -> Self {
        Self {
            ef_construction: 50,
            max_connections: 70,
            nb_layers: None,
        }
    }
}

impl Default for EmbeddingParams {
    fn default() -> Self {
        Self {
            k_neighbors: 6,
            nb_grad_batch: 30,
            scale_rho: 1.0,
            beta: 1.0,
            grad_step: 1.0,
            nb_sampling_by_edge: 10,
            dmap_init: true,
        }
    }
}

impl Default for DimensionReductionParams {
    fn default() -> Self {
        Self {
            output_dim: 2,
            sample_size: None,
            random_seed: 42,
            hnsw_params: HnswParams::default(),
            embedding_params: EmbeddingParams::default(),
        }
    }
}

/// Builder for DimensionReductionParams with fluent interface
#[derive(Default)]
pub struct DimensionReductionParamsBuilder {
    params: DimensionReductionParams,
}

impl DimensionReductionParamsBuilder {
    /// Creates a new builder with default parameters
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the target output dimensionality
    pub fn output_dim(mut self, dim: usize) -> Self {
        self.params.output_dim = dim;
        self
    }

    /// Set the sample size for faster computation on large datasets
    pub fn sample_size(mut self, size: usize) -> Self {
        self.params.sample_size = Some(size);
        self
    }

    /// Set the random seed for reproducible sampling
    pub fn random_seed(mut self, seed: u64) -> Self {
        self.params.random_seed = seed;
        self
    }

    /// Configure HNSW ef_construction parameter
    pub fn ef_construction(mut self, ef_c: usize) -> Self {
        self.params.hnsw_params.ef_construction = ef_c;
        self
    }

    /// Configure HNSW max_connections parameter
    pub fn max_connections(mut self, max_conn: usize) -> Self {
        self.params.hnsw_params.max_connections = max_conn;
        self
    }

    /// Configure HNSW nb_layers parameter
    pub fn nb_layers(mut self, layers: usize) -> Self {
        self.params.hnsw_params.nb_layers = Some(layers);
        self
    }

    /// Configure k_neighbors for k-NN graph construction
    pub fn k_neighbors(mut self, k: usize) -> Self {
        self.params.embedding_params.k_neighbors = k;
        self
    }

    /// Configure number of gradient batches
    pub fn nb_grad_batch(mut self, batches: usize) -> Self {
        self.params.embedding_params.nb_grad_batch = batches;
        self
    }

    /// Configure scale_rho parameter
    pub fn scale_rho(mut self, scale: f64) -> Self {
        self.params.embedding_params.scale_rho = scale;
        self
    }

    /// Configure beta (temperature) parameter
    pub fn beta(mut self, beta: f64) -> Self {
        self.params.embedding_params.beta = beta;
        self
    }

    /// Configure gradient step size
    pub fn grad_step(mut self, step: f64) -> Self {
        self.params.embedding_params.grad_step = step;
        self
    }

    /// Configure number of negative samples per edge
    pub fn nb_sampling_by_edge(mut self, samples: usize) -> Self {
        self.params.embedding_params.nb_sampling_by_edge = samples;
        self
    }

    /// Configure whether to use diffusion map initialization
    pub fn dmap_init(mut self, use_dmap: bool) -> Self {
        self.params.embedding_params.dmap_init = use_dmap;
        self
    }

    /// Build the final DimensionReductionParams
    pub fn build(self) -> DimensionReductionParams {
        self.params
    }
}

/// Errors for dimensionality reduction operations
#[derive(Error, Debug)]
pub enum DimensionalityReductionError {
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

    #[error("Invalid parameter: {0}")]
    InvalidParameter(String),

    #[error("Algorithm failed: {0}")]
    AlgorithmError(String),
}

impl From<ValidationError> for DimensionalityReductionError {
    fn from(value: ValidationError) -> Self {
        match value {
            ValidationError::EmptyData => Self::EmptyData,
            ValidationError::EmptyRow => Self::EmptyRow,
            ValidationError::InconsistentDimensions {
                expected,
                found,
                row,
            } => Self::InconsistentDimensions {
                expected,
                found,
                row,
            },
            ValidationError::NonFinite { row, col } => Self::NonFinite { row, col },
            ValidationError::ZeroNorm { row: _ } => Self::InvalidParameter(
                "Zero-norm vector encountered; consider normalizing or filtering.".to_string(),
            ),
        }
    }
}

fn validate_params(
    params: &DimensionReductionParams,
    nrows: usize,
    ncols: usize,
) -> Result<(), DimensionalityReductionError> {
    if params.output_dim == 0 {
        return Err(DimensionalityReductionError::InvalidParameter(
            "output_dim must be greater than 0".to_string(),
        ));
    }

    if params.output_dim > ncols {
        return Err(DimensionalityReductionError::InvalidParameter(format!(
            "output_dim ({}) cannot be greater than input dimensions ({})",
            params.output_dim, ncols
        )));
    }

    if let Some(size) = params.sample_size {
        if size == 0 {
            return Err(DimensionalityReductionError::InvalidParameter(
                "sample_size must be greater than 0".to_string(),
            ));
        }
        if size < 2 {
            return Err(DimensionalityReductionError::InvalidParameter(
                "sample_size must be at least 2 for meaningful reduction".to_string(),
            ));
        }
    }

    if nrows < 2 {
        return Err(DimensionalityReductionError::InvalidParameter(format!(
            "Need at least 2 data points, got {}",
            nrows
        )));
    }

    Ok(())
}

fn sample_indices(total_len: usize, sample_size: Option<usize>, seed: u64) -> Vec<usize> {
    match sample_size {
        Some(size) => {
            let size = std::cmp::min(size, total_len);
            let mut rng = Xoshiro256Plus::seed_from_u64(seed);
            let mut indices: Vec<usize> = (0..total_len).collect();
            indices.shuffle(&mut rng);
            indices.truncate(size);
            indices.sort_unstable();
            indices
        }
        None => (0..total_len).collect(),
    }
}

/// Performs dimensionality reduction on input data using HNSW and Annembed.
/// This is a convenience function that maintains backward compatibility.
///
/// # Arguments
/// * `input_data` - A slice of vectors representing the high-dimensional data points
/// * `output_dim` - The target dimensionality to reduce to
/// * `sample_size` - Optional parameter to use only a subset of data for faster computation
///
/// # Returns
/// * `Result<EmbeddingResult>` - The reduced embeddings and original indices
pub fn perform_dimension_reduction(
    input_data: &[Vec<f64>],
    output_dim: usize,
    sample_size: Option<usize>,
) -> Result<EmbeddingResult, DimensionalityReductionError> {
    let mut builder = DimensionReductionParamsBuilder::new().output_dim(output_dim);

    if let Some(size) = sample_size {
        builder = builder.sample_size(size);
    }

    perform_dimension_reduction_with_params(input_data, builder.build())
}

/// Performs dimensionality reduction on an ndarray view using the same parameters.
pub fn perform_dimension_reduction_array(
    input_data: ArrayView2<f64>,
    output_dim: usize,
    sample_size: Option<usize>,
) -> Result<EmbeddingResult, DimensionalityReductionError> {
    let mut builder = DimensionReductionParamsBuilder::new().output_dim(output_dim);

    if let Some(size) = sample_size {
        builder = builder.sample_size(size);
    }

    perform_dimension_reduction_array_with_params(input_data, builder.build())
}

/// Performs dimensionality reduction on input data using configurable parameters.
///
/// This function provides fine-grained control over the dimensionality reduction process,
/// allowing you to tune both the HNSW index construction and the embedding algorithm.
///
/// # Arguments
/// * `input_data` - A slice of vectors representing the high-dimensional data points
/// * `params` - Configuration parameters for the dimensionality reduction
///
/// # Returns
/// * `Result<EmbeddingResult>` - The reduced embeddings and original indices
pub fn perform_dimension_reduction_with_params(
    input_data: &[Vec<f64>],
    params: DimensionReductionParams,
) -> Result<EmbeddingResult, DimensionalityReductionError> {
    let (nrows, ncols) = validate_vecs(input_data)?;
    validate_params(&params, nrows, ncols)?;

    let indices = sample_indices(input_data.len(), params.sample_size, params.random_seed);
    let data_refs = indices.iter().map(|&idx| &input_data[idx]).collect();

    perform_dimension_reduction_from_refs(data_refs, indices, params)
}

/// Performs dimensionality reduction on an ndarray view using configurable parameters.
pub fn perform_dimension_reduction_array_with_params(
    input_data: ArrayView2<f64>,
    params: DimensionReductionParams,
) -> Result<EmbeddingResult, DimensionalityReductionError> {
    let (nrows, ncols) = validate_array2(input_data)?;
    validate_params(&params, nrows, ncols)?;

    let owned_rows: Vec<Vec<f64>> = input_data.outer_iter().map(|row| row.to_vec()).collect();
    let indices = sample_indices(owned_rows.len(), params.sample_size, params.random_seed);
    let data_refs = indices.iter().map(|&idx| &owned_rows[idx]).collect();

    perform_dimension_reduction_from_refs(data_refs, indices, params)
}

fn perform_dimension_reduction_from_refs(
    data_refs: Vec<&Vec<f64>>,
    original_indices: Vec<usize>,
    params: DimensionReductionParams,
) -> Result<EmbeddingResult, DimensionalityReductionError> {
    let nb_layer = params
        .hnsw_params
        .nb_layers
        .unwrap_or_else(|| 16.min((data_refs.len() as f64).ln().trunc() as usize));

    let hnsw = Hnsw::<f64, DistL2>::new(
        params.hnsw_params.max_connections,
        data_refs.len(),
        nb_layer,
        params.hnsw_params.ef_construction,
        DistL2 {},
    );

    let data_with_id: Vec<_> = data_refs
        .iter()
        .enumerate()
        .map(|(id, data)| (*data, id))
        .collect();
    hnsw.parallel_insert(&data_with_id);

    let kgraph: KGraph<f64> = kgraph_from_hnsw_all(&hnsw, params.embedding_params.k_neighbors)
        .map_err(|e| {
            DimensionalityReductionError::AlgorithmError(format!(
                "Failed to create KGraph from HNSW index with knbn={}: {}",
                params.embedding_params.k_neighbors, e
            ))
        })?;

    let mut embed_params = EmbedderParams::default();
    embed_params.nb_grad_batch = params.embedding_params.nb_grad_batch;
    embed_params.scale_rho = params.embedding_params.scale_rho;
    embed_params.beta = params.embedding_params.beta;
    embed_params.grad_step = params.embedding_params.grad_step;
    embed_params.nb_sampling_by_edge = params.embedding_params.nb_sampling_by_edge;
    embed_params.dmap_init = params.embedding_params.dmap_init;
    embed_params.asked_dim = params.output_dim;

    let mut embedder = Embedder::new(&kgraph, embed_params);
    embedder.embed().map_err(|e| {
        DimensionalityReductionError::AlgorithmError(format!(
            "Failed to embed data into {}-dimensional space: {}",
            params.output_dim, e
        ))
    })?;

    let embedded_data = embedder.get_embedded_reindexed();
    let embeddings: Vec<Vec<f64>> = embedded_data
        .outer_iter()
        .map(|row| {
            row.as_slice()
                .map_or_else(|| row.to_vec(), |slice| slice.to_vec())
        })
        .collect();

    Ok(EmbeddingResult {
        embeddings,
        original_indices,
    })
}
