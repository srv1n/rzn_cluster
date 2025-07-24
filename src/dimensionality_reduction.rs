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
//! let data = vec![
//!     vec![1.0, 2.0, 3.0, 4.0],
//!     vec![5.0, 6.0, 7.0, 8.0],
//!     vec![9.0, 10.0, 11.0, 12.0],
//! ];
//!
//! // Reduce to 2 dimensions
//! let result = perform_dimension_reduction(&data, 2, None)?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! ## Advanced usage with custom parameters
//! ```no_run
//! use rzn_cluster::dimensionality_reduction::{
//!     DimensionReductionParamsBuilder,
//!     perform_dimension_reduction_with_params
//! };
//!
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
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use anyhow::{anyhow, Result};
// HashSet import removed - no longer needed after optimization
use rand::seq::SliceRandom;
use rand_xoshiro::rand_core::SeedableRng;
use rand_xoshiro::Xoshiro256Plus;
use hnsw_rs::prelude::*;
use annembed::prelude::*;
use annembed::fromhnsw::kgraph::{kgraph_from_hnsw_all, KGraph};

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

/// Validates that the input data is suitable for dimensionality reduction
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
///
/// # Examples
///
/// ## Basic dimensionality reduction
/// ```
/// use rzn_cluster::dimensionality_reduction::{perform_dimension_reduction, EmbeddingResult};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// // High-dimensional data (e.g., 10 dimensions)
/// let data = vec![
///     vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
///     vec![2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
///     vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0],
///     vec![11.0, 21.0, 31.0, 41.0, 51.0, 61.0, 71.0, 81.0, 91.0, 101.0],
/// ];
///
/// // Reduce to 2 dimensions
/// let result = perform_dimension_reduction(&data, 2, None)?;
///
/// // Check results
/// assert_eq!(result.embeddings.len(), data.len());
/// assert_eq!(result.embeddings[0].len(), 2);
/// assert_eq!(result.original_indices, vec![0, 1, 2, 3]);
///
/// // The embeddings preserve relative distances
/// println!("2D embeddings: {:?}", result.embeddings);
/// # Ok(())
/// # }
/// ```
///
/// ## Using sampling for large datasets
/// ```
/// use rzn_cluster::dimensionality_reduction::perform_dimension_reduction;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// // Create a large dataset
/// let mut data = Vec::new();
/// for i in 0..1000 {
///     let point = vec![
///         i as f64,
///         (i * 2) as f64,
///         (i * 3) as f64,
///         (i * 4) as f64,
///         (i * 5) as f64,
///     ];
///     data.push(point);
/// }
///
/// // Use only 100 samples for faster computation
/// let result = perform_dimension_reduction(&data, 2, Some(100))?;
///
/// assert_eq!(result.embeddings.len(), 100);
/// assert_eq!(result.original_indices.len(), 100);
///
/// // Original indices tell us which points were sampled
/// for (i, &original_idx) in result.original_indices.iter().enumerate() {
///     println!("Embedding {} corresponds to original point {}", i, original_idx);
/// }
/// # Ok(())
/// # }
/// ```
///
/// ## Error handling
/// ```
/// use rzn_cluster::dimensionality_reduction::perform_dimension_reduction;
///
/// # fn main() {
/// // Empty data
/// let empty_data: Vec<Vec<f64>> = vec![];
/// assert!(perform_dimension_reduction(&empty_data, 2, None).is_err());
///
/// // Invalid output dimension
/// let data = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
/// assert!(perform_dimension_reduction(&data, 0, None).is_err()); // Zero dimensions
/// assert!(perform_dimension_reduction(&data, 5, None).is_err()); // More than input dimensions
///
/// // Invalid sample size
/// assert!(perform_dimension_reduction(&data, 2, Some(0)).is_err());
/// assert!(perform_dimension_reduction(&data, 2, Some(1)).is_err()); // Too few samples
/// # }
/// ```
pub fn perform_dimension_reduction(
    input_data: &[Vec<f64>],
    output_dim: usize,
    sample_size: Option<usize>,
) -> Result<EmbeddingResult> {
    let mut builder = DimensionReductionParamsBuilder::new()
        .output_dim(output_dim);
    
    if let Some(size) = sample_size {
        builder = builder.sample_size(size);
    }
    
    perform_dimension_reduction_with_params(input_data, builder.build())
}

/// Performs dimensionality reduction on input data using configurable parameters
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
///
/// # Examples
///
/// ## Basic usage with custom parameters
/// ```
/// use rzn_cluster::dimensionality_reduction::{DimensionReductionParamsBuilder, perform_dimension_reduction_with_params};
/// 
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let params = DimensionReductionParamsBuilder::new()
///     .output_dim(3)
///     .sample_size(1000)
///     .ef_construction(100)
///     .k_neighbors(10)
///     .build();
/// 
/// let data = vec![
///     vec![1.0, 2.0, 3.0, 4.0, 5.0],
///     vec![2.0, 3.0, 4.0, 5.0, 6.0],
///     vec![10.0, 20.0, 30.0, 40.0, 50.0],
///     vec![11.0, 21.0, 31.0, 41.0, 51.0],
/// ];
/// let result = perform_dimension_reduction_with_params(&data, params)?;
/// 
/// assert_eq!(result.embeddings.len(), 4);
/// assert_eq!(result.embeddings[0].len(), 3);
/// # Ok(())
/// # }
/// ```
///
/// ## Advanced configuration for quality vs speed trade-off
/// ```
/// use rzn_cluster::dimensionality_reduction::{
///     DimensionReductionParamsBuilder,
///     perform_dimension_reduction_with_params
/// };
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// // Create test data
/// let mut data = Vec::new();
/// for i in 0..50 {
///     data.push(vec![
///         (i as f64).sin(),
///         (i as f64).cos(),
///         (i as f64 * 0.1).sin(),
///         (i as f64 * 0.1).cos(),
///         i as f64 / 50.0,
///     ]);
/// }
///
/// // High quality but slower parameters
/// let high_quality_params = DimensionReductionParamsBuilder::new()
///     .output_dim(2)
///     .ef_construction(200)       // Higher construction quality
///     .max_connections(100)       // More connections
///     .k_neighbors(15)            // More neighbors
///     .nb_grad_batch(100)         // More gradient batches
///     .grad_step(0.1)             // Smaller steps for precision
///     .nb_sampling_by_edge(50)    // More negative samples
///     .build();
///
/// let result = perform_dimension_reduction_with_params(&data, high_quality_params)?;
/// println!("High quality embedding complete");
///
/// // Fast but lower quality parameters
/// let fast_params = DimensionReductionParamsBuilder::new()
///     .output_dim(2)
///     .ef_construction(30)        // Lower construction quality
///     .max_connections(30)        // Fewer connections
///     .k_neighbors(5)             // Fewer neighbors
///     .nb_grad_batch(10)          // Fewer gradient batches
///     .grad_step(2.0)             // Larger steps
///     .nb_sampling_by_edge(5)     // Fewer negative samples
///     .build();
///
/// let fast_result = perform_dimension_reduction_with_params(&data, fast_params)?;
/// println!("Fast embedding complete");
/// # Ok(())
/// # }
/// ```
///
/// ## Reproducible results with seeding
/// ```
/// use rzn_cluster::dimensionality_reduction::{
///     DimensionReductionParamsBuilder,
///     perform_dimension_reduction_with_params
/// };
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let data = vec![
///     vec![1.0, 2.0, 3.0],
///     vec![4.0, 5.0, 6.0],
///     vec![7.0, 8.0, 9.0],
///     vec![10.0, 11.0, 12.0],
/// ];
///
/// // Create params with specific seed
/// let params = DimensionReductionParamsBuilder::new()
///     .output_dim(2)
///     .random_seed(12345)  // Fixed seed for reproducibility
///     .build();
///
/// // Multiple runs with same seed produce same sampling
/// let result1 = perform_dimension_reduction_with_params(&data, params.clone())?;
/// let result2 = perform_dimension_reduction_with_params(&data, params)?;
///
/// // When not using sampling, results are deterministic
/// // (The embeddings might differ slightly due to algorithm randomness)
/// assert_eq!(result1.original_indices, result2.original_indices);
/// # Ok(())
/// # }
/// ```
///
/// ## Working with different initialization strategies
/// ```
/// use rzn_cluster::dimensionality_reduction::{
///     DimensionReductionParamsBuilder,
///     perform_dimension_reduction_with_params
/// };
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let data = vec![
///     vec![1.0, 0.0, 0.0, 0.0],
///     vec![0.0, 1.0, 0.0, 0.0],
///     vec![0.0, 0.0, 1.0, 0.0],
///     vec![0.0, 0.0, 0.0, 1.0],
/// ];
///
/// // Use diffusion map initialization (default)
/// let dmap_params = DimensionReductionParamsBuilder::new()
///     .output_dim(2)
///     .dmap_init(true)
///     .build();
///
/// let dmap_result = perform_dimension_reduction_with_params(&data, dmap_params)?;
///
/// // Use random initialization
/// let random_params = DimensionReductionParamsBuilder::new()
///     .output_dim(2)
///     .dmap_init(false)
///     .build();
///
/// let random_result = perform_dimension_reduction_with_params(&data, random_params)?;
///
/// // Both produce valid embeddings but may have different properties
/// assert_eq!(dmap_result.embeddings.len(), 4);
/// assert_eq!(random_result.embeddings.len(), 4);
/// # Ok(())
/// # }
/// ```
pub fn perform_dimension_reduction_with_params(
    input_data: &[Vec<f64>],
    params: DimensionReductionParams,
) -> Result<EmbeddingResult> {
    // Validate input data
    let (nrows, ncols) = validate_data(input_data, "perform_dimension_reduction_with_params")?;
    
    // Validate parameters
    if params.output_dim == 0 {
        return Err(anyhow!(
            "perform_dimension_reduction_with_params: output_dim must be greater than 0"
        ));
    }
    
    if params.output_dim > ncols {
        return Err(anyhow!(
            "perform_dimension_reduction_with_params: output_dim ({}) cannot be greater than input dimensions ({})",
            params.output_dim, ncols
        ));
    }
    
    if let Some(size) = params.sample_size {
        if size == 0 {
            return Err(anyhow!(
                "perform_dimension_reduction_with_params: sample_size must be greater than 0"
            ));
        }
        if size < 2 {
            return Err(anyhow!(
                "perform_dimension_reduction_with_params: sample_size must be at least 2 for meaningful reduction"
            ));
        }
    }
    
    // Check if we have enough data points for the algorithm
    if nrows < 2 {
        return Err(anyhow!(
            "perform_dimension_reduction_with_params: Need at least 2 data points, got {}",
            nrows
        ));
    }
    
    let (data_to_use, original_indices) = if let Some(size) = params.sample_size {
        let size = std::cmp::min(size, input_data.len());
        let mut rng = Xoshiro256Plus::seed_from_u64(params.random_seed);
        let mut indices: Vec<usize> = (0..input_data.len()).collect();
        indices.shuffle(&mut rng);
        
        // Avoid unnecessary cloning and allocations - directly take the first 'size' elements
        let mut sorted_indices: Vec<usize> = indices[0..size].to_vec();
        sorted_indices.sort_unstable();
        
        // Use references to avoid cloning when possible
        let sampled_data = sorted_indices
            .iter()
            .map(|&idx| &input_data[idx])
            .collect::<Vec<&Vec<f64>>>();
        
        // Only clone when necessary for the HNSW index
        let data_for_hnsw = sampled_data
            .iter()
            .map(|v| (*v).clone())
            .collect::<Vec<Vec<f64>>>();
        
        (data_for_hnsw, sorted_indices)
    } else {
        // Avoid unnecessary cloning when not sampling
        (
            input_data.to_vec(),
            (0..input_data.len()).collect(),
        )
    };

    // Create HNSW index with configurable parameters
    let nb_layer = params.hnsw_params.nb_layers.unwrap_or_else(|| {
        16.min((data_to_use.len() as f64).ln().trunc() as usize)
    });
    
    let hnsw = Hnsw::<f64, DistL2>::new(
        params.hnsw_params.max_connections,
        data_to_use.len(),
        nb_layer,
        params.hnsw_params.ef_construction,
        DistL2 {},
    );

    // Insert data into HNSW - avoid creating intermediate vector
    let data_refs: Vec<_> = data_to_use.iter().collect();
    let data_with_id: Vec<_> = data_refs.into_iter()
        .enumerate()
        .map(|(id, data)| (data, id))
        .collect();
    hnsw.parallel_insert(&data_with_id);

    // Create KGraph with configurable k_neighbors
    let kgraph: KGraph<f64> = kgraph_from_hnsw_all(&hnsw, params.embedding_params.k_neighbors)
        .map_err(|e| anyhow::anyhow!("Failed to create KGraph from HNSW index with knbn={}: {}", params.embedding_params.k_neighbors, e))?;

    // Set up Embedder with configurable parameters
    let mut embed_params = EmbedderParams::default();
    embed_params.nb_grad_batch = params.embedding_params.nb_grad_batch;
    embed_params.scale_rho = params.embedding_params.scale_rho;
    embed_params.beta = params.embedding_params.beta;
    embed_params.grad_step = params.embedding_params.grad_step;
    embed_params.nb_sampling_by_edge = params.embedding_params.nb_sampling_by_edge;
    embed_params.dmap_init = params.embedding_params.dmap_init;
    embed_params.asked_dim = params.output_dim;
    
    let mut embedder = Embedder::new(&kgraph, embed_params);
    embedder.embed()
        .map_err(|e| anyhow::anyhow!("Failed to embed data into {}-dimensional space: {}", params.output_dim, e))?;

    // Get embedded data - optimize conversion
    let embedded_data = embedder.get_embedded_reindexed();
    let embeddings: Vec<Vec<f64>> = embedded_data
        .outer_iter()
        .map(|row| {
            // Use as_slice().unwrap() for contiguous arrays to avoid unnecessary allocation
            if let Some(slice) = row.as_slice() {
                slice.to_vec()
            } else {
                row.to_vec()
            }
        })
        .collect();

    Ok(EmbeddingResult {
        embeddings,
        original_indices,
    })
} 