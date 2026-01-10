use ndarray::Array2;
use thiserror::Error;

#[derive(Error, Debug)]
pub enum UtilsError {
    #[error("Failed to create ndarray from vector: {0}")]
    NdarrayCreationError(String),
    #[error("Inconsistent row length: expected {expected}, found {found} at row {row}")]
    InconsistentRowLength {
        expected: usize,
        found: usize,
        row: usize,
    },
    #[error("Vector dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch { expected: usize, actual: usize },
    #[error("Division by zero error in vector calculation")]
    DivisionByZero,
    #[error("Empty vector provided")]
    EmptyVector,
    #[error("Invalid parameter: {0}")]
    InvalidParameter(String),
}

/// Convert a 2D vector to ndarray Array2<f64>
///
/// This function efficiently converts a Vec<Vec<f64>> structure to an ndarray Array2<f64>,
/// which is used internally by many clustering algorithms. It validates the input data
/// and ensures all rows have the same number of columns.
///
/// # Arguments
/// * `data` - The 2D vector to convert
///
/// # Returns
/// * `Result<Array2<f64>, UtilsError>` - The resulting 2D array or an error
///
/// # Examples
///
/// ## Basic conversion
/// ```
/// use rzn_cluster::utils::vec_to_array2;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let data = vec![
///     vec![1.0, 2.0, 3.0],
///     vec![4.0, 5.0, 6.0],
///     vec![7.0, 8.0, 9.0],
/// ];
///
/// let array = vec_to_array2(&data)?;
/// assert_eq!(array.shape(), &[3, 3]);
/// assert_eq!(array[[0, 0]], 1.0);
/// assert_eq!(array[[2, 2]], 9.0);
/// # Ok(())
/// # }
/// ```
///
/// ## Empty data handling
/// ```
/// use rzn_cluster::utils::vec_to_array2;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let empty_data: Vec<Vec<f64>> = vec![];
/// let array = vec_to_array2(&empty_data)?;
/// assert_eq!(array.shape(), &[0, 0]);
/// # Ok(())
/// # }
/// ```
///
/// ## Error on inconsistent dimensions
/// ```
/// use rzn_cluster::utils::vec_to_array2;
///
/// # fn main() {
/// let inconsistent_data = vec![
///     vec![1.0, 2.0, 3.0],
///     vec![4.0, 5.0],      // Different length!
/// ];
///
/// // This will return an error due to shape mismatch
/// assert!(vec_to_array2(&inconsistent_data).is_err());
/// # }
/// ```
pub fn vec_to_array2(data: &[Vec<f64>]) -> Result<Array2<f64>, UtilsError> {
    if data.is_empty() {
        return Array2::from_shape_vec((0, 0), vec![])
            .map_err(|e| UtilsError::NdarrayCreationError(e.to_string()));
    }

    let nrows = data.len();
    let ncols = data[0].len();

    for (row_idx, row) in data.iter().enumerate() {
        if row.len() != ncols {
            return Err(UtilsError::InconsistentRowLength {
                expected: ncols,
                found: row.len(),
                row: row_idx,
            });
        }
    }

    // Pre-allocate with exact capacity to avoid reallocations
    let capacity = nrows * ncols;
    let mut flat_data = Vec::with_capacity(capacity);

    for row in data {
        flat_data.extend_from_slice(row);
    }

    Array2::from_shape_vec((nrows, ncols), flat_data)
        .map_err(|e| UtilsError::NdarrayCreationError(e.to_string()))
}

/// Convert a flat slice into an Array2 with the provided shape.
///
/// # Arguments
/// * `data` - Flat data in row-major order
/// * `nrows` - Number of rows
/// * `ncols` - Number of columns
pub fn slice_to_array2(
    data: &[f64],
    nrows: usize,
    ncols: usize,
) -> Result<Array2<f64>, UtilsError> {
    if nrows == 0 || ncols == 0 {
        return Err(UtilsError::InvalidParameter(
            "nrows and ncols must be greater than 0".to_string(),
        ));
    }

    if data.len() != nrows * ncols {
        return Err(UtilsError::DimensionMismatch {
            expected: nrows * ncols,
            actual: data.len(),
        });
    }

    Array2::from_shape_vec((nrows, ncols), data.to_vec())
        .map_err(|e| UtilsError::NdarrayCreationError(e.to_string()))
}

/// Compute Euclidean distance between two vectors
///
/// Calculates the Euclidean distance (L2 norm) between two vectors. This is the straight-line
/// distance between two points in n-dimensional space.
///
/// # Arguments
/// * `v1` - First vector
/// * `v2` - Second vector
///
/// # Returns
/// * `Result<f64, UtilsError>` - Euclidean distance or an error
///
/// # Examples
///
/// ## Basic distance calculation
/// ```
/// use rzn_cluster::utils::euclidean_distance;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let v1 = vec![0.0, 0.0];
/// let v2 = vec![3.0, 4.0];
///
/// let distance = euclidean_distance(&v1, &v2)?;
/// assert_eq!(distance, 5.0); // 3-4-5 triangle
/// # Ok(())
/// # }
/// ```
///
/// ## Higher dimensions
/// ```
/// use rzn_cluster::utils::euclidean_distance;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let v1 = vec![1.0, 2.0, 3.0, 4.0];
/// let v2 = vec![5.0, 6.0, 7.0, 8.0];
///
/// let distance = euclidean_distance(&v1, &v2)?;
/// // sqrt((5-1)^2 + (6-2)^2 + (7-3)^2 + (8-4)^2) = sqrt(64) = 8.0
/// assert_eq!(distance, 8.0);
/// # Ok(())
/// # }
/// ```
///
/// ## Error handling
/// ```
/// use rzn_cluster::utils::euclidean_distance;
///
/// # fn main() {
/// let v1 = vec![1.0, 2.0, 3.0];
/// let v2 = vec![4.0, 5.0]; // Different dimension
///
/// assert!(euclidean_distance(&v1, &v2).is_err());
/// # }
/// ```
pub fn euclidean_distance(v1: &[f64], v2: &[f64]) -> Result<f64, UtilsError> {
    if v1.len() != v2.len() {
        return Err(UtilsError::DimensionMismatch {
            expected: v1.len(),
            actual: v2.len(),
        });
    }

    Ok(v1
        .iter()
        .zip(v2.iter())
        .map(|(&a, &b)| (a - b).powi(2))
        .sum::<f64>()
        .sqrt())
}

/// Compute cosine similarity between two vectors
///
/// Calculates the cosine of the angle between two vectors. This metric measures the similarity
/// of the direction of two vectors, regardless of their magnitude. Values range from -1 (opposite
/// directions) to 1 (same direction), with 0 indicating orthogonal vectors.
///
/// # Arguments
/// * `v1` - First vector
/// * `v2` - Second vector
///
/// # Returns
/// * `Result<f64, UtilsError>` - Cosine similarity (-1 to 1, where 1 means identical direction) or an error
///
/// # Examples
///
/// ## Identical direction vectors
/// ```
/// use rzn_cluster::utils::cosine_similarity;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let v1 = vec![1.0, 0.0];
/// let v2 = vec![2.0, 0.0]; // Same direction, different magnitude
///
/// let similarity = cosine_similarity(&v1, &v2)?;
/// assert!((similarity - 1.0).abs() < 1e-10); // Similarity ~ 1.0
/// # Ok(())
/// # }
/// ```
///
/// ## Orthogonal vectors
/// ```
/// use rzn_cluster::utils::cosine_similarity;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let v1 = vec![1.0, 0.0];
/// let v2 = vec![0.0, 1.0]; // 90 degrees apart
///
/// let similarity = cosine_similarity(&v1, &v2)?;
/// assert!((similarity - 0.0).abs() < 1e-10); // Similarity ~ 0.0
/// # Ok(())
/// # }
/// ```
///
/// ## Opposite direction vectors
/// ```
/// use rzn_cluster::utils::cosine_similarity;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let v1 = vec![1.0, 1.0];
/// let v2 = vec![-1.0, -1.0]; // Opposite direction
///
/// let similarity = cosine_similarity(&v1, &v2)?;
/// assert!((similarity - (-1.0)).abs() < 1e-10); // Similarity ~ -1.0
/// # Ok(())
/// # }
/// ```
///
/// ## Error handling
/// ```
/// use rzn_cluster::utils::cosine_similarity;
///
/// # fn main() {
/// // Dimension mismatch
/// let v1 = vec![1.0, 2.0];
/// let v2 = vec![1.0, 2.0, 3.0];
/// assert!(cosine_similarity(&v1, &v2).is_err());
///
/// // Zero vector (division by zero)
/// let v1 = vec![0.0, 0.0];
/// let v2 = vec![1.0, 1.0];
/// assert!(cosine_similarity(&v1, &v2).is_err());
/// # }
/// ```
pub fn cosine_similarity(v1: &[f64], v2: &[f64]) -> Result<f64, UtilsError> {
    if v1.len() != v2.len() {
        return Err(UtilsError::DimensionMismatch {
            expected: v1.len(),
            actual: v2.len(),
        });
    }

    let (mut dot_product, mut mag1_sq, mut mag2_sq) = (0.0, 0.0, 0.0);

    // Compute all values in a single pass to improve cache locality
    for (&a, &b) in v1.iter().zip(v2.iter()) {
        dot_product += a * b;
        mag1_sq += a * a;
        mag2_sq += b * b;
    }

    let mag1 = mag1_sq.sqrt();
    let mag2 = mag2_sq.sqrt();

    if mag1 == 0.0 || mag2 == 0.0 {
        return Err(UtilsError::DivisionByZero);
    }

    Ok(dot_product / (mag1 * mag2))
}

/// Normalize vectors to unit length
///
/// Converts each vector to have a magnitude (length) of 1 while preserving its direction.
/// This is useful for algorithms that are sensitive to vector magnitude or when you want
/// to focus on direction rather than magnitude.
///
/// # Arguments
/// * `vectors` - The vectors to normalize (each inner Vec is a vector)
///
/// # Returns
/// * `Result<Vec<Vec<f64>>, UtilsError>` - The normalized vectors or an error
///
/// # Examples
///
/// ## Basic normalization
/// ```
/// use rzn_cluster::utils::normalize_vectors;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let vectors = vec![
///     vec![3.0, 4.0],      // Magnitude: 5
///     vec![1.0, 0.0],      // Magnitude: 1 (already normalized)
///     vec![5.0, 12.0],     // Magnitude: 13
/// ];
///
/// let normalized = normalize_vectors(&vectors)?;
///
/// // Check that all vectors have magnitude 1
/// for vec in &normalized {
///     let magnitude = vec.iter().map(|&x| x * x).sum::<f64>().sqrt();
///     assert!((magnitude - 1.0).abs() < 1e-10);
/// }
///
/// // Check specific values
/// assert!((normalized[0][0] - 0.6).abs() < 1e-10);  // 3/5
/// assert!((normalized[0][1] - 0.8).abs() < 1e-10);  // 4/5
/// assert_eq!(normalized[1][0], 1.0);  // Already normalized
/// # Ok(())
/// # }
/// ```
///
/// ## Higher dimensional vectors
/// ```
/// use rzn_cluster::utils::normalize_vectors;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let vectors = vec![
///     vec![1.0, 1.0, 1.0, 1.0],  // All components equal
///     vec![2.0, 0.0, 0.0, 0.0],  // Only first component
/// ];
///
/// let normalized = normalize_vectors(&vectors)?;
///
/// // First vector: each component should be 1/2 = 0.5
/// let expected = 1.0 / 4.0_f64.sqrt();
/// for &val in &normalized[0] {
///     assert!((val - expected).abs() < 1e-10);
/// }
///
/// // Second vector: [1, 0, 0, 0]
/// assert_eq!(normalized[1], vec![1.0, 0.0, 0.0, 0.0]);
/// # Ok(())
/// # }
/// ```
///
/// ## Error handling
/// ```
/// use rzn_cluster::utils::normalize_vectors;
///
/// # fn main() {
/// // Empty vectors list
/// let empty: Vec<Vec<f64>> = vec![];
/// assert!(normalize_vectors(&empty).is_err());
///
/// // Vector with zero magnitude
/// let zero_vectors = vec![vec![0.0, 0.0, 0.0]];
/// assert!(normalize_vectors(&zero_vectors).is_err());
///
/// // Empty vector (no dimensions)
/// let empty_dim = vec![vec![]];
/// assert!(normalize_vectors(&empty_dim).is_err());
/// # }
/// ```
pub fn normalize_vectors(vectors: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, UtilsError> {
    if vectors.is_empty() {
        return Err(UtilsError::EmptyVector);
    }

    let mut normalized = Vec::with_capacity(vectors.len());

    for vector in vectors {
        if vector.is_empty() {
            return Err(UtilsError::EmptyVector);
        }

        // Calculate magnitude in a single pass
        let magnitude = vector.iter().map(|&x| x * x).sum::<f64>().sqrt();

        if magnitude == 0.0 {
            return Err(UtilsError::DivisionByZero);
        }

        // Normalize the vector
        let normalized_vec: Vec<f64> = vector.iter().map(|&x| x / magnitude).collect();

        normalized.push(normalized_vec);
    }

    Ok(normalized)
}

/// Standardize features using z-score standardization
///
/// Transforms features to have zero mean and unit variance. This is crucial for many machine
/// learning algorithms that are sensitive to the scale of input features. Each feature dimension
/// is standardized independently across all samples.
///
/// # Arguments
/// * `features` - The features to standardize (each inner Vec is a sample)
///
/// # Returns
/// * `Result<Vec<Vec<f64>>, UtilsError>` - The standardized features or an error
///
/// # Examples
///
/// ## Basic standardization
/// ```
/// use rzn_cluster::utils::standardize_features;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let features = vec![
///     vec![1.0, 100.0],  // Sample 1: low first feature, medium second
///     vec![2.0, 200.0],  // Sample 2: medium first, high second
///     vec![3.0, 0.0],    // Sample 3: high first, low second
/// ];
///
/// let standardized = standardize_features(&features)?;
///
/// // Each feature should have mean ~ 0
/// let mean_feature_0: f64 = standardized.iter().map(|s| s[0]).sum::<f64>() / 3.0;
/// let mean_feature_1: f64 = standardized.iter().map(|s| s[1]).sum::<f64>() / 3.0;
/// assert!(mean_feature_0.abs() < 1e-10);
/// assert!(mean_feature_1.abs() < 1e-10);
///
/// // Each feature should have variance ~ 1
/// let var_feature_0: f64 = standardized.iter()
///     .map(|s| s[0] * s[0])
///     .sum::<f64>() / 3.0;
/// assert!((var_feature_0 - 1.0).abs() < 1e-10);
/// # Ok(())
/// # }
/// ```
///
/// ## Handling constant features
/// ```
/// use rzn_cluster::utils::standardize_features;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let features = vec![
///     vec![1.0, 5.0, 10.0],
///     vec![2.0, 5.0, 20.0],
///     vec![3.0, 5.0, 30.0],
/// ];
///
/// let standardized = standardize_features(&features)?;
///
/// // The second feature is constant (always 5.0)
/// // It should be standardized to 0 for all samples
/// assert_eq!(standardized[0][1], 0.0);
/// assert_eq!(standardized[1][1], 0.0);
/// assert_eq!(standardized[2][1], 0.0);
/// # Ok(())
/// # }
/// ```
///
/// ## Real-world example with different scales
/// ```
/// use rzn_cluster::utils::standardize_features;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// // Features: [age_in_years, salary_in_thousands, years_experience]
/// let features = vec![
///     vec![25.0, 50.0, 2.0],
///     vec![35.0, 80.0, 10.0],
///     vec![45.0, 120.0, 20.0],
///     vec![30.0, 60.0, 5.0],
/// ];
///
/// let standardized = standardize_features(&features)?;
///
/// // All features now have comparable scales
/// println!("Original scales:");
/// println!("  Age: 25-45");
/// println!("  Salary: 50-120");
/// println!("  Experience: 2-20");
/// println!("\nAfter standardization, all features have:");
/// println!("  Mean = 0, Std Dev = 1");
///
/// // Verify the transformation preserves relative differences
/// // The person with highest salary should still have highest standardized salary
/// let salary_col: Vec<f64> = standardized.iter().map(|s| s[1]).collect();
/// let max_salary_idx = salary_col
///     .iter()
///     .enumerate()
///     .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
///     .map(|(idx, _)| idx);
/// assert_eq!(max_salary_idx, Some(2)); // Third person has highest salary
/// # Ok(())
/// # }
/// ```
///
/// ## Error handling
/// ```
/// use rzn_cluster::utils::standardize_features;
///
/// # fn main() {
/// // Empty features
/// let empty: Vec<Vec<f64>> = vec![];
/// assert!(standardize_features(&empty).is_err());
///
/// // Inconsistent dimensions
/// let inconsistent = vec![
///     vec![1.0, 2.0],
///     vec![3.0, 4.0, 5.0], // Different number of features!
/// ];
/// assert!(standardize_features(&inconsistent).is_err());
///
/// // Empty feature vector
/// let empty_features = vec![vec![], vec![]];
/// assert!(standardize_features(&empty_features).is_err());
/// # }
/// ```
pub fn standardize_features(features: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, UtilsError> {
    if features.is_empty() {
        return Err(UtilsError::EmptyVector);
    }

    let n_samples = features.len();
    let n_features = features[0].len();

    if n_features == 0 {
        return Err(UtilsError::EmptyVector);
    }

    // Check all samples have the same number of features
    for sample in features.iter() {
        if sample.len() != n_features {
            return Err(UtilsError::DimensionMismatch {
                expected: n_features,
                actual: sample.len(),
            });
        }
    }

    // Pre-allocate result
    let mut standardized = vec![vec![0.0; n_features]; n_samples];

    // For each feature dimension
    for j in 0..n_features {
        // Calculate mean
        let mean: f64 = features.iter().map(|sample| sample[j]).sum::<f64>() / n_samples as f64;

        // Calculate standard deviation
        let variance: f64 = features
            .iter()
            .map(|sample| {
                let diff = sample[j] - mean;
                diff * diff
            })
            .sum::<f64>()
            / n_samples as f64;

        let std_dev = variance.sqrt();

        // If standard deviation is 0, all values are the same
        if std_dev == 0.0 {
            // Set to 0 for constant features
            for row in &mut standardized {
                row[j] = 0.0;
            }
        } else {
            // Standardize
            for (i, row) in standardized.iter_mut().enumerate() {
                row[j] = (features[i][j] - mean) / std_dev;
            }
        }
    }

    Ok(standardized)
}

/// Compute Manhattan distance (L1 distance) between two vectors
///
/// Calculates the sum of absolute differences between corresponding elements of two vectors.
/// Also known as L1 distance, city block distance, or taxicab distance. This metric represents
/// the distance you would travel on a grid (like city blocks) between two points.
///
/// # Arguments
/// * `v1` - First vector
/// * `v2` - Second vector
///
/// # Returns
/// * `Result<f64, UtilsError>` - Manhattan distance or an error
///
/// # Examples
///
/// ## Basic 2D example
/// ```
/// use rzn_cluster::utils::manhattan_distance;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let v1 = vec![0.0, 0.0];
/// let v2 = vec![3.0, 4.0];
///
/// let distance = manhattan_distance(&v1, &v2)?;
/// assert_eq!(distance, 7.0); // |3-0| + |4-0| = 3 + 4 = 7
/// # Ok(())
/// # }
/// ```
///
/// ## Higher dimensions
/// ```
/// use rzn_cluster::utils::manhattan_distance;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let v1 = vec![1.0, 2.0, 3.0, 4.0];
/// let v2 = vec![5.0, 5.0, 5.0, 5.0];
///
/// let distance = manhattan_distance(&v1, &v2)?;
/// // |5-1| + |5-2| + |5-3| + |5-4| = 4 + 3 + 2 + 1 = 10
/// assert_eq!(distance, 10.0);
/// # Ok(())
/// # }
/// ```
///
/// ## Comparing with Euclidean distance
/// ```
/// use rzn_cluster::utils::{manhattan_distance, euclidean_distance};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let v1 = vec![0.0, 0.0];
/// let v2 = vec![3.0, 4.0];
///
/// let manhattan = manhattan_distance(&v1, &v2)?;
/// let euclidean = euclidean_distance(&v1, &v2)?;
///
/// assert_eq!(manhattan, 7.0);  // 3 + 4
/// assert_eq!(euclidean, 5.0);  // sqrt(3^2 + 4^2)
/// assert!(manhattan >= euclidean); // Manhattan distance is always >= Euclidean
/// # Ok(())
/// # }
/// ```
///
/// ## Error handling
/// ```
/// use rzn_cluster::utils::manhattan_distance;
///
/// # fn main() {
/// let v1 = vec![1.0, 2.0];
/// let v2 = vec![3.0, 4.0, 5.0]; // Different dimension
///
/// assert!(manhattan_distance(&v1, &v2).is_err());
/// # }
/// ```
pub fn manhattan_distance(v1: &[f64], v2: &[f64]) -> Result<f64, UtilsError> {
    if v1.len() != v2.len() {
        return Err(UtilsError::DimensionMismatch {
            expected: v1.len(),
            actual: v2.len(),
        });
    }

    let distance = v1.iter().zip(v2.iter()).map(|(&a, &b)| (a - b).abs()).sum();

    Ok(distance)
}

/// Compute Minkowski distance (generalized distance metric)
///
/// A generalization of both Euclidean and Manhattan distances. The parameter p determines
/// which specific distance metric is used:
/// - p = 1: Manhattan distance (L1 norm)
/// - p = 2: Euclidean distance (L2 norm)
/// - p -> infinity: Chebyshev distance (Linfinity norm, maximum coordinate difference)
///
/// # Arguments
/// * `v1` - First vector
/// * `v2` - Second vector
/// * `p` - The order of the Minkowski distance (p=1 is Manhattan, p=2 is Euclidean)
///
/// # Returns
/// * `Result<f64, UtilsError>` - Minkowski distance or an error
///
/// # Examples
///
/// ## Different values of p
/// ```
/// use rzn_cluster::utils::minkowski_distance;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let v1 = vec![0.0, 0.0];
/// let v2 = vec![3.0, 4.0];
///
/// // p = 1 (Manhattan distance)
/// let manhattan = minkowski_distance(&v1, &v2, 1.0)?;
/// assert_eq!(manhattan, 7.0); // |3| + |4| = 7
///
/// // p = 2 (Euclidean distance)
/// let euclidean = minkowski_distance(&v1, &v2, 2.0)?;
/// assert_eq!(euclidean, 5.0); // sqrt(3^2 + 4^2) = 5
///
/// // p = 3
/// let p3_distance = minkowski_distance(&v1, &v2, 3.0)?;
/// let expected = (3.0_f64.powi(3) + 4.0_f64.powi(3)).powf(1.0/3.0);
/// assert!((p3_distance - expected).abs() < 1e-10);
/// # Ok(())
/// # }
/// ```
///
/// ## Chebyshev distance (p = infinity)
/// ```
/// use rzn_cluster::utils::minkowski_distance;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let v1 = vec![1.0, 2.0, 3.0];
/// let v2 = vec![4.0, 6.0, 5.0];
///
/// // p = infinity gives the maximum coordinate difference
/// let chebyshev = minkowski_distance(&v1, &v2, f64::INFINITY)?;
/// // max(|4-1|, |6-2|, |5-3|) = max(3, 4, 2) = 4
/// assert_eq!(chebyshev, 4.0);
/// # Ok(())
/// # }
/// ```
///
/// ## Fractional p values
/// ```
/// use rzn_cluster::utils::minkowski_distance;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let v1 = vec![0.0, 0.0];
/// let v2 = vec![1.0, 1.0];
///
/// // p = 0.5 (fractional p is allowed)
/// let p_half = minkowski_distance(&v1, &v2, 0.5)?;
/// // (1^0.5 + 1^0.5)^(1/0.5) = (1 + 1)^2 = 4
/// assert_eq!(p_half, 4.0);
///
/// // As p approaches 0, the distance approaches the number of non-zero differences
/// let p_small = minkowski_distance(&v1, &v2, 0.1)?;
/// assert!(p_small > 100.0); // Very large for small p
/// # Ok(())
/// # }
/// ```
///
/// ## Comparing different metrics
/// ```
/// use rzn_cluster::utils::minkowski_distance;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let v1 = vec![0.0, 0.0, 0.0];
/// let v2 = vec![1.0, 2.0, 3.0];
///
/// let mut distances = Vec::new();
/// for p in [0.5, 1.0, 1.5, 2.0, 3.0, 10.0] {
///     let dist = minkowski_distance(&v1, &v2, p)?;
///     distances.push((p, dist));
///     println!("p = {}: distance = {:.4}", p, dist);
/// }
///
/// // For p >= 1, larger p gives smaller distances
/// assert!(distances[1].1 > distances[3].1); // Manhattan > Euclidean
/// # Ok(())
/// # }
/// ```
///
/// ## Error handling
/// ```
/// use rzn_cluster::utils::minkowski_distance;
///
/// # fn main() {
/// let v1 = vec![1.0, 2.0];
/// let v2 = vec![3.0, 4.0];
///
/// // Invalid p values
/// assert!(minkowski_distance(&v1, &v2, 0.0).is_err());  // p must be > 0
/// assert!(minkowski_distance(&v1, &v2, -1.0).is_err()); // p must be > 0
///
/// // Dimension mismatch
/// let v3 = vec![1.0, 2.0, 3.0];
/// assert!(minkowski_distance(&v1, &v3, 2.0).is_err());
/// # }
/// ```
pub fn minkowski_distance(v1: &[f64], v2: &[f64], p: f64) -> Result<f64, UtilsError> {
    if v1.len() != v2.len() {
        return Err(UtilsError::DimensionMismatch {
            expected: v1.len(),
            actual: v2.len(),
        });
    }

    if p <= 0.0 {
        return Err(UtilsError::InvalidParameter(
            "p must be greater than 0".to_string(),
        ));
    }

    if p.is_infinite() {
        // Chebyshev distance (Linfinity)
        let max_diff = v1
            .iter()
            .zip(v2.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0, f64::max);
        Ok(max_diff)
    } else {
        let sum: f64 = v1
            .iter()
            .zip(v2.iter())
            .map(|(&a, &b)| (a - b).abs().powf(p))
            .sum();

        Ok(sum.powf(1.0 / p))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_normalize_vectors() -> Result<(), UtilsError> {
        let vectors = vec![vec![3.0, 4.0], vec![1.0, 0.0], vec![0.0, 2.0]];

        let normalized = normalize_vectors(&vectors)?;

        // Check that all vectors have magnitude 1
        for vec in &normalized {
            let magnitude = vec.iter().map(|&x| x * x).sum::<f64>().sqrt();
            assert_relative_eq!(magnitude, 1.0, epsilon = 1e-10);
        }

        // Check specific values
        assert_relative_eq!(normalized[0][0], 0.6, epsilon = 1e-10);
        assert_relative_eq!(normalized[0][1], 0.8, epsilon = 1e-10);
        assert_relative_eq!(normalized[1][0], 1.0, epsilon = 1e-10);
        assert_relative_eq!(normalized[1][1], 0.0, epsilon = 1e-10);
        Ok(())
    }

    #[test]
    fn test_standardize_features() -> Result<(), UtilsError> {
        let features = vec![
            vec![1.0, 2.0, 3.0],
            vec![4.0, 5.0, 6.0],
            vec![7.0, 8.0, 9.0],
        ];

        let standardized = standardize_features(&features)?;

        // Check that each feature has mean 0 and std dev 1
        let n_samples = features.len();
        let n_features = features[0].len();

        for j in 0..n_features {
            let mean: f64 =
                standardized.iter().map(|sample| sample[j]).sum::<f64>() / n_samples as f64;
            assert_relative_eq!(mean, 0.0, epsilon = 1e-10);

            let variance: f64 = standardized
                .iter()
                .map(|sample| {
                    let diff = sample[j] - mean;
                    diff * diff
                })
                .sum::<f64>()
                / n_samples as f64;
            assert_relative_eq!(variance, 1.0, epsilon = 1e-10);
        }
        Ok(())
    }

    #[test]
    fn test_manhattan_distance() -> Result<(), UtilsError> {
        let v1 = vec![1.0, 2.0, 3.0];
        let v2 = vec![4.0, 5.0, 6.0];

        let distance = manhattan_distance(&v1, &v2)?;
        assert_relative_eq!(distance, 9.0, epsilon = 1e-10);
        Ok(())
    }

    #[test]
    fn test_minkowski_distance() -> Result<(), UtilsError> {
        let v1 = vec![1.0, 2.0, 3.0];
        let v2 = vec![4.0, 5.0, 6.0];

        // Test p=1 (Manhattan)
        let manhattan = minkowski_distance(&v1, &v2, 1.0)?;
        assert_relative_eq!(manhattan, 9.0, epsilon = 1e-10);

        // Test p=2 (Euclidean)
        let euclidean = minkowski_distance(&v1, &v2, 2.0)?;
        let expected_euclidean = ((3.0_f64).powi(2) + (3.0_f64).powi(2) + (3.0_f64).powi(2)).sqrt();
        assert_relative_eq!(euclidean, expected_euclidean, epsilon = 1e-10);

        // Test p=infinity (Chebyshev)
        let chebyshev = minkowski_distance(&v1, &v2, f64::INFINITY)?;
        assert_relative_eq!(chebyshev, 3.0, epsilon = 1e-10);
        Ok(())
    }

    #[test]
    fn test_error_conditions() {
        // Test dimension mismatch
        let v1 = vec![1.0, 2.0];
        let v2 = vec![1.0, 2.0, 3.0];

        assert!(manhattan_distance(&v1, &v2).is_err());
        assert!(minkowski_distance(&v1, &v2, 2.0).is_err());

        // Test empty vectors
        let empty_vectors: Vec<Vec<f64>> = vec![];
        assert!(normalize_vectors(&empty_vectors).is_err());
        assert!(standardize_features(&empty_vectors).is_err());

        // Test invalid p value
        assert!(minkowski_distance(&v1, &v1, -1.0).is_err());
        assert!(minkowski_distance(&v1, &v1, 0.0).is_err());
    }
}
