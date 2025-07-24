use ndarray::Array2;
use thiserror::Error;

#[derive(Error, Debug)]
pub enum UtilsError {
    #[error("Failed to create ndarray from vector: {0}")]
    NdarrayCreationError(String),
    #[error("Vector dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch { expected: usize, actual: usize },
    #[error("Division by zero error in vector calculation")]
    DivisionByZero,
}

/// Convert a 2D vector to ndarray Array2<f64>
///
/// # Arguments
/// * `data` - The 2D vector to convert
///
/// # Returns
/// * `Result<Array2<f64>, UtilsError>` - The resulting 2D array or an error
pub fn vec_to_array2(data: &[Vec<f64>]) -> Result<Array2<f64>, UtilsError> {
    if data.is_empty() {
        return Array2::from_shape_vec((0, 0), vec![])
            .map_err(|e| UtilsError::NdarrayCreationError(e.to_string()));
    }
    
    let nrows = data.len();
    let ncols = data[0].len();
    let flat_data: Vec<f64> = data.iter().flat_map(|v| v.iter().cloned()).collect();
    
    Array2::from_shape_vec((nrows, ncols), flat_data)
        .map_err(|e| UtilsError::NdarrayCreationError(e.to_string()))
}

/// Compute Euclidean distance between two vectors
///
/// # Arguments
/// * `v1` - First vector
/// * `v2` - Second vector
///
/// # Returns
/// * `Result<f64, UtilsError>` - Euclidean distance or an error
pub fn euclidean_distance(v1: &[f64], v2: &[f64]) -> Result<f64, UtilsError> {
    if v1.len() != v2.len() {
        return Err(UtilsError::DimensionMismatch { 
            expected: v1.len(), 
            actual: v2.len() 
        });
    }
    
    Ok(v1.iter()
        .zip(v2.iter())
        .map(|(&a, &b)| (a - b).powi(2))
        .sum::<f64>()
        .sqrt())
}

/// Compute cosine similarity between two vectors
///
/// # Arguments
/// * `v1` - First vector
/// * `v2` - Second vector
///
/// # Returns
/// * `Result<f64, UtilsError>` - Cosine similarity (-1 to 1, where 1 means identical direction) or an error
pub fn cosine_similarity(v1: &[f64], v2: &[f64]) -> Result<f64, UtilsError> {
    if v1.len() != v2.len() {
        return Err(UtilsError::DimensionMismatch { 
            expected: v1.len(), 
            actual: v2.len() 
        });
    }
    
    let dot_product = v1.iter().zip(v2.iter()).map(|(&a, &b)| a * b).sum::<f64>();
    
    let mag1 = v1.iter().map(|&x| x.powi(2)).sum::<f64>().sqrt();
    let mag2 = v2.iter().map(|&x| x.powi(2)).sum::<f64>().sqrt();
    
    if mag1 == 0.0 || mag2 == 0.0 {
        return Err(UtilsError::DivisionByZero);
    }
    
    Ok(dot_product / (mag1 * mag2))
} 