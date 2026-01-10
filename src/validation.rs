use ndarray::ArrayView2;
use thiserror::Error;

#[derive(Error, Debug, Clone, PartialEq)]
pub enum ValidationError {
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
}

pub fn validate_vecs(data: &[Vec<f64>]) -> Result<(usize, usize), ValidationError> {
    if data.is_empty() {
        return Err(ValidationError::EmptyData);
    }

    let nrows = data.len();
    let ncols = data[0].len();

    if ncols == 0 {
        return Err(ValidationError::EmptyRow);
    }

    for (i, row) in data.iter().enumerate() {
        if row.len() != ncols {
            return Err(ValidationError::InconsistentDimensions {
                expected: ncols,
                found: row.len(),
                row: i,
            });
        }

        for (j, &value) in row.iter().enumerate() {
            if !value.is_finite() {
                return Err(ValidationError::NonFinite { row: i, col: j });
            }
        }
    }

    Ok((nrows, ncols))
}

pub fn validate_array2(data: ArrayView2<f64>) -> Result<(usize, usize), ValidationError> {
    if data.is_empty() {
        return Err(ValidationError::EmptyData);
    }

    let nrows = data.nrows();
    let ncols = data.ncols();

    if ncols == 0 {
        return Err(ValidationError::EmptyRow);
    }

    for (i, row) in data.outer_iter().enumerate() {
        for (j, &value) in row.iter().enumerate() {
            if !value.is_finite() {
                return Err(ValidationError::NonFinite { row: i, col: j });
            }
        }
    }

    Ok((nrows, ncols))
}

pub fn validate_nonzero_norms_vecs(data: &[Vec<f64>]) -> Result<(), ValidationError> {
    for (i, row) in data.iter().enumerate() {
        let norm_sq: f64 = row.iter().map(|&v| v * v).sum();
        if norm_sq == 0.0 {
            return Err(ValidationError::ZeroNorm { row: i });
        }
    }
    Ok(())
}

pub fn validate_nonzero_norms_array(data: ArrayView2<f64>) -> Result<(), ValidationError> {
    for (i, row) in data.outer_iter().enumerate() {
        let norm_sq: f64 = row.iter().map(|&v| v * v).sum();
        if norm_sq == 0.0 {
            return Err(ValidationError::ZeroNorm { row: i });
        }
    }
    Ok(())
}
