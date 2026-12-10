//! The crate's one error type.

use std::fmt;

/// Every failure the crate reports. Bad rows are not errors: they are excluded and reported in
/// [`crate::InputReport`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// The buffer length is not a multiple of `dim`, or `dim` is 0.
    Shape {
        /// Length of the buffer.
        len: usize,
        /// Requested dimension.
        dim: usize,
    },
    /// A step was given no rows to work on.
    Empty,
    /// A parameter is out of range.
    InvalidParam {
        /// Parameter name.
        name: &'static str,
        /// What is wrong with it.
        reason: String,
    },
    /// Fewer distinct kept rows than the step needs.
    TooFewPoints {
        /// Rows the step needs.
        need: usize,
        /// Rows it got.
        got: usize,
    },
    /// Two inputs that must have the same length do not.
    LengthMismatch {
        /// Expected length.
        expected: usize,
        /// Actual length.
        got: usize,
    },
    /// A model and the vectors given with it do not match.
    ModelMismatch {
        /// What differs.
        reason: String,
    },
    /// The input is larger than the crate supports.
    TooLarge {
        /// What is too large.
        what: &'static str,
        /// The limit.
        limit: usize,
        /// The requested size.
        got: usize,
    },
    /// A large buffer could not be allocated.
    Alloc {
        /// Bytes requested.
        bytes: usize,
    },
    /// The caller's cancel flag was set.
    Cancelled,
}

/// Result with the crate's [`Error`].
pub type Result<T> = std::result::Result<T, Error>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Shape { len, dim } => {
                write!(f, "buffer of {len} values is not a whole number of rows of dimension {dim}")
            }
            Error::Empty => write!(f, "no rows to work on"),
            Error::InvalidParam { name, reason } => write!(f, "invalid parameter `{name}`: {reason}"),
            Error::TooFewPoints { need, got } => {
                write!(f, "too few distinct rows: need {need}, got {got}")
            }
            Error::LengthMismatch { expected, got } => {
                write!(f, "length mismatch: expected {expected}, got {got}")
            }
            Error::ModelMismatch { reason } => write!(f, "model does not match the vectors: {reason}"),
            Error::TooLarge { what, limit, got } => {
                write!(f, "{what} is too large: {got} exceeds the limit of {limit}")
            }
            Error::Alloc { bytes } => write!(f, "could not allocate {bytes} bytes"),
            Error::Cancelled => write!(f, "cancelled"),
        }
    }
}

impl std::error::Error for Error {}

/// Allocates a zeroed vector of `len` elements, or returns [`Error::Alloc`].
pub(crate) fn try_vec<T: Clone>(len: usize, value: T) -> Result<Vec<T>> {
    let bytes = len.saturating_mul(std::mem::size_of::<T>());
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| Error::Alloc { bytes })?;
    v.resize(len, value);
    Ok(v)
}

/// Returns [`Error::InvalidParam`].
pub(crate) fn invalid<T>(name: &'static str, reason: impl Into<String>) -> Result<T> {
    Err(Error::InvalidParam { name, reason: reason.into() })
}
