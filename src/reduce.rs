//! Dimension reduction for input that does not fit (spec 2.12, ruling R2): Matryoshka truncation only.
//!
//! Truncation keeps the first `m` values of every row and, under cosine, re-normalises the row. It is one
//! sequential pass over the input, so the input may be memory-mapped: the pass reads each page once, in
//! order, and writes the owned working copy that every later step uses.
//!
//! The working copy has one row per input row, so row ids never change. Rows the input guards excluded
//! are written as all-NaN rows. Building a [`Vectors`] over the copy ([`Reduced::vectors`]) therefore
//! excludes them again, and also collapses rows that only became identical after truncation.

use crate::control::{Control, Stage};
use crate::data::{Metric, Vectors};
use crate::error::{Error, Result, invalid, try_vec};
use crate::guard::InputReport;
use rayon::prelude::*;

/// Rows per parallel block (and per progress step).
const BLOCK_ROWS: usize = 4096;

/// How to shrink the rows.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reduction {
    /// Keep every value (the working copy is still made, so the input can be released).
    None,
    /// Keep the first `m` values of each row, `1 <= m <= dim`, and re-normalise under cosine. Use only
    /// with a Matryoshka model, and with one of the sizes the model supports.
    Truncate(usize),
}

/// The owned working copy made by [`reduce`].
///
/// It stores the copy and the guard report of the original input. [`Reduced::vectors`] borrows the copy
/// as a [`Vectors`] for the later steps. Excluded rows stay excluded (as NaN rows) and the row ids are
/// those of the original input, so labels and graphs built on it index the caller's rows. The report of
/// the new `Vectors` describes the working copy (an originally excluded row shows as `NonFinite`); the
/// reasons of the original input are in [`Reduced::input_report`].
#[derive(Debug, Clone)]
pub struct Reduced {
    data: Vec<f32>,
    dim: usize,
    rows: usize,
    metric: Metric,
    reduction: Reduction,
    input_report: InputReport,
}

impl Reduced {
    /// Values per row of the working copy.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Rows in the working copy (the same as in the input).
    pub fn len(&self) -> usize {
        self.rows
    }

    /// True when there are no rows.
    pub fn is_empty(&self) -> bool {
        self.rows == 0
    }

    /// The reduction that made this copy.
    pub fn reduction(&self) -> Reduction {
        self.reduction
    }

    /// The metric of the input.
    pub fn metric(&self) -> Metric {
        self.metric
    }

    /// What the input guards did to the original input, with its reasons.
    pub fn input_report(&self) -> &InputReport {
        &self.input_report
    }

    /// The working copy, row-major, `len() * dim()` values.
    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    /// The working copy as [`Vectors`], running the guards over it. It borrows the copy, never copies it.
    pub fn vectors(&self) -> Result<Vectors<'_>> {
        Vectors::new(&self.data, self.dim, self.metric)
    }
}

/// Makes the owned working copy of `v` under `r`.
///
/// Memory: the copy (`n * m * 4` bytes) and nothing else of note (the input is read in order). The result
/// is the same at any thread count. Fails with [`Error::InvalidParam`] when `Truncate(m)` has `m` of 0 or
/// above the input dimension, [`Error::Empty`] for an input with no rows, [`Error::Alloc`] when the copy
/// does not fit, and [`Error::Cancelled`].
///
/// ```
/// use rzn_cluster::{Control, Metric, Reduction, Vectors, reduce};
/// let data = [3.0f32, 4.0, 9.0, 0.0, 6.0, 8.0, 9.0, 9.0];
/// let v = Vectors::new(&data, 4, Metric::Cosine).unwrap();
/// let r = reduce(&v, &Reduction::Truncate(2), &Control::default()).unwrap();
/// assert_eq!(r.dim(), 2);
/// assert_eq!(r.len(), 2);
/// // The first two values of each row, re-normalised to unit length: (3, 4) / 5.
/// assert!((r.as_slice()[0] - 0.6).abs() < 1e-6);
/// ```
pub fn reduce(v: &Vectors, r: &Reduction, c: &Control) -> Result<Reduced> {
    let (n, dim) = (v.len(), v.dim());
    let m = match *r {
        Reduction::None => dim,
        Reduction::Truncate(m) => {
            if m == 0 || m > dim {
                return invalid("reduction", format!("Truncate({m}) needs 1 <= m <= {dim}"));
            }
            m
        }
    };
    if n == 0 {
        return Err(Error::Empty);
    }
    let _span = tracing::info_span!("reduce", n, dim, m).entered();
    let start = std::time::Instant::now();
    let total = n.checked_mul(m).ok_or(Error::TooLarge { what: "working copy", limit: usize::MAX, got: n })?;
    let mut out = try_vec(total, 0f32)?;
    let tracker = c.tracker(Stage::Reduce, n as u64);
    c.check()?;
    let renormalise = matches!(r, Reduction::Truncate(_)) && v.metric() == Metric::Cosine;
    out.par_chunks_mut(BLOCK_ROWS * m).enumerate().try_for_each(|(b, block)| {
        let first = b * BLOCK_ROWS;
        for (k, dst) in block.chunks_exact_mut(m).enumerate() {
            let i = first + k;
            let src = v.row(i).map(|row| &row[..m]);
            match src {
                Some(src) if v.kept_index(i).is_some() => {
                    if renormalise {
                        let sq: f64 = src.iter().map(|&x| x as f64 * x as f64).sum();
                        let norm = sq.sqrt();
                        if norm > 0.0 && norm.is_finite() {
                            for (d, &x) in dst.iter_mut().zip(src) {
                                *d = (x as f64 / norm) as f32;
                            }
                        } else {
                            // The first m values vanish: leave zeros, the guards exclude the row later.
                            dst.fill(0.0);
                        }
                    } else {
                        dst.copy_from_slice(src);
                    }
                }
                _ => dst.fill(f32::NAN),
            }
        }
        tracker.step((block.len() / m) as u64)
    })?;
    tracker.finish();
    tracing::info!(n, dim, m, elapsed_ms = start.elapsed().as_millis() as u64, "reduce");
    Ok(Reduced { data: out, dim: m, rows: n, metric: v.metric(), reduction: *r, input_report: v.report().clone() })
}
