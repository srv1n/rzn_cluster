//! Dimension reduction for input that does not fit (spec 2.12 with rulings R2, R9 and R14): the int8
//! working copy and Matryoshka truncation.
//!
//! Both are one sequential pass over the input (two for int8), so the input may be memory-mapped: each
//! pass reads each page once, in order, and the last writes the owned working copy every later step uses.
//!
//! - **Truncation** keeps the first `m` values of every row and, under cosine, re-normalises the row.
//! - **int8** keeps every value as a signed byte with one symmetric scale per dimension: the scale of
//!   dimension `j` is the largest `|x_j|` over the kept rows divided by 127, and a value is stored as
//!   `round(x_j / scale_j)`, clamped to -127..=127. Under cosine the rows are unit-normalised first. The
//!   scales are fixed when the copy is made and stored in the model (ruling R14); rows placed later are
//!   quantised with the stored scales ([`quantise`]). Steps read the copy by de-quantising blocks into
//!   the same `f32` scratch the `f32` path uses, so there is one matrix-multiply kernel for both.
//!
//! The working copy has one row per input row, so row ids never change. Rows the input guards excluded
//! are written as all-NaN rows (all-missing codes for int8). Building a [`Vectors`] over the copy
//! ([`Reduced::vectors`]) therefore excludes them again, and also collapses rows that only became
//! identical after the reduction.

use crate::control::{Control, Stage, Tracker};
use crate::data::{Metric, Vectors};
use crate::error::{Error, Result, invalid, try_vec};
use crate::guard::InputReport;
use crate::linalg::INT8_MISSING;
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
    /// Keep every value as an int8 code with one symmetric scale per dimension, fixed when the copy is
    /// made (rulings R9 and R14): a quarter of the `f32` memory. Works with any model.
    Int8,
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
    codes: Vec<i8>,
    scales: Vec<f32>,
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

    /// The working copy, row-major, `len() * dim()` values; empty for [`Reduction::Int8`] (see
    /// [`Reduced::codes`]).
    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    /// The int8 codes, row-major, `len() * dim()` values; empty unless the reduction is
    /// [`Reduction::Int8`]. Value `j` of a row is `codes[j] * scales()[j]`; an excluded row is all -128.
    pub fn codes(&self) -> &[i8] {
        &self.codes
    }

    /// The per-dimension scales of an int8 copy (`dim()` values); empty unless the reduction is
    /// [`Reduction::Int8`].
    pub fn scales(&self) -> &[f32] {
        &self.scales
    }

    /// The working copy as [`Vectors`], running the guards over it. It borrows the copy, never copies it.
    pub fn vectors(&self) -> Result<Vectors<'_>> {
        match self.reduction {
            Reduction::Int8 => Vectors::from_int8(&self.codes, &self.scales, self.metric),
            _ => Vectors::new(&self.data, self.dim, self.metric),
        }
    }
}

/// Makes the owned working copy of `v` under `r`.
///
/// Memory: the copy (`n * m * 4` bytes, or `n * dim` bytes for [`Reduction::Int8`]) and nothing else of
/// note (the input is read in order; int8 reads it twice, once for the scales). The result is the same at
/// any thread count. Fails with [`Error::InvalidParam`] when `Truncate(m)` has `m` of 0 or above the input
/// dimension, [`Error::Empty`] for an input with no rows, [`Error::Alloc`] when the copy does not fit, and
/// [`Error::Cancelled`].
///
/// ```
/// use rzn_cluster::{Control, Metric, Reduction, Vectors, reduce};
/// let data = [0.5f32, -1.0, 0.25, 1.0, 0.0, 0.5];
/// let v = Vectors::new(&data, 2, Metric::Euclidean).unwrap();
/// let r = reduce(&v, &Reduction::Int8, &Control::default()).unwrap();
/// // One scale per dimension: the largest magnitude over 127.
/// assert_eq!(r.scales(), &[0.5 / 127.0, 1.0 / 127.0]);
/// assert_eq!(&r.codes()[..2], &[127, -127]);
/// ```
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
        Reduction::Int8 => {
            if n == 0 {
                return Err(Error::Empty);
            }
            let _span = tracing::info_span!("reduce", n, dim, int8 = true).entered();
            let start = std::time::Instant::now();
            let tracker = c.tracker(Stage::Reduce, 2 * n as u64);
            c.check()?;
            let scales = int8_scales(v, None, &tracker, c)?;
            let codes = quantise_rows(v, None, &scales, &tracker, c)?;
            tracker.finish();
            tracing::info!(n, dim, elapsed_ms = start.elapsed().as_millis() as u64, "reduce int8");
            return Ok(int8_copy(v, codes, scales));
        }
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
        let mut buf = Vec::new();
        for (k, dst) in block.chunks_exact_mut(m).enumerate() {
            let i = first + k;
            match v.kept_index(i) {
                Some(_) => {
                    let src = &v.row_values(i, &mut buf)[..m];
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
    Ok(Reduced {
        data: out,
        codes: Vec::new(),
        scales: Vec::new(),
        dim: m,
        rows: n,
        metric: v.metric(),
        reduction: *r,
        input_report: v.report().clone(),
    })
}

/// Quantises the rows of `v` to an int8 working copy with the given per-dimension `scales` (for example
/// the scales a model stored at fit time, [`crate::MapModel::int8_scales`]), instead of scales measured on
/// `v`. This is how rows placed later, and fitted rows rebuilt from the raw input, get exactly the codes
/// the fit used. A value beyond 127 times its scale is clamped to the largest code.
///
/// Fails with [`Error::InvalidParam`] when `scales` does not have one finite, non-negative value per
/// dimension, [`Error::Empty`] for an input with no rows, [`Error::Alloc`] and [`Error::Cancelled`].
///
/// ```
/// use rzn_cluster::{Control, Metric, Reduction, Vectors, quantise, reduce};
/// let fit = Vectors::new(&[1.0f32, 2.0, -1.0, 0.5], 2, Metric::Euclidean).unwrap();
/// let r = reduce(&fit, &Reduction::Int8, &Control::default()).unwrap();
/// let new = Vectors::new(&[0.25f32, 4.0], 2, Metric::Euclidean).unwrap();
/// let q = quantise(&new, r.scales(), &Control::default()).unwrap();
/// assert_eq!(q.codes(), &[32, 127]); // 4.0 is beyond the fit's range: clamped
/// ```
pub fn quantise(v: &Vectors, scales: &[f32], c: &Control) -> Result<Reduced> {
    if scales.len() != v.dim() {
        return invalid("scales", format!("has {} values for {} dimensions", scales.len(), v.dim()));
    }
    if scales.iter().any(|s| !(s.is_finite() && *s >= 0.0)) {
        return invalid("scales", "must be finite and at least 0");
    }
    let n = v.len();
    if n == 0 {
        return Err(Error::Empty);
    }
    let _span = tracing::info_span!("quantise", n, dim = v.dim()).entered();
    let tracker = c.tracker(Stage::Reduce, n as u64);
    c.check()?;
    let codes = quantise_rows(v, None, scales, &tracker, c)?;
    tracker.finish();
    Ok(int8_copy(v, codes, scales.to_vec()))
}

fn int8_copy(v: &Vectors, codes: Vec<i8>, scales: Vec<f32>) -> Reduced {
    Reduced {
        data: Vec::new(),
        codes,
        scales,
        dim: v.dim(),
        rows: v.len(),
        metric: v.metric(),
        reduction: Reduction::Int8,
        input_report: v.report().clone(),
    }
}

/// Row `i` of `v` as it is quantised: unit-normalised under cosine (norm in `f64`, as truncation does),
/// as given otherwise. A row whose norm vanishes reads as zeros (the guards exclude it later).
fn prepared<'s>(v: &'s Vectors, i: usize, raw: &'s mut Vec<f32>, unit: &'s mut Vec<f32>) -> &'s [f32] {
    let row = v.row_values(i, raw);
    if v.metric() != Metric::Cosine {
        return row;
    }
    let norm = row.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt();
    unit.clear();
    if norm > 0.0 && norm.is_finite() {
        unit.extend(row.iter().map(|&x| (x as f64 / norm) as f32));
    } else {
        unit.resize(row.len(), 0.0);
    }
    unit
}

/// One value's code under `scale`: `round(x / scale)` clamped to -127..=127; 0 for a zero scale.
#[inline]
fn code(x: f32, scale: f32) -> i8 {
    if scale > 0.0 { (x / scale).round().clamp(-127.0, 127.0) as i8 } else { 0 }
}

/// Symmetric per-dimension scales of the kept rows of `v` (all rows, or `rows`): the largest magnitude of
/// each dimension over 127. Maxima are exact, so the result does not depend on the thread count.
pub(crate) fn int8_scales(v: &Vectors, rows: Option<&[u32]>, tracker: &Tracker, c: &Control) -> Result<Vec<f32>> {
    let d = v.dim();
    let count = rows.map_or(v.len(), <[u32]>::len);
    let row_at = |j: usize| rows.map_or(j, |r| r[j] as usize);
    c.check()?;
    let maxima: Vec<Vec<f32>> = (0..count.div_ceil(BLOCK_ROWS))
        .into_par_iter()
        .map(|b| -> Result<Vec<f32>> {
            let mut mx = vec![0f32; d];
            let (mut raw, mut unit) = (Vec::new(), Vec::new());
            let (lo, hi) = (b * BLOCK_ROWS, ((b + 1) * BLOCK_ROWS).min(count));
            for j in lo..hi {
                let i = row_at(j);
                if v.kept_index(i).is_none() {
                    continue;
                }
                for (m, &x) in mx.iter_mut().zip(prepared(v, i, &mut raw, &mut unit)) {
                    *m = m.max(x.abs());
                }
            }
            tracker.step((hi - lo) as u64)?;
            Ok(mx)
        })
        .collect::<Result<_>>()?;
    let mut scales = try_vec(d, 0f32)?;
    for mx in &maxima {
        for (s, &m) in scales.iter_mut().zip(mx) {
            *s = s.max(m);
        }
    }
    for s in &mut scales {
        *s /= 127.0;
    }
    Ok(scales)
}

/// Int8 codes of the rows of `v` (all rows, or `rows`), row-major; excluded rows are all
/// [`INT8_MISSING`].
pub(crate) fn quantise_rows(
    v: &Vectors,
    rows: Option<&[u32]>,
    scales: &[f32],
    tracker: &Tracker,
    c: &Control,
) -> Result<Vec<i8>> {
    let d = v.dim();
    let count = rows.map_or(v.len(), <[u32]>::len);
    let row_at = |j: usize| rows.map_or(j, |r| r[j] as usize);
    let total = count.checked_mul(d).ok_or(Error::TooLarge { what: "working copy", limit: usize::MAX, got: count })?;
    let mut out = try_vec(total, 0i8)?;
    c.check()?;
    out.par_chunks_mut(BLOCK_ROWS * d).enumerate().try_for_each(|(b, block)| {
        let (mut raw, mut unit) = (Vec::new(), Vec::new());
        for (k, dst) in block.chunks_exact_mut(d).enumerate() {
            let i = row_at(b * BLOCK_ROWS + k);
            if v.kept_index(i).is_none() {
                dst.fill(INT8_MISSING);
                continue;
            }
            for ((q, &x), &s) in dst.iter_mut().zip(prepared(v, i, &mut raw, &mut unit)).zip(scales) {
                *q = code(x, s);
            }
        }
        tracker.step((block.len() / d) as u64)
    })?;
    Ok(out)
}
