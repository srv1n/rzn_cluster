//! The matrix-multiply kernel and helpers around it.
//!
//! This file holds the crate's only `unsafe`: one checked call into `matrixmultiply::sgemm`. The kernel
//! is always called on one thread for one block; callers run blocks in parallel with Rayon
//! (spec 2.2), so results do not depend on the thread count.
#![allow(unsafe_code)]

use crate::error::{Error, Result};

/// Rows per block handed to the kernel.
pub(crate) const BLOCK: usize = 1024;

/// `out[i * p + j] = a_i · b_j`, where `a` holds `m = a.len() / dim` rows and `b` holds
/// `p = b.len() / dim` rows, both row-major with `dim` values per row.
pub(crate) fn dots(a: &[f32], b: &[f32], dim: usize, out: &mut [f32]) -> Result<()> {
    if dim == 0 || a.len() % dim != 0 || b.len() % dim != 0 {
        return Err(Error::Shape { len: a.len().max(b.len()), dim });
    }
    let (m, p) = (a.len() / dim, b.len() / dim);
    let want = m.checked_mul(p).ok_or(Error::TooLarge { what: "kernel block", limit: isize::MAX as usize, got: m })?;
    if out.len() != want {
        return Err(Error::LengthMismatch { expected: want, got: out.len() });
    }
    if m == 0 || p == 0 {
        return Ok(());
    }
    let (rsa, rsb, rsc) = (isize::try_from(dim), isize::try_from(dim), isize::try_from(p));
    let (Ok(rsa), Ok(csb), Ok(rsc)) = (rsa, rsb, rsc) else {
        return Err(Error::TooLarge { what: "kernel stride", limit: isize::MAX as usize, got: dim.max(p) });
    };
    // SAFETY: `a` has m rows of `dim` values at row stride `dim`, read as an m by dim matrix with
    // strides (dim, 1). `b` has p rows of `dim` values, read as its transpose (dim by p) with strides
    // (1, dim). `out` has exactly m * p values, written as an m by p matrix with strides (p, 1). All
    // lengths were checked above and the three slices cannot overlap (`out` is a unique borrow).
    unsafe {
        matrixmultiply::sgemm(m, dim, p, 1.0, a.as_ptr(), rsa, 1, b.as_ptr(), 1, csb, 0.0, out.as_mut_ptr(), rsc, 1);
    }
    Ok(())
}

/// Code of a missing value in an int8 working copy (an excluded row). Symmetric quantisation uses
/// -127..=127 only, so -128 is free; it de-quantises to NaN, which the input guards exclude.
pub(crate) const INT8_MISSING: i8 = i8::MIN;

/// De-quantises int8 codes into `f32` scratch: `out[j] = codes[j] * scales[j]` (NaN for
/// [`INT8_MISSING`]). This is how an int8 working copy reaches [`dots`]: blocks are de-quantised into
/// the same `f32` buffers the `f32` path gathers into, so there is one kernel for both (spec 12, P1).
/// The three slices have the same length.
#[inline]
pub(crate) fn dequantise(codes: &[i8], scales: &[f32], out: &mut [f32]) {
    for ((o, &q), &s) in out.iter_mut().zip(codes).zip(scales) {
        *o = if q == INT8_MISSING { f32::NAN } else { f32::from(q) * s };
    }
}

/// Inserts `(d, id)` into a row of the k best candidates, kept sorted by (distance, id). Empty slots
/// hold `(f32::INFINITY, u32::MAX)`.
#[inline]
pub(crate) fn push_top(ids: &mut [u32], dist: &mut [f32], id: u32, d: f32) {
    let k = ids.len();
    if k == 0 {
        return;
    }
    let worse = |dist: &[f32], ids: &[u32], i: usize| (dist[i], ids[i]) > (d, id);
    if !worse(dist, ids, k - 1) {
        return;
    }
    let mut pos = k - 1;
    while pos > 0 && worse(dist, ids, pos - 1) {
        ids[pos] = ids[pos - 1];
        dist[pos] = dist[pos - 1];
        pos -= 1;
    }
    ids[pos] = id;
    dist[pos] = d;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn random(len: usize, rng: &mut Rng, positive: bool) -> Vec<f32> {
        (0..len).map(|_| if positive { rng.f32() } else { rng.f32() * 2.0 - 1.0 }).collect()
    }

    fn oracle(a: &[f32], b: &[f32], dim: usize) -> Vec<f64> {
        let (m, p) = (a.len() / dim, b.len() / dim);
        let mut out = vec![0f64; m * p];
        for i in 0..m {
            for j in 0..p {
                out[i * p + j] = (0..dim).map(|t| a[i * dim + t] as f64 * b[j * dim + t] as f64).sum::<f64>();
            }
        }
        out
    }

    fn norm(r: &[f32]) -> f64 {
        r.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt()
    }

    /// Spec 6.2, kernel wrapper: relative error at most 1e-5 against an f64 hand loop on random blocks,
    /// every shape including 1 row and 1 column. For mixed-sign data the error is taken relative to
    /// |a_i| |b_j| (the scale of a dot product's rounding error); for positive data relative to the value.
    #[test]
    fn kernel_matches_f64_oracle() {
        let mut rng = Rng::stream(1, 0, 0);
        let mut worst = (0f64, 0f64);
        for &dim in &[1usize, 2, 3, 7, 16, 64, 100, 257, 768, 1024] {
            for &m in &[1usize, 2, 5, 17, 64, 130] {
                for &p in &[1usize, 3, 8, 33, 100] {
                    for positive in [false, true] {
                        let a = random(m * dim, &mut rng, positive);
                        let b = random(p * dim, &mut rng, positive);
                        let mut out = vec![0f32; m * p];
                        dots(&a, &b, dim, &mut out).unwrap();
                        let want = oracle(&a, &b, dim);
                        for i in 0..m {
                            for j in 0..p {
                                let got = out[i * p + j] as f64;
                                let w = want[i * p + j];
                                let err = if positive {
                                    (got - w).abs() / w.abs().max(f64::MIN_POSITIVE)
                                } else {
                                    let scale = norm(&a[i * dim..(i + 1) * dim]) * norm(&b[j * dim..(j + 1) * dim]);
                                    (got - w).abs() / scale.max(f64::MIN_POSITIVE)
                                };
                                let slot = if positive { &mut worst.1 } else { &mut worst.0 };
                                *slot = slot.max(err);
                                assert!(err <= 1e-5, "dim {dim} m {m} p {p} positive {positive}: {got} vs {w}");
                            }
                        }
                    }
                }
            }
        }
        eprintln!("kernel worst relative error: mixed sign {:.2e}, positive {:.2e}", worst.0, worst.1);
    }

    #[test]
    fn kernel_rejects_bad_shapes() {
        let a = [1f32; 6];
        let mut out = [0f32; 4];
        assert!(matches!(dots(&a, &a, 4, &mut out), Err(Error::Shape { .. })));
        assert!(matches!(dots(&a, &a, 0, &mut out), Err(Error::Shape { .. })));
        assert!(matches!(dots(&a, &a, 3, &mut out[..3]), Err(Error::LengthMismatch { .. })));
        dots(&a, &a, 3, &mut out).unwrap();
        assert_eq!(out, [3.0; 4]);
        dots(&[], &a, 3, &mut []).unwrap();
    }

    #[test]
    fn top_k_keeps_best_sorted_with_id_ties() {
        let mut ids = [u32::MAX; 3];
        let mut d = [f32::INFINITY; 3];
        for (id, x) in [(5u32, 2.0f32), (1, 1.0), (9, 3.0), (2, 1.0), (0, 5.0), (7, 0.5)] {
            push_top(&mut ids, &mut d, id, x);
        }
        assert_eq!(ids, [7, 1, 2]);
        assert_eq!(d, [0.5, 1.0, 1.0]);
    }
}
