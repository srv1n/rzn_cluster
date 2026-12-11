//! The matrix-multiply kernel and helpers around it.
//!
//! This file holds the crate's only `unsafe`: one checked call into `matrixmultiply::sgemm`, and the
//! calls into the bit-count and int8 loops compiled for CPU features detected at run time (S20). The
//! kernel is always called on one thread for one block; callers run blocks in parallel with Rayon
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

/// Hamming distances of one bit code against a block of codes: `out[j]` is the number of differing bits
/// of `q` and `b[j * w..(j + 1) * w]`, where `w = q.len()`. `b.len()` is `out.len() * w`.
///
/// The count is exact, so the result does not depend on how it is computed. On x86-64 the loop is
/// compiled a second time with the `popcnt` (and, where present, `avx2`) instructions, chosen at run
/// time; the baseline x86-64 target has neither, and its software count is several times slower.
#[inline]
pub(crate) fn hamming(q: &[u64], b: &[u64], out: &mut [u32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("popcnt") {
            // SAFETY: the function only needs the two features, which were just detected.
            unsafe { hamming_avx2(q, b, out) };
            return;
        }
        if std::arch::is_x86_feature_detected!("popcnt") {
            // SAFETY: as above, for `popcnt`.
            unsafe { hamming_popcnt(q, b, out) };
            return;
        }
    }
    hamming_plain(q, b, out);
}

#[inline(always)]
fn hamming_plain(q: &[u64], b: &[u64], out: &mut [u32]) {
    let w = q.len();
    if w == 0 {
        out.fill(0);
        return;
    }
    for (o, row) in out.iter_mut().zip(b.chunks_exact(w)) {
        let mut acc = 0u32;
        for (x, y) in q.iter().zip(row) {
            acc += (x ^ y).count_ones();
        }
        *o = acc;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
fn hamming_avx2(q: &[u64], b: &[u64], out: &mut [u32]) {
    hamming_plain(q, b, out);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
fn hamming_popcnt(q: &[u64], b: &[u64], out: &mut [u32]) {
    hamming_plain(q, b, out);
}

/// Dot products of one int8 row against a block of int8 rows: `out[j] = sum_t a[t] * b[j * w + t]` in
/// `i32`, where `w = a.len()` (exact for `w` up to 133,000 values of magnitude at most 127). `b.len()` is
/// `out.len() * w`.
///
/// Exact integer arithmetic, so the result does not depend on how it is computed. On x86-64 with `avx2`
/// (chosen at run time), 32 values at a time: `|a|` times `b` with `a`'s sign, by unsigned-by-signed byte
/// multiply-add into 16 bits (at most 2 x 127 x 127, no saturation), then into 32-bit sums, four rows of
/// `b` per load of `a`. Values must lie in -127..=127 (the codes are clamped there).
#[inline]
pub(crate) fn dots_i8(a: &[i8], b: &[i8], out: &mut [i32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the function only needs `avx2`, which was just detected.
            unsafe { dots_i8_avx2(a, b, out) };
            return;
        }
    }
    dots_i8_plain(a, b, out);
}

#[inline(always)]
fn dots_i8_plain(a: &[i8], b: &[i8], out: &mut [i32]) {
    let w = a.len();
    if w == 0 {
        out.fill(0);
        return;
    }
    for (o, row) in out.iter_mut().zip(b.chunks_exact(w)) {
        // Products of two int8 values fit in i16 sums of two; 16 lanes of i32 partial sums.
        let mut acc = [0i32; 16];
        let (ca, cb) = (a.chunks_exact(16), row.chunks_exact(16));
        let (ta, tb) = (ca.remainder(), cb.remainder());
        for (x, y) in ca.zip(cb) {
            for t in 0..16 {
                acc[t] += i32::from(i16::from(x[t]) * i16::from(y[t]));
            }
        }
        let mut s: i32 = acc.iter().sum();
        for (&x, &y) in ta.iter().zip(tb) {
            s += i32::from(x) * i32::from(y);
        }
        *o = s;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn dots_i8_avx2(a: &[i8], b: &[i8], out: &mut [i32]) {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi32, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_set1_epi16,
        _mm256_setzero_si256, _mm256_sign_epi8, _mm256_storeu_si256,
    };
    let w = a.len();
    if w == 0 {
        out.fill(0);
        return;
    }
    let full = w / 32 * 32;
    let ones = _mm256_set1_epi16(1);
    let sum = |v: __m256i| -> i32 {
        let mut lanes = [0i32; 8];
        // SAFETY: `lanes` is 32 bytes; unaligned store.
        unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), v) };
        lanes.iter().sum()
    };
    let tail =
        |row: &[i8]| -> i32 { a[full..].iter().zip(&row[full..]).map(|(&x, &y)| i32::from(x) * i32::from(y)).sum() };
    let mut blocks = out.chunks_exact_mut(4).zip(b.chunks_exact(4 * w));
    for (o, rows) in &mut blocks {
        let (r0, r1, r2, r3) = (&rows[..w], &rows[w..2 * w], &rows[2 * w..3 * w], &rows[3 * w..]);
        let (mut s0, mut s1, mut s2, mut s3) =
            (_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256());
        let mut i = 0;
        while i < full {
            // SAFETY: `i + 32 <= full <= w`, and every row is `w` long; unaligned loads.
            unsafe {
                let x = _mm256_loadu_si256(a.as_ptr().add(i).cast());
                let ax = _mm256_sign_epi8(x, x);
                let dot = |r: &[i8]| {
                    let y = _mm256_loadu_si256(r.as_ptr().add(i).cast());
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(y, x)), ones)
                };
                s0 = _mm256_add_epi32(s0, dot(r0));
                s1 = _mm256_add_epi32(s1, dot(r1));
                s2 = _mm256_add_epi32(s2, dot(r2));
                s3 = _mm256_add_epi32(s3, dot(r3));
            }
            i += 32;
        }
        o[0] = sum(s0) + tail(r0);
        o[1] = sum(s1) + tail(r1);
        o[2] = sum(s2) + tail(r2);
        o[3] = sum(s3) + tail(r3);
    }
    let done = out.len() / 4 * 4;
    for (o, row) in out[done..].iter_mut().zip(b[done * w..].chunks_exact(w)) {
        let mut s = _mm256_setzero_si256();
        let mut i = 0;
        while i < full {
            // SAFETY: as above.
            unsafe {
                let x = _mm256_loadu_si256(a.as_ptr().add(i).cast());
                let y = _mm256_loadu_si256(row.as_ptr().add(i).cast());
                let p = _mm256_maddubs_epi16(_mm256_sign_epi8(x, x), _mm256_sign_epi8(y, x));
                s = _mm256_add_epi32(s, _mm256_madd_epi16(p, ones));
            }
            i += 32;
        }
        *o = sum(s) + tail(row);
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

    /// The dispatched bit-count and int8 loops against the portable ones and against naive sums, every
    /// width including remainders. Runs on every architecture.
    #[test]
    fn hamming_and_int8_dots_match_plain_loops() {
        let mut rng = Rng::stream(3, 0, 0);
        for w in [1usize, 2, 3, 12, 24, 33] {
            let q: Vec<u64> = (0..w).map(|_| rng.next_u64()).collect();
            let b: Vec<u64> = (0..7 * w).map(|_| rng.next_u64()).collect();
            let mut out = vec![0u32; 7];
            hamming(&q, &b, &mut out);
            // The portable loop (what ships on Apple silicon) and the dispatched one agree exactly.
            let mut plain = vec![0u32; 7];
            hamming_plain(&q, &b, &mut plain);
            assert_eq!(out, plain, "w {w}");
            for (j, &o) in out.iter().enumerate() {
                let want: u32 = (0..w).map(|t| (q[t] ^ b[j * w + t]).count_ones()).sum();
                assert_eq!(o, want, "w {w} row {j}");
            }
        }
        for w in [1usize, 15, 16, 17, 64, 100, 1536] {
            let mut val = || (rng.below(255) as i32 - 127) as i8;
            let a: Vec<i8> = (0..w).map(|_| val()).collect();
            let mut b: Vec<i8> = (0..5 * w).map(|_| val()).collect();
            // Extremes, so no partial sum can overflow unnoticed.
            b[..w].fill(-127);
            let mut out = vec![0i32; 5];
            dots_i8(&a, &b, &mut out);
            let mut plain = vec![0i32; 5];
            dots_i8_plain(&a, &b, &mut plain);
            assert_eq!(out, plain, "w {w}");
            for (j, &o) in out.iter().enumerate() {
                let want: i32 = (0..w).map(|t| i32::from(a[t]) * i32::from(b[j * w + t])).sum();
                assert_eq!(o, want, "w {w} row {j}");
            }
        }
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
