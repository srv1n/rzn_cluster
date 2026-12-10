//! The start position: the top principal components of the rows (Kobak and Linderman 2021), found by
//! randomised subspace iteration (Halko, Martinsson and Tropp 2011) with the block kernel, then scaled
//! the way `umap-learn` scales a PCA start.

use crate::control::{Control, Stage};
use crate::data::Vectors;
use crate::error::{Result, try_vec};
use crate::linalg::{BLOCK, dots};
use crate::rng::Rng;
use rayon::prelude::*;

/// Extra basis vectors carried beyond `dim`, and subspace iterations.
const OVERSAMPLE: usize = 8;
const ITERATIONS: usize = 4;
/// `umap-learn`'s `noisy_scale_coords`: largest coordinate 10, then Gaussian noise of this spread.
const MAX_COORD: f32 = 10.0;
const NOISE: f64 = 1e-4;

/// A standard normal draw (Box-Muller).
pub(crate) fn normal(rng: &mut Rng) -> f64 {
    let u = rng.f64().max(f64::MIN_POSITIVE);
    let v = rng.f64();
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

/// Gathers rows `ids` of `v` (as [`Vectors::gather`] gives them) minus `mean`.
fn centred(v: &Vectors, ids: &[u32], mean: &[f32], out: &mut Vec<f32>) {
    v.gather(ids, out);
    for row in out.chunks_exact_mut(mean.len()) {
        row.iter_mut().zip(mean).for_each(|(x, m)| *x -= m);
    }
}

/// Row-major transpose of an `r` by `c` matrix, in 32 by 32 tiles (S14: the plain double loop, writing
/// with a stride of `r`, was most of the start's time at 1M rows).
fn transpose(a: &[f32], r: usize, c: usize, out: &mut Vec<f32>) {
    const TILE: usize = 32;
    out.clear();
    out.resize(r * c, 0.0);
    for i0 in (0..r).step_by(TILE) {
        for j0 in (0..c).step_by(TILE) {
            for i in i0..(i0 + TILE).min(r) {
                for j in j0..(j0 + TILE).min(c) {
                    out[j * r + i] = a[i * c + j];
                }
            }
        }
    }
}

/// Orthonormalises the `l` rows of `q` (each of length `d`) in place by modified Gram-Schmidt in `f64`.
/// A row that is (numerically) dependent on the earlier ones becomes zero.
fn orthonormalise(q: &mut [f32], l: usize, d: usize) {
    let mut rows: Vec<Vec<f64>> = q.chunks_exact(d).map(|r| r.iter().map(|&x| x as f64).collect()).collect();
    let scale = rows.iter().map(|r| r.iter().map(|x| x * x).sum::<f64>()).fold(0f64, f64::max).sqrt();
    for i in 0..l {
        for j in 0..i {
            let (head, tail) = rows.split_at_mut(i);
            let dot: f64 = head[j].iter().zip(tail[0].iter()).map(|(a, b)| a * b).sum();
            tail[0].iter_mut().zip(head[j].iter()).for_each(|(x, y)| *x -= dot * y);
        }
        let nrm = rows[i].iter().map(|x| x * x).sum::<f64>().sqrt();
        if nrm > 1e-10 * scale.max(f64::MIN_POSITIVE) {
            rows[i].iter_mut().for_each(|x| *x /= nrm);
        } else {
            rows[i].iter_mut().for_each(|x| *x = 0.0);
        }
    }
    for (dst, src) in q.chunks_exact_mut(d).zip(&rows) {
        dst.iter_mut().zip(src).for_each(|(a, &b)| *a = b as f32);
    }
}

/// Eigenvalues and eigenvectors (columns of the returned row-major matrix) of a symmetric `l` by `l`
/// matrix, by cyclic Jacobi rotations.
fn symmetric_eigen(mut a: Vec<f64>, l: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![0f64; l * l];
    for i in 0..l {
        v[i * l + i] = 1.0;
    }
    for _ in 0..100 {
        let off: f64 = (0..l)
            .flat_map(|i| (0..l).filter(move |&j| j != i).map(move |j| (i, j)))
            .map(|(i, j)| a[i * l + j].powi(2))
            .sum();
        let total: f64 = a.iter().map(|x| x * x).sum();
        if off <= 1e-30 * total.max(f64::MIN_POSITIVE) {
            break;
        }
        for p in 0..l {
            for q in p + 1..l {
                let apq = a[p * l + q];
                if apq == 0.0 {
                    continue;
                }
                let theta = (a[q * l + q] - a[p * l + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let cs = 1.0 / (t * t + 1.0).sqrt();
                let sn = t * cs;
                for k in 0..l {
                    let (akp, akq) = (a[k * l + p], a[k * l + q]);
                    a[k * l + p] = cs * akp - sn * akq;
                    a[k * l + q] = sn * akp + cs * akq;
                }
                for k in 0..l {
                    let (apk, aqk) = (a[p * l + k], a[q * l + k]);
                    a[p * l + k] = cs * apk - sn * aqk;
                    a[q * l + k] = sn * apk + cs * aqk;
                }
                for k in 0..l {
                    let (vkp, vkq) = (v[k * l + p], v[k * l + q]);
                    v[k * l + p] = cs * vkp - sn * vkq;
                    v[k * l + q] = sn * vkp + cs * vkq;
                }
            }
        }
    }
    ((0..l).map(|i| a[i * l + i]).collect(), v)
}

/// Sums per-block `f32` partials of equal length in block order, in `f64`.
fn sum_in_order(parts: &[Vec<f32>], len: usize) -> Vec<f64> {
    let mut acc = vec![0f64; len];
    for p in parts {
        acc.iter_mut().zip(p).for_each(|(a, &x)| *a += x as f64);
    }
    acc
}

/// Top `dim` principal-component scores of rows `ids` of `v` (row-major, one row per id), by randomised
/// subspace iteration. Components beyond the input's rank or dimension are zero.
pub(crate) fn principal_scores(v: &Vectors, ids: &[u32], dim: usize, seed: u64, c: &Control) -> Result<Vec<f32>> {
    let m = ids.len();
    let d = v.dim();
    let l = (dim + OVERSAMPLE).min(d);
    let tracker = c.tracker(Stage::LayoutInit, (ITERATIONS + 2) as u64);
    c.check()?;

    // Mean.
    let parts: Vec<Vec<f64>> = ids
        .par_chunks(BLOCK)
        .map(|blk| {
            let mut buf = Vec::new();
            v.gather(blk, &mut buf);
            let mut s = vec![0f64; d];
            for row in buf.chunks_exact(d) {
                s.iter_mut().zip(row).for_each(|(a, &x)| *a += x as f64);
            }
            s
        })
        .collect();
    let mut mean = vec![0f64; d];
    for p in &parts {
        mean.iter_mut().zip(p).for_each(|(a, x)| *a += x);
    }
    let mean: Vec<f32> = mean.iter().map(|&x| (x / m as f64) as f32).collect();
    drop(parts);
    tracker.step(1)?;

    // Random start basis (l rows of length d), then subspace iteration q <- orth((X^T X) q).
    let mut rng = Rng::stream(seed, Stage::LayoutInit.id(), 0);
    let mut q: Vec<f32> = (0..l * d).map(|_| normal(&mut rng) as f32).collect();
    orthonormalise(&mut q, l, d);
    for _ in 0..ITERATIONS {
        let parts: Vec<Vec<f32>> = ids
            .par_chunks(BLOCK)
            .map(|blk| -> Result<Vec<f32>> {
                let (mut x, mut xt, mut yt) = (Vec::new(), Vec::new(), Vec::new());
                centred(v, blk, &mean, &mut x);
                let b = blk.len();
                let mut y = vec![0f32; b * l];
                dots(&x, &q, d, &mut y)?;
                transpose(&x, b, d, &mut xt);
                transpose(&y, b, l, &mut yt);
                let mut z = vec![0f32; l * d];
                dots(&yt, &xt, b, &mut z)?;
                Ok(z)
            })
            .collect::<Result<_>>()?;
        let z = sum_in_order(&parts, l * d);
        drop(parts);
        q.iter_mut().zip(&z).for_each(|(a, &b)| *a = b as f32);
        orthonormalise(&mut q, l, d);
        tracker.step(1)?;
    }

    // Scores on the basis, and the small eigenproblem of their covariance.
    let mut y = try_vec(m * l, 0f32)?;
    let parts: Vec<Vec<f32>> = y
        .par_chunks_mut(BLOCK * l)
        .zip(ids.par_chunks(BLOCK))
        .map(|(yb, blk)| -> Result<Vec<f32>> {
            let mut x = Vec::new();
            centred(v, blk, &mean, &mut x);
            dots(&x, &q, d, yb)?;
            let mut cov = vec![0f32; l * l];
            for row in yb.chunks_exact(l) {
                for i in 0..l {
                    for j in 0..l {
                        cov[i * l + j] += row[i] * row[j];
                    }
                }
            }
            Ok(cov)
        })
        .collect::<Result<_>>()?;
    let cov = sum_in_order(&parts, l * l);
    let (vals, vecs) = symmetric_eigen(cov, l);
    let mut order: Vec<usize> = (0..l).collect();
    order.sort_by(|&i, &j| vals[j].total_cmp(&vals[i]).then(i.cmp(&j)));
    let mut out = try_vec(m * dim, 0f32)?;
    out.par_chunks_mut(BLOCK * dim).zip(y.par_chunks(BLOCK * l)).for_each(|(ob, yb)| {
        for (orow, yrow) in ob.chunks_exact_mut(dim).zip(yb.chunks_exact(l)) {
            for (t, &e) in order.iter().take(dim).enumerate() {
                orow[t] = (0..l).map(|i| yrow[i] as f64 * vecs[i * l + e]).sum::<f64>() as f32;
            }
        }
    });
    tracker.step(1)?;
    tracker.finish();
    Ok(out)
}

/// `umap-learn`'s scaling of a start position: the largest coordinate becomes 10, Gaussian noise of
/// spread 1e-4 is added (stream (seed, layout start, 1 + point)), then each axis is mapped to [0, 10].
pub(crate) fn scale_start(coords: &mut [f32], dim: usize, seed: u64) {
    let max = coords.par_iter().map(|x| x.abs()).reduce(|| 0.0, f32::max);
    let expansion = if max > 0.0 { MAX_COORD / max } else { 1.0 };
    coords.par_chunks_mut(dim).enumerate().for_each(|(i, row)| {
        let mut rng = Rng::stream(seed, Stage::LayoutInit.id(), 1 + i as u64);
        for x in row.iter_mut() {
            *x = *x * expansion + (normal(&mut rng) * NOISE) as f32;
        }
    });
    for t in 0..dim {
        let (lo, hi) = coords
            .par_chunks(dim)
            .map(|r| (r[t], r[t]))
            .reduce(|| (f32::INFINITY, f32::NEG_INFINITY), |a, b| (a.0.min(b.0), a.1.max(b.1)));
        let range = hi - lo;
        coords.par_chunks_mut(dim).for_each(|r| {
            r[t] = if range > 0.0 { MAX_COORD * (r[t] - lo) / range } else { 0.0 };
        });
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
    use super::*;
    use crate::data::Metric;

    #[test]
    fn eigen_of_a_known_matrix() {
        let (vals, vecs) = symmetric_eigen(vec![2.0, 1.0, 1.0, 2.0], 2);
        let mut v = vals.clone();
        v.sort_by(f64::total_cmp);
        assert!((v[0] - 1.0).abs() < 1e-12 && (v[1] - 3.0).abs() < 1e-12);
        let top = if vals[0] > vals[1] { 0 } else { 1 };
        assert!((vecs[top].abs() - 0.5f64.sqrt()).abs() < 1e-12);
    }

    /// Points along one direction in 5-D plus small noise: the first score recovers the position.
    #[test]
    fn first_component_follows_the_spread() {
        let mut rng = Rng::stream(3, 0, 0);
        let dir = [0.6f32, -0.8, 0.0, 0.0, 0.0];
        let mut data = Vec::new();
        let mut t_of = Vec::new();
        for i in 0..500 {
            let t = i as f32 / 50.0 - 5.0;
            t_of.push(t);
            for &dv in &dir {
                data.push(dv * t + 0.01 * normal(&mut rng) as f32);
            }
        }
        let v = Vectors::new(&data, 5, Metric::Euclidean).unwrap();
        let ids: Vec<u32> = (0..500).collect();
        let s = principal_scores(&v, &ids, 2, 1, &Control::default()).unwrap();
        let first: Vec<f32> = s.chunks_exact(2).map(|r| r[0]).collect();
        let corr = first.iter().zip(&t_of).map(|(a, b)| a * b).sum::<f32>()
            / (first.iter().map(|a| a * a).sum::<f32>().sqrt() * t_of.iter().map(|b| b * b).sum::<f32>().sqrt());
        assert!(corr.abs() > 0.9999, "{corr}");
    }
}
