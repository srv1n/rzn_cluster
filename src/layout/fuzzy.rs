//! The fuzzy graph of UMAP (McInnes, Healy and Melville 2018), as `umap-learn`'s `fuzzy_simplicial_set`.
//!
//! Per node: `rho` is the distance to the nearest neighbour at a non-zero distance, and `sigma` is found
//! by binary search so that the membership strengths `exp(-(d - rho) / sigma)` of the node's neighbours
//! sum to `log2(k + 1)`. The directed strengths are then symmetrised with `w + wᵀ − w∘wᵀ`.
//!
//! `umap-learn` counts the point itself as its own first neighbour (`n_neighbors` includes it); a
//! [`KnnGraph`] does not. So a graph of `k` neighbours here is `umap-learn`'s `n_neighbors = k + 1`, and
//! means over a neighbour list include the point itself at distance 0, as they do there.

use crate::control::{Control, Stage};
use crate::error::{Result, try_vec};
use crate::knn::KnnGraph;
use rayon::prelude::*;

/// Binary-search steps and tolerance on the sum of strengths (`umap-learn`'s values).
const SEARCH_STEPS: usize = 64;
const SEARCH_TOL: f64 = 1e-5;
/// `sigma` is at least this times the mean neighbour distance (`umap-learn`'s `MIN_K_DIST_SCALE`).
const MIN_SCALE: f64 = 1e-3;
/// Nodes per parallel task.
const CHUNK: usize = 4096;

/// The local metric of one point: strengths are `exp(-(d - rho) / sigma)`, and 1 up to `rho`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Bandwidth {
    pub rho: f32,
    pub sigma: f32,
}

/// The bandwidth of one point from its neighbour distances (ascending, finite, without the point
/// itself), for a graph of `k` neighbours per point. `global_mean` is the mean over all lists of the
/// graph, each counting the point itself at distance 0: the floor on `sigma` for a point whose distances
/// are all zero. Same arithmetic as `umap-learn`'s `smooth_knn_dist` with `local_connectivity = 1`.
pub(crate) fn bandwidth(dists: &[f32], k: usize, global_mean: f64) -> Bandwidth {
    let target = ((k + 1) as f64).log2();
    let rho = dists.iter().copied().find(|&d| d > 0.0).unwrap_or(0.0);
    let (mut lo, mut hi, mut mid) = (0f64, f64::INFINITY, 1f64);
    for _ in 0..SEARCH_STEPS {
        let mut psum = 0f64;
        for &d in dists {
            let e = d - rho;
            psum += if e > 0.0 { (-(e as f64) / mid).exp() } else { 1.0 };
        }
        if (psum - target).abs() < SEARCH_TOL {
            break;
        }
        if psum > target {
            hi = mid;
            mid = (lo + hi) / 2.0;
        } else {
            lo = mid;
            mid = if hi.is_infinite() { mid * 2.0 } else { (lo + hi) / 2.0 };
        }
    }
    let mut sigma = mid as f32 as f64;
    let floor = if rho > 0.0 {
        let mean = dists.iter().map(|&d| d as f64).sum::<f64>() / (dists.len() + 1) as f64;
        MIN_SCALE * mean
    } else {
        MIN_SCALE * global_mean
    };
    if sigma < floor {
        sigma = floor;
    }
    Bandwidth { rho, sigma: sigma as f32 }
}

/// Membership strength of a neighbour at distance `d` (`umap-learn`'s `compute_membership_strengths`).
#[inline]
pub(crate) fn membership(d: f32, bw: Bandwidth) -> f32 {
    if d - bw.rho <= 0.0 || bw.sigma == 0.0 { 1.0 } else { (-((d - bw.rho) / bw.sigma)).exp() }
}

/// Mean over all neighbour lists of `g`, each counting the point itself at distance 0.
pub(crate) fn global_mean(g: &KnnGraph) -> f64 {
    let n = g.len();
    // Per-chunk sums combined in chunk order, so the result does not depend on the thread count.
    let parts: Vec<(f64, usize)> = (0..n.div_ceil(CHUNK))
        .into_par_iter()
        .map(|b| {
            (b * CHUNK..((b + 1) * CHUNK).min(n)).fold((0f64, 0usize), |acc, i| {
                let d = g.distances(i);
                (acc.0 + d.iter().map(|&x| x as f64).sum::<f64>(), acc.1 + d.len() + 1)
            })
        })
        .collect();
    let (sum, count) = parts.iter().fold((0f64, 0usize), |a, b| (a.0 + b.0, a.1 + b.1));
    if count == 0 { 0.0 } else { sum / count as f64 }
}

/// A symmetric sparse graph in compressed rows: row `i` is `cols[offsets[i]..offsets[i + 1]]`, ascending,
/// with matching `weights`. No zero weights and no self edges.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FuzzyGraph {
    pub offsets: Vec<usize>,
    pub cols: Vec<u32>,
    pub weights: Vec<f32>,
}

impl FuzzyGraph {
    pub(crate) fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    pub(crate) fn row(&self, i: usize) -> (&[u32], &[f32]) {
        let (a, b) = (self.offsets[i], self.offsets[i + 1]);
        (&self.cols[a..b], &self.weights[a..b])
    }

    /// The largest weight (0 for a graph without edges).
    pub(crate) fn max_weight(&self) -> f32 {
        self.weights.par_iter().copied().reduce(|| 0.0, f32::max)
    }
}

/// The symmetrised fuzzy graph of `g`.
pub(crate) fn fuzzy_graph(g: &KnnGraph, c: &Control) -> Result<FuzzyGraph> {
    let n = g.len();
    let tracker = c.tracker(Stage::FuzzyGraph, 3);
    c.check()?;
    let k = g.k();
    let mean = global_mean(g);

    // Directed strengths, each row sorted by column. Empty slots keep column u32::MAX.
    let mut dcols = try_vec(n * k, u32::MAX)?;
    let mut dw = try_vec(n * k, 0f32)?;
    dcols.par_chunks_mut(k * CHUNK).zip(dw.par_chunks_mut(k * CHUNK)).enumerate().for_each(|(b, (cc, ww))| {
        let mut row: Vec<(u32, f32)> = Vec::with_capacity(k);
        for (r, (cr, wr)) in cc.chunks_exact_mut(k).zip(ww.chunks_exact_mut(k)).enumerate() {
            let i = b * CHUNK + r;
            let (ids, ds) = (g.neighbors(i), g.distances(i));
            let bw = bandwidth(ds, k, mean);
            row.clear();
            row.extend(ids.iter().zip(ds).map(|(&j, &d)| (j, membership(d, bw))).filter(|&(_, w)| w != 0.0));
            row.sort_unstable_by_key(|x| x.0);
            for (t, &(j, w)) in row.iter().enumerate() {
                cr[t] = j;
                wr[t] = w;
            }
        }
    });
    tracker.step(1)?;

    // Transpose by counting sort; walking rows in order leaves each incoming list sorted by source.
    let mut toff = try_vec(n + 1, 0usize)?;
    for &j in &dcols {
        if j != u32::MAX {
            toff[j as usize + 1] += 1;
        }
    }
    for i in 0..n {
        toff[i + 1] += toff[i];
    }
    let mut fill = toff.clone();
    let mut tcols = try_vec(toff[n], 0u32)?;
    let mut tw = try_vec(toff[n], 0f32)?;
    for i in 0..n {
        for t in 0..k {
            let j = dcols[i * k + t];
            if j == u32::MAX {
                break;
            }
            let pos = &mut fill[j as usize];
            tcols[*pos] = i as u32;
            tw[*pos] = dw[i * k + t];
            *pos += 1;
        }
    }
    drop(fill);
    tracker.step(1)?;

    // Merge each row's outgoing and incoming lists: w + wᵀ − w∘wᵀ in f32, as scipy computes it.
    let merge = |i: usize, out: &mut dyn FnMut(u32, f32)| {
        let a_end = dcols[i * k..(i + 1) * k].iter().position(|&j| j == u32::MAX).unwrap_or(k);
        let (ac, aw) = (&dcols[i * k..i * k + a_end], &dw[i * k..i * k + a_end]);
        let (bc, bw) = (&tcols[toff[i]..toff[i + 1]], &tw[toff[i]..toff[i + 1]]);
        let (mut x, mut y) = (0, 0);
        while x < ac.len() || y < bc.len() {
            let ca = ac.get(x).copied().unwrap_or(u32::MAX);
            let cb = bc.get(y).copied().unwrap_or(u32::MAX);
            let (col, w) = if ca == cb {
                let (p, q) = (aw[x], bw[y]);
                x += 1;
                y += 1;
                (ca, (p + q) - p * q)
            } else if ca < cb {
                x += 1;
                (ca, aw[x - 1])
            } else {
                y += 1;
                (cb, bw[y - 1])
            };
            if w != 0.0 {
                out(col, w);
            }
        }
    };
    let counts: Vec<usize> = (0..n)
        .into_par_iter()
        .with_min_len(CHUNK)
        .map(|i| {
            let mut cnt = 0;
            merge(i, &mut |_, _| cnt += 1);
            cnt
        })
        .collect();
    let mut offsets = try_vec(n + 1, 0usize)?;
    for i in 0..n {
        offsets[i + 1] = offsets[i] + counts[i];
    }
    drop(counts);
    let m = offsets[n];
    let mut cols = try_vec(m, 0u32)?;
    let mut weights = try_vec(m, 0f32)?;
    // Split the output at row boundaries so each task writes only its own rows.
    let mut tasks: Vec<(usize, &mut [u32], &mut [f32])> = Vec::with_capacity(n.div_ceil(CHUNK));
    let (mut rest_c, mut rest_w) = (cols.as_mut_slice(), weights.as_mut_slice());
    for start in (0..n).step_by(CHUNK) {
        let end = (start + CHUNK).min(n);
        let len = offsets[end] - offsets[start];
        let (hc, tc) = rest_c.split_at_mut(len);
        let (hw, tw2) = rest_w.split_at_mut(len);
        tasks.push((start, hc, hw));
        rest_c = tc;
        rest_w = tw2;
    }
    tasks.into_par_iter().for_each(|(start, oc, ow)| {
        let end = (start + CHUNK).min(n);
        let mut pos = 0;
        for i in start..end {
            merge(i, &mut |col, w| {
                oc[pos] = col;
                ow[pos] = w;
                pos += 1;
            });
        }
    });
    tracker.step(1)?;
    tracker.finish();
    Ok(FuzzyGraph { offsets, cols, weights })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
    use super::*;

    #[test]
    fn bandwidth_hits_the_target_sum() {
        let d = [0.5f32, 0.7, 0.8, 1.0, 1.3, 1.4, 2.0];
        let bw = bandwidth(&d, d.len(), 1.0);
        assert_eq!(bw.rho, 0.5);
        let sum: f64 = d.iter().map(|&x| membership(x, bw) as f64).sum();
        assert!((sum - 8f64.log2()).abs() < 1e-4, "{sum}");
    }

    #[test]
    fn bandwidth_of_all_zero_distances_uses_the_global_floor() {
        let bw = bandwidth(&[0.0, 0.0, 0.0], 3, 2.0);
        assert_eq!(bw.rho, 0.0);
        assert!(bw.sigma >= 2e-3);
        assert_eq!(membership(0.0, bw), 1.0);
    }
}
