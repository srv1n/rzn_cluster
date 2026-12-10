//! Weighted k-means: Lloyd's algorithm with greedy k-means++ seeding; spherical k-means under cosine.
//!
//! Assignment is one kernel call per block of rows against a block of centroids. Centroid sums are taken
//! in `f64`, one Rayon task per slice of dimensions, each summing rows in a fixed order, so the result does
//! not depend on the thread count.

use crate::control::{Control, Stage};
use crate::data::{Labels, Vectors};
use crate::error::{Error, Result, invalid, try_vec};
use crate::linalg::{BLOCK, dots};
use crate::rng::Rng;
use rayon::prelude::*;

/// K-means parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct KMeansParams {
    /// Number of clusters.
    pub k: usize,
    /// Most Lloyd rounds per run.
    pub max_iter: usize,
    /// Stop when the squared centroid shift summed over clusters is at most `tol` times the mean
    /// per-dimension variance of the data (scikit-learn's rule).
    pub tol: f64,
    /// Independent runs from different seeds; the lowest inertia wins.
    pub n_init: usize,
    /// Start from these centroids (`k` rows of the input's dimension, row-major) instead of k-means++.
    /// Under cosine they are normalised first. With a start given, `n_init` is ignored.
    pub init: Option<Vec<f32>>,
}

impl Default for KMeansParams {
    fn default() -> Self {
        KMeansParams { k: 8, max_iter: 300, tol: 1e-4, n_init: 1, init: None }
    }
}

/// The result of [`kmeans`].
#[derive(Debug, Clone)]
pub struct KMeansFit {
    /// One label per input row; excluded rows are `Excluded`, collapsed duplicates take their
    /// representative's label.
    pub labels: Labels,
    /// Centroids, row-major, one per cluster in label order. Under cosine they are unit vectors.
    pub centroids: Vec<f32>,
    /// Values per centroid.
    pub dim: usize,
    /// Weighted sum of squared distances from rows to their centroid (under cosine, between unit
    /// vectors: 2 times (1 - cosine)).
    pub inertia: f64,
    /// Lloyd rounds of the winning run.
    pub iterations: usize,
    /// Whether the winning run met the stopping rule before `max_iter`.
    pub converged: bool,
}

/// How centroids are seeded.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Init {
    /// Greedy k-means++ (scikit-learn's), with `2 + ln k` trials per centroid.
    PlusPlus,
    /// k distinct rows drawn with probability proportional to weight. Cheap; used for partitioning.
    Random,
    /// Given centroids, already in the space of [`Vectors::gather`].
    Given(Vec<f32>),
}

/// One run on a subset of kept rows.
pub(crate) struct Run {
    /// Centroids, k by dim, in the space of [`Vectors::gather`].
    pub centroids: Vec<f32>,
    /// Centroid of each row of `ids`.
    pub labels: Vec<u32>,
    /// Squared distance of each row of `ids` to its centroid.
    pub d2: Vec<f32>,
    pub inertia: f64,
    pub iterations: usize,
    pub converged: bool,
}

/// K-means over the kept rows of `v`, weighted by duplicate counts.
///
/// ```
/// use rzn_cluster::{kmeans, Control, KMeansParams, Metric, Vectors};
/// let data = [0.0, 0.0, 0.1, 0.0, 10.0, 10.0, 10.1, 10.0];
/// let v = Vectors::new(&data, 2, Metric::Euclidean).unwrap();
/// let fit = kmeans(&v, &KMeansParams { k: 2, ..Default::default() }, &Control::default()).unwrap();
/// assert_eq!(fit.labels.members(0), &[0, 1]);
/// ```
pub fn kmeans(v: &Vectors, p: &KMeansParams, c: &Control) -> Result<KMeansFit> {
    if p.k == 0 {
        return invalid("k", "must be at least 1");
    }
    if p.max_iter == 0 {
        return invalid("max_iter", "must be at least 1");
    }
    if p.n_init == 0 {
        return invalid("n_init", "must be at least 1");
    }
    if !(p.tol >= 0.0 && p.tol.is_finite()) {
        return invalid("tol", "must be finite and at least 0");
    }
    let n = v.n_nodes();
    if n < p.k {
        return Err(Error::TooFewPoints { need: p.k, got: n });
    }
    let _span = tracing::info_span!("kmeans", n, d = v.dim(), k = p.k).entered();
    let start = std::time::Instant::now();
    let d = v.dim();
    let (init, runs) = match &p.init {
        None => (Init::PlusPlus, p.n_init),
        Some(cents) => {
            if cents.len() != p.k * d {
                return Err(Error::LengthMismatch { expected: p.k * d, got: cents.len() });
            }
            if cents.iter().any(|x| !x.is_finite()) {
                return invalid("init", "centroids must be finite");
            }
            let mut cents = cents.clone();
            if v.metric() == crate::data::Metric::Cosine {
                for row in cents.chunks_exact_mut(d) {
                    let nrm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
                    if nrm <= 0.0 {
                        return invalid("init", "a centroid has zero norm under cosine");
                    }
                    row.iter_mut().for_each(|x| *x /= nrm);
                }
            }
            (Init::Given(cents), 1)
        }
    };
    let ids: Vec<u32> = (0..n as u32).collect();
    let tracker = c.tracker(Stage::KMeans, (runs * p.max_iter) as u64);
    let mut best: Option<Run> = None;
    for run in 0..runs {
        let r = fit_ids(v, &ids, p.k, p.max_iter, p.tol, init.clone(), run as u64, c, &|| tracker.step(1))?;
        if best.as_ref().is_none_or(|b| r.inertia < b.inertia) {
            best = Some(r);
        }
    }
    tracker.finish();
    let Some(best) = best else { return Err(Error::Empty) };
    let node_labels: Vec<Option<u32>> = best.labels.iter().map(|&l| Some(l)).collect();
    let (labels, new_id) = Labels::from_nodes(v, &node_labels)?;
    let mut centroids = try_vec(labels.n_clusters() * d, 0f32)?;
    for (old, &new) in new_id.iter().enumerate() {
        if new != u32::MAX {
            let new = new as usize;
            centroids[new * d..(new + 1) * d].copy_from_slice(&best.centroids[old * d..(old + 1) * d]);
        }
    }
    tracing::info!(
        n,
        k = p.k,
        inertia = best.inertia,
        iterations = best.iterations,
        elapsed_ms = start.elapsed().as_millis() as u64,
        "kmeans"
    );
    Ok(KMeansFit {
        labels,
        centroids,
        dim: d,
        inertia: best.inertia,
        iterations: best.iterations,
        converged: best.converged,
    })
}

/// One k-means run over the kept rows `ids`. `round` is called after every Lloyd round (progress and
/// cancel). `stream` picks the random stream.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_ids(
    v: &Vectors,
    ids: &[u32],
    k: usize,
    max_iter: usize,
    tol: f64,
    init: Init,
    stream: u64,
    c: &Control,
    round: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Run> {
    let w: Vec<f64> = ids.iter().map(|&i| v.weights()[i as usize] as f64).collect();
    let mut rng = Rng::stream(c.seed, Stage::KMeans.id(), stream);
    let mut centroids = match init {
        Init::PlusPlus => seed_plus_plus(v, ids, &w, k, &mut rng, c)?,
        Init::Random => seed_random(v, ids, &w, k, &mut rng)?,
        Init::Given(cents) => cents,
    };
    let tol_scaled = tol * mean_variance(v, ids, &w)?;
    let (mut labels, mut d2, mut inertia) = assign(v, ids, &w, &centroids, c)?;
    let mut iterations = 0;
    let mut converged = false;
    while iterations < max_iter {
        iterations += 1;
        let next = update(v, ids, &w, &labels, &d2, k, &centroids)?;
        let shift: f64 = centroids.iter().zip(&next).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
        centroids = next;
        let (l2, dd, inn) = assign(v, ids, &w, &centroids, c)?;
        let same = l2 == labels;
        labels = l2;
        d2 = dd;
        inertia = inn;
        tracing::debug!(iteration = iterations, inertia, shift, "kmeans round");
        round()?;
        if same || shift <= tol_scaled {
            converged = true;
            break;
        }
    }
    Ok(Run { centroids, labels, d2, inertia, iterations, converged })
}

/// Nearest centroid of each row of `ids` (ties to the lower centroid), its squared distance, and the
/// weighted inertia.
pub(crate) fn assign(
    v: &Vectors,
    ids: &[u32],
    w: &[f64],
    centroids: &[f32],
    c: &Control,
) -> Result<(Vec<u32>, Vec<f32>, f64)> {
    let d = v.dim();
    let c_sq: Vec<f32> = centroids.chunks_exact(d).map(|r| r.iter().map(|x| x * x).sum()).collect();
    let mut labels = try_vec(ids.len(), 0u32)?;
    let mut d2 = try_vec(ids.len(), 0f32)?;
    let partial: Vec<f64> = labels
        .par_chunks_mut(BLOCK)
        .zip(d2.par_chunks_mut(BLOCK))
        .zip(ids.par_chunks(BLOCK))
        .zip(w.par_chunks(BLOCK))
        .map(|(((lab, dist), blk), wb)| -> Result<f64> {
            c.check()?;
            let mut x = Vec::new();
            v.gather(blk, &mut x);
            let m = blk.len();
            dist.fill(f32::INFINITY);
            let mut out = Vec::new();
            for (cb, cents) in centroids.chunks(BLOCK * d).enumerate() {
                let p = cents.len() / d;
                out.clear();
                out.resize(m * p, 0.0);
                dots(&x, cents, d, &mut out)?;
                for r in 0..m {
                    let xs = v.node_sq_norm(blk[r] as usize);
                    let row = &out[r * p..(r + 1) * p];
                    for (j, &dot) in row.iter().enumerate() {
                        let jj = cb * BLOCK + j;
                        let e = (xs + c_sq[jj] - 2.0 * dot).max(0.0);
                        if e < dist[r] {
                            dist[r] = e;
                            lab[r] = jj as u32;
                        }
                    }
                }
            }
            Ok(dist.iter().zip(wb).map(|(&e, &wt)| e as f64 * wt).sum())
        })
        .collect::<Result<Vec<f64>>>()?;
    Ok((labels, d2, partial.iter().sum()))
}

/// Dimensions per task when summing rows into centroids.
const DIM_SLICE: usize = 8;

/// Weighted sums of the rows of `ids` per label, in `f64`: (sums, k by d; weight per label). Each task
/// owns a slice of dimensions and walks the rows in order, so the sums do not depend on thread count.
fn sums(v: &Vectors, ids: &[u32], w: &[f64], labels: &[u32], k: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    let d = v.dim();
    let slices: Vec<Vec<f64>> = (0..d.div_ceil(DIM_SLICE))
        .into_par_iter()
        .map(|s| {
            let (lo, hi) = (s * DIM_SLICE, ((s + 1) * DIM_SLICE).min(d));
            let width = hi - lo;
            let mut acc = vec![0f64; k * width];
            let mut buf = Vec::new();
            for (i, &id) in ids.iter().enumerate() {
                let (part, scale) = v.node_part(id as usize, lo, hi, &mut buf);
                let l = labels[i] as usize;
                let wt = w[i];
                let dst = &mut acc[l * width..(l + 1) * width];
                for (a, &x) in dst.iter_mut().zip(part) {
                    *a += wt * (x * scale) as f64;
                }
            }
            acc
        })
        .collect();
    let mut out = try_vec(k * d, 0f64)?;
    for (s, acc) in slices.iter().enumerate() {
        let lo = s * DIM_SLICE;
        let width = ((s + 1) * DIM_SLICE).min(d) - lo;
        for l in 0..k {
            out[l * d + lo..l * d + lo + width].copy_from_slice(&acc[l * width..(l + 1) * width]);
        }
    }
    let mut wsum = try_vec(k, 0f64)?;
    for (i, &l) in labels.iter().enumerate() {
        wsum[l as usize] += w[i];
    }
    Ok((out, wsum))
}

/// New centroids from the current labels. An empty cluster (or, under cosine, one whose mean is near
/// zero) is re-seeded with the row farthest from its centroid, then the next farthest, and so on.
fn update(v: &Vectors, ids: &[u32], w: &[f64], labels: &[u32], d2: &[f32], k: usize, old: &[f32]) -> Result<Vec<f32>> {
    let d = v.dim();
    let (s, wsum) = sums(v, ids, w, labels, k)?;
    let cosine = v.metric() == crate::data::Metric::Cosine;
    let mut next = try_vec(k * d, 0f32)?;
    let mut empty = Vec::new();
    for j in 0..k {
        let dst = &mut next[j * d..(j + 1) * d];
        if wsum[j] <= 0.0 {
            empty.push(j);
            continue;
        }
        let mean: Vec<f64> = s[j * d..(j + 1) * d].iter().map(|x| x / wsum[j]).collect();
        if cosine {
            let nrm = mean.iter().map(|x| x * x).sum::<f64>().sqrt();
            if nrm <= 1e-12 {
                empty.push(j);
                continue;
            }
            for (o, m) in dst.iter_mut().zip(&mean) {
                *o = (m / nrm) as f32;
            }
        } else {
            for (o, m) in dst.iter_mut().zip(&mean) {
                *o = *m as f32;
            }
        }
    }
    if !empty.is_empty() {
        let mut order: Vec<usize> = (0..ids.len()).collect();
        order.sort_by(|&a, &b| d2[b].total_cmp(&d2[a]).then(a.cmp(&b)));
        let mut buf = Vec::new();
        for (slot, &j) in empty.iter().enumerate() {
            match order.get(slot) {
                Some(&i) => {
                    v.gather(&ids[i..i + 1], &mut buf);
                    next[j * d..(j + 1) * d].copy_from_slice(&buf);
                }
                None => next[j * d..(j + 1) * d].copy_from_slice(&old[j * d..(j + 1) * d]),
            }
        }
    }
    Ok(next)
}

/// Mean over dimensions of the weighted variance of the rows of `ids`.
fn mean_variance(v: &Vectors, ids: &[u32], w: &[f64]) -> Result<f64> {
    let d = v.dim();
    let zeros = vec![0u32; ids.len()];
    let (s, wsum) = sums(v, ids, w, &zeros, 1)?;
    let total = wsum[0];
    if total <= 0.0 {
        return Ok(0.0);
    }
    let sq: f64 = ids
        .par_chunks(BLOCK)
        .zip(w.par_chunks(BLOCK))
        .map(|(blk, wb)| {
            let mut buf = Vec::new();
            blk.iter()
                .zip(wb)
                .map(|(&id, &wt)| {
                    let (row, scale) = v.node_row(id as usize, &mut buf);
                    wt * row.iter().map(|&x| ((x * scale) as f64).powi(2)).sum::<f64>()
                })
                .sum::<f64>()
        })
        .collect::<Vec<f64>>()
        .iter()
        .sum();
    let mean_sq: f64 = s.iter().map(|m| (m / total).powi(2)).sum();
    Ok(((sq / total - mean_sq) / d as f64).max(0.0))
}

/// Picks an index into `w` with probability proportional to `w[i] * x[i]`, given the block sums of
/// that product. Returns `None` when the total is not positive.
fn draw(rng: &mut Rng, w: &[f64], x: &[f32], block_sums: &[f64]) -> Option<usize> {
    let total: f64 = block_sums.iter().sum();
    if total <= 0.0 || !total.is_finite() {
        return None;
    }
    let mut r = rng.f64() * total;
    let mut last_positive = None;
    for (b, &s) in block_sums.iter().enumerate() {
        if s > 0.0 {
            last_positive = Some(b);
        }
        if r < s {
            let lo = b * BLOCK;
            let hi = (lo + BLOCK).min(w.len());
            let mut last = None;
            for i in lo..hi {
                let p = w[i] * x[i] as f64;
                if p > 0.0 {
                    last = Some(i);
                    if r < p {
                        return Some(i);
                    }
                }
                r -= p;
            }
            return last;
        }
        r -= s;
    }
    // Rounding left r just above the total: take the last row with positive mass.
    let b = last_positive?;
    let lo = b * BLOCK;
    (lo..(lo + BLOCK).min(w.len())).rev().find(|&i| w[i] * x[i] as f64 > 0.0)
}

fn block_sums(w: &[f64], x: &[f32]) -> Vec<f64> {
    w.par_chunks(BLOCK)
        .zip(x.par_chunks(BLOCK))
        .map(|(wb, xb)| wb.iter().zip(xb).map(|(&a, &b)| a * b as f64).sum())
        .collect()
}

/// Squared distances from each row of `ids` to each of the rows `cand` (gathered), as an
/// `ids.len()` by `cand.len() / d` matrix.
fn dist_to(v: &Vectors, ids: &[u32], cand: &[f32], c: &Control) -> Result<Vec<f32>> {
    let d = v.dim();
    let p = cand.len() / d;
    let c_sq: Vec<f32> = cand.chunks_exact(d).map(|r| r.iter().map(|x| x * x).sum()).collect();
    let mut out = try_vec(ids.len() * p, 0f32)?;
    out.par_chunks_mut(BLOCK * p).zip(ids.par_chunks(BLOCK)).try_for_each(|(o, blk)| -> Result<()> {
        c.check()?;
        let mut x = Vec::new();
        v.gather(blk, &mut x);
        dots(&x, cand, d, o)?;
        for (r, row) in o.chunks_exact_mut(p).enumerate() {
            let xs = v.node_sq_norm(blk[r] as usize);
            for (e, cs) in row.iter_mut().zip(&c_sq) {
                *e = (xs + cs - 2.0 * *e).max(0.0);
            }
        }
        Ok(())
    })?;
    Ok(out)
}

/// Greedy k-means++ (Arthur and Vassilvitskii 2007; scikit-learn's greedy variant with `2 + ln k`
/// candidates per step).
fn seed_plus_plus(v: &Vectors, ids: &[u32], w: &[f64], k: usize, rng: &mut Rng, c: &Control) -> Result<Vec<f32>> {
    let d = v.dim();
    let n = ids.len();
    let trials = 2 + (k as f64).ln() as usize;
    let mut centroids = Vec::with_capacity(k * d);
    let mut chosen = vec![false; n];
    let ones = vec![1f32; n];
    let first = draw(rng, w, &ones, &block_sums(w, &ones)).unwrap_or(0);
    let mut buf = Vec::new();
    v.gather(&ids[first..first + 1], &mut buf);
    centroids.extend_from_slice(&buf);
    chosen[first] = true;
    let mut d2 = dist_to(v, ids, &buf, c)?;
    for _ in 1..k {
        let sums = block_sums(w, &d2);
        let mut cand: Vec<usize> = (0..trials).filter_map(|_| draw(rng, w, &d2, &sums)).collect();
        if cand.is_empty() {
            // Every remaining row coincides with a centroid: take the first row not chosen.
            cand.push(chosen.iter().position(|&x| !x).unwrap_or(0));
        }
        let cand_ids: Vec<u32> = cand.iter().map(|&i| ids[i]).collect();
        v.gather(&cand_ids, &mut buf);
        let dc = dist_to(v, ids, &buf, c)?;
        let t = cand.len();
        let pot: Vec<f64> = (0..t)
            .map(|j| {
                dc.par_chunks(BLOCK * t)
                    .zip(d2.par_chunks(BLOCK))
                    .zip(w.par_chunks(BLOCK))
                    .map(|((o, cur), wb)| {
                        o.chunks_exact(t)
                            .zip(cur)
                            .zip(wb)
                            .map(|((row, &cu), &wt)| wt * cu.min(row[j]) as f64)
                            .sum::<f64>()
                    })
                    .collect::<Vec<f64>>()
                    .iter()
                    .sum()
            })
            .collect();
        let mut best = 0;
        for j in 1..t {
            if pot[j] < pot[best] {
                best = j;
            }
        }
        chosen[cand[best]] = true;
        centroids.extend_from_slice(&buf[best * d..(best + 1) * d]);
        for (cu, row) in d2.iter_mut().zip(dc.chunks_exact(t)) {
            *cu = cu.min(row[best]);
        }
        c.check()?;
    }
    Ok(centroids)
}

/// k distinct rows drawn with probability proportional to weight.
fn seed_random(v: &Vectors, ids: &[u32], w: &[f64], k: usize, rng: &mut Rng) -> Result<Vec<f32>> {
    let n = ids.len();
    // Weighted sampling without replacement (Efraimidis and Spirakis): keys u^(1/w), keep the k largest.
    let mut keyed: Vec<(f64, usize)> = (0..n).map(|i| (rng.f64().max(f64::MIN_POSITIVE).ln() / w[i], i)).collect();
    keyed.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut pick: Vec<u32> = keyed.iter().take(k).map(|&(_, i)| ids[i]).collect();
    pick.sort_unstable();
    let mut out = Vec::new();
    v.gather(&pick, &mut out);
    Ok(out)
}
