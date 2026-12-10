//! Representative rows per cluster: maximal marginal relevance (Carbonell and Goldstein 1998), plus
//! optional random members drawn with the seed.
//!
//! The first pick is the row nearest the centroid. Each next pick maximises
//! `similarity to the centroid - diversity * (highest similarity to a row already picked)`.
//! Under cosine, similarity is the cosine. Under Euclidean it is `-distance / r`, with `r` the mean
//! distance of the cluster's rows to its centroid, so the two terms have comparable scale.

use crate::control::{Control, Stage};
use crate::data::{Labels, Metric, Vectors};
use crate::error::{Error, Result, invalid, try_vec};
use crate::rng::Rng;
use crate::tree::{cluster_centroid, own_kept};
use rayon::prelude::*;

/// Parameters of [`representatives`].
#[derive(Debug, Clone, PartialEq)]
pub struct RepresentativeParams {
    /// Rows picked by relevance and diversity per cluster (fewer when the cluster has fewer rows).
    pub per_cluster: usize,
    /// Weight of the penalty for resembling a row already picked, in `0.0..=1.0`. 0 gives the rows
    /// nearest the centroid.
    pub diversity: f32,
    /// Further members drawn at random (distinct from the picks), listed after them.
    pub random: usize,
}

impl Default for RepresentativeParams {
    fn default() -> Self {
        RepresentativeParams { per_cluster: 5, diversity: 0.5, random: 0 }
    }
}

const PAR_MIN: usize = 2048;

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for l in 0..8 {
            acc[l] += x[l] * y[l];
        }
    }
    let tail: f32 = ra.iter().zip(rb).map(|(x, y)| x * y).sum();
    acc.iter().sum::<f32>() + tail
}

#[inline]
fn dist(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for l in 0..8 {
            let t = x[l] - y[l];
            acc[l] += t * t;
        }
    }
    let tail: f32 = ra.iter().zip(rb).map(|(x, y)| (x - y) * (x - y)).sum();
    (acc.iter().sum::<f32>() + tail).sqrt()
}

/// `out[i]` = cosine (dot of the normalised row with the unit `target`) or Euclidean distance of candidate
/// `ks[i]` to `target`.
fn against(v: &Vectors, ks: &[u32], target: &[f32], out: &mut [f32]) {
    let one = |k: &u32, buf: &mut Vec<f32>| {
        let (row, scale) = v.node_row(*k as usize, buf);
        match v.metric() {
            Metric::Cosine => dot(row, target) * scale,
            Metric::Euclidean => dist(row, target),
        }
    };
    if ks.len() >= PAR_MIN {
        out.par_chunks_mut(1024).zip(ks.par_chunks(1024)).for_each(|(o, k)| {
            let mut buf = Vec::new();
            for (o, k) in o.iter_mut().zip(k) {
                *o = one(k, &mut buf);
            }
        });
    } else {
        let mut buf = Vec::new();
        for (o, k) in out.iter_mut().zip(ks) {
            *o = one(k, &mut buf);
        }
    }
}

/// Row `k` (a kept row), as it is compared: normalised under cosine.
fn target_of(v: &Vectors, k: u32) -> Vec<f32> {
    let mut buf = Vec::new();
    let (row, scale) = v.node_row(k as usize, &mut buf);
    row.iter().map(|x| x * scale).collect()
}

fn pick_cluster(v: &Vectors, members: &[u32], c: u32, p: &RepresentativeParams, ctl: &Control) -> Result<Vec<u32>> {
    // Candidates: the kept rows themselves, never excluded rows or collapsed duplicates.
    let ks: Vec<u32> = members.iter().filter_map(|&r| own_kept(v, r)).map(|k| k as u32).collect();
    let n = ks.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut centroid = try_vec(v.dim(), 0f32)?;
    cluster_centroid(v, members, &mut centroid)?;
    let mut rel = try_vec(n, 0f32)?;
    against(v, &ks, &centroid, &mut rel);
    let mut scale_r = 1f32;
    if v.metric() == Metric::Euclidean {
        let mean = (rel.iter().map(|&x| f64::from(x)).sum::<f64>() / n as f64).max(f64::MIN_POSITIVE);
        scale_r = mean as f32;
        rel.iter_mut().for_each(|x| *x = -*x / scale_r);
    }
    let want = p.per_cluster.min(n);
    let mut taken = try_vec(n, false)?;
    let mut max_sim = try_vec(n, f32::NEG_INFINITY)?;
    let mut sim = try_vec(n, 0f32)?;
    let mut picks: Vec<u32> = Vec::with_capacity(want.saturating_add(p.random.min(n)));
    for round in 0..want {
        ctl.check()?;
        let mut best = usize::MAX;
        let mut best_score = f32::NEG_INFINITY;
        for i in 0..n {
            if taken[i] {
                continue;
            }
            let score = if round == 0 { rel[i] } else { rel[i] - p.diversity * max_sim[i] };
            if best == usize::MAX || score > best_score {
                best = i;
                best_score = score;
            }
        }
        taken[best] = true;
        picks.push(best as u32);
        if round + 1 < want {
            let t = target_of(v, ks[best]);
            against(v, &ks, &t, &mut sim);
            for (m, &s) in max_sim.iter_mut().zip(&sim) {
                let s = if v.metric() == Metric::Euclidean { -s / scale_r } else { s };
                if s > *m {
                    *m = s;
                }
            }
        }
    }
    let mut out: Vec<u32> = picks.iter().map(|&i| v.kept()[ks[i as usize] as usize]).collect();
    let extra = p.random.min(n - want);
    if extra > 0 {
        let mut rest: Vec<u32> = (0..n as u32).filter(|&i| !taken[i as usize]).collect();
        let mut rng = Rng::stream(ctl.seed, Stage::Describe.id(), u64::from(c));
        for i in 0..extra {
            let j = i + rng.below((rest.len() - i) as u64) as usize;
            rest.swap(i, j);
            out.push(v.kept()[ks[rest[i] as usize] as usize]);
        }
    }
    Ok(out)
}

/// Representative rows of every cluster: `per_cluster` rows by maximal marginal relevance, then up to
/// `random` further members drawn with `c.seed`. Returns row ids, one list per cluster in label order.
///
/// Picks are distinct rows of their cluster. Excluded rows are never chosen, and neither is a collapsed
/// duplicate; the kept row that stands for a group may be. Noise is not a cluster.
///
/// ```
/// use rzn_cluster::{representatives, Control, Label, Labels, Metric, RepresentativeParams, Vectors};
/// let data = [1.0, 0.0, 0.9, 0.1, 0.0, 1.0];
/// let v = Vectors::new(&data, 2, Metric::Cosine).unwrap();
/// let l = Labels::from_labels(&[Label::Cluster(0), Label::Cluster(0), Label::Cluster(0)]).unwrap();
/// let p = RepresentativeParams { per_cluster: 2, ..Default::default() };
/// let r = representatives(&v, &l, &p, &Control::default()).unwrap();
/// assert_eq!(r[0].len(), 2);
/// ```
pub fn representatives(v: &Vectors, labels: &Labels, p: &RepresentativeParams, c: &Control) -> Result<Vec<Vec<u32>>> {
    if labels.len() != v.len() {
        return Err(Error::LengthMismatch { expected: v.len(), got: labels.len() });
    }
    if !(p.diversity.is_finite() && (0.0..=1.0).contains(&p.diversity)) {
        return invalid("diversity", "must be between 0 and 1");
    }
    let m = labels.n_clusters();
    let _span = tracing::info_span!("representatives", n = v.len(), d = v.dim(), k = m).entered();
    let start = std::time::Instant::now();
    c.check()?;
    let tracker = c.tracker(Stage::Describe, m as u64);
    let out = (0..m as u32)
        .into_par_iter()
        .map(|cl| {
            let r = pick_cluster(v, labels.members(cl), cl, p, c)?;
            tracker.step(1)?;
            Ok(r)
        })
        .collect::<Result<Vec<_>>>()?;
    tracker.finish();
    tracing::debug!(elapsed_ms = start.elapsed().as_millis() as u64, "representatives done");
    Ok(out)
}
