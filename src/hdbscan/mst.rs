//! Core distances and the exact spanning tree of mutual-reachability distance (Prim over all pairs).
//!
//! Mutual reachability of nodes a and b is `max(core(a), core(b), dist(a, b))`. The core distance of a
//! node is the smallest distance r at which the weights of the nodes within r, its own weight included,
//! reach `min_samples`: the `min_samples`-th nearest neighbour counted with the point itself, as in
//! `sklearn.cluster.HDBSCAN`, where a node of weight w stands for w rows at distance 0 (under
//! [`CoreWeights::All`]; the other rules count fewer of a node's own copies).

use super::CoreWeights;
use super::tree::Edge;
use crate::control::Tracker;
use crate::data::Metric;
use crate::error::{Error, Result, try_vec};
use crate::linalg::push_top;
use rayon::prelude::*;

/// Rows per parallel task for core distances, and per progress report in Prim.
const ROWS: usize = 256;
const PRIM_REPORT: usize = 1024;
/// Prim scans the remaining nodes in parallel above this many, in chunks of `PRIM_CHUNK`.
const PRIM_PARALLEL: usize = 8192;
const PRIM_CHUNK: usize = 4096;

/// A distance between two gathered rows, computed in two steps: a cheaper monotone `raw` value (squared
/// distance under Euclidean), then `finish` to the distance. The core-distance search ranks raw values.
trait Dist: Sync {
    fn raw(a: &[f32], b: &[f32]) -> f32;
    fn finish(raw: f32) -> f32;
}

/// Euclidean distance.
struct Euclid;
impl Dist for Euclid {
    #[inline]
    fn raw(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>()
    }
    #[inline]
    fn finish(raw: f32) -> f32 {
        raw.sqrt()
    }
}

/// 1 - cosine of unit rows.
struct Cos;
impl Dist for Cos {
    #[inline]
    fn raw(a: &[f32], b: &[f32]) -> f32 {
        (1.0 - a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>()).max(0.0)
    }
    #[inline]
    fn finish(raw: f32) -> f32 {
        raw
    }
}

/// The core distance of a node of weight `self_weight` from its neighbours sorted by distance: the first
/// distance at which the cumulative weight reaches `min_samples` (0 when the node's own weight does).
/// `None` when the listed neighbours do not carry enough weight.
pub(crate) fn core_of(
    self_weight: u32,
    neighbors: impl IntoIterator<Item = (f32, u32)>,
    min_samples: usize,
) -> Option<f32> {
    let mut have = self_weight as u64;
    if have >= min_samples as u64 {
        return Some(0.0);
    }
    for (d, w) in neighbors {
        have += w as u64;
        if have >= min_samples as u64 {
            return Some(d);
        }
    }
    None
}

/// Core distance of every node of `x` (n rows of `dim`, as gathered), by a plain loop over all pairs.
/// The caller has checked that the weights sum to at least `min_samples`.
/// `rule` says how the weights count (see [`CoreWeights`]).
pub(crate) fn core_distances(
    x: &[f32],
    dim: usize,
    metric: Metric,
    weights: &[u32],
    rule: CoreWeights,
    min_samples: usize,
    tracker: &Tracker,
) -> Result<Vec<f32>> {
    match metric {
        Metric::Euclidean => core_with::<Euclid>(x, dim, weights, rule, min_samples, tracker),
        Metric::Cosine => core_with::<Cos>(x, dim, weights, rule, min_samples, tracker),
    }
}

fn core_with<D: Dist>(
    x: &[f32],
    dim: usize,
    weights: &[u32],
    rule: CoreWeights,
    min_samples: usize,
    tracker: &Tracker,
) -> Result<Vec<f32>> {
    let n = weights.len();
    let mut core = try_vec(n, 0f32)?;
    core.par_chunks_mut(ROWS).enumerate().try_for_each(|(chunk, out)| -> Result<()> {
        let mut ids = Vec::new();
        let mut ds = Vec::new();
        for (r, slot) in out.iter_mut().enumerate() {
            let i = chunk * ROWS + r;
            let wi = rule.own(weights[i]) as usize;
            if wi >= min_samples {
                *slot = 0.0;
                continue;
            }
            // At most `min_samples - wi` neighbours are needed, since every weight is at least 1.
            let k = (min_samples - wi).min(n - 1);
            ids.clear();
            ids.resize(k, u32::MAX);
            ds.clear();
            ds.resize(k, f32::INFINITY);
            let xi = &x[i * dim..(i + 1) * dim];
            for (j, xj) in x.chunks_exact(dim).enumerate() {
                if j != i {
                    push_top(&mut ids, &mut ds, j as u32, D::raw(xi, xj));
                }
            }
            // Ranking by raw value keeps the multiset of the k smallest distances, so the result is the same.
            let list = ds.iter().zip(&ids).map(|(&d, &j)| (D::finish(d), rule.neighbor(weights[j as usize])));
            // Every other node is listed when k = n - 1, and their weights reach min_samples (checked by
            // the caller under the same rule).
            *slot = core_of(rule.own(weights[i]), list, min_samples)
                .ok_or(Error::TooFewPoints { need: min_samples, got: n })?;
        }
        tracker.step(out.len() as u64)
    })?;
    Ok(core)
}

/// The minimum spanning tree of mutual-reachability distance over all pairs of nodes of `x`, by Prim's
/// algorithm from node 0. Ties go to the node with the smaller id, so the tree does not depend on the
/// thread count. Returns n - 1 edges `(from, to, weight)` in the order they were added.
pub(crate) fn prim(x: &[f32], dim: usize, metric: Metric, core: &[f32], tracker: &Tracker) -> Result<Vec<Edge>> {
    match metric {
        Metric::Euclidean => prim_with::<Euclid>(x, dim, core, tracker),
        Metric::Cosine => prim_with::<Cos>(x, dim, core, tracker),
    }
}

/// The nodes not yet in the tree, compacted: id, coordinates, core distance, best mutual-reachability
/// distance to the tree so far and the tree node it comes from. Removal swaps the last node in.
struct Remaining {
    dim: usize,
    ids: Vec<u32>,
    x: Vec<f32>,
    core: Vec<f32>,
    best: Vec<f32>,
    from: Vec<u32>,
}

/// One chunk of [`Remaining`], borrowed for a scan.
struct Chunk<'a> {
    ids: &'a [u32],
    x: &'a [f32],
    core: &'a [f32],
    best: &'a mut [f32],
    from: &'a mut [u32],
    offset: usize,
}

impl Chunk<'_> {
    /// Updates each node's best distance from the node just added (`u`, at `xu` with core `cu`) and returns
    /// the nearest as (best, id, position). Branch-free over contiguous arrays.
    #[inline]
    fn scan<D: Dist>(self, u: u32, xu: &[f32], cu: f32, dim: usize) -> (f32, u32, usize) {
        let mut min = (f32::INFINITY, u32::MAX, usize::MAX);
        let rows = self.x.chunks_exact(dim);
        for (p, ((((&v, xv), &cv), b), f)) in
            self.ids.iter().zip(rows).zip(self.core).zip(self.best.iter_mut()).zip(self.from.iter_mut()).enumerate()
        {
            let d = D::finish(D::raw(xu, xv)).max(cu).max(cv);
            let better = d < *b;
            *b = if better { d } else { *b };
            *f = if better { u } else { *f };
            if (*b, v) < (min.0, min.1) {
                min = (*b, v, self.offset + p);
            }
        }
        min
    }
}

impl Remaining {
    fn chunks(&mut self, size: usize) -> impl IndexedParallelIterator<Item = Chunk<'_>> {
        let dim = self.dim;
        self.ids
            .par_chunks(size)
            .zip(self.x.par_chunks(size * dim))
            .zip(self.core.par_chunks(size))
            .zip(self.best.par_chunks_mut(size))
            .zip(self.from.par_chunks_mut(size))
            .enumerate()
            .map(move |(c, ((((ids, x), core), best), from))| Chunk { ids, x, core, best, from, offset: c * size })
    }

    fn all(&mut self) -> Chunk<'_> {
        Chunk { ids: &self.ids, x: &self.x, core: &self.core, best: &mut self.best, from: &mut self.from, offset: 0 }
    }

    fn swap_remove(&mut self, pos: usize) {
        let d = self.dim;
        let last = self.ids.len() - 1;
        self.x.copy_within(last * d..(last + 1) * d, pos * d);
        self.x.truncate(last * d);
        self.ids.swap_remove(pos);
        self.core.swap_remove(pos);
        self.best.swap_remove(pos);
        self.from.swap_remove(pos);
    }
}

fn prim_with<D: Dist>(x: &[f32], dim: usize, core: &[f32], tracker: &Tracker) -> Result<Vec<Edge>> {
    let n = core.len();
    if n < 2 || x.len() != n * dim {
        tracker.step(1)?;
        return Ok(Vec::new());
    }
    let mut edges = Vec::new();
    edges.try_reserve_exact(n.saturating_sub(1)).map_err(|_| Error::Alloc { bytes: n * 12 })?;
    let m = n.saturating_sub(1);
    let mut rest = Remaining {
        dim,
        ids: try_vec(m, 0u32)?,
        x: try_vec(m * dim, 0f32)?,
        core: try_vec(m, 0f32)?,
        best: try_vec(m, f32::INFINITY)?,
        from: try_vec(m, u32::MAX)?,
    };
    for (k, id) in rest.ids.iter_mut().enumerate() {
        *id = k as u32 + 1;
    }
    rest.x.copy_from_slice(&x[dim..]);
    rest.core.copy_from_slice(&core[1..]);
    let mut xu = try_vec(dim, 0f32)?;
    xu.copy_from_slice(&x[..dim]);
    let (mut u, mut cu) = (0u32, core[0]);
    let mut since = 0usize;
    while !rest.ids.is_empty() {
        let (b, v, pos) = if rest.ids.len() > PRIM_PARALLEL {
            rest.chunks(PRIM_CHUNK)
                .map(|ch| ch.scan::<D>(u, &xu, cu, dim))
                .reduce(|| (f32::INFINITY, u32::MAX, usize::MAX), |a, b| if (b.0, b.1) < (a.0, a.1) { b } else { a })
        } else {
            rest.all().scan::<D>(u, &xu, cu, dim)
        };
        if pos >= rest.ids.len() {
            // Only possible if every remaining distance is NaN, which the input guards rule out.
            return Err(Error::InvalidParam { name: "points", reason: "distances are not comparable".into() });
        }
        edges.push(Edge { a: rest.from[pos], b: v, w: b });
        xu.copy_from_slice(&rest.x[pos * dim..(pos + 1) * dim]);
        cu = rest.core[pos];
        u = v;
        rest.swap_remove(pos);
        since += 1;
        if since == PRIM_REPORT {
            tracker.step(since as u64)?;
            since = 0;
        }
    }
    tracker.step(since as u64 + 1)?;
    Ok(edges)
}

/// Sum of the finite edge weights.
pub(crate) fn total_weight(edges: &[Edge]) -> f64 {
    edges.iter().filter(|e| e.w.is_finite()).map(|e| e.w as f64).sum()
}
