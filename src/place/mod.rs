//! Placing new rows on a fitted map, and when to rebuild it (spec 2.13).
//!
//! Per new row, after the input guards and the model's reduction (an int8 model quantises new rows with
//! the scales it stored at fit time, ruling R14):
//!
//! 1. **Neighbours** among the fitted rows ([`search`]): the `probes + 1` cells nearest by centroid,
//!    searched exactly, or all fitted rows when the model has no cells. New rows are never neighbours of
//!    each other.
//! 2. **Same as a fitted row** (nearest distance at most the model's `dup_eps`, 0 by default): the row
//!    takes that row's coordinates, label and strength.
//! 3. **Weights**: the fit's bandwidth search on the row's `k` distances.
//! 4. **Start**: the weighted mean of the neighbours' coordinates.
//! 5. **Optimise**: a third of the fit's epochs at a quarter of its step size (`umap-learn`'s `transform`),
//!    pulled toward the neighbours and pushed from fitted rows drawn as negative samples; fitted rows do
//!    not move.
//! 6. **Cluster** by neighbour vote: membership weights summed per label; the largest sum wins (ties to
//!    the smaller cluster id, noise last). `Noise` when noise wins or when the nearest fitted neighbour is
//!    farther than the `far_quantile` of the winning cluster's fit-time nearest-neighbour distances.
//!    Strength is the winning share (0 for noise).
//! 7. **Category**: [`MapModel::category`].
//!
//! Random numbers for a row come from the stream for (seed, hash of the row's working bytes). With step 1
//! this makes a placement a pure function of (model, row, parameters, seed): placing batch A then batch B
//! gives the same bytes as placing them together, at any thread count.

mod model;
mod search;

pub use model::{MODEL_FORMAT_VERSION, MapModel, ModelParams, ModelParts, ModelSetup, NOISE_NODE};

use crate::control::{Control, Stage};
use crate::data::{EXCLUDED, Labels, NOISE, Vectors};
use crate::error::{Error, Result, invalid, try_vec};
use crate::guard::{InputReport, Reason, ReasonCounts};
use crate::layout::Layout;
use crate::layout::fuzzy::{self, FuzzyGraph};
use crate::layout::optimize::{self, Problem, Schedule};
use crate::reduce::{Reduction, quantise, reduce};
use crate::rng::mix;
use search::Fitted;

/// Placement parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct PlaceParams {
    /// Nearest cells searched for each new row besides the nearest one (models with cells only).
    pub probes: usize,
    /// A row whose nearest fitted neighbour is farther than this quantile (0 to 1) of the winning
    /// cluster's fit-time nearest-neighbour distances is noise. Default 1 (the largest such distance):
    /// in eval E3 (`docs/SCALE.md`, section 4) no lower quantile raised agreement with the full fit by
    /// more than 0.002 ARI, and quantiles at or below 0.9 lowered it and added noise.
    pub far_quantile: f32,
    /// Epochs; `None` means a third of the fit's (`umap-learn`'s rule for `transform`).
    pub epochs: Option<usize>,
}

impl Default for PlaceParams {
    fn default() -> Self {
        PlaceParams { probes: 8, far_quantile: 1.0, epochs: None }
    }
}

/// Counts and sums behind the drift measures of [`staleness`], for one or more batches. They add:
/// [`Drift::merge`] of two batches' drift equals the drift of the two placed together, exactly.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Drift {
    /// New rows given a place on the map (not excluded), duplicates included.
    pub placed: u64,
    /// New rows excluded by the input guards.
    pub excluded: u64,
    /// Placed rows labelled noise.
    pub noise: u64,
    /// Sum over placed rows of the distance to the nearest fitted row, in fixed point: units of 2^-32
    /// (integers add exactly in any order; distances are rounded down to the unit).
    pub nn_distance_sum: u128,
}

/// Fixed-point scale of [`Drift::nn_distance_sum`].
const FIXED: f64 = 4_294_967_296.0;

impl Drift {
    /// Adds `other` to `self`.
    pub fn merge(&mut self, other: &Drift) {
        self.placed += other.placed;
        self.excluded += other.excluded;
        self.noise += other.noise;
        self.nn_distance_sum = self.nn_distance_sum.saturating_add(other.nn_distance_sum);
    }

    /// Mean distance from a placed row to its nearest fitted row (0 when none was placed).
    pub fn mean_nn_distance(&self) -> f64 {
        if self.placed == 0 { 0.0 } else { self.nn_distance_sum as f64 / FIXED / self.placed as f64 }
    }

    fn add_row(&mut self, noise: bool, nn: f32) {
        self.placed += 1;
        self.noise += noise as u64;
        let fixed = if nn.is_finite() { (nn as f64 * FIXED).floor().min(u128::MAX as f64) as u128 } else { 0 };
        self.nn_distance_sum = self.nn_distance_sum.saturating_add(fixed);
    }
}

/// The result of [`place`], one entry per new row.
#[derive(Debug, Clone, PartialEq)]
pub struct Placement {
    /// Map coordinates; NaN (and `None` from [`Layout::get`]) for excluded rows.
    pub map: Layout,
    /// Labels with the model's cluster ids (not renumbered).
    pub labels: Labels,
    /// Membership strength: the winning share of the neighbour vote, the fitted row's strength for a row
    /// equal to a fitted row, 0 for noise and excluded rows.
    pub strength: Vec<f32>,
    /// What the input guards did to the new rows (after the model's reduction).
    pub report: InputReport,
    /// This batch's drift counts.
    pub drift: Drift,
}

/// Why a model no longer applies, whatever the drift.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HardReason {
    /// The embedding model changed.
    Embedder,
    /// The metric changed.
    Metric,
    /// The input dimension changed.
    Dimension,
    /// The reduction changed.
    Reduction,
}

/// Thresholds for [`staleness`]; a measure only recommends a rebuild when its threshold is set. Eval E5
/// (`docs/SCALE.md`, section 4) set the default of `max_placed_share` to 0.02; it gave no value for the
/// other two, which stay unset.
#[derive(Debug, Clone, PartialEq)]
pub struct StalenessThresholds {
    /// Largest acceptable share of placed rows among all rows on the map. Default 0.02: in eval E5 (162,651
    /// questions in post-time order, fit on the oldest half) a map with 2.0% of its rows placed still agreed
    /// with a full rebuild inside the seed floor (ARI 0.586 to 0.605, floor 0.579 to 0.642); at 3.9% it did
    /// not (0.541 to 0.571, floor 0.582 to 0.669), nor at any larger share measured.
    pub max_placed_share: Option<f64>,
    /// Largest acceptable noise share of placed rows minus the noise share at fit time. No default: in E5
    /// the gap stayed between -0.063 and -0.042 while agreement fell.
    pub max_noise_gap: Option<f64>,
    /// Largest acceptable ratio of the placed rows' mean nearest-fitted distance to the fit's. No default:
    /// in E5 the ratio stayed between 1.005 and 1.035 while agreement fell.
    pub max_distance_ratio: Option<f64>,
    /// The setup new rows come from now; a difference from the model's is a hard reason to rebuild.
    pub current: Option<ModelSetup>,
}

impl Default for StalenessThresholds {
    fn default() -> Self {
        StalenessThresholds { max_placed_share: Some(0.02), max_noise_gap: None, max_distance_ratio: None, current: None }
    }
}

/// The drift measures of a model and whether to rebuild it.
#[derive(Debug, Clone, PartialEq)]
pub struct Staleness {
    /// Placed rows divided by all rows on the map (fitted and placed).
    pub placed_share: f64,
    /// Noise share among placed rows minus the noise share at fit time (0 when none was placed).
    pub noise_gap: f64,
    /// Mean distance from placed rows to their nearest fitted row divided by the fit-time mean
    /// nearest-neighbour distance (0 when none was placed).
    pub distance_ratio: f64,
    /// Set when the setup changed.
    pub hard: Option<HardReason>,
    /// True on a hard reason or when a measure exceeds its threshold (when one is set).
    pub rebuild_recommended: bool,
}

/// The drift measures of `model` after the batches summed in `total` (spec 2.13, "When a map is stale").
///
/// ```
/// use rzn_cluster::{staleness, Drift, MapModel, StalenessThresholds};
/// # fn f(model: &MapModel, total: &Drift) {
/// let s = staleness(model, total, &StalenessThresholds { max_placed_share: Some(0.5), ..Default::default() });
/// if s.rebuild_recommended { /* rebuild */ }
/// # }
/// ```
pub fn staleness(model: &MapModel, total: &Drift, t: &StalenessThresholds) -> Staleness {
    let all = model.fit_rows().saturating_add(total.placed);
    let placed_share = if all == 0 { 0.0 } else { total.placed as f64 / all as f64 };
    let (noise_gap, distance_ratio) = if total.placed == 0 {
        (0.0, 0.0)
    } else {
        let gap = total.noise as f64 / total.placed as f64 - model.fit_noise_share();
        let fit = model.fit_mean_nn_distance();
        let mean = total.mean_nn_distance();
        let ratio = if fit > 0.0 {
            mean / fit
        } else if mean > 0.0 {
            f64::INFINITY
        } else {
            1.0
        };
        (gap, ratio)
    };
    let hard = t.current.as_ref().and_then(|cur| {
        let m = model.setup();
        if cur.embedder != m.embedder {
            Some(HardReason::Embedder)
        } else if cur.metric != m.metric {
            Some(HardReason::Metric)
        } else if cur.input_dim != m.input_dim {
            Some(HardReason::Dimension)
        } else if cur.reduction != m.reduction {
            Some(HardReason::Reduction)
        } else {
            None
        }
    });
    let over = |x: f64, limit: Option<f64>| limit.is_some_and(|l| x > l);
    let rebuild_recommended = hard.is_some()
        || over(placed_share, t.max_placed_share)
        || over(noise_gap, t.max_noise_gap)
        || over(distance_ratio, t.max_distance_ratio);
    Staleness { placed_share, noise_gap, distance_ratio, hard, rebuild_recommended }
}

/// Hash of a row's bytes: the key of its random stream.
fn row_key(row: &[f32]) -> u64 {
    let mut h: u64 = 0x5851_f42d_4c95_7f2d;
    for x in row {
        h = mix(h ^ x.to_bits() as u64);
    }
    h
}

/// The input report after the reduction: rows excluded by the original guards keep their reasons.
pub(crate) fn merged_report(raw: &InputReport, work: &InputReport) -> InputReport {
    let mut counts = ReasonCounts::default();
    let excluded: Vec<(u32, Reason)> = work
        .excluded
        .iter()
        .map(|&(r, reason)| {
            let reason = match raw.excluded.binary_search_by_key(&r, |e| e.0) {
                Ok(i) => raw.excluded[i].1,
                Err(_) => reason,
            };
            counts.add(reason);
            (r, reason)
        })
        .collect();
    for _ in &work.duplicate_of {
        counts.add(Reason::ExactDuplicate);
    }
    InputReport { excluded, counts, ..work.clone() }
}

/// Places the rows of `new` on the map of `model` (spec 2.13).
///
/// `fitted` are the fit's working vectors (after its reduction), the same rows the model was built from
/// (for an int8 model, the int8 copy with the model's scales: [`crate::quantise`] with
/// [`MapModel::int8_scales`] rebuilds it from the raw fitted rows); `new` are rows at the model's input
/// dimension, which go through the model's reduction here (int8: quantised with the stored scales). Rows the
/// guards exclude get NaN coordinates and `Label::Excluded`; bad rows never fail the call. Fails with
/// [`Error::ModelMismatch`] when the metric or a dimension differs from the model's or `fitted` is not
/// the model's fitted rows (or not its int8 copy), [`Error::InvalidParam`] for bad parameters and [`Error::Cancelled`].
///
/// ```
/// use rzn_cluster::*;
/// let data: Vec<f32> = (0..120).map(|i| ((i * 37) % 11) as f32 + (i / 60) as f32 * 50.0).collect();
/// let v = Vectors::new(&data, 2, Metric::Euclidean).unwrap();
/// let c = Control::default();
/// let g = knn_graph(&v, &KnnParams { k: 5, ..Default::default() }, &c).unwrap();
/// let lp = LayoutParams { epochs: Some(30), ..Default::default() };
/// let map = layout(&v, &g, &lp, &c).unwrap();
/// let clusters = hdbscan(&v, &HdbscanParams { min_cluster_size: Some(5), ..Default::default() }, &c).unwrap();
/// let mp = ModelParams { layout: lp, ..Default::default() };
/// let model = MapModel::new(&v, &g, &map, &clusters.labels, &clusters.strength, &mp, &c).unwrap();
/// let new = Vectors::new(&[1.5, 2.5, 52.0, 53.0], 2, Metric::Euclidean).unwrap();
/// let out = place(&model, &v, &new, &PlaceParams::default(), &c).unwrap();
/// assert!(out.map.get(1).is_some());
/// assert_eq!(out.drift.placed, 2);
/// ```
pub fn place(model: &MapModel, fitted: &Vectors, new: &Vectors, p: &PlaceParams, c: &Control) -> Result<Placement> {
    if !(0.0..=1.0).contains(&p.far_quantile) {
        return invalid("far_quantile", "must be between 0 and 1");
    }
    let mp = &model.p;
    let mismatch = |reason: String| Err(Error::ModelMismatch { reason });
    if new.metric() != mp.metric || fitted.metric() != mp.metric {
        return mismatch(format!("the model's metric is {:?}", mp.metric));
    }
    if new.dim() != mp.input_dim {
        return mismatch(format!("new rows have {} values, the model's input has {}", new.dim(), mp.input_dim));
    }
    if fitted.dim() != model.dim() || fitted.len() != mp.fitted_rows {
        return mismatch(format!(
            "fitted vectors are {} rows of {}, the model's are {} rows of {}",
            fitted.len(),
            fitted.dim(),
            mp.fitted_rows,
            model.dim()
        ));
    }
    let same_scales = match (model.int8_scales(), fitted.int8_scales()) {
        (Some(a), Some(b)) => a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
        (None, None) => true,
        _ => false,
    };
    if !same_scales {
        return mismatch("fitted vectors are not the model's int8 working copy (scales differ)".into());
    }
    let n_model = model.n_nodes();
    let mut kept_of_node = try_vec(n_model, 0u32)?;
    for (i, &row) in mp.node_rows.iter().enumerate() {
        match fitted.kept_index(row as usize) {
            Some(ki) if fitted.kept().get(ki) == Some(&row) => kept_of_node[i] = ki as u32,
            _ => return mismatch(format!("model node {i} is fitted row {row}, which is not a kept row")),
        }
    }

    // The model's reduction.
    let reduced = match mp.reduction {
        Reduction::Truncate(_) if !new.is_empty() => Some(reduce(new, &mp.reduction, c)?),
        Reduction::Int8 if !new.is_empty() => Some(quantise(new, &mp.int8_scales, c)?),
        _ => None,
    };
    let owned;
    let work: &Vectors = match &reduced {
        Some(r) => {
            owned = r.vectors()?;
            &owned
        }
        None => new,
    };
    let report = if reduced.is_some() { merged_report(new.report(), work.report()) } else { new.report().clone() };

    let nq = work.n_nodes();
    let map_dim = mp.map_dim;
    let _span = tracing::info_span!("place", n = new.len(), d = model.dim(), k = mp.k).entered();
    let start = std::time::Instant::now();
    // Per kept new row: coordinates, raw label, strength, nearest fitted distance.
    let mut coords = try_vec(nq * map_dim, 0f32)?;
    let mut label = try_vec(nq, NOISE)?;
    let mut strength = try_vec(nq, 0f32)?;
    let mut nearest = try_vec(nq, f32::INFINITY)?;
    let k = mp.k.min(n_model);
    if nq > 0 && k > 0 {
        let f = Fitted { model, v: fitted, kept_of_node: &kept_of_node };
        let (ids, dist) = search::neighbours(&f, work, k, p.probes, c)?;
        c.check()?;
        // Steps 2 to 4 and 6 per row; rows not equal to a fitted row go on to the optimiser.
        let mut moving: Vec<u32> = Vec::new();
        let mut offsets = vec![0usize];
        let (mut cols, mut weights) = (Vec::new(), Vec::new());
        let mut votes: Vec<(u32, f64)> = Vec::with_capacity(k);
        for i in 0..nq {
            let (ni, nd) = (&ids[i * k..(i + 1) * k], &dist[i * k..(i + 1) * k]);
            let len = ni.iter().position(|&x| x == u32::MAX).unwrap_or(k);
            let (ni, nd) = (&ni[..len], &nd[..len]);
            let Some(&first) = ni.first() else { continue };
            nearest[i] = nd[0];
            let out = &mut coords[i * map_dim..(i + 1) * map_dim];
            if nd[0] <= mp.dup_eps {
                let j = first as usize;
                out.copy_from_slice(&mp.coords[j * map_dim..(j + 1) * map_dim]);
                label[i] = if mp.labels[j] == NOISE_NODE { NOISE } else { mp.labels[j] };
                strength[i] = mp.strength[j];
                continue;
            }
            let bw = fuzzy::bandwidth(nd, k, mp.global_mean);
            votes.clear();
            let mut total = 0f64;
            out.fill(0.0);
            let mut acc = vec![0f64; map_dim];
            for (&j, &d) in ni.iter().zip(nd) {
                let w = fuzzy::membership(d, bw);
                if w == 0.0 {
                    continue;
                }
                total += w as f64;
                let j = j as usize;
                for (a, &x) in acc.iter_mut().zip(&mp.coords[j * map_dim..(j + 1) * map_dim]) {
                    *a += w as f64 * x as f64;
                }
                cols.push(j as u32);
                weights.push(w);
                match votes.iter_mut().find(|v| v.0 == mp.labels[j]) {
                    Some(v) => v.1 += w as f64,
                    None => votes.push((mp.labels[j], w as f64)),
                }
            }
            if total > 0.0 {
                for (o, a) in out.iter_mut().zip(&acc) {
                    *o = (a / total) as f32;
                }
            }
            moving.push(i as u32);
            offsets.push(cols.len());
            // Vote: largest sum, ties to the smaller id (noise is u32::MAX, so last).
            votes.sort_unstable_by_key(|v| v.0);
            let best = votes.iter().fold(None::<(u32, f64)>, |b, &v| match b {
                Some(b) if b.1 >= v.1 => Some(b),
                _ => Some(v),
            });
            if let Some((l, s)) = best {
                if l != NOISE_NODE && nd[0] <= model.far_threshold(l, p.far_quantile) {
                    label[i] = l;
                    strength[i] = (s / total) as f32;
                }
            }
        }
        // Step 5: optimise the moving rows against the fixed fitted map.
        let epochs = p.epochs.unwrap_or(mp.epochs / 3);
        if !moving.is_empty() && epochs > 0 {
            let mut head = try_vec(moving.len() * map_dim, 0f32)?;
            for (t, &i) in moving.iter().enumerate() {
                let i = i as usize;
                head[t * map_dim..(t + 1) * map_dim].copy_from_slice(&coords[i * map_dim..(i + 1) * map_dim]);
            }
            let mut buf = Vec::new();
            let keys: Vec<u64> = moving
                .iter()
                .map(|&i| {
                    let (row, _) = work.node_row(i as usize, &mut buf);
                    row_key(row)
                })
                .collect();
            let graph = FuzzyGraph { offsets, cols, weights };
            let schedule = Schedule {
                epochs,
                learning_rate: mp.learning_rate / 4.0,
                repulsion: mp.repulsion,
                negative_rate: mp.negative_samples,
                optimizer: mp.optimizer,
            };
            let problem = Problem {
                head: &mut head,
                tail: Some(&mp.coords),
                graph: &graph,
                max_weight: 1.0,
                keys: Some(&keys),
                dim: map_dim,
            };
            optimize::run(problem, model.curve(), &schedule, c.seed, Stage::Place, c)?;
            for (t, &i) in moving.iter().enumerate() {
                let i = i as usize;
                coords[i * map_dim..(i + 1) * map_dim].copy_from_slice(&head[t * map_dim..(t + 1) * map_dim]);
            }
        }
    } else if nq > 0 {
        // A degenerate model (no fitted rows): every kept row is noise at the origin.
        tracing::debug!("place on a model without fitted rows");
    }

    // One entry per input row.
    let rows = new.len();
    let mut out_coords = try_vec(rows * map_dim, f32::NAN)?;
    let mut of_row = try_vec(rows, EXCLUDED)?;
    let mut out_strength = try_vec(rows, 0f32)?;
    let mut drift = Drift::default();
    for r in 0..rows {
        let Some(i) = work.kept_index(r) else {
            drift.excluded += 1;
            continue;
        };
        out_coords[r * map_dim..(r + 1) * map_dim].copy_from_slice(&coords[i * map_dim..(i + 1) * map_dim]);
        of_row[r] = label[i];
        out_strength[r] = strength[i];
        drift.add_row(label[i] == NOISE, nearest[i]);
    }
    let labels = Labels::from_of_row(of_row, mp.n_clusters)?;
    tracing::info!(
        n = rows,
        placed = drift.placed,
        noise = drift.noise,
        elapsed_ms = start.elapsed().as_millis() as u64,
        "place"
    );
    Ok(Placement { map: Layout { dim: map_dim, coords: out_coords }, labels, strength: out_strength, report, drift })
}

#[cfg(test)]
mod tests;
