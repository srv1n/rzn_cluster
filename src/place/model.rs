//! The fitted map as plain arrays: what [`crate::place`] needs, stored by the engine in its own format.

use crate::control::Control;
use crate::data::{Label, Labels, Metric, Vectors};
use crate::error::{Error, Result, invalid, try_vec};
use crate::knn::{self, KnnGraph};
use crate::layout::{Layout, LayoutParams, Optimizer, curve, fuzzy};
use crate::reduce::Reduction;

/// Graph nodes above this count get cells at model build time when the graph has none (an exact or
/// caller-supplied graph); at or below it, `place` searches all fitted rows exactly. The same value as
/// [`crate::KnnParams::exact_below`]'s default.
const EXACT_BELOW: usize = 30_000;

/// Label of a noise node in [`ModelParts::labels`].
pub const NOISE_NODE: u32 = u32::MAX;

/// The format of [`ModelParts`] this crate writes. Version 1 is the format before the int8 working copy
/// (no [`ModelParts::int8_scales`]); [`MapModel::from_parts`] still reads it. Version 2 adds the int8
/// scales.
pub const MODEL_FORMAT_VERSION: u32 = 2;

/// What new rows must come from for a model to apply: the embedding model, metric, input dimension and
/// reduction. A difference is a hard reason to rebuild (see [`crate::staleness`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelSetup {
    /// The caller's name for the embedding model (for example `"google/embeddinggemma-2"`); the crate only
    /// compares it.
    pub embedder: String,
    /// The metric.
    pub metric: Metric,
    /// Values per row of the input, before reduction.
    pub input_dim: usize,
    /// How the input was reduced to the working vectors.
    pub reduction: Reduction,
}

/// What [`MapModel::new`] needs besides the fitted results.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelParams {
    /// The parameters the map was laid out with (curve, epochs and step sizes of placement follow them).
    pub layout: LayoutParams,
    /// How the fitted working vectors were made from the input.
    pub reduction: Reduction,
    /// Values per input row before reduction; `None` means the fitted vectors' dimension (no reduction).
    pub input_dim: Option<usize>,
    /// The caller's name for the embedding model, compared by [`crate::staleness`].
    pub embedder: String,
    /// The `dup_eps` the kNN graph was built with: a new row within it of a fitted row takes that row's
    /// place, as a near duplicate collapsed in the fit does. 0 means exact equality only.
    pub dup_eps: f32,
    /// The topic tree as parent arrays: `tree[0][c]` is the level-1 parent of cluster `c`, `tree[l][p]` the
    /// level-`l + 1` parent of level-`l` node `p`. Empty for no tree.
    pub tree: Vec<Vec<u32>>,
}

impl Default for ModelParams {
    fn default() -> Self {
        ModelParams {
            layout: LayoutParams::default(),
            reduction: Reduction::None,
            input_dim: None,
            embedder: String::new(),
            dup_eps: 0.0,
            tree: Vec::new(),
        }
    }
}

/// Every array of a [`MapModel`], for storage. Node `i` is one distinct fitted row (a node of the fit's
/// kNN graph); per-node arrays are indexed by it.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelParts {
    /// Format version: [`MODEL_FORMAT_VERSION`] when written by this crate; 1 for a model stored before
    /// the int8 working copy existed (its `int8_scales` is empty).
    pub version: u32,
    /// See [`ModelSetup`].
    pub embedder: String,
    /// The metric.
    pub metric: Metric,
    /// Values per input row before reduction.
    pub input_dim: usize,
    /// The reduction; the working dimension is `m` for `Truncate(m)`, else `input_dim`.
    pub reduction: Reduction,
    /// For [`Reduction::Int8`]: the per-dimension scales fixed at fit time (ruling R14), one per input
    /// dimension; new rows are quantised with them ([`crate::quantise`]). Empty for other reductions.
    pub int8_scales: Vec<f32>,
    /// Rows of the fitted vectors (including excluded and collapsed rows).
    pub fitted_rows: usize,
    /// The fitted row of each node.
    pub node_rows: Vec<u32>,
    /// Rows each node stands for (1 plus its collapsed duplicates).
    pub node_weights: Vec<u32>,
    /// Cell of each node, or empty when `place` searches all nodes exactly.
    pub cell_of: Vec<u32>,
    /// Cell centroids, row-major at the working dimension (unit rows under cosine); empty without cells.
    pub centroids: Vec<f32>,
    /// Map dimensions.
    pub map_dim: usize,
    /// Map coordinates of each node, row-major.
    pub coords: Vec<f32>,
    /// Cluster of each node, or [`NOISE_NODE`].
    pub labels: Vec<u32>,
    /// Number of clusters (ids are below it).
    pub n_clusters: usize,
    /// Membership strength of each node.
    pub strength: Vec<f32>,
    /// Distance from each node to its nearest other node at fit time (infinite when it had none).
    pub nn_distance: Vec<f32>,
    /// The topic tree as parent arrays (see [`ModelParams::tree`]).
    pub tree: Vec<Vec<u32>>,
    /// Neighbours per row.
    pub k: usize,
    /// Mean neighbour distance of the fit's graph, each list counting the row itself at 0: the floor of a
    /// bandwidth whose distances are all 0.
    pub global_mean: f64,
    /// See [`ModelParams::dup_eps`].
    pub dup_eps: f32,
    /// Curve parameter `a` of the map.
    pub curve_a: f32,
    /// Curve parameter `b` of the map.
    pub curve_b: f32,
    /// Epochs of the fit's layout; placement runs a third of them.
    pub epochs: usize,
    /// The fit's initial step size; placement starts at a quarter of it.
    pub learning_rate: f32,
    /// The fit's repulsion.
    pub repulsion: f32,
    /// The fit's negative samples per sampled edge.
    pub negative_samples: usize,
    /// The fit's optimiser.
    pub optimizer: Optimizer,
}

/// A fitted map, ready to place new rows: the reduction, the cells, the map coordinates, the curve,
/// labels, strengths, the tree and the fit statistics drift is measured against. Plain arrays:
/// [`MapModel::into_parts`] and [`MapModel::from_parts`] round-trip it exactly.
#[derive(Debug, Clone, PartialEq)]
pub struct MapModel {
    pub(crate) p: ModelParts,
    /// Members of cell `c` are `cell_members[cell_offsets[c]..cell_offsets[c + 1]]`, ascending node ids.
    pub(crate) cell_offsets: Vec<usize>,
    pub(crate) cell_members: Vec<u32>,
    /// Finite nearest-neighbour distances of the nodes of cluster `c`, ascending, at
    /// `cluster_nn[cluster_offsets[c]..cluster_offsets[c + 1]]`.
    cluster_offsets: Vec<usize>,
    cluster_nn: Vec<f32>,
    fit_rows: u64,
    fit_noise_rows: u64,
    fit_nn_mean: f64,
}

impl MapModel {
    /// Builds the model of a fit: `fitted` are the working vectors the graph `g` was built from, `map` the
    /// layout of `g` (one row per fitted row), `labels` and `strength` one per fitted row (for example a
    /// [`crate::Clustering`]'s). When `g` was not partitioned and has more than 30,000 nodes, cells are
    /// built here (k-means as the partitioned graph does, seeded by `c`) so `place` need not search every
    /// fitted row.
    pub fn new(
        fitted: &Vectors,
        g: &KnnGraph,
        map: &Layout,
        labels: &Labels,
        strength: &[f32],
        p: &ModelParams,
        c: &Control,
    ) -> Result<MapModel> {
        let rows = fitted.len();
        let n = g.len();
        let mismatch = |reason: String| Err(Error::ModelMismatch { reason });
        if labels.len() != rows {
            return Err(Error::LengthMismatch { expected: rows, got: labels.len() });
        }
        if strength.len() != rows {
            return Err(Error::LengthMismatch { expected: rows, got: strength.len() });
        }
        if map.len() != rows || map.dim == 0 {
            return mismatch(format!("the map has {} rows of {} values for {rows} fitted rows", map.len(), map.dim));
        }
        let input_dim = match (p.reduction, p.input_dim) {
            (Reduction::None, None) => fitted.dim(),
            (Reduction::None, Some(d)) if d == fitted.dim() => d,
            (Reduction::Truncate(m), Some(d)) if m == fitted.dim() && d >= m => d,
            (Reduction::Int8, None) => fitted.dim(),
            (Reduction::Int8, Some(d)) if d == fitted.dim() => d,
            _ => {
                return invalid(
                    "input_dim",
                    format!(
                        "{:?} with input_dim {:?} does not give the fitted dimension {}",
                        p.reduction,
                        p.input_dim,
                        fitted.dim()
                    ),
                );
            }
        };
        if !(p.dup_eps >= 0.0 && p.dup_eps.is_finite()) {
            return invalid("dup_eps", "must be finite and at least 0");
        }
        let int8_scales = match (p.reduction, fitted.int8_scales()) {
            (Reduction::Int8, Some(s)) => s.to_vec(),
            (Reduction::Int8, None) => return mismatch("Int8 needs the fitted int8 working copy".into()),
            (_, None) => Vec::new(),
            (r, Some(_)) => return mismatch(format!("{r:?} with fitted vectors that are an int8 working copy")),
        };
        let mut node_rows = try_vec(n, 0u32)?;
        let mut kept_of_node = try_vec(n, 0u32)?;
        for i in 0..n {
            let row = g.row(i).unwrap_or(u32::MAX);
            match fitted.kept_index(row as usize) {
                Some(ki) if fitted.kept().get(ki) == Some(&row) => {
                    node_rows[i] = row;
                    kept_of_node[i] = ki as u32;
                }
                _ => return mismatch(format!("graph node {i} stands for row {row}, which is not a kept fitted row")),
            }
        }
        let map_dim = map.dim;
        let mut coords = try_vec(n * map_dim, 0f32)?;
        let mut node_labels = try_vec(n, NOISE_NODE)?;
        let mut node_strength = try_vec(n, 0f32)?;
        let mut nn_distance = try_vec(n, f32::INFINITY)?;
        let mut node_weights = try_vec(n, 1u32)?;
        for i in 0..n {
            let r = node_rows[i] as usize;
            let Some(xy) = map.get(r) else { return mismatch(format!("fitted row {r} has no map coordinates")) };
            coords[i * map_dim..(i + 1) * map_dim].copy_from_slice(xy);
            node_labels[i] = match labels.get(r) {
                Label::Cluster(cl) => cl,
                Label::Noise => NOISE_NODE,
                Label::Excluded => return mismatch(format!("fitted row {r} is a graph node but labelled excluded")),
            };
            node_strength[i] = strength[r];
            if let Some(&d) = g.distances(i).first() {
                nn_distance[i] = d;
            }
            node_weights[i] = g.weight(i).unwrap_or(1);
        }
        let (cell_of, centroids) = match (g.cells(), g.cell_centroids()) {
            (Some(cells), Some(cent)) => (cells.to_vec(), cent.to_vec()),
            _ if n > EXACT_BELOW => {
                let (kept_cell, cent) = knn::partition(fitted, (n as f64).sqrt().round() as usize, c)?;
                (kept_of_node.iter().map(|&ki| kept_cell[ki as usize]).collect(), cent)
            }
            _ => (Vec::new(), Vec::new()),
        };
        let curve = curve::fit(p.layout.min_dist, p.layout.spread);
        let parts = ModelParts {
            version: MODEL_FORMAT_VERSION,
            embedder: p.embedder.clone(),
            metric: fitted.metric(),
            input_dim,
            reduction: p.reduction,
            int8_scales,
            fitted_rows: rows,
            node_rows,
            node_weights,
            cell_of,
            centroids,
            map_dim,
            coords,
            labels: node_labels,
            n_clusters: labels.n_clusters(),
            strength: node_strength,
            nn_distance,
            tree: p.tree.clone(),
            k: g.k(),
            global_mean: fuzzy::global_mean(g),
            dup_eps: p.dup_eps,
            curve_a: curve.a,
            curve_b: curve.b,
            epochs: p.layout.epochs_for(n),
            learning_rate: p.layout.learning_rate,
            repulsion: p.layout.repulsion,
            negative_samples: p.layout.negative_samples,
            optimizer: p.layout.optimizer,
        };
        MapModel::from_parts(parts)
    }

    /// The model's arrays, for storage.
    pub fn into_parts(self) -> ModelParts {
        self.p
    }

    /// A model from stored arrays. Checks every length and range; fails with [`Error::InvalidParam`]
    /// naming the first field that is inconsistent. Reads format versions 1 and 2
    /// ([`MODEL_FORMAT_VERSION`]).
    pub fn from_parts(p: ModelParts) -> Result<MapModel> {
        let n = p.node_rows.len();
        if !(1..=MODEL_FORMAT_VERSION).contains(&p.version) {
            return invalid("version", format!("{} is not a known format (1 to {MODEL_FORMAT_VERSION})", p.version));
        }
        let dim = match p.reduction {
            Reduction::None | Reduction::Int8 => p.input_dim,
            Reduction::Truncate(m) => m,
        };
        if dim == 0 || dim > p.input_dim {
            return invalid("reduction", format!("{:?} does not fit input_dim {}", p.reduction, p.input_dim));
        }
        let len = |name: &'static str, got: usize, want: usize| -> Result<()> {
            if got == want { Ok(()) } else { invalid(name, format!("has {got} values, expected {want}")) }
        };
        if p.reduction == Reduction::Int8 {
            if p.version < 2 {
                return invalid("reduction", format!("Int8 needs format version 2, not {}", p.version));
            }
            len("int8_scales", p.int8_scales.len(), dim)?;
            if p.int8_scales.iter().any(|s| !(s.is_finite() && *s >= 0.0)) {
                return invalid("int8_scales", "must be finite and at least 0");
            }
        } else {
            len("int8_scales", p.int8_scales.len(), 0)?;
        }
        len("node_weights", p.node_weights.len(), n)?;
        len("labels", p.labels.len(), n)?;
        len("strength", p.strength.len(), n)?;
        len("nn_distance", p.nn_distance.len(), n)?;
        if p.map_dim == 0 {
            return invalid("map_dim", "must be at least 1");
        }
        len("coords", p.coords.len(), n.saturating_mul(p.map_dim))?;
        if p.coords.iter().any(|x| !x.is_finite()) {
            return invalid("coords", "must be finite");
        }
        if p.node_rows.iter().any(|&r| r as usize >= p.fitted_rows) {
            return invalid("node_rows", format!("a row is not below fitted_rows {}", p.fitted_rows));
        }
        if p.node_rows.windows(2).any(|w| w[0] >= w[1]) {
            return invalid("node_rows", "must be strictly ascending");
        }
        if p.labels.iter().any(|&l| l != NOISE_NODE && l as usize >= p.n_clusters) {
            return invalid("labels", format!("a cluster id is not below n_clusters {}", p.n_clusters));
        }
        if p.n_clusters >= NOISE_NODE as usize - 1 {
            return invalid("n_clusters", "is too large");
        }
        if p.nn_distance.iter().any(|d| d.is_nan() || *d < 0.0) {
            return invalid("nn_distance", "must be at least 0");
        }
        if p.k == 0 && n > 0 {
            return invalid("k", "must be at least 1");
        }
        let curve_ok = p.curve_a > 0.0 && p.curve_a.is_finite() && p.curve_b > 0.0 && p.curve_b.is_finite();
        if !curve_ok {
            return invalid("curve_a", "the curve parameters must be finite and above 0");
        }
        if !(p.learning_rate > 0.0 && p.learning_rate.is_finite()) {
            return invalid("learning_rate", "must be finite and above 0");
        }
        if !(p.repulsion >= 0.0 && p.repulsion.is_finite()) {
            return invalid("repulsion", "must be finite and at least 0");
        }
        if !(p.dup_eps >= 0.0 && p.dup_eps.is_finite()) {
            return invalid("dup_eps", "must be finite and at least 0");
        }
        if !p.global_mean.is_finite() || p.global_mean < 0.0 {
            return invalid("global_mean", "must be finite and at least 0");
        }
        // Tree: every parent id indexes the next level; the first level has one entry per cluster.
        let mut below = p.n_clusters;
        for (l, level) in p.tree.iter().enumerate() {
            if level.len() != below {
                return invalid("tree", format!("level {l} has {} parents for {below} nodes", level.len()));
            }
            below = level.iter().max().map_or(0, |&m| m as usize + 1);
            if let Some(next) = p.tree.get(l + 1) {
                below = below.max(next.len());
            }
        }
        // Cells.
        let (cell_offsets, cell_members) = if p.cell_of.is_empty() {
            if !p.centroids.is_empty() {
                return invalid("centroids", "given without cell_of");
            }
            (Vec::new(), Vec::new())
        } else {
            len("cell_of", p.cell_of.len(), n)?;
            if p.centroids.is_empty() || p.centroids.len() % dim != 0 {
                return invalid("centroids", format!("must be whole rows of the working dimension {dim}"));
            }
            let cells = p.centroids.len() / dim;
            if p.centroids.iter().any(|x| !x.is_finite()) {
                return invalid("centroids", "must be finite");
            }
            if p.cell_of.iter().any(|&cl| cl as usize >= cells) {
                return invalid("cell_of", format!("a cell is not below the {cells} centroids"));
            }
            group(&p.cell_of, cells, |_| true)?
        };
        // Per-cluster nearest-neighbour distances, ascending.
        let cluster_of: Vec<u32> = p.labels.iter().map(|&l| if l == NOISE_NODE { u32::MAX } else { l }).collect();
        let (cluster_offsets, mut cluster_nodes) =
            group(&cluster_of, p.n_clusters, |i| p.nn_distance[i as usize].is_finite())?;
        let mut cluster_nn = try_vec(cluster_nodes.len(), 0f32)?;
        for c in 0..p.n_clusters {
            let (a, b) = (cluster_offsets[c], cluster_offsets[c + 1]);
            for t in a..b {
                cluster_nn[t] = p.nn_distance[cluster_nodes[t] as usize];
            }
            cluster_nn[a..b].sort_unstable_by(f32::total_cmp);
        }
        cluster_nodes.clear();
        // Fit statistics, per fitted row: a collapsed duplicate counts at distance 0 from its twin.
        let (mut rows, mut noise, mut nn_rows, mut nn_sum) = (0u64, 0u64, 0u64, 0f64);
        for i in 0..n {
            let w = p.node_weights[i] as u64;
            rows += w;
            if p.labels[i] == NOISE_NODE {
                noise += w;
            }
            if p.nn_distance[i].is_finite() {
                nn_rows += w;
                nn_sum += p.nn_distance[i] as f64;
            }
        }
        let fit_nn_mean = if nn_rows == 0 { 0.0 } else { nn_sum / nn_rows as f64 };
        Ok(MapModel {
            p,
            cell_offsets,
            cell_members,
            cluster_offsets,
            cluster_nn,
            fit_rows: rows,
            fit_noise_rows: noise,
            fit_nn_mean,
        })
    }

    /// The setup new rows must come from.
    pub fn setup(&self) -> ModelSetup {
        ModelSetup {
            embedder: self.p.embedder.clone(),
            metric: self.p.metric,
            input_dim: self.p.input_dim,
            reduction: self.p.reduction,
        }
    }

    /// Distinct fitted rows (graph nodes).
    pub fn n_nodes(&self) -> usize {
        self.p.node_rows.len()
    }

    /// Number of clusters.
    pub fn n_clusters(&self) -> usize {
        self.p.n_clusters
    }

    /// Values per working vector (after the reduction).
    pub fn dim(&self) -> usize {
        match self.p.reduction {
            Reduction::None | Reduction::Int8 => self.p.input_dim,
            Reduction::Truncate(m) => m,
        }
    }

    /// The int8 scales fixed at fit time, for [`Reduction::Int8`] models: pass them to
    /// [`crate::quantise`] to rebuild the fitted working vectors from the raw fitted rows.
    pub fn int8_scales(&self) -> Option<&[f32]> {
        (self.p.reduction == Reduction::Int8).then_some(&self.p.int8_scales[..])
    }

    /// Fitted rows on the map: rows that were not excluded, duplicates included.
    pub fn fit_rows(&self) -> u64 {
        self.fit_rows
    }

    /// Share of the fitted rows on the map labelled noise.
    pub fn fit_noise_share(&self) -> f64 {
        if self.fit_rows == 0 { 0.0 } else { self.fit_noise_rows as f64 / self.fit_rows as f64 }
    }

    /// Mean distance from a fitted row to its nearest other fitted row (a collapsed duplicate at 0).
    pub fn fit_mean_nn_distance(&self) -> f64 {
        self.fit_nn_mean
    }

    /// The category of `label` at tree level `level`: level 0 is the cluster itself, level 1 its parent in
    /// the tree, and so on. `None` for noise, excluded rows, unknown ids and levels beyond the tree.
    ///
    /// ```
    /// use rzn_cluster::{Label, MapModel};
    /// # fn f(model: &MapModel) {
    /// let group = model.category(Label::Cluster(3), 1);
    /// # }
    /// ```
    pub fn category(&self, label: Label, level: usize) -> Option<u32> {
        let Label::Cluster(mut node) = label else { return None };
        if node as usize >= self.p.n_clusters {
            return None;
        }
        for parents in self.p.tree.get(..level)? {
            node = *parents.get(node as usize)?;
        }
        Some(node)
    }

    /// The `q` quantile (nearest rank) of the fit-time nearest-neighbour distances inside cluster `c`;
    /// infinite when the cluster has none.
    pub(crate) fn far_threshold(&self, c: u32, q: f32) -> f32 {
        let c = c as usize;
        let Some(&a) = self.cluster_offsets.get(c) else { return f32::INFINITY };
        let b = self.cluster_offsets.get(c + 1).copied().unwrap_or(a);
        let m = b - a;
        if m == 0 {
            return f32::INFINITY;
        }
        let rank = ((q as f64 * m as f64).ceil() as usize).clamp(1, m);
        self.cluster_nn[a + rank - 1]
    }

    pub(crate) fn curve(&self) -> curve::Curve {
        curve::Curve { a: self.p.curve_a, b: self.p.curve_b }
    }

    /// Members of cell `c`.
    pub(crate) fn cell(&self, c: usize) -> &[u32] {
        &self.cell_members[self.cell_offsets[c]..self.cell_offsets[c + 1]]
    }

    pub(crate) fn n_cells(&self) -> usize {
        self.cell_offsets.len().saturating_sub(1)
    }
}

/// Counting sort of the ids `i` with `keep(i)` by `key[i]` (keys of `u32::MAX` dropped) into `groups`
/// lists: offsets and ascending members.
fn group(key: &[u32], groups: usize, keep: impl Fn(u32) -> bool) -> Result<(Vec<usize>, Vec<u32>)> {
    let mut offsets = try_vec(groups + 1, 0usize)?;
    for (i, &g) in key.iter().enumerate() {
        if g != u32::MAX && keep(i as u32) {
            offsets[g as usize + 1] += 1;
        }
    }
    for g in 0..groups {
        offsets[g + 1] += offsets[g];
    }
    let mut fill = offsets.clone();
    let mut members = try_vec(offsets[groups], 0u32)?;
    for (i, &g) in key.iter().enumerate() {
        if g != u32::MAX && keep(i as u32) {
            members[fill[g as usize]] = i as u32;
            fill[g as usize] += 1;
        }
    }
    Ok((offsets, members))
}
