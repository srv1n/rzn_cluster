//! The map: UMAP (McInnes, Healy and Melville 2018) written in the crate (spec 2.5).
//!
//! 1. Fuzzy graph from the kNN graph ([`fuzzy`]), as `umap-learn`'s `fuzzy_simplicial_set`.
//! 2. Curve parameters from `min_dist` and `spread` ([`curve`]), as `umap-learn`'s `find_ab_params`.
//! 3. Start position from the top principal components ([`init`]), scaled as `umap-learn` scales a PCA
//!    start.
//! 4. Optimisation one epoch at a time ([`optimize`]), so the result does not depend on thread count.
//!
//! The layout places graph nodes: kept rows, after any near-duplicate collapse of the graph. A row
//! collapsed onto another takes its representative's coordinates; an excluded row gets NaN.
//!
//! **Weights of collapsed duplicates are not used here.** The map shows distinct points: the fuzzy graph
//! is a per-point local metric, and a copy of a point adds no new distance to it. Pulling a node's
//! neighbours harder because it stands for many rows would drag them into it, and a topic of reposts
//! would shrink to a dot. Weights count where mass matters: k-means, HDBSCAN core distances and cluster
//! sizes. The PCA start is also unweighted, for the same reason.

pub(crate) mod curve;
pub(crate) mod fuzzy;
pub(crate) mod init;
pub(crate) mod optimize;

use crate::control::{Control, Stage};
use crate::data::{Metric, Vectors};
use crate::error::{Error, Result, invalid, try_vec};
use crate::knn::KnnGraph;
use crate::quality::Quality;

/// How positions are updated from each epoch's summed gradient.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Optimizer {
    /// Plain gradient steps with `umap-learn`'s clipping and linearly decaying step size.
    Sgd,
    /// Adam (Kingma and Ba 2015) with `umap-learn` 0.6's constants and step-size schedule.
    Adam,
}

/// Layout parameters. Defaults follow `umap-learn`.
#[derive(Debug, Clone, PartialEq)]
pub struct LayoutParams {
    /// Output dimensions.
    pub dim: usize,
    /// Smallest distance between points in the map. At most `spread`.
    pub min_dist: f32,
    /// Scale of the map's clumps.
    pub spread: f32,
    /// Epochs; `None` means 500 up to 10,000 graph nodes and `large_epochs` above (`umap-learn`'s rule,
    /// with its 200 above 10,000 nodes made a parameter).
    pub epochs: Option<usize>,
    /// Epochs above 10,000 graph nodes when `epochs` is `None`: 80 in [`Quality::Draft`], the default, and
    /// `umap-learn`'s 200 in [`Quality::Standard`] and [`Quality::Thorough`] (ruling R19).
    pub large_epochs: usize,
    /// Initial step size.
    pub learning_rate: f32,
    /// Weight of the push between non-neighbours (`umap-learn`'s `repulsion_strength`).
    pub repulsion: f32,
    /// Negative samples per sampled edge.
    pub negative_samples: usize,
    /// How each epoch's gradient is applied.
    pub optimizer: Optimizer,
}

impl Default for LayoutParams {
    /// [`LayoutParams::preset`] of [`Quality::Draft`], the default preset (ruling R16).
    fn default() -> Self {
        LayoutParams::preset(Quality::Draft)
    }
}

impl LayoutParams {
    /// The layout settings of a preset (ruling R19): `umap-learn`'s defaults (2 dimensions, `min_dist`
    /// 0.1, plain gradient steps), with 80 epochs above 10,000 nodes in `Draft` and 200 in `Standard` and
    /// `Thorough`. Up to 10,000 nodes every preset runs 500.
    pub fn preset(q: Quality) -> LayoutParams {
        LayoutParams {
            dim: 2,
            min_dist: 0.1,
            spread: 1.0,
            epochs: None,
            large_epochs: if q == Quality::Draft { 80 } else { 200 },
            learning_rate: 1.0,
            repulsion: 1.0,
            negative_samples: 5,
            optimizer: Optimizer::Sgd,
        }
    }

    pub(crate) fn validate(&self) -> Result<()> {
        if self.dim == 0 {
            return invalid("dim", "must be at least 1");
        }
        if !(self.spread > 0.0 && self.spread.is_finite()) {
            return invalid("spread", "must be finite and above 0");
        }
        if !(self.min_dist >= 0.0 && self.min_dist <= self.spread) {
            return invalid("min_dist", "must be at least 0 and at most `spread`");
        }
        if !(self.learning_rate > 0.0 && self.learning_rate.is_finite()) {
            return invalid("learning_rate", "must be finite and above 0");
        }
        if !(self.repulsion >= 0.0 && self.repulsion.is_finite()) {
            return invalid("repulsion", "must be finite and at least 0");
        }
        Ok(())
    }

    /// Epochs for a graph of `n` nodes.
    pub(crate) fn epochs_for(&self, n: usize) -> usize {
        self.epochs.unwrap_or(if n <= 10_000 { 500 } else { self.large_epochs })
    }

    pub(crate) fn schedule(&self, epochs: usize) -> optimize::Schedule {
        optimize::Schedule {
            epochs,
            learning_rate: self.learning_rate,
            repulsion: self.repulsion,
            negative_rate: self.negative_samples,
            optimizer: self.optimizer,
        }
    }
}

/// Map coordinates, one row of `dim` values per input row.
///
/// Excluded rows have NaN coordinates in [`Layout::coords`] and `None` from [`Layout::get`]; collapsed
/// duplicates have their representative's coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct Layout {
    /// Values per row.
    pub dim: usize,
    /// Row-major coordinates.
    pub coords: Vec<f32>,
}

impl Layout {
    /// Rows.
    pub fn len(&self) -> usize {
        self.coords.len().checked_div(self.dim).unwrap_or(0)
    }

    /// True when there are no rows.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Coordinates of row `i`; `None` for an excluded row or past the end.
    pub fn get(&self, i: usize) -> Option<&[f32]> {
        let row = self.coords.get(i.checked_mul(self.dim)?..(i + 1).checked_mul(self.dim)?)?;
        if row.iter().any(|x| x.is_nan()) { None } else { Some(row) }
    }

    /// The map as Euclidean [`Vectors`]: excluded rows are excluded again (non-finite), and rows with the
    /// same coordinates are collapsed.
    pub fn as_vectors(&self) -> Result<Vectors<'_>> {
        Vectors::new(&self.coords, self.dim, Metric::Euclidean)
    }
}

/// Checks that `g` was built from `v` and returns, for each graph node, its index among `v`'s kept rows.
fn graph_nodes(v: &Vectors, g: &KnnGraph) -> Result<Vec<u32>> {
    let mismatch = |reason: String| Err(Error::ModelMismatch { reason });
    if g.node_of_row(v.len()).is_some() {
        return mismatch("the graph has more rows than the vectors".into());
    }
    for r in 0..v.len() {
        if g.node_of_row(r).is_some() != v.kept_index(r).is_some() {
            return mismatch(format!("row {r} is excluded in one of the graph and the vectors only"));
        }
    }
    let mut out = try_vec(g.len(), 0u32)?;
    for (i, o) in out.iter_mut().enumerate() {
        let row = g.row(i).unwrap_or(u32::MAX);
        match v.kept_index(row as usize) {
            Some(k) if v.kept().get(k) == Some(&row) => *o = k as u32,
            _ => return mismatch(format!("graph node {i} stands for row {row}, which is not a kept row")),
        }
    }
    Ok(out)
}

/// Lays out the nodes of `g` in `p.dim` dimensions (UMAP).
///
/// `g` must have been built from `v` (by [`crate::knn_graph`] or [`KnnGraph::from_parts`]). The same
/// input, parameters and seed give the same bytes at any thread count.
///
/// ```
/// use rzn_cluster::{knn_graph, layout, Control, KnnParams, LayoutParams, Metric, Vectors};
/// let data: Vec<f32> = (0..60).map(|i| ((i * 37) % 11) as f32 + (i / 30) as f32 * 50.0).collect();
/// let v = Vectors::new(&data, 2, Metric::Euclidean).unwrap();
/// let c = Control::default();
/// let g = knn_graph(&v, &KnnParams { k: 5, ..Default::default() }, &c).unwrap();
/// let map = layout(&v, &g, &LayoutParams { epochs: Some(50), ..Default::default() }, &c).unwrap();
/// assert_eq!(map.len(), 30);
/// assert!(map.get(0).is_some());
/// ```
pub fn layout(v: &Vectors, g: &KnnGraph, p: &LayoutParams, c: &Control) -> Result<Layout> {
    p.validate()?;
    let vnodes = graph_nodes(v, g)?;
    let n = g.len();
    if n < 2 {
        return Err(Error::TooFewPoints { need: 2, got: n });
    }
    let dim = p.dim;
    let total = n.checked_mul(dim).ok_or(Error::TooLarge { what: "layout", limit: usize::MAX, got: n })?;
    let epochs = p.epochs_for(n);
    let start = std::time::Instant::now();

    let fuzzy = {
        let _span = tracing::info_span!("fuzzy_graph", n, k = g.k()).entered();
        let t = std::time::Instant::now();
        let f = fuzzy::fuzzy_graph(g, c)?;
        tracing::info!(n, edges = f.cols.len(), elapsed_ms = t.elapsed().as_millis() as u64, "fuzzy_graph");
        f
    };
    let curve = curve::fit(p.min_dist, p.spread);
    let mut coords = {
        let _span = tracing::info_span!("layout_init", n, d = v.dim(), dim).entered();
        let t = std::time::Instant::now();
        let mut s = init::principal_scores(v, &vnodes, dim, c.seed, c)?;
        init::scale_start(&mut s, dim, c.seed);
        tracing::info!(n, d = v.dim(), dim, elapsed_ms = t.elapsed().as_millis() as u64, "layout_init");
        s
    };
    debug_assert_eq!(coords.len(), total);
    {
        let _span = tracing::info_span!("layout", n, dim, epochs).entered();
        let t = std::time::Instant::now();
        let max_weight = fuzzy.max_weight();
        let problem = optimize::Problem { head: &mut coords, tail: None, graph: &fuzzy, max_weight, keys: None, dim };
        optimize::run(problem, curve, &p.schedule(epochs), c.seed, Stage::Layout, c)?;
        tracing::info!(n, dim, epochs, a = curve.a, b = curve.b, elapsed_ms = t.elapsed().as_millis() as u64, "layout");
    }

    let rows = v.len();
    let mut out = try_vec(rows * dim, f32::NAN)?;
    for (r, orow) in out.chunks_exact_mut(dim).enumerate() {
        if let Some(node) = g.node_of_row(r) {
            orow.copy_from_slice(&coords[node * dim..(node + 1) * dim]);
        }
    }
    tracing::debug!(rows, elapsed_ms = start.elapsed().as_millis() as u64, "layout total");
    Ok(Layout { dim, coords: out })
}

/// The start of a layout without its epochs: the top principal components of the rows, scaled as
/// [`layout`] scales them, one row per input row (NaN for excluded rows). What [`crate::topic_map`]
/// returns for the map when [`crate::TopicMapParams::skip_map`] is set.
pub(crate) fn layout_start(v: &Vectors, g: &KnnGraph, p: &LayoutParams, c: &Control) -> Result<Layout> {
    p.validate()?;
    let vnodes = graph_nodes(v, g)?;
    let dim = p.dim;
    let _span = tracing::info_span!("layout_init", n = g.len(), d = v.dim(), dim).entered();
    let mut coords = init::principal_scores(v, &vnodes, dim, c.seed, c)?;
    init::scale_start(&mut coords, dim, c.seed);
    let mut out = try_vec(v.len() * dim, f32::NAN)?;
    for (r, orow) in out.chunks_exact_mut(dim).enumerate() {
        if let Some(node) = g.node_of_row(r) {
            orow.copy_from_slice(&coords[node * dim..(node + 1) * dim]);
        }
    }
    Ok(Layout { dim, coords: out })
}

#[cfg(test)]
mod tests;
