//! HDBSCAN* (Campello, Moulavi and Sander 2013), weighted (spec 2.6).
//!
//! Two parts that meet at a list of weighted edges:
//!
//! - [`mst`]: core distances and the spanning tree of mutual-reachability distance. The exact path is
//!   Prim's algorithm over all pairs: O(n²) time, O(n) memory.
//! - [`graph`]: the graph path for large n: core distances from a kNN graph of the points, Kruskal over
//!   the graph's edges; [`join`] joins the pieces the graph leaves apart at their exact distance.
//! - [`tree`]: from spanning-tree edges to labels: the single-linkage hierarchy, condensing with
//!   `min_cluster_size`, stability, excess-of-mass or leaf selection, membership strengths and
//!   persistence. A graph path builds its own edges and reuses this part unchanged.
//!
//! Every kept row carries a weight (1 plus the rows collapsed onto it). Cluster sizes are sums of weights.
//! How weights count in core distances is [`CoreWeights`]: by default a node's own copies count once
//! ([`CoreWeights::OwnOnce`]); with [`CoreWeights::All`] the result equals exact HDBSCAN on the uncollapsed
//! rows (merges at equal distance are taken together, see [`tree`], which is
//! what makes that equality exact).

pub(crate) mod graph;
pub(crate) mod join;
pub(crate) mod mst;
pub(crate) mod tree;

#[cfg(test)]
mod graph_tests;
#[cfg(test)]
mod tests;

use crate::control::{Control, Stage};
use crate::data::{Labels, Metric, Vectors};
use crate::error::{Error, Result, invalid, try_vec};
use crate::knn::KnnMethod;

/// How clusters are chosen from the condensed tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Selection {
    /// Excess of mass: the set of non-overlapping clusters with the largest total stability (the
    /// `hdbscan` default).
    ExcessOfMass,
    /// The leaves of the condensed tree: many small, homogeneous clusters.
    Leaf,
}

/// How the spanning tree is built (spec 2.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HdbscanPath {
    /// Exact up to `exact_below` kept rows, the graph path above.
    Auto,
    /// Prim's algorithm over all pairs: exact, O(n²) time.
    Exact,
    /// Kruskal over the edges of a kNN graph of the points; pieces the graph leaves apart are joined at
    /// their exact nearest mutual-reachability distance.
    Graph,
}

/// How the weights of collapsed duplicates count in core distances. Cluster sizes always count every row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoreWeights {
    /// Every row counts, a node's own copies included: the result equals exact HDBSCAN on the uncollapsed
    /// rows. A node with at least `min_samples` copies has core distance 0, so its cluster has infinite
    /// stability and excess of mass breaks up every cluster above it.
    All,
    /// A node's own copies count as one row for its own core distance; its neighbours' copies count in
    /// full. A repeated row is as dense as its surroundings, and its copies still weigh in cluster sizes and
    /// stability.
    OwnOnce,
    /// Core distances over distinct points: no copies count, own or neighbours'.
    Distinct,
}

impl CoreWeights {
    /// The weight a node's own copies carry in its core distance.
    pub(crate) fn own(self, w: u32) -> u32 {
        match self {
            CoreWeights::All => w,
            CoreWeights::OwnOnce | CoreWeights::Distinct => 1,
        }
    }

    /// The weight a neighbour carries in a node's core distance.
    pub(crate) fn neighbor(self, w: u32) -> u32 {
        match self {
            CoreWeights::All | CoreWeights::OwnOnce => w,
            CoreWeights::Distinct => 1,
        }
    }
}

/// HDBSCAN parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct HdbscanParams {
    /// Smallest cluster, counted by weight. At least 2. `None` (the default) scales with the input (ruling
    /// R12): `round(n / 3,000)` clamped to 10..=100, with n the rows clustered (kept rows, duplicates
    /// counted), so 10 up to 31,499 rows and 54 at 163,000. See [`HdbscanParams::resolve`].
    pub min_cluster_size: Option<usize>,
    /// Weighted neighbour count for the core distance, the point itself included (as in
    /// `sklearn.cluster.HDBSCAN`). `None` means 10 when `min_cluster_size` is also `None` (ruling R12), and
    /// `min_cluster_size` when that is given (the `hdbscan` library's rule).
    pub min_samples: Option<usize>,
    /// Cluster selection rule.
    pub selection: Selection,
    /// Exact or graph path.
    pub path: HdbscanPath,
    /// With [`HdbscanPath::Auto`], the largest number of kept rows clustered exactly (planner rule 7).
    /// Default 5,000: above it the exact path's O(n²) spanning tree is slower than the graph path and
    /// more than twice the `hdbscan` library's time (S14, `docs/PERFORMANCE.md`).
    pub exact_below: usize,
    /// Neighbours per point on the graph path; `None` means twice `min_samples`. At least
    /// `min_samples - 1`.
    pub graph_neighbors: Option<usize>,
    /// How the graph path builds its kNN graph (exact up to the kNN step's own `exact_below`, partitioned
    /// above, with [`KnnMethod::Auto`]).
    pub graph_knn: KnnMethod,
    /// How duplicate weights count in core distances; [`CoreWeights::OwnOnce`] by default (measured in
    /// `docs/ALGORITHMS.md`, S7).
    pub core_weights: CoreWeights,
    /// `max_cluster_size` of the `hdbscan` library: excess of mass keeps no cluster heavier than this (its
    /// weight when it splits off its parent) and takes its children instead. `None` (the default) for no
    /// limit. Leaf selection ignores it, as the library does. Use it to stop one cluster from swallowing most
    /// of the rows (ruling R21); [`crate::TopicMapParams::max_cluster_share`] sets it from a share of rows.
    pub max_cluster_size: Option<usize>,
    /// `cluster_selection_epsilon` of the library, a distance in the clustering space: a selected cluster
    /// that split off below it is replaced by its nearest ancestor that split off above it, so nothing
    /// finer than epsilon is kept (Malzer and Baum 2020). Applies to both rules. 0 (the default) for none.
    pub cluster_selection_epsilon: f64,
    /// `cluster_selection_epsilon_max` of the library: excess of mass keeps no cluster that split off above
    /// this distance. Infinite (the default) for none; at least `cluster_selection_epsilon`.
    pub cluster_selection_epsilon_max: f64,
    /// `allow_single_cluster` of the library: the root can be the one cluster selected (it then keeps only
    /// the rows at its densest level, or those within `cluster_selection_epsilon` when that is set), and
    /// the epsilon search may climb to it. Off by default.
    pub allow_single_cluster: bool,
    /// `alpha` of the library (robust single linkage): mutual reachability is
    /// `max(core(a), core(b), dist(a, b) / alpha)`, core distances unscaled. 1 (the default) for plain
    /// HDBSCAN*.
    pub alpha: f64,
}

impl Default for HdbscanParams {
    fn default() -> Self {
        HdbscanParams {
            min_cluster_size: None,
            min_samples: None,
            selection: Selection::ExcessOfMass,
            path: HdbscanPath::Auto,
            exact_below: 5_000,
            graph_neighbors: None,
            graph_knn: KnnMethod::Auto,
            core_weights: CoreWeights::OwnOnce,
            max_cluster_size: None,
            cluster_selection_epsilon: 0.0,
            cluster_selection_epsilon_max: f64::INFINITY,
            allow_single_cluster: false,
            alpha: 1.0,
        }
    }
}

/// The result of [`hdbscan`].
#[derive(Debug, Clone, PartialEq)]
pub struct Clustering {
    /// One label per input row. Excluded rows are `Excluded`; collapsed duplicates take their
    /// representative's label.
    pub labels: Labels,
    /// Membership strength per input row in [0, 1]: the density level at which the row left its cluster,
    /// relative to the cluster's densest level. 0 for noise and excluded rows.
    pub strength: Vec<f32>,
    /// Per cluster, in label order: the cluster's stability divided by its size times the largest finite
    /// density level in the tree (`cluster_persistence_` of the `hdbscan` library), in [0, 1].
    pub persistence: Vec<f32>,
    /// Total mutual-reachability weight of the spanning tree (on the graph path, of the spanning forest of
    /// the kNN graph), edges at infinite distance left out.
    pub spanning_tree_weight: f64,
}

/// Default `min_samples` when neither it nor `min_cluster_size` is given (ruling R12).
pub(crate) const DEFAULT_MIN_SAMPLES: usize = 10;

/// Rows per unit of the default `min_cluster_size` (ruling R12).
const ROWS_PER_SIZE: u64 = 3_000;

/// Bounds of the default `min_cluster_size` (ruling R12).
const DEFAULT_SIZE_MIN: u64 = 10;
const DEFAULT_SIZE_MAX: u64 = 100;

impl HdbscanParams {
    /// `min_cluster_size` of parameters that [`hdbscan`] has resolved (internal steps run on those).
    pub(crate) fn cluster_size(&self) -> usize {
        self.min_cluster_size.unwrap_or(DEFAULT_SIZE_MIN as usize)
    }

    /// The selection options of resolved parameters.
    pub(crate) fn select(&self) -> tree::Select {
        tree::Select {
            min_cluster_size: self.cluster_size(),
            selection: self.selection,
            max_cluster_size: self.max_cluster_size.map_or(u64::MAX, |m| m as u64),
            epsilon: self.cluster_selection_epsilon,
            epsilon_max: self.cluster_selection_epsilon_max,
            allow_single_cluster: self.allow_single_cluster,
        }
    }

    /// The `(min_cluster_size, min_samples)` used on `rows` rows (the kept rows' total weight): an explicit
    /// value always wins; `min_cluster_size` defaults to `round(rows / 3,000)` clamped to 10..=100, and
    /// `min_samples` to 10 with it, or to an explicit `min_cluster_size` (ruling R12).
    ///
    /// ```
    /// use rzn_cluster::HdbscanParams;
    /// let auto = HdbscanParams::default();
    /// assert_eq!(auto.resolve(5_000), (10, 10));
    /// assert_eq!(auto.resolve(162_651), (54, 10));
    /// assert_eq!(auto.resolve(5_000_000), (100, 10));
    /// let given = HdbscanParams { min_cluster_size: Some(25), ..Default::default() };
    /// assert_eq!(given.resolve(162_651), (25, 25));
    /// ```
    pub fn resolve(&self, rows: u64) -> (usize, usize) {
        match self.min_cluster_size {
            Some(m) => (m, self.min_samples.unwrap_or(m)),
            None => {
                let m = (rows.saturating_add(ROWS_PER_SIZE / 2) / ROWS_PER_SIZE)
                    .clamp(DEFAULT_SIZE_MIN, DEFAULT_SIZE_MAX) as usize;
                (m, self.min_samples.unwrap_or(DEFAULT_MIN_SAMPLES))
            }
        }
    }
}

/// Checks the parameters against the kept rows' `weights`; returns `(min_cluster_size, min_samples)`.
pub(crate) fn check_params(p: &HdbscanParams, weights: &[u32]) -> Result<(usize, usize)> {
    if p.min_cluster_size.is_some_and(|m| m < 2) {
        return invalid("min_cluster_size", "must be at least 2");
    }
    if p.max_cluster_size == Some(0) {
        return invalid("max_cluster_size", "must be at least 1 (None for no limit)");
    }
    let eps = p.cluster_selection_epsilon;
    if !(eps.is_finite() && eps >= 0.0) {
        return invalid("cluster_selection_epsilon", "must be a finite distance, 0 or more");
    }
    if p.cluster_selection_epsilon_max.is_nan() || p.cluster_selection_epsilon_max < eps {
        return invalid("cluster_selection_epsilon_max", "must be at least cluster_selection_epsilon");
    }
    if !(p.alpha.is_finite() && p.alpha > 0.0) {
        return invalid("alpha", "must be finite and above 0");
    }
    let rows: u64 = weights.iter().map(|&w| u64::from(w)).sum();
    let (min_cluster_size, min_samples) = p.resolve(rows);
    if min_samples == 0 {
        return invalid("min_samples", "must be at least 1");
    }
    if let Some(k) = p.graph_neighbors {
        if k.saturating_add(1) < min_samples {
            return invalid("graph_neighbors", "must be at least min_samples - 1");
        }
    }
    let n = weights.len();
    if n < 2 {
        return Err(Error::TooFewPoints { need: 2, got: n });
    }
    // The most weight any node can see in its core distance: its own (as counted) plus every other node's.
    let r = p.core_weights;
    let others: u64 = weights.iter().map(|&w| r.neighbor(w) as u64).sum();
    let total = weights.iter().map(|&w| others - r.neighbor(w) as u64 + r.own(w) as u64).min().unwrap_or(0);
    if (min_samples as u64) > total {
        return Err(Error::TooFewPoints { need: min_samples, got: total.min(usize::MAX as u64) as usize });
    }
    Ok((min_cluster_size, min_samples))
}

/// HDBSCAN over the kept rows of `points`, weighted by duplicate counts.
///
/// Meant for low-dimensional points (a 2-D or 5-D layout). Up to `exact_below` kept rows the spanning tree
/// is exact (Prim over all pairs, O(n²) distance evaluations by a plain loop); above, it is built over a
/// kNN graph of the points with `graph_neighbors` neighbours (see [`HdbscanPath`]).
///
/// ```
/// use rzn_cluster::{hdbscan, Control, HdbscanParams, Label, Metric, Vectors};
/// let mut data = Vec::new();
/// for i in 0..20 {
///     let t = i as f32 * 0.01;
///     data.extend_from_slice(&[t, 0.0, 10.0 + t, 10.0]);
/// }
/// let v = Vectors::new(&data, 2, Metric::Euclidean).unwrap();
/// let p = HdbscanParams { min_cluster_size: Some(5), ..Default::default() };
/// let c = hdbscan(&v, &p, &Control::default()).unwrap();
/// assert_eq!(c.labels.n_clusters(), 2);
/// assert_eq!(c.labels.get(0), Label::Cluster(0));
/// assert_eq!(c.labels.get(1), Label::Cluster(1));
/// ```
pub fn hdbscan(points: &Vectors, p: &HdbscanParams, c: &Control) -> Result<Clustering> {
    let n = points.n_nodes();
    let weights = points.weights();
    let (min_cluster_size, min_samples) = check_params(p, weights)?;
    // Internal steps read the resolved values from here on.
    let p = &HdbscanParams { min_cluster_size: Some(min_cluster_size), min_samples: Some(min_samples), ..p.clone() };
    let d = points.dim();
    let use_graph = match p.path {
        HdbscanPath::Exact => false,
        HdbscanPath::Graph => true,
        HdbscanPath::Auto => n > p.exact_below,
    };
    let _span = tracing::info_span!("hdbscan", n, d, min_cluster_size, min_samples, graph = use_graph).entered();
    let start = std::time::Instant::now();
    c.check()?;
    let (nodes, spanning_tree_weight, components) = if use_graph {
        let k = graph::neighbors_for(p, min_samples, n);
        let r = graph::graph_nodes(points, min_samples, k, p, c)?;
        (r.nodes, r.weight, r.components)
    } else {
        let bytes = n.saturating_mul(d).saturating_mul(4);
        let mut x = Vec::new();
        x.try_reserve_exact(n.saturating_mul(d)).map_err(|_| Error::Alloc { bytes })?;
        points.gather_range(0, n, &mut x);
        let (nodes, w) = exact_nodes(&x, d, points.metric(), weights, min_samples, p, c)?;
        (nodes, w, 1)
    };
    let out = finish(points, &nodes, spanning_tree_weight)?;
    tracing::info!(
        n,
        components,
        clusters = out.labels.n_clusters(),
        noise = out.labels.noise().len(),
        spanning_tree_weight,
        elapsed_ms = start.elapsed().as_millis() as u64,
        "hdbscan"
    );
    Ok(out)
}

/// The exact path over `x` (rows of `dim`, as gathered) with one weight per row: core distances, Prim,
/// then the tree. Returns the per-node result and the spanning tree's weight.
pub(crate) fn exact_nodes(
    x: &[f32],
    dim: usize,
    metric: Metric,
    weights: &[u32],
    min_samples: usize,
    p: &HdbscanParams,
    c: &Control,
) -> Result<(tree::NodeClusters, f64)> {
    let n = weights.len();
    let tracker = c.tracker(Stage::SpanningTree, 2 * n as u64);
    let core = {
        let _span = tracing::info_span!("core_distances", n, dim, min_samples).entered();
        mst::core_distances(x, dim, metric, weights, p.core_weights, min_samples, &tracker)?
    };
    let scaled = tree::scaled_core(&core, p.alpha)?;
    let mut edges = {
        let _span = tracing::info_span!("spanning_tree", n, dim).entered();
        mst::prim(x, dim, metric, scaled.as_deref().unwrap_or(&core), &tracker)?
    };
    tracker.finish();
    if let Some(sc) = &scaled {
        tree::unscale(&mut edges, &core, sc, p.alpha);
    }
    let weight = mst::total_weight(&edges);
    let nodes = tree::clusters_from_edges(weights, &core, edges, &p.select(), c)?;
    Ok((nodes, weight))
}

/// Turns per-node results into per-row [`Clustering`] for the kept rows of `v` (nodes in the order of
/// [`Vectors::kept`]).
pub(crate) fn finish(v: &Vectors, nodes: &tree::NodeClusters, spanning_tree_weight: f64) -> Result<Clustering> {
    let (labels, new_id) = Labels::from_nodes(v, &nodes.labels)?;
    let mut strength = try_vec(v.len(), 0f32)?;
    for (r, s) in strength.iter_mut().enumerate() {
        if let Some(k) = v.kept_index(r) {
            *s = nodes.strength[k];
        }
    }
    let mut persistence = try_vec(labels.n_clusters(), 0f32)?;
    for (old, &new) in new_id.iter().enumerate() {
        if let (Some(slot), Some(&val)) = (persistence.get_mut(new as usize), nodes.persistence.get(old)) {
            *slot = val;
        }
    }
    Ok(Clustering { labels, strength, persistence, spanning_tree_weight })
}
