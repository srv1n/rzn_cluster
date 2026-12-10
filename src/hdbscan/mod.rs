//! HDBSCAN* (Campello, Moulavi and Sander 2013), weighted (spec 2.6).
//!
//! Two parts that meet at a list of weighted edges:
//!
//! - [`mst`]: core distances and the spanning tree of mutual-reachability distance. The exact path is
//!   Prim's algorithm over all pairs: O(n²) time, O(n) memory.
//! - [`tree`]: from spanning-tree edges to labels: the single-linkage hierarchy, condensing with
//!   `min_cluster_size`, stability, excess-of-mass or leaf selection, membership strengths and
//!   persistence. A graph path builds its own edges and reuses this part unchanged.
//!
//! Every kept row carries a weight (1 plus the rows collapsed onto it). Core distance counts neighbours by
//! weight and cluster sizes are sums of weights, so the result equals exact HDBSCAN on the uncollapsed rows.
//! Merges at equal distance are taken together (see [`tree`]), which is what makes that equality exact.

pub(crate) mod mst;
pub(crate) mod tree;

#[cfg(test)]
mod tests;

use crate::control::{Control, Stage};
use crate::data::{Labels, Metric, Vectors};
use crate::error::{Error, Result, invalid, try_vec};

/// How clusters are chosen from the condensed tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Selection {
    /// Excess of mass: the set of non-overlapping clusters with the largest total stability (the
    /// `hdbscan` default).
    ExcessOfMass,
    /// The leaves of the condensed tree: many small, homogeneous clusters.
    Leaf,
}

/// HDBSCAN parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct HdbscanParams {
    /// Smallest cluster, counted by weight. At least 2.
    pub min_cluster_size: usize,
    /// Weighted neighbour count for the core distance, the point itself included (as in
    /// `sklearn.cluster.HDBSCAN`); `None` means `min_cluster_size`.
    pub min_samples: Option<usize>,
    /// Cluster selection rule.
    pub selection: Selection,
}

impl Default for HdbscanParams {
    fn default() -> Self {
        HdbscanParams { min_cluster_size: 10, min_samples: None, selection: Selection::ExcessOfMass }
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
    /// Total mutual-reachability weight of the spanning tree, edges at infinite distance left out.
    pub spanning_tree_weight: f64,
}

/// Checks the parameters against `n` kept rows of total weight `total`; returns `min_samples`.
pub(crate) fn check_params(p: &HdbscanParams, n: usize, total: u64) -> Result<usize> {
    if p.min_cluster_size < 2 {
        return invalid("min_cluster_size", "must be at least 2");
    }
    let min_samples = p.min_samples.unwrap_or(p.min_cluster_size);
    if min_samples == 0 {
        return invalid("min_samples", "must be at least 1");
    }
    if n < 2 {
        return Err(Error::TooFewPoints { need: 2, got: n });
    }
    if (min_samples as u64) > total {
        return Err(Error::TooFewPoints { need: min_samples, got: total.min(usize::MAX as u64) as usize });
    }
    Ok(min_samples)
}

/// Exact HDBSCAN over the kept rows of `points`, weighted by duplicate counts.
///
/// Meant for low-dimensional points (a 2-D or 5-D layout): distances are computed by a plain loop, and the
/// spanning tree costs O(n²) distance evaluations.
///
/// ```
/// use rzn_cluster::{hdbscan, Control, HdbscanParams, Label, Metric, Vectors};
/// let mut data = Vec::new();
/// for i in 0..20 {
///     let t = i as f32 * 0.01;
///     data.extend_from_slice(&[t, 0.0, 10.0 + t, 10.0]);
/// }
/// let v = Vectors::new(&data, 2, Metric::Euclidean).unwrap();
/// let p = HdbscanParams { min_cluster_size: 5, ..Default::default() };
/// let c = hdbscan(&v, &p, &Control::default()).unwrap();
/// assert_eq!(c.labels.n_clusters(), 2);
/// assert_eq!(c.labels.get(0), Label::Cluster(0));
/// assert_eq!(c.labels.get(1), Label::Cluster(1));
/// ```
pub fn hdbscan(points: &Vectors, p: &HdbscanParams, c: &Control) -> Result<Clustering> {
    let n = points.n_nodes();
    let weights = points.weights();
    let total: u64 = weights.iter().map(|&w| w as u64).sum();
    let min_samples = check_params(p, n, total)?;
    let d = points.dim();
    let _span = tracing::info_span!("hdbscan", n, d, min_cluster_size = p.min_cluster_size, min_samples).entered();
    let start = std::time::Instant::now();
    c.check()?;
    let bytes = n.saturating_mul(d).saturating_mul(4);
    let mut x = Vec::new();
    x.try_reserve_exact(n.saturating_mul(d)).map_err(|_| Error::Alloc { bytes })?;
    points.gather_range(0, n, &mut x);
    let (nodes, spanning_tree_weight) = exact_nodes(&x, d, points.metric(), weights, min_samples, p, c)?;
    drop(x);
    let out = finish(points, &nodes, spanning_tree_weight)?;
    tracing::info!(
        n,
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
        mst::core_distances(x, dim, metric, weights, min_samples, &tracker)?
    };
    let edges = {
        let _span = tracing::info_span!("spanning_tree", n, dim).entered();
        mst::prim(x, dim, metric, &core, &tracker)?
    };
    tracker.finish();
    let weight = mst::total_weight(&edges);
    let nodes = tree::clusters_from_edges(weights, &core, edges, p.min_cluster_size, p.selection, c)?;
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
