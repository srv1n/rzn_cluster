//! The graph path (spec 2.6, large n): core distances from a kNN graph of the points, mutual-reachability
//! weights on the graph's edges only, and Kruskal's algorithm over them. Pieces the graph leaves apart are
//! joined at their exact nearest mutual-reachability distance by [`super::join`] (not at infinite distance:
//! see there for why).
//!
//! With an exact kNN graph the core distances are exact; the tree can only miss an exact spanning-tree
//! edge inside a piece that is in no node's neighbour list. Spec 6.2 bounds the effect: ARI against the
//! exact path and the total weight against the exact tree's.

use super::tree::{Edge, NodeClusters, UnionFind, clusters_from_edges};
use super::{HdbscanParams, mst::core_of};
use crate::control::{Control, Stage};
use crate::data::Vectors;
use crate::error::{Error, Result, try_vec};
use crate::knn::{KnnCodes, KnnParams, knn_graph};
use rayon::prelude::*;

/// Default neighbours per point on the graph path, as a multiple of `min_samples` (`docs/ALGORITHMS.md`,
/// S7, for the measurement behind it).
pub(crate) const NEIGHBOR_FACTOR: usize = 2;

/// What the graph path returns besides the per-node result.
pub(crate) struct GraphResult {
    pub nodes: NodeClusters,
    /// Total finite weight of the spanning tree.
    pub weight: f64,
    /// Connected pieces of the kNN graph before they were joined (1 when it joins every node).
    pub components: usize,
}

/// Neighbours per point for `min_samples` on `n` nodes: the caller's value or the default, at most n - 1.
pub(crate) fn neighbors_for(p: &HdbscanParams, min_samples: usize, n: usize) -> usize {
    p.graph_neighbors.unwrap_or(NEIGHBOR_FACTOR.saturating_mul(min_samples)).min(n.saturating_sub(1)).max(1)
}

/// HDBSCAN over the kept rows of `points` through a kNN graph of `k` neighbours.
pub(crate) fn graph_nodes(
    points: &Vectors,
    min_samples: usize,
    k: usize,
    p: &HdbscanParams,
    c: &Control,
) -> Result<GraphResult> {
    let n = points.n_nodes();
    let weights = points.weights();
    // The points are a low-dimensional layout, where the cell search is already close: NN-Descent on lists
    // of k only, not the default pool (S19, `docs/PERFORMANCE.md`: on DBpedia's 1M x 5 layout the same
    // 1,014 clusters in 9.6 s as with the pool of 64 in 29.9 s; without the descent a graph-path bar fails).
    // Pinned here so the presets' kNN settings do not reach it: full rows (a layout is short), 2 cells per
    // square root of the points (S20's presets; S19 used 1).
    let knn = KnnParams {
        k,
        method: p.graph_knn,
        probes: 2,
        pool: k,
        bits_pool: k,
        codes: KnnCodes::Full,
        cell_factor: 2.0,
        ..Default::default()
    };
    let g = knn_graph(points, &knn, c)?;
    if g.len() != n {
        return Err(Error::LengthMismatch { expected: n, got: g.len() });
    }
    let tracker = c.tracker(Stage::SpanningTree, 3);
    let rule = p.core_weights;
    let core = {
        let _span = tracing::info_span!("core_distances", n, k, min_samples).entered();
        let mut core = try_vec(n, 0f32)?;
        core.par_iter_mut().enumerate().for_each(|(i, slot)| {
            let list =
                g.neighbors(i).iter().zip(g.distances(i)).map(|(&j, &d)| (d, rule.neighbor(weights[j as usize])));
            // A list too short to reach min_samples (an approximate graph can leave one short) means the
            // node is never dense enough: it can only join at infinite distance.
            *slot = core_of(rule.own(weights[i]), list, min_samples).unwrap_or(f32::INFINITY);
        });
        core
    };
    tracker.step(1)?;
    // With alpha, every edge is built at alpha times its scale, `max(alpha core, dist)`, and scaled back.
    let scaled = super::tree::scaled_core(&core, p.alpha)?;
    let core_e = scaled.as_deref().unwrap_or(&core);
    let edges = {
        let mut edges = Vec::new();
        let total: usize = (0..n).map(|i| g.neighbors(i).len()).sum();
        edges.try_reserve_exact(total).map_err(|_| Error::Alloc { bytes: total.saturating_mul(12) })?;
        for i in 0..n {
            for (&j, &d) in g.neighbors(i).iter().zip(g.distances(i)) {
                let w = d.max(core_e[i]).max(core_e[j as usize]);
                let (a, b) = if (i as u32) < j { (i as u32, j) } else { (j, i as u32) };
                edges.push(Edge { a, b, w });
            }
        }
        edges
    };
    drop(g);
    tracker.step(1)?;
    let (mut forest, components) = {
        let _span = tracing::info_span!("spanning_tree", n, edges = edges.len()).entered();
        kruskal(n, edges)?
    };
    if components > 1 {
        let _span = tracing::info_span!("join_pieces", n, pieces = components).entered();
        let mut x = Vec::new();
        x.try_reserve_exact(n.saturating_mul(points.dim()))
            .map_err(|_| Error::Alloc { bytes: n.saturating_mul(points.dim()).saturating_mul(4) })?;
        points.gather_range(0, n, &mut x);
        let joins = super::join::join_pieces(&x, points.dim(), points.metric(), core_e, &forest, c)?;
        forest.extend_from_slice(&joins);
    }
    if let Some(sc) = &scaled {
        super::tree::unscale(&mut forest, &core, sc, p.alpha);
    }
    tracker.step(1)?;
    tracker.finish();
    let weight = super::mst::total_weight(&forest);
    tracing::debug!(n, components, weight, "graph spanning forest");
    let nodes = clusters_from_edges(weights, &core, forest, &p.select(), c)?;
    Ok(GraphResult { nodes, weight, components })
}

/// Kruskal's algorithm: the minimum spanning forest of `edges` over `n` nodes, and its number of trees.
/// Edges are taken in (weight, a, b) order, so the forest does not depend on the thread count.
pub(crate) fn kruskal(n: usize, mut edges: Vec<Edge>) -> Result<(Vec<Edge>, usize)> {
    edges.par_sort_unstable_by(|x, y| x.w.total_cmp(&y.w).then(x.a.cmp(&y.a)).then(x.b.cmp(&y.b)));
    let mut uf = UnionFind::new(n)?;
    let mut forest = Vec::new();
    forest.try_reserve_exact(n.saturating_sub(1)).map_err(|_| Error::Alloc { bytes: n.saturating_mul(12) })?;
    for e in edges {
        let (ra, rb) = (uf.find(e.a), uf.find(e.b));
        if ra != rb {
            uf.union(ra, rb);
            forest.push(e);
            if forest.len() + 1 == n {
                break;
            }
        }
    }
    let components = n - forest.len();
    Ok((forest, components))
}
