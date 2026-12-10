//! Spec 6.2 graph-path bar (S7): the graph path against the crate's exact path, on fixtures up to 30,000
//! points: ARI at least 0.95, and spanning-tree weight at most 1.01 times exact.
//!
//! Pieces the kNN graph leaves apart are joined at their exact distance, so the graph path's tree spans
//! every point and can never weigh less than the exact tree. `join_experiment` shows why they are not joined
//! at infinite distance.
//!
//! `cargo test --release --lib -- --ignored --nocapture neighbor_sweep` prints the same numbers at 1 to 4
//! times `min_samples` neighbours.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use super::graph::{graph_nodes, neighbors_for};
use super::tree::{NodeClusters, clusters_from_edges};
use super::*;
use crate::compare::compare;
use crate::knn::{KnnParams, knn_graph};
use crate::layout::{LayoutParams, layout};
use std::path::PathBuf;

fn fixture(name: &str) -> (Vec<f32>, usize) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/reference/hdbscan").join(format!("{name}.bin"));
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let nl = bytes.iter().position(|&b| b == b'\n').unwrap();
    let header: Vec<&str> = std::str::from_utf8(&bytes[..nl]).unwrap().split_whitespace().collect();
    assert_eq!(header[0], "f32");
    let cols: usize = header[2].parse().unwrap();
    let x = bytes[nl + 1..].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    (x, cols)
}

/// The generator of `tests/common` (xorshift, Box-Muller), so the fixtures match the integration tests'.
struct Gen(u64);
impl Gen {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
    fn normal(&mut self) -> f32 {
        let u = self.next().max(1e-7);
        let v = self.next();
        (-2.0 * u.ln()).sqrt() * (std::f32::consts::TAU * v).cos()
    }
}

/// `tests/common::mixture`: Gaussians of unequal size and spread.
fn mixture(n: usize, dim: usize, centers: usize, spread: f32, seed: u64) -> Vec<f32> {
    let mut g = Gen(seed.max(1));
    let c: Vec<f32> = (0..centers * dim).map(|_| g.normal()).collect();
    let sizes: Vec<f32> = (0..centers).map(|_| 0.2 + g.next() * g.next() * 4.0).collect();
    let total: f32 = sizes.iter().sum();
    let mut data = Vec::with_capacity(n * dim);
    for _ in 0..n {
        let mut r = g.next() * total;
        let mut j = 0;
        while j + 1 < centers && r >= sizes[j] {
            r -= sizes[j];
            j += 1;
        }
        let s = spread * (0.5 + g.next());
        for t in 0..dim {
            data.push(c[j * dim + t] + s * g.normal());
        }
    }
    data
}

/// A 5-D clustering layout (`min_dist` 0) of `n` rows from a 32-D mixture of 40 topics.
fn layout_fixture(n: usize) -> Vec<f32> {
    let x = mixture(n, 32, 40, 0.6, 21);
    let v = Vectors::new(&x, 32, Metric::Euclidean).unwrap();
    let c = Control { seed: 1, ..Default::default() };
    let g = knn_graph(&v, &KnnParams::default(), &c).unwrap();
    layout(&v, &g, &LayoutParams { dim: 5, min_dist: 0.0, ..Default::default() }, &c).unwrap().coords
}

/// The four S6 fixtures, a 30,000-point 5-D mixture and a 20,000-point 5-D layout.
fn fixtures() -> Vec<(String, Vec<f32>, usize)> {
    let mut out = Vec::new();
    for name in ["blobs", "moons", "digits2", "digits5"] {
        let (x, d) = fixture(name);
        out.push((name.to_string(), x, d));
    }
    out.push(("mixture30k".into(), mixture(30_000, 5, 40, 0.3, 9), 5));
    out.push(("layout20k".into(), layout_fixture(20_000), 5));
    out
}

fn settings() -> [(&'static str, HdbscanParams); 3] {
    [
        ("default", HdbscanParams::default()),
        ("m25s5", HdbscanParams { min_cluster_size: 25, min_samples: Some(5), ..Default::default() }),
        ("leaf", HdbscanParams { selection: Selection::Leaf, ..Default::default() }),
    ]
}

/// The exact path's result and its tree's weight.
struct Exact {
    nodes: NodeClusters,
    weight: f64,
}

fn exact(v: &Vectors, p: &HdbscanParams) -> Exact {
    let n = v.n_nodes();
    let ms = p.min_samples.unwrap_or(p.min_cluster_size);
    let mut x = Vec::new();
    v.gather_range(0, n, &mut x);
    let c = Control::default();
    let tracker = c.tracker(crate::control::Stage::SpanningTree, 1);
    let core = mst::core_distances(&x, v.dim(), v.metric(), v.weights(), p.core_weights, ms, &tracker).unwrap();
    let edges = mst::prim(&x, v.dim(), v.metric(), &core, &tracker).unwrap();
    let weight = mst::total_weight(&edges);
    let nodes = clusters_from_edges(v.weights(), &core, edges, p.min_cluster_size, p.selection, &c).unwrap();
    Exact { nodes, weight }
}

struct Bar {
    k: usize,
    ari: f64,
    /// Tree weight over the exact tree's.
    ratio: f64,
    /// Pieces of the kNN graph before the join.
    components: usize,
    clusters: (usize, usize),
}

fn bar(v: &Vectors, e: &Exact, p: &HdbscanParams, k: Option<usize>, knn: KnnMethod) -> Bar {
    let ms = p.min_samples.unwrap_or(p.min_cluster_size);
    let p = HdbscanParams { graph_neighbors: k, graph_knn: knn, ..p.clone() };
    let k = neighbors_for(&p, ms, v.n_nodes());
    let g = graph_nodes(v, ms, k, &p, &Control::default()).unwrap();
    let (la, _) = Labels::from_nodes(v, &e.nodes.labels).unwrap();
    let (lb, _) = Labels::from_nodes(v, &g.nodes.labels).unwrap();
    Bar {
        k,
        ari: compare(&la, &lb).unwrap().ari,
        ratio: g.weight / e.weight,
        components: g.components,
        clusters: (lb.n_clusters(), la.n_clusters()),
    }
}

/// Spec 6.2, HDBSCAN graph path, at the default neighbour count (2 times `min_samples`), with the exact
/// and the partitioned kNN graph, on every fixture and setting.
#[test]
fn graph_path_bar() {
    for (name, x, d) in fixtures() {
        let v = Vectors::new(&x, d, Metric::Euclidean).unwrap();
        for (tag, p) in settings() {
            let e = exact(&v, &p);
            for knn in [KnnMethod::Exact, KnnMethod::Partitioned] {
                let b = bar(&v, &e, &p, None, knn);
                eprintln!(
                    "{name} ({} points) {tag}, {knn:?} kNN at k {}: ARI {:.4}, weight ratio {:.6}, {} pieces \
                     joined, clusters {} vs {} exact",
                    v.n_nodes(),
                    b.k,
                    b.ari,
                    b.ratio,
                    b.components,
                    b.clusters.0,
                    b.clusters.1
                );
                assert!(b.ari >= 0.95, "{name} {tag} {knn:?}: ARI {}", b.ari);
                assert!(b.ratio <= 1.01, "{name} {tag} {knn:?}: weight ratio {}", b.ratio);
                assert!(b.ratio >= 1.0 - 1e-6, "{name} {tag} {knn:?}: lighter than the exact tree");
            }
        }
    }
}

/// The bar's numbers at 1 to 4 times `min_samples` neighbours (exact kNN), for `docs/ALGORITHMS.md`.
#[test]
#[ignore]
fn neighbor_sweep() {
    for (name, x, d) in fixtures() {
        let v = Vectors::new(&x, d, Metric::Euclidean).unwrap();
        for (tag, p) in settings() {
            let e = exact(&v, &p);
            let ms = p.min_samples.unwrap_or(p.min_cluster_size);
            let mut line = format!("SWEEP {name} {tag}:");
            for f in 1..=4 {
                let b = bar(&v, &e, &p, Some(f * ms), KnnMethod::Exact);
                line += &format!(
                    " | k {} ARI {:.4} ratio {:.5} pieces {} clusters {}/{}",
                    b.k, b.ari, b.ratio, b.components, b.clusters.0, b.clusters.1
                );
            }
            eprintln!("{line}");
        }
    }
}

/// How leftover pieces of the kNN graph are joined, against the exact path (default settings, default k):
/// at infinite distance (spec 2.6), at their true nearest mutual-reachability edges (the kNN edges plus the
/// exact tree's edges, as an exact cross-piece search would find), or all at the forest's largest edge.
#[test]
#[ignore]
fn join_experiment() {
    use super::graph::kruskal;
    use super::tree::{Edge, UnionFind};
    for (name, x, d) in fixtures() {
        let v = Vectors::new(&x, d, Metric::Euclidean).unwrap();
        for (tag, p) in settings() {
            let ms = p.min_samples.unwrap_or(p.min_cluster_size);
            let n = v.n_nodes();
            let c = Control::default();
            let mut xs = Vec::new();
            v.gather_range(0, n, &mut xs);
            let tracker = c.tracker(crate::control::Stage::SpanningTree, 1);
            let core = mst::core_distances(&xs, d, v.metric(), v.weights(), p.core_weights, ms, &tracker).unwrap();
            let prim = mst::prim(&xs, d, v.metric(), &core, &tracker).unwrap();
            let ex =
                clusters_from_edges(v.weights(), &core, prim.clone(), p.min_cluster_size, p.selection, &c).unwrap();
            let (le, _) = Labels::from_nodes(&v, &ex.labels).unwrap();
            let k = neighbors_for(&p, ms, n);
            let g = knn_graph(&v, &KnnParams { k, ..Default::default() }, &c).unwrap();
            let mut edges = Vec::new();
            for i in 0..n {
                for (&j, &dd) in g.neighbors(i).iter().zip(g.distances(i)) {
                    edges.push(Edge { a: i as u32, b: j, w: dd.max(core[i]).max(core[j as usize]) });
                }
            }
            let (forest, pieces) = kruskal(n, edges.clone()).unwrap();
            let score = |f: Vec<Edge>| {
                let r = clusters_from_edges(v.weights(), &core, f, p.min_cluster_size, p.selection, &c).unwrap();
                let (l, _) = Labels::from_nodes(&v, &r.labels).unwrap();
                (compare(&le, &l).unwrap().ari, l.n_clusters())
            };
            let inf = score(forest.clone());
            let mut with_tree = edges.clone();
            with_tree.extend_from_slice(&prim);
            let (joined, _) = kruskal(n, with_tree).unwrap();
            let exact_join = score(joined);
            let top = forest.iter().map(|e| e.w).fold(0f32, f32::max);
            let mut uf = UnionFind::new(n).unwrap();
            for e in &forest {
                uf.union(e.a, e.b);
            }
            let mut at_top = forest.clone();
            let mut first: Option<u32> = None;
            for i in 0..n as u32 {
                if uf.find(i) == i {
                    match first {
                        None => first = Some(i),
                        Some(f) => at_top.push(Edge { a: f, b: i, w: top }),
                    }
                }
            }
            let top_join = score(at_top);
            eprintln!(
                "JOIN {name} {tag}: {pieces} pieces; exact {} clusters; infinite join ARI {:.4} ({}), exact \
                 cross-piece edges ARI {:.4} ({}), all at the largest edge ARI {:.4} ({})",
                le.n_clusters(),
                inf.0,
                inf.1,
                exact_join.0,
                exact_join.1,
                top_join.0,
                top_join.1
            );
        }
    }
}
