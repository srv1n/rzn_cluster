//! Unit tests that need the crate's internals: the duplicate-weight bar (spec 6.2) compares the public
//! function on collapsed rows with the exact path run on the uncollapsed rows, which the public API cannot
//! do because the input guards always collapse exact duplicates.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use super::tree::{Edge, Select, clusters_from_edges};
use super::*;
use crate::data::Label;
use crate::rng::Rng;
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

/// Renumbers labels by first appearance (`u32::MAX` for noise).
fn canonical(labels: impl IntoIterator<Item = Option<u32>>) -> Vec<u32> {
    let mut map = std::collections::BTreeMap::new();
    labels
        .into_iter()
        .map(|l| match l {
            None => u32::MAX,
            Some(c) => {
                let next = map.len() as u32;
                *map.entry(c).or_insert(next)
            }
        })
        .collect()
}

/// The settings of the duplicate-weight bar, under [`CoreWeights::All`], the rule it is about.
fn settings() -> Vec<HdbscanParams> {
    let all = CoreWeights::All;
    vec![
        HdbscanParams { core_weights: all, ..Default::default() },
        HdbscanParams { min_cluster_size: Some(25), min_samples: Some(5), core_weights: all, ..Default::default() },
        HdbscanParams { selection: Selection::Leaf, core_weights: all, ..Default::default() },
    ]
}

/// Spec 6.2, duplicate weights: exact HDBSCAN on collapsed rows with weights under [`CoreWeights::All`]
/// gives identical labels for every row to exact HDBSCAN on the uncollapsed rows. About 15% of the rows
/// get 1 to 3 extra copies, and every 150th row gets 11 (so its core distance is 0 at `min_samples` 10
/// and 5).
#[test]
fn duplicate_weights_match_uncollapsed_rows() {
    for name in ["blobs", "moons", "digits2", "digits5"] {
        let (x, d) = fixture(name);
        let n = x.len() / d;
        let mut rng = Rng::stream(11, 0, 0);
        let mut expanded = Vec::new();
        for i in 0..n {
            let copies = if i % 150 == 7 {
                12
            } else if rng.f64() < 0.15 {
                2 + rng.below(3) as usize
            } else {
                1
            };
            for _ in 0..copies {
                expanded.extend_from_slice(&x[i * d..(i + 1) * d]);
            }
        }
        let rows = expanded.len() / d;
        let v = Vectors::new(&expanded, d, Metric::Euclidean).unwrap();
        assert_eq!(v.report().kept as usize, n, "{name}: every original row is kept once");
        for p in settings() {
            let ms = p.min_samples.unwrap_or(p.cluster_size());
            let (raw, raw_weight) =
                exact_nodes(&expanded, d, Metric::Euclidean, &vec![1; rows], ms, &p, &Control::default()).unwrap();
            let want = canonical(raw.labels.iter().copied());
            let got = hdbscan(&v, &p, &Control::default()).unwrap();
            let got_ids: Vec<u32> = (0..rows)
                .map(|i| match got.labels.get(i) {
                    Label::Cluster(c) => c,
                    _ => u32::MAX,
                })
                .collect();
            let differ = want.iter().zip(&got_ids).filter(|(a, b)| a != b).count();
            let k = got.labels.n_clusters();
            eprintln!(
                "{name} {p:?}: {rows} rows, {n} kept, {k} clusters, noise {}, rows differing {differ}",
                got.labels.noise().len()
            );
            assert_eq!(differ, 0, "{name} {p:?}");
            assert_eq!(raw.strength, got.strength, "{name} {p:?}: strengths");
            // The collapsed tree has fewer zero-length edges between copies; the rest are the same.
            assert!(got.spanning_tree_weight <= raw_weight * (1.0 + 1e-6), "{name} {p:?}");
            let mut want_pers = vec![0f32; k];
            for (i, l) in raw.labels.iter().enumerate() {
                if let Some(c) = l {
                    want_pers[want[i] as usize] = raw.persistence[*c as usize];
                }
            }
            for (a, b) in want_pers.iter().zip(&got.persistence) {
                assert!((a - b).abs() <= 1e-5 * a.abs().max(1e-3), "{name} {p:?}: persistence {a} vs {b}");
            }
        }
    }
}

/// The hierarchy depends on the distances only: the full graph (cycles skipped, Kruskal-style), the
/// spanning tree, and the spanning tree in any order give the same clusters.
#[test]
fn hierarchy_independent_of_edge_order_and_tree() {
    let (x, d) = fixture("moons");
    let n = 400;
    let x = &x[..n * d];
    let w = vec![1u32; n];
    let p = HdbscanParams { min_cluster_size: Some(8), ..Default::default() };
    let control = Control::default();
    let tracker = control.tracker(crate::control::Stage::SpanningTree, 1);
    let core = mst::core_distances(x, d, Metric::Euclidean, &w, CoreWeights::All, 8, &tracker).unwrap();
    let tree_edges = mst::prim(x, d, Metric::Euclidean, &core, &tracker).unwrap();
    let base =
        clusters_from_edges(&w, &core, tree_edges.clone(), &Select::new(8, p.selection), &Control::default()).unwrap();
    assert!(base.persistence.len() >= 2);
    let mut rev = tree_edges.clone();
    rev.reverse();
    for e in rev.iter_mut() {
        std::mem::swap(&mut e.a, &mut e.b);
    }
    assert_eq!(clusters_from_edges(&w, &core, rev, &Select::new(8, p.selection), &Control::default()).unwrap(), base);
    let mut all = Vec::new();
    for a in 0..n {
        for b in (a + 1)..n {
            let dist = mst_dist(&x[a * d..(a + 1) * d], &x[b * d..(b + 1) * d]);
            all.push(Edge { a: a as u32, b: b as u32, w: dist.max(core[a]).max(core[b]) });
        }
    }
    assert_eq!(clusters_from_edges(&w, &core, all, &Select::new(8, p.selection), &Control::default()).unwrap(), base);
}

fn mst_dist(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>().sqrt()
}

/// Two groups with no edge between them are joined at infinite distance and split at the root; a group
/// below `min_cluster_size` with no edge is noise.
#[test]
fn forest_is_joined_at_infinity() {
    // Nodes 0..5 in a chain at distance 1, nodes 5..10 at distance 1, node 10 alone.
    let mut edges = Vec::new();
    for g in [0u32, 5] {
        for i in g..g + 4 {
            edges.push(Edge { a: i, b: i + 1, w: 1.0 });
        }
    }
    let w = vec![1u32; 11];
    let core = vec![1f32; 11];
    let r =
        clusters_from_edges(&w, &core, edges, &Select::new(5, Selection::ExcessOfMass), &Control::default()).unwrap();
    let l = canonical(r.labels.iter().copied());
    assert_eq!(l, [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, u32::MAX]);
    assert_eq!(r.strength[10], 0.0);
    assert!(r.strength[..10].iter().all(|&s| s == 1.0));
}

/// A weighted leaf: one node of weight 6 next to 10 single nodes. It is a cluster of its own only when it
/// separates from the rest above its core distance.
#[test]
fn weighted_leaf_rules() {
    // Node 0 has weight 6 and core distance 0.5; nodes 1..=10 form a chain at 1.0.
    let mut w = vec![1u32; 11];
    w[0] = 6;
    let mut core = vec![1f32; 11];
    core[0] = 0.5;
    let mut edges: Vec<Edge> = (1..10).map(|i| Edge { a: i, b: i + 1, w: 1.0 }).collect();
    // Joined above its core distance: the leaf (6 >= 5) and the chain (10) split into two clusters.
    edges.push(Edge { a: 0, b: 1, w: 3.0 });
    let r =
        clusters_from_edges(&w, &core, edges.clone(), &Select::new(5, Selection::ExcessOfMass), &Control::default())
            .unwrap();
    assert_eq!(canonical(r.labels.iter().copied()), [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]);
    // Joined at exactly its core distance (3): below that its 6 rows are single rows, so they leave the
    // root as noise there; the chain continues as the root and nothing is selected.
    let mut core2 = core.clone();
    core2[0] = 3.0;
    let r =
        clusters_from_edges(&w, &core2, edges, &Select::new(5, Selection::ExcessOfMass), &Control::default()).unwrap();
    assert_eq!(canonical(r.labels.iter().copied()), [u32::MAX; 11]);
}
