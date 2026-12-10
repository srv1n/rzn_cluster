//! HDBSCAN's graph path (S7) through the public function: against the exact path on the S6 fixtures (the
//! full spec 6.2 bar is in `src/hdbscan/graph_tests.rs`), determinism, the forest rule, parameter errors and
//! the duplicate-weight rules.
//!
//! Not run by default:
//! - `RZN_S7_DATA=<raw f32 file> RZN_S7_DIM=768 [RZN_S7_SEEDS=0,1,2] cargo test --release --test
//!   hdbscan_graph -- --ignored --nocapture clustering_space`: the clustering-space comparison (spec 9.2,
//!   9.4) on real vectors (raw little-endian `f32`, no header, cosine).
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::{ari, ids};
use rzn_cluster::{
    Clustering, Control, CoreWeights, Error, HdbscanParams, HdbscanPath, KnnMethod, KnnParams, Label, Labels,
    LayoutParams, Metric, Selection, Vectors, compare, hdbscan, knn_graph, layout,
};
use std::path::PathBuf;
use std::time::Instant;

fn fixture(name: &str) -> (Vec<f32>, usize) {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/reference/hdbscan").join(format!("{name}.bin"));
    let bytes = std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    let nl = bytes.iter().position(|&b| b == b'\n').unwrap();
    let h: Vec<&str> = std::str::from_utf8(&bytes[..nl]).unwrap().split_whitespace().collect();
    assert_eq!(h[0], "f32");
    let x = bytes[nl + 1..].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    (x, h[2].parse().unwrap())
}

fn settings() -> [(&'static str, HdbscanParams); 3] {
    [
        ("default", HdbscanParams::default()),
        ("m25s5", HdbscanParams { min_cluster_size: Some(25), min_samples: Some(5), ..Default::default() }),
        ("leaf", HdbscanParams { selection: Selection::Leaf, ..Default::default() }),
    ]
}

fn run(v: &Vectors, p: &HdbscanParams) -> Clustering {
    hdbscan(v, p, &Control::default()).unwrap()
}

/// The graph path through the public function on the four S6 fixtures, with the exact and the partitioned
/// kNN graph: ARI at least 0.95 against the exact path and spanning-tree weight at most 1.01 times exact.
/// The full bar, with larger fixtures and the weight compared with the lightest forest of as many trees, is
/// `graph_path_bar` in `src/hdbscan/graph_tests.rs`.
#[test]
fn graph_path_matches_exact() {
    for name in ["blobs", "moons", "digits2", "digits5"] {
        let (x, d) = fixture(name);
        let v = Vectors::new(&x, d, Metric::Euclidean).unwrap();
        for (tag, p) in settings() {
            let exact = run(&v, &HdbscanParams { path: HdbscanPath::Exact, ..p.clone() });
            for knn in [KnnMethod::Exact, KnnMethod::Partitioned] {
                let g = run(&v, &HdbscanParams { path: HdbscanPath::Graph, graph_knn: knn, ..p.clone() });
                let a = ari(&ids(&exact.labels), &ids(&g.labels));
                let ratio = g.spanning_tree_weight / exact.spanning_tree_weight;
                eprintln!(
                    "{name} {tag} {knn:?} kNN: ARI {a:.4}, weight ratio {ratio:.6}, clusters {} vs {}",
                    g.labels.n_clusters(),
                    exact.labels.n_clusters()
                );
                assert!(a >= 0.95, "{name} {tag} {knn:?}: ARI {a}");
                assert!(ratio <= 1.01, "{name} {tag} {knn:?}: weight ratio {ratio}");
            }
        }
    }
}

/// Spec 6.3: the graph path (partitioned kNN, so the seed matters) gives the same bytes at 1 and 8 threads.
#[test]
fn graph_path_deterministic_across_thread_counts() {
    let (x, _) = common::mixture(12_000, 5, 12, 0.3, 5);
    let v = Vectors::new(&x, 5, Metric::Euclidean).unwrap();
    let p = HdbscanParams { path: HdbscanPath::Graph, graph_knn: KnnMethod::Partitioned, ..Default::default() };
    let c = Control { seed: 7, ..Default::default() };
    let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let eight = rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap();
    let a = one.install(|| hdbscan(&v, &p, &c).unwrap());
    let b = eight.install(|| hdbscan(&v, &p, &c).unwrap());
    assert_eq!(a, b);
    assert!(a.labels.n_clusters() >= 2);
}

/// `Auto` takes the exact path up to `exact_below` kept rows and the graph path above.
#[test]
fn auto_switches_at_exact_below() {
    let (x, d) = fixture("blobs");
    let v = Vectors::new(&x, d, Metric::Euclidean).unwrap();
    let n = v.report().kept as usize;
    let exact = run(&v, &HdbscanParams { path: HdbscanPath::Exact, ..Default::default() });
    let graph = run(&v, &HdbscanParams { path: HdbscanPath::Graph, ..Default::default() });
    assert_eq!(run(&v, &HdbscanParams { exact_below: n, ..Default::default() }), exact);
    assert_eq!(run(&v, &HdbscanParams { exact_below: n - 1, ..Default::default() }), graph);
}

/// Groups that no kNN edge joins are joined at their exact distance: the result equals the exact path's,
/// and a group too small to be a cluster is noise.
#[test]
fn unjoined_groups_join_at_their_distance() {
    let mut x = Vec::new();
    for (g, count) in [(0.0f32, 60), (1000.0, 60), (-1000.0, 6), (40.0, 60)] {
        for i in 0..count {
            let t = i as f32 / count as f32;
            x.extend_from_slice(&[g + t, g + (t * 7.0).sin() * 0.1]);
        }
    }
    let v = Vectors::new(&x, 2, Metric::Euclidean).unwrap();
    let p = HdbscanParams {
        min_cluster_size: Some(10),
        min_samples: Some(4),
        graph_neighbors: Some(4),
        path: HdbscanPath::Graph,
        ..Default::default()
    };
    let c = run(&v, &p);
    let e = run(&v, &HdbscanParams { path: HdbscanPath::Exact, ..p.clone() });
    // Same labels; with 4 neighbours a few edges inside a group differ from the exact tree's.
    assert_eq!(c.labels, e.labels);
    let ratio = c.spanning_tree_weight / e.spanning_tree_weight;
    assert!((1.0 - 1e-6..=1.01).contains(&ratio), "{ratio}");
    assert_eq!(c.labels.n_clusters(), 3, "{:?}", ids(&c.labels));
    assert!((120..126).all(|i| c.labels.get(i) == Label::Noise));
}

/// Parameter errors, never panics.
#[test]
fn graph_parameters() {
    let (x, d) = fixture("moons");
    let v = Vectors::new(&x, d, Metric::Euclidean).unwrap();
    let ctl = Control::default();
    let p = HdbscanParams { graph_neighbors: Some(8), path: HdbscanPath::Graph, ..Default::default() };
    assert!(matches!(hdbscan(&v, &p, &ctl), Err(Error::InvalidParam { name: "graph_neighbors", .. })));
    // min_samples - 1 neighbours is enough; more than the points is clamped.
    for k in [9, 100_000] {
        let p = HdbscanParams { graph_neighbors: Some(k), path: HdbscanPath::Graph, ..Default::default() };
        assert_eq!(hdbscan(&v, &p, &ctl).unwrap().labels.len(), v.len());
    }
    // Tiny inputs on the graph path.
    let data = [0.0f32, 0.0, 1.0, 0.0, 0.0, 1.0];
    let v = Vectors::new(&data, 2, Metric::Euclidean).unwrap();
    let p = HdbscanParams { min_cluster_size: Some(2), path: HdbscanPath::Graph, ..Default::default() };
    assert_eq!(hdbscan(&v, &p, &ctl).unwrap().labels.len(), 3);
    // Two distinct points of 10 copies each: the weight a core distance can reach is 20 under `All`, 11
    // under `OwnOnce` (one own row and the other point's 10) and 2 under `Distinct`.
    let mut data = [0.0f32, 0.0].repeat(10);
    data.extend([5.0f32, 5.0].repeat(10));
    let v = Vectors::new(&data, 2, Metric::Euclidean).unwrap();
    for (rule, reach) in [(CoreWeights::All, 20), (CoreWeights::OwnOnce, 11), (CoreWeights::Distinct, 2)] {
        for path in [HdbscanPath::Exact, HdbscanPath::Graph] {
            for ms in [2, 11, 15] {
                let p = HdbscanParams { min_cluster_size: Some(ms), core_weights: rule, path, ..Default::default() };
                let r = hdbscan(&v, &p, &ctl);
                if ms <= reach {
                    assert_eq!(r.unwrap().labels.len(), 20, "{rule:?} {path:?} {ms}");
                } else {
                    assert_eq!(r, Err(Error::TooFewPoints { need: ms, got: reach }), "{rule:?} {path:?} {ms}");
                }
            }
        }
    }
}

/// Rows repeated many times: under `All` each heavy row has core distance 0 and breaks up the clusters
/// above it (S6's measurement); `OwnOnce` and `Distinct` keep the clustering of the rows without copies.
/// Exact and graph paths agree under every rule.
#[test]
fn heavy_duplicates_by_rule() {
    let (x, d) = fixture("blobs");
    let n = x.len() / d;
    let mut expanded = x.clone();
    for i in (7..n).step_by(150) {
        for _ in 0..11 {
            expanded.extend_from_slice(&x[i * d..(i + 1) * d]);
        }
    }
    let plain = Vectors::new(&x, d, Metric::Euclidean).unwrap();
    let base = run(&plain, &HdbscanParams::default());
    let v = Vectors::new(&expanded, d, Metric::Euclidean).unwrap();
    let rows = expanded.len() / d;
    for rule in [CoreWeights::All, CoreWeights::OwnOnce, CoreWeights::Distinct] {
        let e = run(&v, &HdbscanParams { core_weights: rule, path: HdbscanPath::Exact, ..Default::default() });
        let g = run(&v, &HdbscanParams { core_weights: rule, path: HdbscanPath::Graph, ..Default::default() });
        let first: Vec<u32> = ids(&e.labels)[..n].to_vec();
        let a = ari(&first, &ids(&base.labels));
        let eg = ari(&ids(&e.labels), &ids(&g.labels));
        eprintln!(
            "blobs + 11 copies of every 150th row ({rows} rows), {rule:?}: {} clusters, noise {}; ARI against \
             blobs without copies {a:.4}; graph path {} clusters, ARI to exact {eg:.4} (without copies: {} \
             clusters, noise {})",
            e.labels.n_clusters(),
            e.labels.noise().len(),
            g.labels.n_clusters(),
            base.labels.n_clusters(),
            base.labels.noise().len()
        );
        assert!(eg >= 0.95, "{rule:?}: graph against exact {eg}");
        if rule == CoreWeights::All {
            assert!(e.labels.n_clusters() > base.labels.n_clusters() + 5);
        } else {
            assert!(a >= 0.95, "{rule:?}: {a}");
        }
    }
}

// ---------- the clustering space (spec 9.2, 9.4), on real vectors ----------

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|s| !s.is_empty())
}

/// Share of the clustered rows' input-space neighbours that sit in the same cluster: a check of the
/// clusters against the original vectors, independent of the space they were found in.
fn neighbor_agreement(g: &rzn_cluster::KnnGraph, labels: &Labels) -> f64 {
    let (mut same, mut all) = (0u64, 0u64);
    for i in 0..g.len() {
        let Label::Cluster(c) = labels.get(g.row(i).unwrap() as usize) else { continue };
        for &j in g.neighbors(i) {
            all += 1;
            same += u64::from(labels.get(g.row(j as usize).unwrap() as usize) == Label::Cluster(c));
        }
    }
    same as f64 / all.max(1) as f64
}

/// Connected pieces of a kNN graph.
fn pieces(g: &rzn_cluster::KnnGraph) -> usize {
    let mut parent: Vec<usize> = (0..g.len()).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for i in 0..g.len() {
        for &j in g.neighbors(i) {
            let (a, b) = (find(&mut parent, i), find(&mut parent, j as usize));
            parent[a] = b;
        }
    }
    (0..g.len()).filter(|&i| find(&mut parent, i) == i).count()
}

fn summary(c: &Clustering) -> (usize, f64, f64) {
    let n = c.labels.len();
    let excluded = (0..n).filter(|&i| c.labels.get(i) == Label::Excluded).count();
    let scored = (n - excluded) as f64;
    let largest = (0..c.labels.n_clusters() as u32).map(|k| c.labels.members(k).len()).max().unwrap_or(0);
    (c.labels.n_clusters(), c.labels.noise().len() as f64 / scored, largest as f64 / scored)
}

/// Spec S7 / question 9.2 and 9.4: kNN, then a 5-D layout (`min_dist` 0) or the 2-D map (`min_dist` 0.1),
/// then HDBSCAN, over several seeds; noise share, cluster count, largest cluster, input-space neighbour
/// agreement, and seed-to-seed ARI, for each duplicate-weight rule and selection. One kNN graph (seed 0)
/// is shared by every run; the seed varies the layout.
#[test]
#[ignore]
fn clustering_space() {
    let Some(path) = env("RZN_S7_DATA") else {
        eprintln!("set RZN_S7_DATA to a raw f32 file");
        return;
    };
    let dim: usize = env("RZN_S7_DIM").map(|s| s.parse().unwrap()).unwrap_or(768);
    let seeds: Vec<u64> =
        env("RZN_S7_SEEDS").unwrap_or_else(|| "0,1,2".into()).split(',').map(|s| s.parse().unwrap()).collect();
    let mcs: Vec<usize> =
        env("RZN_S7_MCS").unwrap_or_else(|| "10".into()).split(',').map(|s| s.parse().unwrap()).collect();
    let bytes = std::fs::read(&path).unwrap();
    let x: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    drop(bytes);
    let v = Vectors::new(&x, dim, Metric::Cosine).unwrap();
    let r = v.report();
    let w = v.weights();
    let heavy = |t: u32| w.iter().filter(|&&x| x >= t).count();
    eprintln!(
        "{} rows, {} kept nodes, {} excluded, largest weight {}, nodes with weight >= 2: {}, >= 10: {}, >= 25: {}",
        r.rows,
        r.kept,
        r.excluded.len(),
        w.iter().max().unwrap(),
        heavy(2),
        heavy(10),
        heavy(25)
    );
    let t = Instant::now();
    let g = knn_graph(&v, &KnnParams::default(), &Control::default()).unwrap();
    eprintln!("kNN graph (k 15): {:.1} s", t.elapsed().as_secs_f64());

    let only = |var: &str, name: &str| env(var).is_none_or(|v| v.split(',').any(|x| name.starts_with(x)));
    let spaces = [
        ("5-D min_dist 0", LayoutParams { dim: 5, min_dist: 0.0, ..Default::default() }),
        ("2-D min_dist 0.1", LayoutParams::default()),
    ];
    let rules: Vec<CoreWeights> = [CoreWeights::All, CoreWeights::OwnOnce, CoreWeights::Distinct]
        .into_iter()
        .filter(|r| only("RZN_S7_RULES", &format!("{r:?}")))
        .collect();
    let selections = [Selection::ExcessOfMass, Selection::Leaf];
    for (space, lp) in spaces.iter().filter(|(s, _)| only("RZN_S7_SPACES", s)) {
        // labels[config][seed]
        let mut runs: Vec<(String, Vec<Labels>)> = Vec::new();
        for &seed in &seeds {
            let c = Control { seed, ..Default::default() };
            let t = Instant::now();
            let map = layout(&v, &g, lp, &c).unwrap();
            let lt = t.elapsed().as_secs_f64();
            let pts = map.as_vectors().unwrap();
            let lg = knn_graph(&pts, &KnnParams { k: 20, ..Default::default() }, &c).unwrap();
            eprintln!(
                "{space} seed {seed}: layout {lt:.1} s, {} nodes on the layout, {} pieces in its 20-NN graph",
                pts.report().kept,
                pieces(&lg)
            );
            if seed == seeds[0] && env("RZN_S7_EXACT").is_some() {
                let p = HdbscanParams { core_weights: rules[0], ..Default::default() };
                let t = Instant::now();
                let e = hdbscan(&pts, &HdbscanParams { path: HdbscanPath::Exact, ..p.clone() }, &c).unwrap();
                let et = t.elapsed().as_secs_f64();
                let g = hdbscan(&pts, &HdbscanParams { path: HdbscanPath::Graph, ..p.clone() }, &c).unwrap();
                eprintln!(
                    "  EXACT-CHECK {space} seed {seed} {:?}: exact {et:.1} s, {} clusters, noise {}; graph {} clusters, \
                     noise {}; ARI {:.4}; weight ratio {:.6}",
                    rules[0],
                    e.labels.n_clusters(),
                    e.labels.noise().len(),
                    g.labels.n_clusters(),
                    g.labels.noise().len(),
                    ari(&ids(&e.labels), &ids(&g.labels)),
                    g.spanning_tree_weight / e.spanning_tree_weight
                );
            }
            let mut idx = 0;
            for &m in &mcs {
                for &rule in &rules {
                    for sel in selections {
                        let p = HdbscanParams {
                            min_cluster_size: Some(m),
                            core_weights: rule,
                            selection: sel,
                            ..Default::default()
                        };
                        let t = Instant::now();
                        let cl = hdbscan(&pts, &p, &c).unwrap();
                        let ht = t.elapsed().as_secs_f64();
                        let (k, noise, largest) = summary(&cl);
                        let agree = neighbor_agreement(&g, &cl.labels);
                        let tag = format!("mcs {m} {rule:?} {sel:?}");
                        eprintln!(
                            "  {space} seed {seed} {tag}: {k} clusters, noise {:.1}%, largest {:.1}%, input-space \
                             neighbour agreement {agree:.3}, {ht:.1} s",
                            noise * 100.0,
                            largest * 100.0
                        );
                        if runs.len() <= idx {
                            runs.push((tag, Vec::new()));
                        }
                        runs[idx].1.push(cl.labels);
                        idx += 1;
                    }
                }
            }
        }
        for (tag, labels) in &runs {
            let mut aris = Vec::new();
            let mut aris_nn = Vec::new();
            for a in 0..labels.len() {
                for b in a + 1..labels.len() {
                    let s = compare(&labels[a], &labels[b]).unwrap();
                    aris.push(s.ari);
                    aris_nn.push(s.ari_without_noise);
                }
            }
            let fmt = |v: &[f64]| v.iter().map(|x| format!("{x:.3}")).collect::<Vec<_>>().join(" ");
            eprintln!("SEED-ARI {space} {tag}: ARI {} | without noise {}", fmt(&aris), fmt(&aris_nn));
        }
    }
}

/// Timing of the graph path on `RZN_S7_TIMING_N` points (default 1,000,000) of a 5-D mixture of 2,000
/// Gaussians, default parameters. Run with `--ignored --nocapture`.
#[test]
#[ignore]
fn graph_timing() {
    let n: usize = env("RZN_S7_TIMING_N").map(|s| s.parse().unwrap()).unwrap_or(1_000_000);
    let (x, _) = common::mixture(n, 5, 2000, 0.05, 3);
    let v = Vectors::new(&x, 5, Metric::Euclidean).unwrap();
    let t = Instant::now();
    let g = knn_graph(&v, &KnnParams { k: 20, ..Default::default() }, &Control::default()).unwrap();
    let kt = t.elapsed().as_secs_f64();
    let pieces = pieces(&g);
    drop(g);
    let t = Instant::now();
    let c = run(&v, &HdbscanParams::default());
    eprintln!(
        "{n} x 5: kNN graph alone (k 20) {kt:.1} s, {pieces} pieces; graph-path HDBSCAN (kNN included) {:.1} s, {} \
         clusters, noise {}",
        t.elapsed().as_secs_f64(),
        c.labels.n_clusters(),
        c.labels.noise().len()
    );
}
