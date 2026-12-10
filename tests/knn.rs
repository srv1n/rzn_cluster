//! Spec 6.2 kNN bars: exact against scikit-learn brute force; partitioned against the crate's exact graph.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use rzn_cluster::{Control, Error, KnnGraph, KnnMethod, KnnParams, Metric, Vectors, knn_graph};
use std::sync::atomic::{AtomicBool, Ordering};

const K: usize = 15;

/// Recall of `ours` against reference lists (both per node, node ids): plain, and counting a neighbour as
/// right when it is no farther than the reference's k-th neighbour (distance ties).
fn recall(ours: &KnnGraph, ref_ids: &[u32], ref_dist: &[f32], k: usize) -> (f64, f64) {
    let (mut hit, mut tie_hit, mut total) = (0usize, 0usize, 0usize);
    for i in 0..ours.len() {
        let want = &ref_ids[i * k..(i + 1) * k];
        let kth = ref_dist[(i + 1) * k - 1];
        for (&j, &dj) in ours.neighbors(i).iter().zip(ours.distances(i)) {
            let exact = want.contains(&j);
            hit += exact as usize;
            tie_hit += (exact || dj <= kth * (1.0 + 1e-4) + 1e-6) as usize;
        }
        total += k;
    }
    (hit as f64 / total as f64, tie_hit as f64 / total as f64)
}

fn flat(g: &KnnGraph) -> (Vec<u32>, Vec<f32>) {
    let mut ids = Vec::new();
    let mut d = Vec::new();
    for i in 0..g.len() {
        let mut row = g.neighbors(i).to_vec();
        let mut dr = g.distances(i).to_vec();
        row.resize(g.k(), u32::MAX);
        dr.resize(g.k(), f32::INFINITY);
        ids.extend(row);
        d.extend(dr);
    }
    (ids, d)
}

fn graph(v: &Vectors, p: KnnParams) -> KnnGraph {
    knn_graph(v, &p, &Control::default()).unwrap()
}

fn exact_params() -> KnnParams {
    KnnParams { k: K, method: KnnMethod::Exact, ..Default::default() }
}

fn partitioned_params() -> KnnParams {
    KnnParams { k: K, method: KnnMethod::Partitioned, ..Default::default() }
}

/// Exact kNN: same neighbour sets as scikit-learn `NearestNeighbors(algorithm="brute")`; recall at least
/// 0.999 allowing distance ties.
fn exact_bar(name: &str, metric: Metric) {
    let (x, n, d) = f32s(name);
    let (ref_ids, _, _) = u32s(&format!("{name}_knn_ids"));
    let (ref_d, _, _) = f32s(&format!("{name}_knn_dist"));
    let v = Vectors::new(&x, d, metric).unwrap();
    assert_eq!(v.report().kept as usize, n, "fixture must have no excluded or duplicate rows");
    let g = graph(&v, exact_params());
    let (plain, ties) = recall(&g, &ref_ids, &ref_d, K);
    let max_err = (0..n)
        .flat_map(|i| {
            let (gd, rd) = (g.distances(i), &ref_d[i * K..(i + 1) * K]);
            gd.iter().zip(rd).map(|(a, b)| (a - b).abs() / b.max(1e-3)).collect::<Vec<_>>()
        })
        .fold(0f32, f32::max);
    eprintln!("{name}: exact recall {plain:.5}, allowing ties {ties:.5}, worst relative distance error {max_err:.2e}");
    assert!(ties >= 0.999, "{name}: exact recall {ties}");
    assert!(max_err < 1e-3, "{name}: distance error {max_err}");
}

#[test]
fn exact_matches_sklearn_blobs_sep() {
    exact_bar("blobs_sep", Metric::Euclidean);
}

#[test]
fn exact_matches_sklearn_blobs_hard() {
    exact_bar("blobs_hard", Metric::Euclidean);
}

#[test]
fn exact_matches_sklearn_digits() {
    exact_bar("digits", Metric::Euclidean);
}

#[test]
fn exact_matches_sklearn_cosine() {
    exact_bar("cosine", Metric::Cosine);
}

/// Partitioned kNN: recall at k = 15 at least 0.90 against the crate's exact graph.
fn partitioned_bar(name: &str, x: &[f32], d: usize, metric: Metric) -> f64 {
    let v = Vectors::new(x, d, metric).unwrap();
    let exact = graph(&v, exact_params());
    let (ids, dist) = flat(&exact);
    let part = graph(&v, partitioned_params());
    let cells = part.cells().unwrap().iter().max().unwrap() + 1;
    let (plain, ties) = recall(&part, &ids, &dist, K);
    eprintln!("{name}: n {}, {cells} cells, partitioned recall {plain:.4} (ties {ties:.4})", v.len());
    assert!(plain >= 0.90, "{name}: partitioned recall {plain}");
    plain
}

#[test]
fn partitioned_recall_on_fixtures() {
    for (name, metric) in [
        ("blobs_sep", Metric::Euclidean),
        ("blobs_hard", Metric::Euclidean),
        ("digits", Metric::Euclidean),
        ("cosine", Metric::Cosine),
    ] {
        let (x, _, d) = f32s(name);
        partitioned_bar(name, &x, d, metric);
    }
}

#[test]
fn partitioned_recall_on_synthetic_topics() {
    // Stand-ins for embeddings: many topics of unequal size, in 64 and 256 dimensions, both metrics.
    let (x, _) = mixture(20_000, 64, 300, 0.35, 11);
    partitioned_bar("mixture 20k x 64 euclidean", &x, 64, Metric::Euclidean);
    let (x, _) = mixture(20_000, 256, 500, 0.6, 12);
    partitioned_bar("mixture 20k x 256 cosine", &x, 256, Metric::Cosine);
}

#[test]
fn same_bytes_at_1_and_8_threads() {
    let (x, _) = mixture(6_000, 32, 60, 0.4, 5);
    let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let eight = rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap();
    for p in [exact_params(), partitioned_params(), KnnParams { dup_eps: 0.05, ..partitioned_params() }] {
        for metric in [Metric::Euclidean, Metric::Cosine] {
            let run = || graph(&Vectors::new(&x, 32, metric).unwrap(), p.clone());
            assert_eq!(one.install(run), eight.install(run), "{p:?} {metric:?}");
        }
    }
}

/// S19: NN-Descent on the cell search's lists. Over several batches of local joins (more than 32,768
/// nodes), at two pools, the bytes do not depend on the thread count, and the descent lifts recall over the cell search
/// alone at the same probes.
#[test]
fn descent_same_bytes_over_batches_and_lifts_recall() {
    let (n, d) = (40_000, 24);
    let (x, _) = mixture(n, d, 400, 0.6, 21);
    let v = Vectors::new(&x, d, Metric::Cosine).unwrap();
    let p = KnnParams { k: K, method: KnnMethod::Partitioned, probes: 1, pool: 24, ..Default::default() };
    let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let eight = rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap();
    let g = eight.install(|| graph(&v, p.clone()));
    assert_eq!(one.install(|| graph(&v, p.clone())), g);
    // A pool wider than the descent's default.
    let wide = KnnParams { pool: 64, ..p.clone() };
    assert_eq!(one.install(|| graph(&v, wide.clone())), eight.install(|| graph(&v, wide.clone())));
    let (ids, dist) = flat(&graph(&v, exact_params()));
    let (searched, _) = recall(&graph(&v, KnnParams { refine: 0, ..p.clone() }), &ids, &dist, K);
    let (descended, _) = recall(&g, &ids, &dist, K);
    eprintln!("40k x 24 cosine, 1 probe: cell search alone {searched:.4}, with the descent (pool 24) {descended:.4}");
    assert!(descended > searched && descended >= 0.95, "{searched} -> {descended}");
}

#[test]
fn from_parts_round_trip_and_mapping() {
    let (x, n, d) = f32s("blobs_sep");
    let v = Vectors::new(&x, d, Metric::Euclidean).unwrap();
    let g = graph(&v, exact_params());
    let (ids, dist) = flat(&g);
    // Node ids equal row ids here (no excluded or duplicate rows).
    let rebuilt = KnnGraph::from_parts(&v, K, &ids, &dist).unwrap();
    assert_eq!(rebuilt, g);
    // With an excluded row and a duplicate: neighbours pointing at them are dropped or mapped.
    let mut y = x[..20 * d].to_vec();
    y[3 * d] = f32::NAN;
    let dup: Vec<f32> = y[..d].to_vec();
    y[7 * d..8 * d].copy_from_slice(&dup);
    let v = Vectors::new(&y, d, Metric::Euclidean).unwrap();
    let mut parts = vec![u32::MAX; 20 * 3];
    let mut pd = vec![f32::INFINITY; 20 * 3];
    parts[0..3].copy_from_slice(&[3, 7, 5]); // row 0: excluded row, its own duplicate, row 5
    pd[0..3].copy_from_slice(&[0.1, 0.0, 0.5]);
    parts[3..6].copy_from_slice(&[7, 2, 0]); // row 1: row 7 is row 0's duplicate
    pd[3..6].copy_from_slice(&[0.3, 0.2, 0.3]);
    let g = KnnGraph::from_parts(&v, 3, &parts, &pd).unwrap();
    assert_eq!(g.len(), 18);
    assert_eq!(g.neighbors(0), &[v.kept_index(5).unwrap() as u32]);
    assert_eq!(g.neighbors(1), &[2, 0]);
    assert_eq!(g.distances(1), &[0.2, 0.3]);
    assert!(matches!(KnnGraph::from_parts(&v, 3, &parts[..5], &pd), Err(Error::LengthMismatch { .. })));
    parts[0] = 99;
    assert!(matches!(KnnGraph::from_parts(&v, 3, &parts, &pd), Err(Error::InvalidParam { .. })));
    let _ = n;
}

/// Near duplicates within `dup_eps` collapse onto the earlier row with its weight, and every list that lost
/// a neighbour is searched again: the result equals the exact graph of the data without those rows.
#[test]
fn near_duplicates_collapse_and_repair() {
    let (x, n, d) = f32s("blobs_sep");
    let mut g = Gen(77);
    let mut y = x.clone();
    let mut planted = Vec::new();
    for i in (0..n).step_by(10) {
        let src = (i * 7 + 3) % n;
        if src >= i {
            continue;
        }
        let row: Vec<f32> = x[src * d..(src + 1) * d].iter().map(|&a| a + (g.next() - 0.5) * 1e-3).collect();
        y[i * d..(i + 1) * d].copy_from_slice(&row);
        planted.push((i as u32, src as u32));
    }
    let planted_rows: Vec<u32> = planted.iter().map(|p| p.0).collect();
    for method in [KnnMethod::Exact, KnnMethod::Partitioned] {
        let v = Vectors::new(&y, d, Metric::Euclidean).unwrap();
        let p = KnnParams { k: K, method, dup_eps: 0.01, ..Default::default() };
        let gr = graph(&v, p);
        assert_eq!(gr.near_duplicates(), &planted[..], "{method:?}");
        assert_eq!(gr.len(), n - planted.len());
        for &(row, rep) in &planted {
            let node = gr.node_of_row(row as usize).unwrap();
            assert_eq!(gr.row(node), Some(rep));
            assert!(gr.weight(node).unwrap() >= 2);
        }
        // No list points at a collapsed row.
        for i in 0..gr.len() {
            for &j in gr.neighbors(i) {
                assert!(!planted_rows.contains(&gr.row(j as usize).unwrap()));
            }
        }
        // Compare with the exact graph of the remaining rows.
        let rest: Vec<f32> = (0..n)
            .filter(|i| !planted_rows.contains(&(*i as u32)))
            .flat_map(|i| y[i * d..(i + 1) * d].to_vec())
            .collect();
        let rv = Vectors::new(&rest, d, Metric::Euclidean).unwrap();
        let want = graph(&rv, exact_params());
        let (ids, dist) = flat(&want);
        let (plain, ties) = recall(&gr, &ids, &dist, K);
        eprintln!(
            "{method:?}: after collapse, recall against the exact graph without the planted rows {plain:.4} (ties {ties:.4})"
        );
        if method == KnnMethod::Exact {
            assert!(ties >= 0.999);
        } else {
            assert!(plain >= 0.90);
        }
    }
}

#[test]
fn zero_distance_pairs_are_counted() {
    // Under cosine, a row and twice that row are distinct bytes at distance 0.
    let (x, _, d) = f32s("cosine");
    let mut y = x[..200 * d].to_vec();
    for t in 0..d {
        y[10 * d + t] = 2.0 * y[t];
    }
    let v = Vectors::new(&y, d, Metric::Cosine).unwrap();
    let g = graph(&v, exact_params());
    assert!(g.zero_distance_pairs() >= 2);
    let g = graph(&v, KnnParams { dup_eps: 1e-6, ..exact_params() });
    assert_eq!(g.near_duplicates(), &[(10, 0)]);
}

#[test]
fn bad_parameters_and_degenerate_inputs() {
    let (x, _, d) = f32s("digits");
    let v = Vectors::new(&x, d, Metric::Euclidean).unwrap();
    let c = Control::default();
    for p in [
        KnnParams { k: 0, ..Default::default() },
        KnnParams { cells: Some(0), ..Default::default() },
        KnnParams { dup_eps: f32::NAN, ..Default::default() },
        KnnParams { dup_eps: -1.0, ..Default::default() },
        KnnParams { cell_factor: 0.0, ..Default::default() },
    ] {
        assert!(matches!(knn_graph(&v, &p, &c), Err(Error::InvalidParam { .. })), "{p:?}");
    }
    // Fewer than k + 1 distinct rows.
    let same = vec![1.0f32; 40 * 4];
    let v = Vectors::new(&same, 4, Metric::Euclidean).unwrap();
    assert!(matches!(knn_graph(&v, &KnnParams::default(), &c), Err(Error::TooFewPoints { need: 16, got: 1 })));
    let v = Vectors::new(&[], 4, Metric::Euclidean).unwrap();
    assert!(matches!(knn_graph(&v, &KnnParams::default(), &c), Err(Error::TooFewPoints { .. })));
    // Exactly k + 1 rows, more cells and probes than rows.
    let few: Vec<f32> = (0..16 * 3).map(|i| (i * i % 17) as f32).collect();
    let v = Vectors::new(&few, 3, Metric::Euclidean).unwrap();
    let p = KnnParams { method: KnnMethod::Partitioned, cells: Some(100), probes: 1000, ..Default::default() };
    let g = knn_graph(&v, &p, &c).unwrap();
    assert!((0..g.len()).all(|i| g.neighbors(i).len() == 15));
}

#[test]
fn cancel_and_progress() {
    let (x, _) = mixture(5_000, 16, 40, 0.4, 3);
    let v = Vectors::new(&x, 16, Metric::Euclidean).unwrap();
    let flag = AtomicBool::new(true);
    let c = Control { cancel: Some(&flag), ..Default::default() };
    assert_eq!(knn_graph(&v, &exact_params(), &c).unwrap_err(), Error::Cancelled);
    assert_eq!(knn_graph(&v, &partitioned_params(), &c).unwrap_err(), Error::Cancelled);
    flag.store(false, Ordering::Relaxed);
    let seen = std::sync::Mutex::new(Vec::new());
    let cb = |p: rzn_cluster::Progress| seen.lock().unwrap().push(p);
    let c = Control { progress: Some(&cb), ..Default::default() };
    knn_graph(&v, &partitioned_params(), &c).unwrap();
    let seen = seen.into_inner().unwrap();
    for stage in [rzn_cluster::Stage::Partition, rzn_cluster::Stage::Neighbors] {
        let s: Vec<_> = seen.iter().filter(|p| p.stage == stage).collect();
        assert!(!s.is_empty());
        assert!(s.windows(2).all(|w| w[0].done <= w[1].done));
        assert_eq!(s.last().unwrap().done, s.last().unwrap().total);
    }
}
