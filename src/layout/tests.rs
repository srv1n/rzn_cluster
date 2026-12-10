//! Spec 6.2 bars for the crate-internal parts of the layout, against fixtures from umap-learn
//! (`tests/reference/layout/make_layout_fixtures.py`): fuzzy graph and curve fit.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use super::{curve, fuzzy};
use crate::control::Control;
use crate::data::{Metric, Vectors};
use crate::knn::KnnGraph;
use std::path::PathBuf;

fn read(path: &str) -> (Vec<u8>, String) {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/reference").join(path);
    let bytes = std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    let nl = bytes.iter().position(|&b| b == b'\n').unwrap();
    let kind = std::str::from_utf8(&bytes[..nl]).unwrap().split_whitespace().next().unwrap().to_string();
    (bytes[nl + 1..].to_vec(), kind)
}

fn f32s(path: &str) -> Vec<f32> {
    let (b, kind) = read(path);
    assert_eq!(kind, "f32");
    b.chunks_exact(4).map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect()
}

fn u32s(path: &str) -> Vec<u32> {
    let (b, kind) = read(path);
    assert_eq!(kind, "u32");
    b.chunks_exact(4).map(|x| u32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect()
}

/// Fuzzy graph: same edges as `umap.umap_.fuzzy_simplicial_set` on the same kNN input, weights within
/// 1e-4.
fn fuzzy_bar(name: &str, dim: usize, metric: Metric) {
    let x = f32s(&format!("data/{name}.bin"));
    let v = Vectors::new(&x, dim, metric).unwrap();
    let n = v.len();
    assert_eq!(v.report().kept as usize, n);
    let ids = u32s(&format!("data/{name}_knn_ids.bin"));
    let dist = f32s(&format!("data/{name}_knn_dist.bin"));
    let k = ids.len() / n;
    let g = KnnGraph::from_parts(&v, k, &ids, &dist).unwrap();
    let f = fuzzy::fuzzy_graph(&g, &Control::default()).unwrap();
    let off = u32s(&format!("layout/{name}_fuzzy_offsets.bin"));
    let cols = u32s(&format!("layout/{name}_fuzzy_cols.bin"));
    let vals = f32s(&format!("layout/{name}_fuzzy_vals.bin"));
    assert_eq!(f.len(), n);
    let mut worst = 0f32;
    for i in 0..n {
        let (oc, ow) = f.row(i);
        let (a, b) = (off[i] as usize, off[i + 1] as usize);
        assert_eq!(oc, &cols[a..b], "{name}: edges of node {i}");
        for (x, y) in ow.iter().zip(&vals[a..b]) {
            worst = worst.max((x - y).abs());
        }
    }
    eprintln!("{name}: fuzzy graph {} edges, identical edge sets, worst weight difference {worst:.2e}", f.cols.len());
    assert!(worst <= 1e-4, "{name}: weight difference {worst}");
}

#[test]
fn fuzzy_graph_matches_umap_digits() {
    fuzzy_bar("digits", 64, Metric::Euclidean);
}

#[test]
fn fuzzy_graph_matches_umap_cosine() {
    fuzzy_bar("cosine", 128, Metric::Cosine);
}

/// Curve: both parameters within 1e-3 of `umap.umap_.find_ab_params` over a grid of `min_dist` and
/// `spread`.
#[test]
fn curve_matches_umap_grid() {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/reference/layout/curve.txt");
    let text = std::fs::read_to_string(p).unwrap();
    let (mut worst_a, mut worst_b, mut count) = (0f64, 0f64, 0);
    for line in text.lines() {
        let v: Vec<f64> = line.split_whitespace().map(|x| x.parse().unwrap()).collect();
        let c = curve::fit(v[0] as f32, v[1] as f32);
        let (da, db) = ((c.a as f64 - v[2]).abs(), (c.b as f64 - v[3]).abs());
        assert!(
            da <= 1e-3 && db <= 1e-3,
            "min_dist {} spread {}: ours {c:?}, umap-learn a {} b {}",
            v[0],
            v[1],
            v[2],
            v[3]
        );
        worst_a = worst_a.max(da);
        worst_b = worst_b.max(db);
        count += 1;
    }
    eprintln!("curve: {count} (min_dist, spread) pairs, worst difference a {worst_a:.2e}, b {worst_b:.2e}");
    assert_eq!(count, 36);
}

/// The path `place` (S12) uses: reference points fixed, each moving point keyed by its own stream. A new
/// point with edges to one cluster of fixed points ends inside that cluster, and the result does not
/// depend on which other points move with it.
#[test]
fn epochs_with_fixed_reference_points() {
    use super::optimize::{Problem, Schedule, run};
    use super::{Optimizer, fuzzy::FuzzyGraph};
    use crate::control::Stage;
    // Two fixed clusters of 50 points at x = 0 and x = 20 (rows 0 to 99), in a background of 2,000 points
    // spread over a 100 by 100 square, so most negative samples are far away, as in a real map.
    let mut tail = Vec::new();
    for i in 0..100 {
        let base = if i < 50 { 0.0 } else { 20.0 };
        tail.extend_from_slice(&[base + (i % 7) as f32 * 0.1, (i % 5) as f32 * 0.1]);
    }
    let mut rng = crate::rng::Rng::stream(5, 0, 0);
    for _ in 0..4000 {
        tail.push(rng.f32() * 100.0 - 40.0);
    }
    let before = tail.clone();
    // Point 0 has edges to the first cluster, point 1 to the second; both start in the middle.
    let graph = FuzzyGraph { offsets: vec![0, 10, 20], cols: (0..10).chain(50..60).collect(), weights: vec![1.0; 20] };
    let schedule =
        Schedule { epochs: 100, learning_rate: 1.0, repulsion: 1.0, negative_rate: 5, optimizer: Optimizer::Sgd };
    let curve = curve::fit(0.1, 1.0);
    let place = |head: &mut [f32], graph: &FuzzyGraph, keys: &[u64]| {
        let p = Problem { head, tail: Some(&tail), graph, max_weight: 1.0, keys: Some(keys), dim: 2 };
        run(p, curve, &schedule, 7, Stage::Place, &Control::default()).unwrap();
    };
    let mut both = vec![10.0, 0.0, 10.0, 0.0];
    place(&mut both, &graph, &[111, 222]);
    let near = |x: f32, y: f32, cx: f32| (x - cx).abs() < 2.0 && y.abs() < 2.0;
    assert!(near(both[0], both[1], 0.3) && near(both[2], both[3], 20.3), "{both:?}");
    // The second point alone, with the same key, lands on the same bytes.
    let single = FuzzyGraph { offsets: vec![0, 10], cols: (50..60).collect(), weights: vec![1.0; 10] };
    let mut one = vec![10.0, 0.0];
    place(&mut one, &single, &[222]);
    assert_eq!(one[0].to_bits(), both[2].to_bits());
    assert_eq!(one[1].to_bits(), both[3].to_bits());
    assert_eq!(tail, before);
}
