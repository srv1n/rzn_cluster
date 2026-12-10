#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use super::search::{Fitted, neighbours};
use super::*;
use crate::data::Metric;
use crate::knn::{KnnMethod, KnnParams, knn_graph};
use crate::rng::Rng;
use rayon::prelude::*;

/// Rows from `topics` Gaussian topics on the unit sphere's neighbourhood (cosine data).
fn topics(n: usize, d: usize, topics: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::stream(seed, 0, 0);
    let mut normal = || crate::layout::init::normal(&mut rng) as f32;
    let centres: Vec<f32> = (0..topics * d).map(|_| normal()).collect();
    let mut out = Vec::with_capacity(n * d);
    for i in 0..n {
        let t = (i * 7919) % topics;
        for j in 0..d {
            out.push(centres[t * d + j] + 0.6 * normal());
        }
    }
    out
}

/// Recall at 15 of the cell search against the exact search of the same model, on 20,000 fitted and
/// 2,000 new cosine rows of 200 overlapping topics; recorded in `docs/ALGORITHMS.md`, no spec bar.
#[test]
fn cell_search_recall() {
    let (n, m, d, k) = (20_000, 2_000, 32, 15);
    let x = topics(n, d, 200, 1);
    let xn = topics(m, d, 200, 2);
    let c = Control::default();
    let v = Vectors::new(&x, d, Metric::Cosine).unwrap();
    let q = Vectors::new(&xn, d, Metric::Cosine).unwrap();
    let g = knn_graph(&v, &KnnParams { k, method: KnnMethod::Partitioned, ..Default::default() }, &c).unwrap();
    let map = Layout { dim: 2, coords: vec![0.0; n * 2] };
    let labels = Labels::from_labels(&vec![crate::data::Label::Noise; n]).unwrap();
    let model = MapModel::new(&v, &g, &map, &labels, &vec![0.0; n], &ModelParams::default(), &c).unwrap();
    let mut parts = model.clone().into_parts();
    parts.cell_of.clear();
    parts.centroids.clear();
    let exact_model = MapModel::from_parts(parts).unwrap();
    let kept: Vec<u32> = (0..n as u32).collect();
    let (ei, _) = neighbours(&Fitted { model: &exact_model, v: &v, kept_of_node: &kept }, &q, k, 0, &c).unwrap();
    let mut last = 0.0;
    for probes in [2usize, 4, 8, 16, 32] {
        let t = std::time::Instant::now();
        let (ci, _) = neighbours(&Fitted { model: &model, v: &v, kept_of_node: &kept }, &q, k, probes, &c).unwrap();
        let secs = t.elapsed().as_secs_f64();
        let hits: usize = (0..m)
            .into_par_iter()
            .map(|i| ci[i * k..(i + 1) * k].iter().filter(|j| ei[i * k..(i + 1) * k].contains(j)).count())
            .sum();
        let recall = hits as f64 / (m * k) as f64;
        eprintln!(
            "probes {probes}: recall at {k} {recall:.4} over {} cells, {:.1} us per row",
            model.n_cells(),
            secs * 1e6 / m as f64
        );
        assert!(recall >= last, "recall falls with more probes");
        if probes == 8 {
            assert!(recall >= 0.8, "{recall}");
        }
        last = recall;
    }
}
