//! Spec S12: placing new rows (`place`), the model's parts, drift and staleness.
//!
//! - Spec 6.2 "Placement, layout": trustworthiness at 15 of the placed rows at least umap-learn
//!   `transform`'s minus 0.02, on the same split (fixtures from `tests/reference/place/`).
//! - Spec 6.3: placing is a pure function (batch A then B equals A and B together, at 1 and 8 threads);
//!   placing a fitted row returns its fitted coordinates and label.
//! - A model survives `into_parts` and `from_parts` with identical placements; drift merges exactly.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::Gen;
use rayon::prelude::*;
use rzn_cluster::{
    Control, Drift, Error, HardReason, HdbscanParams, KnnMethod, KnnParams, Label, Labels, Layout, LayoutParams,
    MapModel, Metric, ModelParams, PlaceParams, Placement, Progress, Reduction, Stage, StalenessThresholds, Vectors,
    hdbscan, knn_graph, layout, place, reduce, staleness,
};
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

const K: usize = 15;

// ---------- fixtures and measures ----------

fn f32s(dir: &str, name: &str) -> (Vec<f32>, usize, usize) {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/reference").join(dir).join(format!("{name}.bin"));
    let bytes = std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    let nl = bytes.iter().position(|&b| b == b'\n').unwrap();
    let h: Vec<&str> = std::str::from_utf8(&bytes[..nl]).unwrap().split_whitespace().collect();
    assert_eq!(h[0], "f32");
    let v = bytes[nl + 1..].chunks_exact(4).map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect();
    (v, h[1].parse().unwrap(), h[2].parse().unwrap())
}

fn expected(key: &str) -> Vec<f64> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/reference/place/expected.txt");
    let text = std::fs::read_to_string(p).unwrap();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(key).and_then(|r| r.strip_prefix(' ')) {
            return rest.split_whitespace().map(|x| x.parse().unwrap()).collect();
        }
    }
    panic!("no expectation {key}");
}

fn dist(a: &[f32], b: &[f32], metric: Metric) -> f64 {
    match metric {
        Metric::Euclidean => a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum::<f64>(),
        Metric::Cosine => {
            let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
            for (&x, &y) in a.iter().zip(b) {
                ab += x as f64 * y as f64;
                aa += x as f64 * x as f64;
                bb += y as f64 * y as f64;
            }
            1.0 - ab / (aa.sqrt() * bb.sqrt())
        }
    }
}

/// Trustworthiness at `k` with only `queries` as query rows; neighbours and ranks among all rows, ties by
/// index (the formula of `tests/reference/place/make_place_fixtures.py`).
fn trust(x: &[f32], d: usize, metric: Metric, emb: &[f32], queries: &[usize], k: usize) -> f64 {
    let n = x.len() / d;
    let penalty: f64 = queries
        .par_iter()
        .map(|&i| {
            let xi = &x[i * d..(i + 1) * d];
            let di: Vec<f64> =
                (0..n).map(|j| if j == i { f64::INFINITY } else { dist(xi, &x[j * d..(j + 1) * d], metric) }).collect();
            let ei = &emb[i * 2..i * 2 + 2];
            let mut de: Vec<(f64, usize)> =
                (0..n).filter(|&j| j != i).map(|j| (dist(ei, &emb[j * 2..j * 2 + 2], Metric::Euclidean), j)).collect();
            de.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            de[..k]
                .iter()
                .map(|&(_, j)| {
                    let rank = 1 + di.iter().enumerate().filter(|&(t, &v)| v < di[j] || (v == di[j] && t < j)).count();
                    (rank as f64 - k as f64).max(0.0)
                })
                .sum::<f64>()
        })
        .sum();
    let s = queries.len() as f64;
    1.0 - penalty * 2.0 / (s * k as f64 * (2.0 * n as f64 - 3.0 * k as f64 - 1.0))
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s[s.len() / 2]
}

fn rows(x: &[f32], d: usize, ids: &[usize]) -> Vec<f32> {
    ids.iter().flat_map(|&i| x[i * d..(i + 1) * d].iter().copied()).collect()
}

fn bits(p: &Placement) -> (Vec<u32>, Vec<Label>, Vec<u32>) {
    (
        p.map.coords.iter().map(|x| x.to_bits()).collect(),
        (0..p.labels.len()).map(|i| p.labels.get(i)).collect(),
        p.strength.iter().map(|x| x.to_bits()).collect(),
    )
}

/// A fitted map: graph, layout, exact HDBSCAN labels, model.
struct Fit<'a> {
    v: Vectors<'a>,
    map: Layout,
    labels: Labels,
    model: MapModel,
}

fn fit<'a>(
    x: &'a [f32],
    d: usize,
    metric: Metric,
    kp: &KnnParams,
    lp: &LayoutParams,
    seed: u64,
    cluster: bool,
) -> Fit<'a> {
    let c = Control { seed, ..Default::default() };
    let v = Vectors::new(x, d, metric).unwrap();
    let g = knn_graph(&v, kp, &c).unwrap();
    let map = layout(&v, &g, lp, &c).unwrap();
    let (labels, strength) = if cluster {
        // Cluster the 2-D map (any clustering will do for placement).
        let mv = map.as_vectors().unwrap();
        let cl = hdbscan(&mv, &HdbscanParams { min_cluster_size: Some(10), ..Default::default() }, &c).unwrap();
        (cl.labels, cl.strength)
    } else {
        let l: Vec<Label> =
            (0..v.len()).map(|r| if v.kept_index(r).is_some() { Label::Noise } else { Label::Excluded }).collect();
        (Labels::from_labels(&l).unwrap(), vec![0.0; v.len()])
    };
    let mp = ModelParams { layout: lp.clone(), ..Default::default() };
    let model = MapModel::new(&v, &g, &map, &labels, &strength, &mp, &c).unwrap();
    Fit { v, map, labels, model }
}

// ---------- spec 6.2: placement layout bar ----------

/// Rows `i % 3 == 2` are placed, the others fitted (the fixture script's split). For seeds 0 to 4: fit
/// our map on the fitted rows, place the rest, and take the trustworthiness at 15 of the placed rows in
/// the whole map. The median must reach umap-learn's (fit then `transform`) minus 0.02, and every seed
/// umap-learn's worst minus 0.02. Also placed into umap-learn's own fitted map, which isolates `place`.
fn place_bar(name: &str, x: &[f32], d: usize, metric: Metric) {
    let n = x.len() / d;
    let fit_ids: Vec<usize> = (0..n).filter(|i| i % 3 != 2).collect();
    let new_ids: Vec<usize> = (0..n).filter(|i| i % 3 == 2).collect();
    let (xf, xn) = (rows(x, d, &fit_ids), rows(x, d, &new_ids));
    let kp = KnnParams { k: K, method: KnnMethod::Exact, ..Default::default() };
    let lp = LayoutParams::default();
    let newv = Vectors::new(&xn, d, metric).unwrap();
    let assemble = |fit_xy: &[f32], placed: &[f32]| {
        let mut emb = vec![0f32; n * 2];
        for (t, &i) in fit_ids.iter().enumerate() {
            emb[i * 2..i * 2 + 2].copy_from_slice(&fit_xy[t * 2..t * 2 + 2]);
        }
        for (t, &i) in new_ids.iter().enumerate() {
            emb[i * 2..i * 2 + 2].copy_from_slice(&placed[t * 2..t * 2 + 2]);
        }
        emb
    };
    let (mut ours, mut into_umap, mut secs) = (Vec::new(), Vec::new(), 0.0);
    for seed in 0..5u64 {
        let c = Control { seed, ..Default::default() };
        let f = fit(&xf, d, metric, &kp, &lp, seed, false);
        let t = Instant::now();
        let out = place(&f.model, &f.v, &newv, &PlaceParams::default(), &c).unwrap();
        secs += t.elapsed().as_secs_f64() / 5.0;
        ours.push(trust(x, d, metric, &assemble(&f.map.coords, &out.map.coords), &new_ids, K));
        // Into umap-learn's fitted map of the same seed.
        let (uemb, _, _) = f32s("place", &format!("{name}_seed{seed}"));
        let umap_fit = rows(&uemb, 2, &fit_ids);
        let umap_map = Layout { dim: 2, coords: umap_fit.clone() };
        let g = knn_graph(&f.v, &kp, &c).unwrap();
        let mp = ModelParams { layout: lp.clone(), ..Default::default() };
        let m = MapModel::new(&f.v, &g, &umap_map, &f.labels, &vec![0.0; f.v.len()], &mp, &c).unwrap();
        let out = place(&m, &f.v, &newv, &PlaceParams::default(), &c).unwrap();
        into_umap.push(trust(x, d, metric, &assemble(&umap_fit, &out.map.coords), &new_ids, K));
    }
    let reference = expected(&format!("{name}.place_trust"));
    let (rmed, rmin) = (median(&reference), reference.iter().copied().fold(1.0, f64::min));
    // Our measure agrees with the fixture script's on umap-learn's own maps.
    let (uemb, _, _) = f32s("place", &format!("{name}_seed0"));
    let check = trust(x, d, metric, &uemb, &new_ids, K);
    assert!(
        (check - reference[0]).abs() < 1e-5,
        "{name}: trustworthiness {check} against the script's {}",
        reference[0]
    );
    let r4 = |v: &[f64]| v.iter().map(|t| (t * 1e4).round() / 1e4).collect::<Vec<_>>();
    eprintln!(
        "{name}: placed-row trust ours {:?} median {:.4}; placed into umap-learn's map {:?} median {:.4}; \
         umap-learn transform {:?} median {:.4}; {secs:.3} s per place of {} rows",
        r4(&ours),
        median(&ours),
        r4(&into_umap),
        median(&into_umap),
        r4(&reference),
        rmed,
        new_ids.len()
    );
    assert!(median(&ours) >= rmed - 0.02, "{name}: {ours:?} against umap-learn {rmed}");
    assert!(median(&into_umap) >= rmed - 0.02, "{name}: into umap-learn's map {into_umap:?} against {rmed}");
    for t in ours.iter().chain(&into_umap) {
        assert!(*t >= rmin - 0.02, "{name}: a seed fell below umap-learn's worst {rmin}: {t}");
    }
}

#[test]
fn place_bar_digits() {
    let (x, _, d) = common::f32s("digits");
    place_bar("digits", &x, d, Metric::Euclidean);
}

#[test]
fn place_bar_cosine() {
    let (x, _, d) = common::f32s("cosine");
    place_bar("cosine", &x, d, Metric::Cosine);
}

#[test]
fn place_bar_cancer() {
    let (x, _, d) = f32s("layout", "cancer");
    place_bar("cancer", &x, d, Metric::Euclidean);
}

// ---------- spec 6.3: pure function ----------

fn mixture(n: usize, d: usize, seed: u64) -> Vec<f32> {
    common::mixture(n, d, 12, 0.3, seed).0
}

/// Placing A then B gives the same bytes as A and B together (in either order, at 1 and 8 threads), and
/// the drift of A merged with B's equals the drift of A and B together. Run on a model with cells (a
/// partitioned graph) and on one searched exactly.
#[test]
fn placement_is_a_pure_function() {
    let d = 24;
    let both = mixture(3400, d, 3);
    let (x, mut xn) = (both[..3000 * d].to_vec(), both[3000 * d..].to_vec());
    // Bad and duplicate rows among the new ones, and a fitted row.
    xn[5 * d] = f32::NAN;
    let (a, b) = xn.split_at_mut(10 * d);
    b[..d].copy_from_slice(&a[3 * d..4 * d]);
    xn[20 * d..21 * d].copy_from_slice(&x[100 * d..101 * d]);
    for method in [KnnMethod::Partitioned, KnnMethod::Exact] {
        let kp = KnnParams { k: K, method, cells: Some(30), probes: 3, ..Default::default() };
        let lp = LayoutParams { epochs: Some(150), ..Default::default() };
        let f = fit(&x, d, Metric::Cosine, &kp, &lp, 5, true);
        let c = Control { seed: 9, ..Default::default() };
        let pp = PlaceParams::default();
        let run = |data: &[f32], threads: usize| {
            let v = Vectors::new(data, d, Metric::Cosine).unwrap();
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            pool.install(|| place(&f.model, &f.v, &v, &pp, &c).unwrap())
        };
        let all = run(&xn, 8);
        assert_eq!(bits(&all), bits(&run(&xn, 1)));
        let split = 150 * d;
        let (pa, pb) = (run(&xn[..split], 8), run(&xn[split..], 1));
        let (ba, bb, bt) = (bits(&pa), bits(&pb), bits(&all));
        assert_eq!([ba.0.clone(), bb.0.clone()].concat(), bt.0);
        assert_eq!([ba.1.clone(), bb.1.clone()].concat(), bt.1);
        assert_eq!([ba.2.clone(), bb.2.clone()].concat(), bt.2);
        let mut merged = pb.drift;
        merged.merge(&pa.drift);
        assert_eq!(merged, all.drift);
        // Rows in reverse order give the same per-row results.
        let rev: Vec<f32> = xn.chunks_exact(d).rev().flatten().copied().collect();
        let pr = run(&rev, 4);
        let m = xn.len() / d;
        for i in 0..m {
            assert_eq!(pr.map.coords[(m - 1 - i) * 2].to_bits(), all.map.coords[i * 2].to_bits());
            assert_eq!(pr.labels.get(m - 1 - i), all.labels.get(i));
        }
        assert_eq!(pr.drift, all.drift);
        assert_eq!(all.labels.get(5), Label::Excluded);
        assert!(all.map.get(5).is_none());
        assert_eq!(all.map.get(10), all.map.get(3));
        assert_eq!(all.map.get(20), f.map.get(100));
        assert_eq!(all.drift.placed, m as u64 - 1);
        assert_eq!(all.drift.excluded, 1);
        eprintln!(
            "{method:?}: {} rows placed, {} noise, mean nearest distance {:.4} (fit {:.4})",
            all.drift.placed,
            all.drift.noise,
            all.drift.mean_nn_distance(),
            f.model.fit_mean_nn_distance()
        );
    }
}

/// Placing every fitted row (duplicates included) returns its fitted coordinates, label and strength.
#[test]
fn fitted_rows_land_on_their_fitted_place() {
    let d = 16;
    let mut x = mixture(2500, d, 11);
    x.copy_within(0..d, 7 * d); // row 7 repeats row 0
    for method in [KnnMethod::Partitioned, KnnMethod::Exact] {
        let kp = KnnParams { k: K, method, cells: Some(25), probes: 2, ..Default::default() };
        let lp = LayoutParams { epochs: Some(100), ..Default::default() };
        let f = fit(&x, d, Metric::Euclidean, &kp, &lp, 2, true);
        let mut strength = vec![0f32; f.v.len()];
        // Strengths as the model holds them.
        let parts = f.model.clone().into_parts();
        for (i, &r) in parts.node_rows.iter().enumerate() {
            strength[r as usize] = parts.strength[i];
        }
        let out = place(&f.model, &f.v, &f.v, &PlaceParams::default(), &Control::default()).unwrap();
        for r in 0..f.v.len() {
            let node_row = f.v.kept()[f.v.kept_index(r).unwrap()] as usize;
            assert_eq!(out.map.get(r), f.map.get(r), "{method:?} row {r}");
            assert_eq!(out.labels.get(r), f.labels.get(r), "{method:?} row {r}");
            assert_eq!(out.strength[r], strength[node_row]);
        }
        assert_eq!(out.drift.mean_nn_distance(), 0.0);
        assert!(f.labels.n_clusters() > 1);
        eprintln!("{method:?}: {} fitted rows placed back exactly, {} clusters", f.v.len(), f.labels.n_clusters());
    }
}

// ---------- parts, drift, staleness, tree ----------

#[test]
fn model_parts_round_trip() {
    let d = 16;
    let x = mixture(2000, d, 5);
    let xn = mixture(300, d, 6);
    let kp = KnnParams { k: K, method: KnnMethod::Partitioned, cells: Some(20), ..Default::default() };
    let f = fit(&x, d, Metric::Euclidean, &kp, &LayoutParams { epochs: Some(60), ..Default::default() }, 1, true);
    let newv = Vectors::new(&xn, d, Metric::Euclidean).unwrap();
    let c = Control { seed: 4, ..Default::default() };
    let before = place(&f.model, &f.v, &newv, &PlaceParams::default(), &c).unwrap();
    let parts = f.model.clone().into_parts();
    assert!(!parts.cell_of.is_empty());
    let back = MapModel::from_parts(parts.clone()).unwrap();
    assert_eq!(back, f.model);
    let after = place(&back, &f.v, &newv, &PlaceParams::default(), &c).unwrap();
    assert_eq!(bits(&before), bits(&after));
    assert_eq!(before.drift, after.drift);
    // Inconsistent parts are refused.
    let mut bad = parts.clone();
    bad.coords.pop();
    assert!(matches!(MapModel::from_parts(bad), Err(Error::InvalidParam { name: "coords", .. })));
    let mut bad = parts.clone();
    bad.labels[0] = parts.n_clusters as u32;
    assert!(matches!(MapModel::from_parts(bad), Err(Error::InvalidParam { name: "labels", .. })));
    let mut bad = parts.clone();
    bad.cell_of[0] = 10_000;
    assert!(matches!(MapModel::from_parts(bad), Err(Error::InvalidParam { name: "cell_of", .. })));
    let mut bad = parts;
    bad.tree = vec![vec![0; 1]];
    assert!(matches!(MapModel::from_parts(bad), Err(Error::InvalidParam { name: "tree", .. })));
}

#[test]
fn category_follows_a_hand_made_tree() {
    let d = 8;
    let x = mixture(800, d, 2);
    let kp = KnnParams { k: 10, method: KnnMethod::Exact, ..Default::default() };
    let f = fit(&x, d, Metric::Euclidean, &kp, &LayoutParams { epochs: Some(50), ..Default::default() }, 3, true);
    let m = f.labels.n_clusters();
    assert!(m >= 3, "{m} clusters");
    // Level 1: clusters in pairs; level 2: everything in one category.
    let tree = vec![(0..m as u32).map(|c| c / 2).collect::<Vec<_>>(), vec![0; m.div_ceil(2)]];
    let mut parts = f.model.into_parts();
    parts.tree = tree;
    let model = MapModel::from_parts(parts).unwrap();
    let out = place(&model, &f.v, &f.v, &PlaceParams::default(), &Control::default()).unwrap();
    for r in 0..out.labels.len() {
        match out.labels.get(r) {
            Label::Cluster(cl) => {
                assert_eq!(model.category(Label::Cluster(cl), 0), Some(cl));
                assert_eq!(model.category(Label::Cluster(cl), 1), Some(cl / 2));
                assert_eq!(model.category(Label::Cluster(cl), 2), Some(0));
                assert_eq!(model.category(Label::Cluster(cl), 3), None);
            }
            l => assert_eq!(model.category(l, 1), None),
        }
    }
    assert_eq!(model.category(Label::Cluster(m as u32), 0), None);
}

#[test]
fn drift_and_staleness() {
    let d = 16;
    let both = mixture(2000, d, 8);
    let x = both[..1500 * d].to_vec();
    let kp = KnnParams { k: K, method: KnnMethod::Exact, ..Default::default() };
    let f = fit(&x, d, Metric::Cosine, &kp, &LayoutParams { epochs: Some(60), ..Default::default() }, 1, true);
    // New rows far from everything (a new topic) drift; rows from the fitted distribution do not much.
    let near = both[1500 * d..].to_vec();
    let mut g = Gen(99);
    let far: Vec<f32> = (0..500 * d).map(|_| g.normal()).collect();
    let c = Control::default();
    let pn =
        place(&f.model, &f.v, &Vectors::new(&near, d, Metric::Cosine).unwrap(), &PlaceParams::default(), &c).unwrap();
    let pf =
        place(&f.model, &f.v, &Vectors::new(&far, d, Metric::Cosine).unwrap(), &PlaceParams::default(), &c).unwrap();
    let none = StalenessThresholds { max_placed_share: None, ..Default::default() };
    let sn = staleness(&f.model, &pn.drift, &none);
    let sf = staleness(&f.model, &pf.drift, &none);
    eprintln!("near: {sn:?}\nfar: {sf:?}");
    assert!(!sn.rebuild_recommended && !sf.rebuild_recommended, "no thresholds, no recommendation");
    assert!(sf.distance_ratio > sn.distance_ratio && sf.noise_gap >= sn.noise_gap);
    assert!((sn.placed_share - 500.0 / 2000.0).abs() < 1e-12);
    let mut total = pn.drift;
    total.merge(&pf.drift);
    assert_eq!(total.placed, 1000);
    let st = staleness(&f.model, &total, &StalenessThresholds { max_placed_share: Some(0.3), ..Default::default() });
    assert!(st.rebuild_recommended && st.hard.is_none());
    let ratio = StalenessThresholds { max_distance_ratio: Some(sn.distance_ratio * 1.01), ..none.clone() };
    assert!(!staleness(&f.model, &pn.drift, &ratio).rebuild_recommended);
    assert!(staleness(&f.model, &pf.drift, &ratio).rebuild_recommended);
    // Hard reasons.
    let mut setup = f.model.setup();
    assert!(
        staleness(&f.model, &Drift::default(), &StalenessThresholds { current: Some(setup.clone()), ..none.clone() })
            .hard
            .is_none()
    );
    setup.embedder = "another model".into();
    let s =
        staleness(&f.model, &Drift::default(), &StalenessThresholds { current: Some(setup.clone()), ..none.clone() });
    assert_eq!(s.hard, Some(HardReason::Embedder));
    assert!(s.rebuild_recommended);
    setup = f.model.setup();
    setup.reduction = Reduction::Truncate(8);
    let s = staleness(&f.model, &Drift::default(), &StalenessThresholds { current: Some(setup), ..none });
    assert_eq!(s.hard, Some(HardReason::Reduction));
}

// ---------- reduction, bad input, errors, control ----------

/// A model fitted on truncated vectors places raw rows through the same truncation.
#[test]
fn truncation_is_applied_to_new_rows() {
    let d = 32;
    let x = mixture(1200, d, 21);
    let raw = Vectors::new(&x, d, Metric::Cosine).unwrap();
    let c = Control::default();
    let red = reduce(&raw, &Reduction::Truncate(16), &c).unwrap();
    let fv = red.vectors().unwrap();
    let kp = KnnParams { k: K, method: KnnMethod::Exact, ..Default::default() };
    let g = knn_graph(&fv, &kp, &c).unwrap();
    let lp = LayoutParams { epochs: Some(60), ..Default::default() };
    let map = layout(&fv, &g, &lp, &c).unwrap();
    let mv = map.as_vectors().unwrap();
    let cl = hdbscan(&mv, &HdbscanParams::default(), &c).unwrap();
    let mp = ModelParams { layout: lp, reduction: Reduction::Truncate(16), input_dim: Some(d), ..Default::default() };
    let model = MapModel::new(&fv, &g, &map, &cl.labels, &cl.strength, &mp, &c).unwrap();
    assert_eq!(model.setup().input_dim, d);
    let out = place(&model, &fv, &raw, &PlaceParams::default(), &c).unwrap();
    for r in 0..raw.len() {
        assert_eq!(out.map.get(r), map.get(r));
        assert_eq!(out.labels.get(r), cl.labels.get(r));
    }
    // Reasons survive the reduction; a row that vanishes under truncation is excluded after it.
    let mut odd = x[..4 * d].to_vec();
    odd[20] = f32::NAN; // row 0: NaN beyond the kept prefix
    odd[d..d + 16].fill(0.0); // row 1: the kept prefix is zero
    let ov = Vectors::new(&odd, d, Metric::Cosine).unwrap();
    let out = place(&model, &fv, &ov, &PlaceParams::default(), &c).unwrap();
    assert_eq!(out.report.excluded, vec![(0, rzn_cluster::Reason::NonFinite), (1, rzn_cluster::Reason::ZeroNorm)]);
    assert_eq!((out.report.counts.non_finite, out.report.counts.zero_norm), (1, 1));
    assert_eq!(out.map.get(2), map.get(2));
    assert_eq!(out.drift.excluded, 2);
    // Working-dimension rows are not the model's input.
    assert!(matches!(place(&model, &fv, &fv, &PlaceParams::default(), &c), Err(Error::ModelMismatch { .. })));
}

#[test]
fn bad_rows_never_fail_and_errors() {
    let d = 8;
    let x = mixture(600, d, 4);
    let kp = KnnParams { k: 10, method: KnnMethod::Exact, ..Default::default() };
    let f = fit(&x, d, Metric::Cosine, &kp, &LayoutParams { epochs: Some(30), ..Default::default() }, 1, true);
    let c = Control::default();
    let pp = PlaceParams::default();
    let mut bad = vec![0f32; 6 * d];
    bad[0] = f32::INFINITY; // row 0 non-finite, row 1 zero, row 2 constant
    for t in 0..d {
        bad[2 * d + t] = 1.0;
    }
    bad[3 * d..4 * d].copy_from_slice(&x[..d]);
    bad[4 * d..5 * d].copy_from_slice(&x[..d]);
    bad[5 * d..6 * d].copy_from_slice(&x[d..2 * d]);
    for data in [&bad[..], &bad[..3 * d], &[][..], &bad[3 * d..4 * d]] {
        let v = Vectors::new(data, d, Metric::Cosine).unwrap();
        let out = place(&f.model, &f.v, &v, &pp, &c).unwrap();
        assert_eq!(out.labels.len(), v.len());
        assert_eq!(out.map.len(), v.len());
        assert_eq!(out.drift.placed + out.drift.excluded, v.len() as u64);
        for r in 0..v.len() {
            assert_eq!(out.map.get(r).is_none(), out.labels.get(r) == Label::Excluded);
        }
    }
    let v = Vectors::new(&bad, d, Metric::Cosine).unwrap();
    let out = place(&f.model, &f.v, &v, &pp, &c).unwrap();
    assert_eq!(out.report.excluded.len(), 3);
    assert_eq!(out.map.get(3), f.map.get(0));
    assert_eq!(out.map.get(4), f.map.get(0));
    // Errors: metric, dimension, fitted rows, parameters, cancel.
    let e = Vectors::new(&x, d, Metric::Euclidean).unwrap();
    assert!(matches!(place(&f.model, &f.v, &e, &pp, &c), Err(Error::ModelMismatch { .. })));
    let short = Vectors::new(&x[..d * 4], d / 2, Metric::Cosine).unwrap();
    assert!(matches!(place(&f.model, &f.v, &short, &pp, &c), Err(Error::ModelMismatch { .. })));
    let fewer = Vectors::new(&x[..d * 500], d, Metric::Cosine).unwrap();
    assert!(matches!(place(&f.model, &fewer, &v, &pp, &c), Err(Error::ModelMismatch { .. })));
    let q = PlaceParams { far_quantile: 1.5, ..Default::default() };
    assert!(matches!(place(&f.model, &f.v, &v, &q, &c), Err(Error::InvalidParam { name: "far_quantile", .. })));
    let flag = AtomicBool::new(true);
    let cancel = Control { cancel: Some(&flag), ..Default::default() };
    assert!(matches!(place(&f.model, &f.v, &v, &pp, &cancel), Err(Error::Cancelled)));
}

#[test]
fn progress_never_decreases_and_completes() {
    let d = 8;
    let x = mixture(800, d, 4);
    let kp = KnnParams { k: 10, method: KnnMethod::Exact, ..Default::default() };
    let f = fit(&x, d, Metric::Euclidean, &kp, &LayoutParams { epochs: Some(30), ..Default::default() }, 1, false);
    let xn = mixture(2000, d, 5);
    let v = Vectors::new(&xn, d, Metric::Euclidean).unwrap();
    let seen: Mutex<Vec<Progress>> = Mutex::new(Vec::new());
    let cb = |p: Progress| seen.lock().unwrap().push(p);
    let c = Control { progress: Some(&cb), ..Default::default() };
    place(&f.model, &f.v, &v, &PlaceParams::default(), &c).unwrap();
    let seen = seen.into_inner().unwrap();
    for stage in [Stage::Neighbors, Stage::Place] {
        let s: Vec<&Progress> = seen.iter().filter(|p| p.stage == stage).collect();
        assert!(!s.is_empty(), "{stage:?}");
        assert!(s.windows(2).all(|w| w[0].done <= w[1].done));
        assert_eq!(s.last().unwrap().done, s.last().unwrap().total);
    }
}

// ---------- the caution of S5: placed rows near a tight cluster stay in it ----------

/// Summed per-epoch gradients overshoot when many neighbours sit on one spot. New rows next to members of
/// tight clusters must land inside their cluster's region of the map, not be pushed out.
#[test]
fn rows_next_to_a_tight_cluster_stay_in_it() {
    let d = 16;
    let mut g = Gen(3);
    // Four very tight clusters of 300 rows plus a diffuse background of 600.
    let centres: Vec<f32> = (0..4 * d).map(|_| g.normal() * 10.0).collect();
    let mut x = Vec::new();
    let mut truth = Vec::new();
    for i in 0..1800 {
        if i < 1200 {
            let cidx = i % 4;
            x.extend((0..d).map(|t| centres[cidx * d + t] + 0.01 * g.normal()));
            truth.push(cidx);
        } else {
            x.extend((0..d).map(|_| g.normal() * 12.0));
            truth.push(9);
        }
    }
    let kp = KnnParams { k: K, method: KnnMethod::Exact, ..Default::default() };
    let f = fit(&x, d, Metric::Euclidean, &kp, &LayoutParams::default(), 1, true);
    // New rows: fresh draws from the tight clusters.
    let xn: Vec<f32> = (0..200)
        .flat_map(|i| (0..d).map(|t| centres[(i % 4) * d + t] + 0.01 * g.normal()).collect::<Vec<_>>())
        .collect();
    let v = Vectors::new(&xn, d, Metric::Euclidean).unwrap();
    let out = place(&f.model, &f.v, &v, &PlaceParams::default(), &Control::default()).unwrap();
    let mut worst = 0f32;
    for cidx in 0..4 {
        let members: Vec<usize> = (0..1200).filter(|&i| truth[i] == cidx).collect();
        let (mut lo, mut hi) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
        for &i in &members {
            let p = f.map.get(i).unwrap();
            for t in 0..2 {
                lo[t] = lo[t].min(p[t]);
                hi[t] = hi[t].max(p[t]);
            }
        }
        let size = (hi[0] - lo[0]).max(hi[1] - lo[1]);
        for i in (0..200).filter(|i| i % 4 == cidx) {
            let p = out.map.get(i).unwrap();
            let outside = (0..2).map(|t| (lo[t] - p[t]).max(p[t] - hi[t]).max(0.0)).fold(0f32, f32::max);
            worst = worst.max(outside / size);
            assert!(outside <= 0.1 * size, "cluster {cidx}: row {i} at {p:?} outside [{lo:?}, {hi:?}]");
        }
    }
    eprintln!("tight clusters: worst distance outside the cluster's box {worst:.3} of its size");
}

/// A graph without cells (here from the caller's own neighbours) of more than 30,000 nodes gets cells
/// when the model is built; fitted rows still land on their own place.
#[test]
fn large_graph_without_cells_gets_cells() {
    let (n, d, k) = (31_000, 4, 5);
    let mut g = Gen(17);
    let x: Vec<f32> = (0..n * d).map(|_| g.normal()).collect();
    let v = Vectors::new(&x, d, Metric::Euclidean).unwrap();
    // Neighbour lists by row order (not true neighbours; the model only needs a graph of this shape).
    let ids: Vec<u32> = (0..n).flat_map(|i| (1..=k).map(move |t| ((i + t) % n) as u32)).collect();
    let dist: Vec<f32> = (0..n * k).map(|t| 1.0 + (t % k) as f32).collect();
    let graph = rzn_cluster::KnnGraph::from_parts(&v, k, &ids, &dist).unwrap();
    let map = Layout { dim: 2, coords: x.chunks_exact(d).flat_map(|r| [r[0], r[1]]).collect() };
    let labels = Labels::from_labels(&vec![Label::Noise; n]).unwrap();
    let c = Control { seed: 3, ..Default::default() };
    let model = MapModel::new(&v, &graph, &map, &labels, &vec![0.0; n], &ModelParams::default(), &c).unwrap();
    let parts = model.clone().into_parts();
    let cells = parts.centroids.len() / d;
    assert_eq!(parts.cell_of.len(), n);
    assert_eq!(cells, 176);
    let probe = Vectors::new(&x[..2000 * d], d, Metric::Euclidean).unwrap();
    let out = place(&model, &v, &probe, &PlaceParams::default(), &c).unwrap();
    for r in 0..2000 {
        assert_eq!(out.map.get(r), map.get(r));
    }
}

fn env(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|s| s.parse().ok()).unwrap_or(default)
}

/// Time to place rows into a fitted map at scale; not run by default:
/// `PLACE_N=100000 PLACE_D=256 cargo test --release --test place -- --ignored --nocapture timing`.
/// Fits on `PLACE_N` rows (partitioned graph, a 10-epoch layout: only placement is timed) and places
/// `PLACE_NEW` more rows of the same topics.
#[test]
#[ignore]
fn timing() {
    let (n, d, m) = (env("PLACE_N", 100_000), env("PLACE_D", 256), env("PLACE_NEW", 100_000));
    let (all, _) = common::mixture(n + m, d, 1000, 0.5, 7);
    let (x, xn) = all.split_at(n * d);
    let c = Control { seed: 1, ..Default::default() };
    let t = Instant::now();
    let kp = KnnParams { k: K, method: KnnMethod::Partitioned, ..Default::default() };
    let lp = LayoutParams { epochs: Some(10), ..Default::default() };
    let f = fit(x, d, Metric::Cosine, &kp, &lp, 1, false);
    let fit_secs = t.elapsed().as_secs_f64();
    let v = Vectors::new(xn, d, Metric::Cosine).unwrap();
    let mut parts = f.model.clone().into_parts();
    parts.epochs = 200; // placement runs a third: the default for a fit above 10,000 rows
    let model = MapModel::from_parts(parts).unwrap();
    let times: Mutex<Vec<(Stage, Instant)>> = Mutex::new(Vec::new());
    let cb = |p: Progress| {
        if p.done == 0 {
            times.lock().unwrap().push((p.stage, Instant::now()));
        }
    };
    let cp = Control { progress: Some(&cb), ..c };
    let t = Instant::now();
    let out = place(&model, &f.v, &v, &PlaceParams::default(), &cp).unwrap();
    let secs = t.elapsed().as_secs_f64();
    let marks = times.into_inner().unwrap();
    let search = marks.iter().find(|m| m.0 == Stage::Place).map_or(secs, |m| (m.1 - t).as_secs_f64());
    eprintln!(
        "fit {n} x {d} in {fit_secs:.1} s ({} cells); placed {m} rows in {secs:.2} s: search {search:.2} s, \
         66 epochs {:.2} s; {:.1} us per row; {} noise",
        model.into_parts().centroids.len() / d,
        secs - search,
        secs * 1e6 / m as f64,
        out.drift.noise
    );
}
