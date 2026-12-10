//! Spec 6.2 layout bar against umap-learn, determinism, the 2.11 row rules, errors, cancel and progress.
//! The fuzzy-graph and curve bars test crate-internal functions and live in `src/layout/tests.rs`.
//!
//! Timing at scale (spec S5, question 9.3), not run by default:
//! `LAYOUT_N=1000000 cargo test --release --test layout -- --ignored --nocapture timing`
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::Gen;
use rayon::prelude::*;
use rzn_cluster::{
    Control, Error, KnnGraph, KnnMethod, KnnParams, Layout, LayoutParams, Metric, Optimizer, Progress, Stage, Vectors,
    knn_graph, layout,
};
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

const K: usize = 15;

// ---------- fixtures ----------

fn read(dir: &str, name: &str) -> (Vec<u8>, usize, usize, String) {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/reference").join(dir).join(format!("{name}.bin"));
    let bytes = std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    let nl = bytes.iter().position(|&b| b == b'\n').unwrap();
    let h: Vec<String> = std::str::from_utf8(&bytes[..nl]).unwrap().split_whitespace().map(String::from).collect();
    (bytes[nl + 1..].to_vec(), h[1].parse().unwrap(), h[2].parse().unwrap(), h[0].clone())
}

fn f32s(dir: &str, name: &str) -> (Vec<f32>, usize, usize) {
    let (b, r, c, kind) = read(dir, name);
    assert_eq!(kind, "f32");
    (b.chunks_exact(4).map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect(), r, c)
}

fn u32s(dir: &str, name: &str) -> Vec<u32> {
    let (b, _, _, kind) = read(dir, name);
    assert_eq!(kind, "u32");
    b.chunks_exact(4).map(|x| u32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect()
}

fn expected(key: &str) -> Vec<f64> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/reference/layout/expected.txt");
    let text = std::fs::read_to_string(p).unwrap();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(key).and_then(|r| r.strip_prefix(' ')) {
            return rest.split_whitespace().map(|x| x.parse().unwrap()).collect();
        }
    }
    panic!("no expectation {key}");
}

// ---------- quality measures ----------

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

/// The `k` nearest other rows of `q` among `pts` (squared Euclidean), ties by index.
fn map_neighbors(pts: &[f32], dim: usize, q: usize, k: usize) -> Vec<usize> {
    let me = &pts[q * dim..(q + 1) * dim];
    let mut best: Vec<(f64, usize)> = Vec::with_capacity(k + 1);
    for (j, p) in pts.chunks_exact(dim).enumerate() {
        if j == q {
            continue;
        }
        let e = dist(me, p, Metric::Euclidean);
        if best.len() < k || (e, j) < best[k - 1] {
            let pos = best.partition_point(|b| *b < (e, j));
            best.insert(pos, (e, j));
            best.truncate(k);
        }
    }
    best.into_iter().map(|b| b.1).collect()
}

/// Trustworthiness at `k` (Venna and Kaski 2001, scikit-learn's formula) of the map `emb` of `x`, over
/// the query rows `queries` (all rows gives scikit-learn's value).
fn trustworthiness(x: &[f32], d: usize, metric: Metric, emb: &[f32], edim: usize, queries: &[usize], k: usize) -> f64 {
    let n = x.len() / d;
    let penalty: f64 = queries
        .par_iter()
        .map(|&i| {
            let xi = &x[i * d..(i + 1) * d];
            let di: Vec<f64> =
                (0..n).map(|j| if j == i { f64::INFINITY } else { dist(xi, &x[j * d..(j + 1) * d], metric) }).collect();
            map_neighbors(emb, edim, i, k)
                .into_iter()
                .map(|j| {
                    let rank = 1 + di.iter().enumerate().filter(|&(t, &v)| v < di[j] || (v == di[j] && t < j)).count();
                    (rank as f64 - k as f64).max(0.0)
                })
                .sum::<f64>()
        })
        .sum();
    let s = queries.len() as f64;
    1.0 - penalty * 2.0 / (s * k as f64 * (2.0 * n as f64 - 3.0 * k as f64 - 1.0))
}

/// Leave-one-out k-nearest-neighbour accuracy on the map over `queries`; vote ties to the smallest label.
fn knn_accuracy(emb: &[f32], edim: usize, y: &[u32], queries: &[usize], k: usize) -> f64 {
    let classes = *y.iter().max().unwrap() as usize + 1;
    let right: usize = queries
        .par_iter()
        .map(|&i| {
            let mut votes = vec![0usize; classes];
            for j in map_neighbors(emb, edim, i, k) {
                votes[y[j] as usize] += 1;
            }
            let best = (0..classes).max_by_key(|&c| (votes[c], std::cmp::Reverse(c))).unwrap();
            (best as u32 == y[i]) as usize
        })
        .sum();
    right as f64 / queries.len() as f64
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s[s.len() / 2]
}

// ---------- layout bar ----------

fn run(v: &Vectors, g: &KnnGraph, p: &LayoutParams, seed: u64) -> Layout {
    layout(v, g, p, &Control { seed, ..Default::default() }).unwrap()
}

/// Spec 6.2: trustworthiness at 15 and 15-NN accuracy on the 2-D map at least umap-learn's minus 0.02.
/// Both are compared as medians over seeds 0 to 4 (umap-learn's with `random_state` 0 to 4, its default
/// spectral start); every seed of ours must also reach umap-learn's worst seed minus 0.02.
fn layout_bar(name: &str, x: &[f32], d: usize, y: &[u32], metric: Metric, p: &LayoutParams) {
    let v = Vectors::new(x, d, metric).unwrap();
    let n = v.len();
    assert_eq!(v.report().kept as usize, n);
    let g = knn_graph(&v, &KnnParams { k: K, method: KnnMethod::Exact, ..Default::default() }, &Control::default())
        .unwrap();
    let all: Vec<usize> = (0..n).collect();
    let (mut trust, mut acc) = (Vec::new(), Vec::new());
    let mut secs = 0.0;
    for seed in 0..5 {
        let t = Instant::now();
        let map = run(&v, &g, p, seed);
        secs += t.elapsed().as_secs_f64() / 5.0;
        trust.push(trustworthiness(x, d, metric, &map.coords, 2, &all, K));
        acc.push(knn_accuracy(&map.coords, 2, y, &all, K));
    }
    let (rt, ra) = (expected(&format!("{name}.spectral.trust")), expected(&format!("{name}.spectral.knn_acc")));
    let (rt_med, ra_med) = (median(&rt), median(&ra));
    let (rt_min, ra_min) = (rt.iter().copied().fold(1.0, f64::min), ra.iter().copied().fold(1.0, f64::min));
    let (pt, pa) =
        (expected(&format!("{name}.pca.trust_median"))[0], expected(&format!("{name}.pca.knn_acc_median"))[0]);
    eprintln!(
        "{name} ({:?}): trust ours {:?} median {:.4} | umap {:.4} (worst {:.4}, pca start {:.4}); \
         15-NN acc ours {:?} median {:.4} | umap {:.4} (worst {:.4}, pca start {:.4}); {secs:.2} s per layout",
        p.optimizer,
        trust.iter().map(|t| (t * 1e4).round() / 1e4).collect::<Vec<_>>(),
        median(&trust),
        rt_med,
        rt_min,
        pt,
        acc.iter().map(|t| (t * 1e4).round() / 1e4).collect::<Vec<_>>(),
        median(&acc),
        ra_med,
        ra_min,
        pa
    );
    assert!(median(&trust) >= rt_med - 0.02, "{name}: trustworthiness {trust:?} against umap-learn {rt_med}");
    assert!(median(&acc) >= ra_med - 0.02, "{name}: 15-NN accuracy {acc:?} against umap-learn {ra_med}");
    for (t, a) in trust.iter().zip(&acc) {
        assert!(*t >= rt_min - 0.02 && *a >= ra_min - 0.02, "{name}: a seed fell below umap-learn's worst: {t} {a}");
    }
}

fn digits() -> (Vec<f32>, usize, Vec<u32>) {
    let (x, _, d) = common::f32s("digits");
    (x, d, u32s("layout", "digits_truth"))
}

fn cosine() -> (Vec<f32>, usize, Vec<u32>) {
    let (x, _, d) = common::f32s("cosine");
    let (y, _, _) = common::u32s("cosine_truth");
    (x, d, y)
}

fn cancer() -> (Vec<f32>, usize, Vec<u32>) {
    let (x, _, d) = f32s("layout", "cancer");
    (x, d, u32s("layout", "cancer_truth"))
}

#[test]
fn trustworthiness_matches_sklearn() {
    let (x, d, _) = digits();
    let (emb, n, edim) = f32s("layout", "digits_umap_seed0");
    let all: Vec<usize> = (0..n).collect();
    let ours = trustworthiness(&x, d, Metric::Euclidean, &emb, edim, &all, K);
    let want = expected("digits.umap_seed0_trust")[0];
    eprintln!("trustworthiness of umap-learn's digits map: ours {ours:.6}, scikit-learn {want:.6}");
    assert!((ours - want).abs() < 1e-4);
}

#[test]
fn layout_bar_digits() {
    let (x, d, y) = digits();
    layout_bar("digits", &x, d, &y, Metric::Euclidean, &LayoutParams::default());
}

#[test]
fn layout_bar_cosine() {
    let (x, d, y) = cosine();
    layout_bar("cosine", &x, d, &y, Metric::Cosine, &LayoutParams::default());
}

#[test]
fn layout_bar_cancer() {
    let (x, d, y) = cancer();
    layout_bar("cancer", &x, d, &y, Metric::Euclidean, &LayoutParams::default());
}

#[test]
fn layout_bar_digits_adam() {
    let (x, d, y) = digits();
    layout_bar(
        "digits",
        &x,
        d,
        &y,
        Metric::Euclidean,
        &LayoutParams { optimizer: Optimizer::Adam, ..Default::default() },
    );
}

#[test]
fn layout_bar_cosine_adam() {
    let (x, d, y) = cosine();
    layout_bar("cosine", &x, d, &y, Metric::Cosine, &LayoutParams { optimizer: Optimizer::Adam, ..Default::default() });
}

#[test]
fn layout_bar_cancer_adam() {
    let (x, d, y) = cancer();
    layout_bar(
        "cancer",
        &x,
        d,
        &y,
        Metric::Euclidean,
        &LayoutParams { optimizer: Optimizer::Adam, ..Default::default() },
    );
}

// ---------- determinism ----------

fn bits(l: &Layout) -> Vec<u32> {
    l.coords.iter().map(|x| x.to_bits()).collect()
}

/// Spec 6.3: same seed, 1 thread against 8 threads, identical bytes. A partitioned graph of 12,000 rows
/// so the epoch runs over many parallel chunks.
#[test]
fn identical_bytes_at_1_and_8_threads() {
    let (x, _) = common::mixture(12_000, 24, 30, 0.6, 5);
    let v = Vectors::new(&x, 24, Metric::Cosine).unwrap();
    let g =
        knn_graph(&v, &KnnParams { k: K, method: KnnMethod::Partitioned, ..Default::default() }, &Control::default())
            .unwrap();
    for optimizer in [Optimizer::Sgd, Optimizer::Adam] {
        for dim in [2, 5] {
            let p = LayoutParams { dim, optimizer, epochs: Some(60), ..Default::default() };
            let at = |threads: usize| {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                pool.install(|| run(&v, &g, &p, 11))
            };
            let (one, eight) = (at(1), at(8));
            assert_eq!(bits(&one), bits(&eight), "{optimizer:?} dim {dim}");
            assert_ne!(bits(&one), bits(&run(&v, &g, &p, 12)), "seed must matter");
        }
    }
}

// ---------- rows, errors, control ----------

/// Spec 2.11 and ruling R5: excluded rows get NaN and `None`; collapsed duplicates take their
/// representative's coordinates, through exact duplicates (guards) and near duplicates (graph).
#[test]
fn excluded_and_duplicate_rows() {
    let (mut x, _) = common::mixture(400, 8, 4, 0.5, 9);
    x[3 * 8 + 2] = f32::NAN; // row 3 excluded
    let row10: Vec<f32> = x[10 * 8..11 * 8].to_vec();
    x[20 * 8..21 * 8].copy_from_slice(&row10); // row 20 duplicates row 10
    let mut near = x[30 * 8..31 * 8].to_vec();
    near[0] += 1e-6;
    x[40 * 8..41 * 8].copy_from_slice(&near); // row 40 is a near duplicate of row 30
    let v = Vectors::new(&x, 8, Metric::Euclidean).unwrap();
    let g = knn_graph(&v, &KnnParams { k: 10, dup_eps: 1e-4, ..Default::default() }, &Control::default()).unwrap();
    assert_eq!(g.near_duplicates(), &[(40, 30)]);
    let map = layout(&v, &g, &LayoutParams { epochs: Some(30), ..Default::default() }, &Control::default()).unwrap();
    assert_eq!(map.len(), 400);
    assert_eq!(map.get(3), None);
    assert!(map.coords[6].is_nan() && map.coords[7].is_nan());
    assert_eq!(map.get(20), map.get(10));
    assert_eq!(map.get(40), map.get(30));
    assert!(map.get(400).is_none());
    assert!((0..400).filter(|&i| i != 3).all(|i| map.get(i).unwrap().iter().all(|c| c.is_finite())));
    let back = map.as_vectors().unwrap();
    assert_eq!(back.report().counts.non_finite, 1);
    assert_eq!(back.report().counts.exact_duplicate, 2);
}

#[test]
fn errors() {
    let (x, _) = common::mixture(200, 6, 3, 0.5, 2);
    let v = Vectors::new(&x, 6, Metric::Euclidean).unwrap();
    let c = Control::default();
    let g = knn_graph(&v, &KnnParams { k: 8, ..Default::default() }, &c).unwrap();
    let bad = |p: LayoutParams, name: &str| {
        let e = layout(&v, &g, &p, &c).unwrap_err();
        assert!(matches!(e, Error::InvalidParam { name: n, .. } if n == name), "{name}: {e:?}");
    };
    bad(LayoutParams { dim: 0, ..Default::default() }, "dim");
    bad(LayoutParams { spread: 0.0, ..Default::default() }, "spread");
    bad(LayoutParams { min_dist: 1.5, ..Default::default() }, "min_dist");
    bad(LayoutParams { min_dist: f32::NAN, ..Default::default() }, "min_dist");
    bad(LayoutParams { learning_rate: 0.0, ..Default::default() }, "learning_rate");
    bad(LayoutParams { repulsion: -1.0, ..Default::default() }, "repulsion");

    // A graph built from other vectors.
    let other = Vectors::new(&x[..100 * 6], 6, Metric::Euclidean).unwrap();
    assert!(matches!(layout(&other, &g, &LayoutParams::default(), &c), Err(Error::ModelMismatch { .. })));
    let mut x2 = x.clone();
    x2[0] = f32::NAN;
    let v2 = Vectors::new(&x2, 6, Metric::Euclidean).unwrap();
    assert!(matches!(layout(&v2, &g, &LayoutParams::default(), &c), Err(Error::ModelMismatch { .. })));

    // One kept row: too few points.
    let one = [1.0f32, 2.0, 1.0, 2.0];
    let v1 = Vectors::new(&one, 2, Metric::Euclidean).unwrap();
    let g1 = KnnGraph::from_parts(&v1, 1, &[u32::MAX, u32::MAX], &[0.0, 0.0]).unwrap();
    assert!(matches!(layout(&v1, &g1, &LayoutParams::default(), &c), Err(Error::TooFewPoints { need: 2, got: 1 })));
}

/// A graph from parts with an isolated node and short lists still lays out every row; zero epochs return
/// the start, which spans [0, 10] on each axis.
#[test]
fn sparse_graph_and_zero_epochs() {
    let (x, _) = common::mixture(50, 3, 2, 0.5, 4);
    let v = Vectors::new(&x, 3, Metric::Euclidean).unwrap();
    let k = 3;
    let mut ids = vec![u32::MAX; 50 * k];
    let mut d = vec![0f32; 50 * k];
    for i in 1..50 {
        ids[i * k] = ((i + 1) % 50).max(1) as u32;
        d[i * k] = 0.5;
    }
    let g = KnnGraph::from_parts(&v, k, &ids, &d).unwrap();
    let c = Control::default();
    let map = layout(&v, &g, &LayoutParams { epochs: Some(40), ..Default::default() }, &c).unwrap();
    assert!(map.coords.iter().all(|x| x.is_finite()));
    let start = layout(&v, &g, &LayoutParams { epochs: Some(0), dim: 3, ..Default::default() }, &c).unwrap();
    for t in 0..3 {
        let col: Vec<f32> = start.coords.chunks_exact(3).map(|r| r[t]).collect();
        let (lo, hi) = col.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |a, &b| (a.0.min(b), a.1.max(b)));
        assert!(lo == 0.0 && (hi - 10.0).abs() < 1e-5, "axis {t}: {lo} {hi}");
    }
}

/// A layout dimension above the input dimension: missing components start as noise, nothing fails.
#[test]
fn more_layout_dims_than_input_dims() {
    let mut g = Gen(3);
    let x: Vec<f32> = (0..300).map(|_| g.normal()).collect();
    let v = Vectors::new(&x, 1, Metric::Euclidean).unwrap();
    let c = Control::default();
    let graph = knn_graph(&v, &KnnParams { k: 10, ..Default::default() }, &c).unwrap();
    let map = layout(&v, &graph, &LayoutParams { dim: 3, epochs: Some(50), ..Default::default() }, &c).unwrap();
    assert!(map.coords.iter().all(|x| x.is_finite()));
}

#[test]
fn cancel_and_progress() {
    let (x, _) = common::mixture(3000, 16, 8, 0.5, 6);
    let v = Vectors::new(&x, 16, Metric::Euclidean).unwrap();
    let g = knn_graph(&v, &KnnParams::default(), &Control::default()).unwrap();
    let p = LayoutParams { epochs: Some(40), ..Default::default() };

    let set = AtomicBool::new(true);
    let c = Control { cancel: Some(&set), ..Default::default() };
    assert_eq!(layout(&v, &g, &p, &c), Err(Error::Cancelled));

    // Cancelled mid-optimisation: returns after at most one more epoch.
    let flag = AtomicBool::new(false);
    let epochs_seen = Mutex::new(0u64);
    let cb = |pr: Progress| {
        if pr.stage == Stage::Layout && pr.done >= 5 {
            *epochs_seen.lock().unwrap() = pr.done;
            flag.store(true, Ordering::Relaxed);
        }
    };
    let c = Control { cancel: Some(&flag), progress: Some(&cb), ..Default::default() };
    assert_eq!(layout(&v, &g, &p, &c), Err(Error::Cancelled));
    assert_eq!(*epochs_seen.lock().unwrap(), 5);

    // Progress: per stage, `done` never decreases and ends at `total`.
    let log = Mutex::new(Vec::<Progress>::new());
    let cb = |pr: Progress| log.lock().unwrap().push(pr);
    let c = Control { progress: Some(&cb), ..Default::default() };
    layout(&v, &g, &p, &c).unwrap();
    let log = log.into_inner().unwrap();
    for stage in [Stage::FuzzyGraph, Stage::LayoutInit, Stage::Layout] {
        let s: Vec<&Progress> = log.iter().filter(|q| q.stage == stage).collect();
        assert!(!s.is_empty(), "{stage:?}");
        assert!(s.windows(2).all(|w| w[0].done <= w[1].done), "{stage:?}");
        let last = s[s.len() - 1];
        assert_eq!(last.done, last.total, "{stage:?}");
    }
    assert_eq!(log.iter().filter(|q| q.stage == Stage::Layout).map(|q| q.total).max(), Some(40));
}

// ---------- timing at scale (ignored) ----------

/// Embedding-like rows: `topics` Gaussian topics of unequal size and spread (0.4 to 1.0 per value) around
/// centres with values of spread `centre_scale`; a small scale makes topics overlap.
/// Returns (data, topic of each row).
fn topics(n: usize, d: usize, topics: usize, centre_scale: f32) -> (Vec<f32>, Vec<u32>) {
    let mut g = Gen(0x7091c5);
    let c: Vec<f32> = (0..topics * d).map(|_| centre_scale * g.normal()).collect();
    let mut data = vec![0f32; n * d];
    let mut y = vec![0u32; n];
    data.par_chunks_mut(d * 4096).zip(y.par_chunks_mut(4096)).enumerate().for_each(|(b, (chunk, yc))| {
        let mut g = Gen(0x9e37_79b9_7f4a_7c15 ^ (b as u64 + 7).wrapping_mul(0xbf58_476d_1ce4_e5b9));
        for (row, yr) in chunk.chunks_exact_mut(d).zip(yc.iter_mut()) {
            let j = ((g.next() * g.next()) * topics as f32) as usize % topics;
            let s = 0.4 + 0.6 * ((j * 7919) % 101) as f32 / 100.0;
            for (t, x) in row.iter_mut().enumerate() {
                *x = c[j * d + t] + s * g.normal();
            }
            *yr = j as u32;
        }
    });
    (data, y)
}

/// `a · b` in eight `f32` lanes (vectorises).
fn dot8(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) {
        for t in 0..8 {
            acc[t] += x[t] * y[t];
        }
    }
    acc.iter().sum::<f32>() + tail
}

/// [`trustworthiness`] under cosine over sampled queries, with `f32` distances, for large inputs.
fn sampled_trust_cosine(x: &[f32], d: usize, emb: &[f32], queries: &[usize], k: usize) -> f64 {
    let n = x.len() / d;
    let inv: Vec<f32> = x.par_chunks(d).map(|r| 1.0 / dot8(r, r).sqrt()).collect();
    let penalty: f64 = queries
        .par_iter()
        .map(|&i| {
            let xi = &x[i * d..(i + 1) * d];
            let di: Vec<f32> = (0..n)
                .map(|j| if j == i { f32::INFINITY } else { 1.0 - dot8(xi, &x[j * d..(j + 1) * d]) * inv[i] * inv[j] })
                .collect();
            map_neighbors(emb, 2, i, k)
                .into_iter()
                .map(|j| {
                    let rank = 1 + di.iter().enumerate().filter(|&(t, &v)| v < di[j] || (v == di[j] && t < j)).count();
                    (rank as f64 - k as f64).max(0.0)
                })
                .sum::<f64>()
        })
        .sum();
    1.0 - penalty * 2.0 / (queries.len() as f64 * k as f64 * (2.0 * n as f64 - 3.0 * k as f64 - 1.0))
}

fn env(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|s| s.parse().ok()).unwrap_or(default)
}

/// Times the fuzzy graph, PCA start and optimisation at `LAYOUT_N` by `LAYOUT_D` (default 1,000,000 by 768,
/// cosine, 2,000 topics, centre scale `LAYOUT_CENTRE` default 1), for each optimiser and epoch count in
/// `LAYOUT_RUNS` (default `sgd:200,adam:200`), and measures each map on `LAYOUT_SAMPLE` (default 1,000)
/// sampled rows: trustworthiness at 15 against exact input-space ranks over all rows, and 15-NN topic
/// accuracy.
#[test]
#[ignore]
fn timing() {
    let (n, d) = (env("LAYOUT_N", 1_000_000), env("LAYOUT_D", 768));
    let runs = std::env::var("LAYOUT_RUNS").unwrap_or_else(|_| "sgd:200,adam:200".into());
    let sample = env("LAYOUT_SAMPLE", 1000);
    let t = Instant::now();
    let centre: f32 = std::env::var("LAYOUT_CENTRE").ok().and_then(|s| s.parse().ok()).unwrap_or(1.0);
    let (x, y) = topics(n, d, env("LAYOUT_TOPICS", 2000), centre);
    eprintln!("data {n} x {d}: {:.1} s", t.elapsed().as_secs_f64());
    let t = Instant::now();
    let v = Vectors::new(&x, d, Metric::Cosine).unwrap();
    assert_eq!(v.report().kept as usize, n);
    let g = knn_graph(&v, &KnnParams::default(), &Control::default()).unwrap();
    eprintln!("guards + kNN graph: {:.1} s", t.elapsed().as_secs_f64());
    let queries: Vec<usize> = (0..sample).map(|i| i * (n / sample)).collect();
    for spec in runs.split(',') {
        let (opt, epochs) = spec.split_once(':').unwrap();
        let optimizer = if opt == "adam" { Optimizer::Adam } else { Optimizer::Sgd };
        let p = LayoutParams { optimizer, epochs: Some(epochs.parse().unwrap()), ..Default::default() };
        let marks = Mutex::new(Vec::<(Stage, u64, Instant)>::new());
        let cb = |pr: Progress| marks.lock().unwrap().push((pr.stage, pr.done, Instant::now()));
        let c = Control { seed: 1, progress: Some(&cb), ..Default::default() };
        let t = Instant::now();
        let map = layout(&v, &g, &p, &c).unwrap();
        let total = t.elapsed().as_secs_f64();
        let marks = marks.into_inner().unwrap();
        let span = |s: Stage| {
            let m: Vec<&(Stage, u64, Instant)> = marks.iter().filter(|q| q.0 == s).collect();
            m.last().unwrap().2.duration_since(m[0].2).as_secs_f64()
        };
        let t = Instant::now();
        let trust = sampled_trust_cosine(&x, d, &map.coords, &queries, K);
        let acc = knn_accuracy(&map.coords, 2, &y, &queries, K);
        eprintln!(
            "{spec}: total {total:.1} s (fuzzy graph {:.1}, PCA start {:.1}, epochs {:.1}, {:.3} s per epoch); \
             sampled trustworthiness {trust:.4}, 15-NN topic accuracy {acc:.4} (measured in {:.0} s)",
            span(Stage::FuzzyGraph),
            span(Stage::LayoutInit),
            span(Stage::Layout),
            span(Stage::Layout) / epochs.parse::<f64>().unwrap(),
            t.elapsed().as_secs_f64()
        );
    }
}
