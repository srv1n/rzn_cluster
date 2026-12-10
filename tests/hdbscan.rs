//! Spec 6.2 HDBSCAN bars, exact path: spanning-tree weight against scipy's minimum spanning tree of the
//! mutual-reachability matrix, labels against `sklearn.cluster.HDBSCAN`, on blobs, moons and the digits
//! layouts (fixtures from `tests/reference/hdbscan/make_hdbscan.py`). The duplicate-weight bar needs the
//! crate's internals and lives in `src/hdbscan/tests.rs`. Plus the properties of spec 6.3.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::{Gen, ari, ids};
use rzn_cluster::{
    Clustering, Control, CoreWeights, Error, HdbscanParams, Label, Metric, Progress, Selection, Stage, Vectors, hdbscan,
};
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

const FIXTURES: [&str; 4] = ["blobs", "moons", "digits2", "digits5"];

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/reference/hdbscan")
}

fn read(name: &str) -> (Vec<u8>, &'static str, usize, usize) {
    let bytes = std::fs::read(dir().join(format!("{name}.bin"))).unwrap_or_else(|e| panic!("fixture {name}: {e}"));
    let nl = bytes.iter().position(|&b| b == b'\n').unwrap();
    let header: Vec<String> = std::str::from_utf8(&bytes[..nl]).unwrap().split_whitespace().map(String::from).collect();
    let kind = if header[0] == "f32" { "f32" } else { "u32" };
    let (rows, cols) = (header[1].parse().unwrap(), header[2].parse().unwrap());
    let body = bytes[nl + 1..].to_vec();
    assert_eq!(body.len(), rows * cols * 4);
    (body, kind, rows, cols)
}

fn points(name: &str) -> (Vec<f32>, usize) {
    let (b, kind, _, cols) = read(name);
    assert_eq!(kind, "f32");
    (b.chunks_exact(4).map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect(), cols)
}

fn labels(name: &str) -> Vec<u32> {
    let (b, kind, _, _) = read(name);
    assert_eq!(kind, "u32");
    b.chunks_exact(4).map(|x| u32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect()
}

fn expected(key: &str) -> f64 {
    let text = std::fs::read_to_string(dir().join("expected.txt")).unwrap();
    text.lines()
        .find_map(|l| l.strip_prefix(key).and_then(|r| r.strip_prefix(' ')))
        .unwrap_or_else(|| panic!("no expectation {key}"))
        .trim()
        .parse()
        .unwrap()
}

/// The fixture's parameter sets: (tag, params). `s1` and `leafs1` (min_samples 1) are tie-free.
fn settings() -> [(&'static str, HdbscanParams); 5] {
    let leaf = Selection::Leaf;
    [
        ("d", HdbscanParams::default()),
        ("m25s5", HdbscanParams { min_cluster_size: Some(25), min_samples: Some(5), ..Default::default() }),
        ("s1", HdbscanParams { min_samples: Some(1), ..Default::default() }),
        ("leaf", HdbscanParams { selection: leaf, ..Default::default() }),
        ("leafs1", HdbscanParams { min_samples: Some(1), selection: leaf, ..Default::default() }),
    ]
}

/// Renumbers labels by first appearance, noise as `u32::MAX`.
fn canonical(l: &[u32]) -> Vec<u32> {
    let mut map = std::collections::BTreeMap::new();
    l.iter()
        .map(|&x| {
            if x == u32::MAX {
                x
            } else {
                let next = map.len() as u32;
                *map.entry(x).or_insert(next)
            }
        })
        .collect()
}

fn run(x: &[f32], d: usize, p: &HdbscanParams) -> Clustering {
    let v = Vectors::new(x, d, Metric::Euclidean).unwrap();
    hdbscan(&v, p, &Control::default()).unwrap()
}

/// Spec 6.2, spanning tree, exact: total weight within 1e-4 relative of
/// `scipy.sparse.csgraph.minimum_spanning_tree` on the mutual-reachability matrix.
#[test]
fn spanning_tree_matches_scipy() {
    for name in FIXTURES {
        let (x, d) = points(name);
        for (tag, p) in settings() {
            let got = run(&x, d, &p).spanning_tree_weight;
            let want = expected(&format!("{name}.{tag}.mst_weight"));
            let rel = (got - want).abs() / want;
            eprintln!("{name} {tag}: spanning tree weight {got:.6} vs scipy {want:.6}, relative error {rel:.2e}");
            assert!(rel <= 1e-4, "{name} {tag}: {got} vs {want}");
        }
    }
}

/// Spec 6.2, HDBSCAN exact: same number of clusters as `sklearn.cluster.HDBSCAN` with the same parameters,
/// ARI at least 0.99 (noise as one class), on tie-free settings. Held here for every excess-of-mass setting
/// too, tied or not. With tied merges, leaf selection differs from scikit-learn by design (see
/// `src/hdbscan/tree.rs`); its ARI is printed, and `levelset_reference` checks those settings.
#[test]
fn labels_match_sklearn() {
    for name in FIXTURES {
        let (x, d) = points(name);
        for (tag, p) in settings() {
            let c = run(&x, d, &p);
            let want = labels(&format!("{name}_{tag}_labels"));
            let got = ids(&c.labels);
            let k_want = expected(&format!("{name}.{tag}.n_clusters")) as usize;
            let ties = expected(&format!("{name}.{tag}.tied_merges")) as usize;
            let a = ari(&got, &want);
            let differ = got.iter().zip(&want).filter(|(g, w)| (**g == u32::MAX) != (**w == u32::MAX)).count();
            eprintln!(
                "{name} {tag}: clusters {} (sklearn {k_want}), noise {} (sklearn {}), ARI {a:.6}, noise flags \
                 differing {differ}, tied merges {ties}",
                c.labels.n_clusters(),
                c.labels.noise().len(),
                want.iter().filter(|&&l| l == u32::MAX).count()
            );
            if ties == 0 || p.selection == Selection::ExcessOfMass {
                assert_eq!(c.labels.n_clusters(), k_want, "{name} {tag}");
                assert!(a >= 0.99, "{name} {tag}: ARI {a}");
            }
            assert!(c.persistence.iter().all(|p| (0.0..=1.0).contains(p)));
            for (i, &s) in c.strength.iter().enumerate() {
                match c.labels.get(i) {
                    Label::Cluster(_) => assert!(s > 0.0 && s <= 1.0, "{name} {tag}: strength {s}"),
                    _ => assert_eq!(s, 0.0),
                }
            }
        }
    }
}

/// Every setting, tied or not: identical partition to scikit-learn's own single-linkage tree condensed with
/// equal-distance merges taken together (`level_set` in the fixture script).
#[test]
fn levelset_reference() {
    for name in FIXTURES {
        let (x, d) = points(name);
        for (tag, p) in settings() {
            let c = run(&x, d, &p);
            let want = labels(&format!("{name}_{tag}_levelset"));
            let got = canonical(&ids(&c.labels));
            let differ = got.iter().zip(&want).filter(|(g, w)| g != w).count();
            assert_eq!(differ, 0, "{name} {tag}: {differ} rows differ from the level-set reference");
        }
    }
}

/// Spec 6.3: same bytes at 1 and 8 threads, on a set large enough for the parallel Prim scan.
#[test]
fn deterministic_across_thread_counts() {
    let (x, _) = common::mixture(12_000, 5, 12, 0.3, 5);
    let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let eight = rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap();
    for p in [HdbscanParams::default(), HdbscanParams { selection: Selection::Leaf, ..Default::default() }] {
        let a = one.install(|| run(&x, 5, &p));
        let b = eight.install(|| run(&x, 5, &p));
        assert_eq!(a, b);
        assert!(a.labels.n_clusters() >= 2);
    }
}

/// Collapsed duplicates take their representative's label and strength; excluded rows are `Excluded` with
/// strength 0; the cosine metric runs.
#[test]
fn guarded_rows_and_cosine() {
    let (mut x, d) = points("moons");
    let n = x.len() / d;
    for i in (0..40).map(|k| k * 37) {
        let row = x[i * d..(i + 1) * d].to_vec();
        x.extend_from_slice(&row);
    }
    x.extend_from_slice(&[f32::NAN, 0.0]);
    let c = run(&x, d, &HdbscanParams::default());
    let rows = x.len() / d;
    assert_eq!(c.labels.len(), rows);
    for (k, i) in (0..40).map(|k| k * 37).enumerate() {
        assert_eq!(c.labels.get(n + k), c.labels.get(i));
        assert_eq!(c.strength[n + k], c.strength[i]);
    }
    assert_eq!(c.labels.get(rows - 1), Label::Excluded);
    assert_eq!(c.strength[rows - 1], 0.0);

    // Cosine: points on two arcs of the unit circle (angles), scaled by varying norms.
    let mut g = Gen(3);
    let mut y = Vec::new();
    for i in 0..400 {
        let base = if i % 2 == 0 { 0.3 } else { 2.0 };
        let t: f32 = base + 0.4 * g.next();
        let r = 1.0 + 5.0 * g.next();
        y.extend_from_slice(&[r * t.cos(), r * t.sin()]);
    }
    let v = Vectors::new(&y, 2, Metric::Cosine).unwrap();
    let c = hdbscan(&v, &HdbscanParams::default(), &Control::default()).unwrap();
    // 1 - cosine is quadratic in the angle, so each arc may split further; no cluster spans both arcs.
    assert!(c.labels.n_clusters() >= 2);
    for k in 0..c.labels.n_clusters() as u32 {
        let m = c.labels.members(k);
        assert!(m.iter().all(|&i| i % 2 == m[0] % 2), "cluster {k} spans both arcs");
    }
}

/// Spec 6.3, bad input: errors, never panics.
#[test]
fn bad_input_and_parameters() {
    let x: Vec<f32> = (0..40).map(|i| i as f32).collect();
    let v = Vectors::new(&x, 2, Metric::Euclidean).unwrap();
    let ctl = Control::default();
    for (p, name) in [
        (HdbscanParams { min_cluster_size: Some(0), ..Default::default() }, "min_cluster_size"),
        (HdbscanParams { min_cluster_size: Some(1), ..Default::default() }, "min_cluster_size"),
        (HdbscanParams { min_samples: Some(0), ..Default::default() }, "min_samples"),
    ] {
        match hdbscan(&v, &p, &ctl) {
            Err(Error::InvalidParam { name: got, .. }) => assert_eq!(got, name),
            other => panic!("{p:?}: {other:?}"),
        }
    }
    // 20 rows, min_samples 21.
    let p = HdbscanParams { min_cluster_size: Some(21), ..Default::default() };
    assert!(matches!(hdbscan(&v, &p, &ctl), Err(Error::TooFewPoints { need: 21, got: 20 })));
    // Empty, one row, every row identical, every row excluded.
    for (data, need, got) in
        [(vec![], 2, 0), (vec![1.0, 2.0], 2, 1), ([1.0f32, 2.0].repeat(50), 2, 1), (vec![f32::NAN; 20], 2, 0)]
    {
        let v = Vectors::new(&data, 2, Metric::Euclidean).unwrap();
        assert_eq!(hdbscan(&v, &HdbscanParams::default(), &ctl), Err(Error::TooFewPoints { need, got }));
    }
    // Two distinct rows carrying enough weight: runs, and the result is all noise or one split.
    let mut data = [0.0f32, 0.0].repeat(10);
    data.extend([5.0f32, 5.0].repeat(10));
    let v = Vectors::new(&data, 2, Metric::Euclidean).unwrap();
    let p = HdbscanParams { min_cluster_size: Some(5), core_weights: CoreWeights::All, ..Default::default() };
    let c = hdbscan(&v, &p, &ctl).unwrap();
    assert_eq!(c.labels.len(), 20);
    // Under `All`, each group of 10 copies has core distance 0 at min_samples 5: two clusters of 10.
    assert_eq!(c.labels.n_clusters(), 2);
    assert_eq!(c.labels.members(0), (0..10).collect::<Vec<u32>>().as_slice());
    // Any parameter at its extreme on a normal input: no panic.
    let (x, d) = points("blobs");
    let v = Vectors::new(&x, d, Metric::Euclidean).unwrap();
    for (mcs, ms) in [(2, Some(1)), (2, None), (x.len() / d, Some(1)), (x.len() / d + 1, Some(x.len() / d))] {
        let p = HdbscanParams { min_cluster_size: Some(mcs), min_samples: ms, ..Default::default() };
        let c = hdbscan(&v, &p, &ctl).unwrap();
        assert_eq!(c.labels.len(), x.len() / d);
    }
}

/// Spec 6.3: with the flag already set, `Cancelled` at once; progress never decreases and ends at the
/// total for each stage.
#[test]
fn cancel_and_progress() {
    let (x, d) = points("digits5");
    let v = Vectors::new(&x, d, Metric::Euclidean).unwrap();
    let flag = AtomicBool::new(true);
    let c = Control { cancel: Some(&flag), ..Default::default() };
    assert_eq!(hdbscan(&v, &HdbscanParams::default(), &c), Err(Error::Cancelled));
    flag.store(false, Ordering::Relaxed);

    let seen: Mutex<Vec<Progress>> = Mutex::new(Vec::new());
    let cb = |p: Progress| seen.lock().unwrap().push(p);
    let c = Control { progress: Some(&cb), cancel: Some(&flag), ..Default::default() };
    hdbscan(&v, &HdbscanParams::default(), &c).unwrap();
    let seen = seen.into_inner().unwrap();
    for stage in [Stage::SpanningTree, Stage::Condense] {
        let s: Vec<&Progress> = seen.iter().filter(|p| p.stage == stage).collect();
        assert!(!s.is_empty(), "{stage:?}");
        assert!(s.windows(2).all(|w| w[0].done <= w[1].done), "{stage:?}");
        let last = s[s.len() - 1];
        assert_eq!(last.done, last.total, "{stage:?}");
    }

    // Set mid-run, from the progress callback: stops after at most one further block.
    let flag = AtomicBool::new(false);
    let calls = Mutex::new(0u32);
    let cb = |p: Progress| {
        let mut k = calls.lock().unwrap();
        *k += 1;
        if p.stage == Stage::SpanningTree && p.done > 0 {
            flag.store(true, Ordering::Relaxed);
        }
    };
    let c = Control { progress: Some(&cb), cancel: Some(&flag), ..Default::default() };
    assert_eq!(hdbscan(&v, &HdbscanParams::default(), &c), Err(Error::Cancelled));
}

/// Timing at the exact path's limit (30,000 points in 5-D): one run. Run with `--ignored --nocapture`; set
/// `RZN_HDBSCAN_TIMING_DATA` to a raw `f32` file (fixture format) to time other points, and
/// `RZN_HDBSCAN_TIMING_MS` to set `min_samples` (1 skips the core-distance scan, which times Prim alone).
#[test]
#[ignore]
fn timing_30k_5d() {
    let (x, d) = match std::env::var("RZN_HDBSCAN_TIMING_DATA") {
        Ok(path) => {
            let bytes = std::fs::read(path).unwrap();
            let nl = bytes.iter().position(|&b| b == b'\n').unwrap();
            let h: Vec<String> =
                std::str::from_utf8(&bytes[..nl]).unwrap().split_whitespace().map(String::from).collect();
            let x: Vec<f32> =
                bytes[nl + 1..].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            (x, h[2].parse().unwrap())
        }
        Err(_) => (common::mixture(30_000, 5, 40, 0.3, 9).0, 5),
    };
    let v = Vectors::new(&x, d, Metric::Euclidean).unwrap();
    // The first n units of the spanning-tree stage are core distances, the next n are Prim.
    let n = v.report().kept as u64;
    let t = std::time::Instant::now();
    let core_done = Mutex::new(None);
    let cb = |p: Progress| {
        if p.stage == Stage::SpanningTree && p.done >= n {
            core_done.lock().unwrap().get_or_insert(t.elapsed().as_secs_f64());
        }
    };
    let ctl = Control { progress: Some(&cb), ..Default::default() };
    let min_samples = std::env::var("RZN_HDBSCAN_TIMING_MS").ok().map(|m| m.parse().unwrap());
    let c = hdbscan(&v, &HdbscanParams { min_samples, ..Default::default() }, &ctl).unwrap();
    let total = t.elapsed().as_secs_f64();
    let core = core_done.into_inner().unwrap().unwrap_or(0.0);
    eprintln!(
        "{} x {d}: {total:.2} s wall (core distances {core:.2} s, Prim and tree {:.2} s), {} clusters, noise {}",
        v.len(),
        total - core,
        c.labels.n_clusters(),
        c.labels.noise().len()
    );
}

/// Ruling R12: unset, `min_cluster_size` is `round(n / 3,000)` clamped to 10..=100 (n the clustered rows,
/// duplicates counted) and `min_samples` is 10; an explicit value always wins.
#[test]
fn default_sizes_scale_with_rows() {
    let auto = HdbscanParams::default();
    assert_eq!((auto.min_cluster_size, auto.min_samples), (None, None));
    for (rows, want) in [
        (0u64, 10usize),
        (1_000, 10),
        (31_499, 10),
        (31_500, 11),
        (44_999, 15),
        (150_000, 50),
        (162_651, 54),
        (298_499, 99),
        (298_500, 100),
        (5_000_000, 100),
        (u64::MAX, 100),
    ] {
        assert_eq!(auto.resolve(rows), (want, 10), "{rows} rows");
    }
    let mcs = HdbscanParams { min_cluster_size: Some(7), ..Default::default() };
    assert_eq!(mcs.resolve(162_651), (7, 7), "the hdbscan library's rule when only min_cluster_size is given");
    let ms = HdbscanParams { min_samples: Some(3), ..Default::default() };
    assert_eq!(ms.resolve(162_651), (54, 3));
    let both = HdbscanParams { min_cluster_size: Some(12), min_samples: Some(4), ..Default::default() };
    assert_eq!(both.resolve(5_000_000), (12, 4));

    // On 45,000 points (graph path) the default is (15, 10): the same result as setting those values, and
    // groups of 12 points are no longer clusters of their own (with an explicit 10 they are).
    let mut g = Gen(17);
    let mut data = Vec::new();
    let big = 44_880usize;
    for i in 0..big {
        let c = (i % 4) as f32 * 100.0;
        data.extend_from_slice(&[c + g.normal(), g.normal()]);
    }
    for t in 0..10 {
        let (cx, cy) = (50.0 + 20.0 * t as f32, 60.0);
        for _ in 0..12 {
            data.extend_from_slice(&[cx + 0.01 * g.normal(), cy + 0.01 * g.normal()]);
        }
    }
    let n = data.len() / 2;
    assert_eq!(n, 45_000);
    let v = Vectors::new(&data, 2, Metric::Euclidean).unwrap();
    let ctl = Control::default();
    let small = |c: &Clustering| (big..n).filter(|&r| c.labels.get(r) != Label::Noise).count();
    let a = hdbscan(&v, &auto, &ctl).unwrap();
    let b = hdbscan(&v, &HdbscanParams { min_cluster_size: Some(10), ..Default::default() }, &ctl).unwrap();
    println!(
        "45,000 rows: default (15, 10) gives {} clusters, {} of 120 small-group rows clustered; explicit 10 gives {} \
         clusters, {} clustered",
        a.labels.n_clusters(),
        small(&a),
        b.labels.n_clusters(),
        small(&b)
    );
    let same = HdbscanParams { min_cluster_size: Some(15), min_samples: Some(10), ..Default::default() };
    assert_eq!(hdbscan(&v, &same, &ctl).unwrap(), a);
    assert_eq!(b.labels.n_clusters(), 14, "4 blobs and 10 groups of 12");
    assert!(a.labels.n_clusters() < 14);
    assert!((big..n).all(|r| b.labels.get(r) != b.labels.get(big) || r < big + 12), "groups apart at 10");
}
