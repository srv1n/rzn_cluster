//! HDBSCAN selection options against the `hdbscan` library 0.8 (story S21, ruling R21): `max_cluster_size`,
//! `cluster_selection_epsilon`, `cluster_selection_epsilon_max`, `allow_single_cluster` and `alpha`, alone and
//! combined, under excess of mass and leaf selection. The reference labels are the library's own
//! `compute_stability` and `get_clusters` on the level-set condensed tree
//! (`tests/reference/hdbscan/make_selection.py`, which also checks that tree against the library's
//! `condense_tree` where there are no ties). Labels must match exactly, up to cluster ids. Plus `topic_map`'s
//! guard against one cluster taking most of the rows (`TopicMapParams::max_cluster_share`).
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::{ids, mixture};
use rzn_cluster::{
    Control, Error, HdbscanParams, HdbscanPath, Metric, Quality, Selection, TopicMapParams, Vectors, hdbscan, topic_map,
};
use std::path::PathBuf;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/reference/hdbscan")
}

/// A fixture file: header `<kind> <rows> <cols>`, then the little-endian body.
fn read(name: &str) -> (String, usize, usize, Vec<u8>) {
    let bytes = std::fs::read(dir().join(format!("{name}.bin"))).unwrap_or_else(|e| panic!("fixture {name}: {e}"));
    let nl = bytes.iter().position(|&b| b == b'\n').unwrap();
    let h: Vec<&str> = std::str::from_utf8(&bytes[..nl]).unwrap().split_whitespace().collect();
    (h[0].to_string(), h[1].parse().unwrap(), h[2].parse().unwrap(), bytes[nl + 1..].to_vec())
}

/// Points of a fixture: `sel_<name>` for the S21 ones, the S6 file otherwise.
fn points(name: &str) -> (Vec<f32>, usize) {
    let file = if dir().join(format!("sel_{name}.bin")).exists() { format!("sel_{name}") } else { name.to_string() };
    let (kind, _, cols, body) = read(&file);
    assert_eq!(kind, "f32");
    (body.chunks_exact(4).map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect(), cols)
}

struct Setting {
    fixture: String,
    tag: String,
    params: HdbscanParams,
}

fn settings() -> Vec<Setting> {
    let text = std::fs::read_to_string(dir().join("selection.txt")).unwrap();
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split_whitespace().collect();
            let max: usize = f[5].parse().unwrap();
            let params = HdbscanParams {
                selection: if f[2] == "eom" { Selection::ExcessOfMass } else { Selection::Leaf },
                min_cluster_size: Some(f[3].parse().unwrap()),
                min_samples: Some(f[4].parse().unwrap()),
                max_cluster_size: (max > 0).then_some(max),
                cluster_selection_epsilon: f[6].parse().unwrap(),
                cluster_selection_epsilon_max: f[7].parse().unwrap(),
                allow_single_cluster: f[8] == "1",
                alpha: f[9].parse().unwrap(),
                path: HdbscanPath::Exact,
                ..Default::default()
            };
            Setting { fixture: f[0].to_string(), tag: f[1].to_string(), params }
        })
        .collect()
}

/// The reference labels of every setting of `fixture`, in the order of `selection.txt`; noise `u32::MAX`.
fn reference(fixture: &str) -> Vec<Vec<u32>> {
    let (kind, rows, cols, body) = read(&format!("sel_{fixture}_labels"));
    assert_eq!(kind, "u8");
    (0..cols)
        .map(|c| (0..rows).map(|r| body[r * cols + c]).map(|b| if b == 255 { u32::MAX } else { b as u32 }).collect())
        .collect()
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

fn run(x: &[f32], d: usize, p: &HdbscanParams) -> Vec<u32> {
    let v = Vectors::new(x, d, Metric::Euclidean).unwrap();
    canonical(&ids(&hdbscan(&v, p, &Control::default()).unwrap().labels))
}

fn check(path: HdbscanPath, only: impl Fn(&Setting) -> bool) {
    let all = settings();
    let mut fixtures: Vec<String> = all.iter().map(|s| s.fixture.clone()).collect();
    fixtures.dedup();
    let mut checked = 0;
    for name in &fixtures {
        let (x, d) = points(name);
        let n = x.len() / d;
        let want = reference(name);
        for (s, want) in all.iter().filter(|s| &s.fixture == name).zip(&want) {
            if !only(s) {
                continue;
            }
            // The graph path over the complete graph has the exact spanning tree.
            let p = HdbscanParams { path, graph_neighbors: Some(n - 1), ..s.params.clone() };
            let got = run(&x, d, &p);
            let differ = got.iter().zip(want).filter(|(g, w)| g != w).count();
            let k = |l: &[u32]| l.iter().filter(|&&c| c != u32::MAX).max().map_or(0, |m| m + 1);
            eprintln!(
                "{name} {} ({path:?}): clusters {} (library {}), rows differing {differ}",
                s.tag,
                k(&got),
                k(want)
            );
            assert_eq!(differ, 0, "{name} {} ({path:?}): {differ} rows differ from the library", s.tag);
            checked += 1;
        }
    }
    assert!(checked > 0);
}

/// Every setting on the exact path.
#[test]
fn selection_matches_library_exact_path() {
    check(HdbscanPath::Exact, |_| true);
}

/// Alpha and the size limit through the graph path (its own edge weights and joins), on the small fixtures.
#[test]
fn selection_matches_library_graph_path() {
    let small = |s: &Setting| s.fixture == "giant" || s.fixture == "single";
    check(HdbscanPath::Graph, |s| small(s) && (s.params.alpha != 1.0 || s.tag.ends_with("_max20")));
}

/// The giant-child case (ruling R19a in small): without a limit, excess of mass keeps the large blob whole
/// beside the far island; `max_cluster_size` at 20% of the rows splits it.
#[test]
fn max_cluster_size_splits_a_giant_child() {
    let (x, d) = points("giant");
    let n = x.len() / d;
    let base = HdbscanParams { min_cluster_size: Some(10), min_samples: Some(5), ..Default::default() };
    let largest = |l: &[u32]| {
        let mut c = std::collections::BTreeMap::new();
        for &v in l.iter().filter(|&&v| v != u32::MAX) {
            *c.entry(v).or_insert(0usize) += 1;
        }
        c.values().copied().max().unwrap_or(0) as f64 / n as f64
    };
    let off = run(&x, d, &base);
    let on = run(&x, d, &HdbscanParams { max_cluster_size: Some(n.div_ceil(5)), ..base });
    let k = |l: &[u32]| l.iter().filter(|&&c| c != u32::MAX).max().map_or(0, |m| m + 1);
    assert_eq!(k(&off), 2);
    assert!(largest(&off) > 0.9);
    assert!(k(&on) >= 8, "{} clusters", k(&on));
    assert!(largest(&on) <= 0.2);
}

/// The options' bounds, as the library checks them.
#[test]
fn bad_selection_options() {
    let (x, d) = points("single");
    let v = Vectors::new(&x, d, Metric::Euclidean).unwrap();
    let c = Control::default();
    let bad = |p: HdbscanParams| matches!(hdbscan(&v, &p, &c), Err(Error::InvalidParam { .. }));
    let p = HdbscanParams::default();
    assert!(bad(HdbscanParams { max_cluster_size: Some(0), ..p.clone() }));
    assert!(bad(HdbscanParams { cluster_selection_epsilon: -1.0, ..p.clone() }));
    assert!(bad(HdbscanParams { cluster_selection_epsilon: f64::NAN, ..p.clone() }));
    assert!(bad(HdbscanParams { cluster_selection_epsilon: 2.0, cluster_selection_epsilon_max: 1.0, ..p.clone() }));
    assert!(bad(HdbscanParams { alpha: 0.0, ..p.clone() }));
    assert!(bad(HdbscanParams { alpha: f64::INFINITY, ..p.clone() }));
    assert!(hdbscan(&v, &HdbscanParams { cluster_selection_epsilon: 1.0, alpha: 0.5, ..p }, &c).is_ok());
}

/// `topic_map`'s guard: the same share in every preset, checked, and applied as `max_cluster_size` of the
/// clustered rows unless that is set. Eight topics of an eighth of the rows each, capped at a tenth: no
/// cluster keeps more than a tenth.
#[test]
fn topic_map_guard() {
    let share = TopicMapParams::default().max_cluster_share;
    assert!(share.is_some_and(|s| s > 0.0 && s < 1.0), "{share:?}");
    for q in [Quality::Draft, Quality::Standard, Quality::Thorough] {
        assert_eq!(TopicMapParams::preset(q).max_cluster_share, share, "{q:?}");
    }
    let (x, _) = mixture(3_000, 16, 8, 0.3, 4);
    let n = 3_000;
    let v = Vectors::new(&x, 16, Metric::Euclidean).unwrap();
    let c = Control { seed: 5, ..Default::default() };
    let base = TopicMapParams { ram_cap: Some(4 << 30), ..Default::default() };
    for bad in [0.0, -0.1, 1.5, f64::NAN] {
        let p = TopicMapParams { max_cluster_share: Some(bad), ..base.clone() };
        assert!(matches!(topic_map(&v, &p, &c), Err(Error::InvalidParam { .. })), "{bad}");
    }
    let largest = |p: &TopicMapParams| {
        let l = topic_map(&v, p, &c).unwrap().clustering.labels;
        (0..l.n_clusters()).map(|k| l.members(k as u32).len()).max().unwrap_or(0)
    };
    let off = largest(&TopicMapParams { max_cluster_share: None, ..base.clone() });
    assert!(off > n / 10, "largest {off}");
    let on = largest(&TopicMapParams { max_cluster_share: Some(0.1), ..base.clone() });
    assert!(on <= n / 10, "largest {on}");
    // An explicit max_cluster_size wins over the share.
    let mut p = TopicMapParams { max_cluster_share: Some(0.1), ..base };
    p.hdbscan.max_cluster_size = Some(n);
    assert_eq!(largest(&p), off);
}
