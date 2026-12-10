//! Spec 6.2 Ward bar against scipy and a brute-force Lance-Williams, nesting of cuts, centroids, and
//! representatives (distinct members, never excluded rows or collapsed duplicates). One ignored test
//! sweeps `diversity` on the private parenting sample (see the end of the file).
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use rzn_cluster::{
    Centroids, Control, Error, Label, Labels, MAX_TREE_CLUSTERS, Metric, RepresentativeParams, Vectors, centroids,
    representatives, topic_tree,
};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

const CUTS: [usize; 3] = [50, 10, 3];

fn fixture(name: &str, kind: &str) -> (Vec<u8>, usize, usize) {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/reference/tree").join(format!("{name}.bin"));
    let bytes = std::fs::read(p).unwrap();
    let nl = bytes.iter().position(|&b| b == b'\n').unwrap();
    let h: Vec<&str> = std::str::from_utf8(&bytes[..nl]).unwrap().split_whitespace().collect();
    assert_eq!(h[0], kind);
    (bytes[nl + 1..].to_vec(), h[1].parse().unwrap(), h[2].parse().unwrap())
}

fn f32_fixture(name: &str) -> (Vec<f32>, usize, usize) {
    let (b, r, c) = fixture(name, "f32");
    (b.chunks_exact(4).map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect(), r, c)
}

fn u32_fixture(name: &str) -> (Vec<u32>, usize, usize) {
    let (b, r, c) = fixture(name, "u32");
    (b.chunks_exact(4).map(|x| u32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect(), r, c)
}

fn check_nested(t: &rzn_cluster::TopicTree) {
    for l in 0..t.n_levels() - 1 {
        let (a, b, par) = (t.assignment(l), t.assignment(l + 1), t.parents(l));
        assert_eq!(par.len(), t.level_len(l));
        for i in 0..a.len() {
            assert_eq!(par[a[i] as usize], b[i], "level {l}, cluster {i}: parent disagrees with the cut above");
        }
        // sizes add up through the parents
        let mut s = vec![0u64; t.level_len(l + 1)];
        for (n, &p) in par.iter().enumerate() {
            s[p as usize] += t.sizes(l)[n];
        }
        assert_eq!(s, t.sizes(l + 1));
    }
    assert!(t.parents(t.n_levels() - 1).is_empty());
}

fn ward_case(name: &str) {
    let (x, m, d) = f32_fixture(&format!("{name}_points"));
    let (sizes, _, _) = u32_fixture(&format!("{name}_sizes"));
    let (heights, _, _) = f32_fixture(&format!("{name}_heights"));
    let (cuts, ncuts, _) = u32_fixture(&format!("{name}_cuts"));
    let c = Centroids::from_parts(x, d, Metric::Euclidean, sizes.iter().map(|&s| u64::from(s)).collect()).unwrap();
    let t = topic_tree(&c, &CUTS).unwrap();
    assert_eq!(t.merges().len(), m - 1);
    let worst = t
        .merges()
        .iter()
        .zip(&heights)
        .map(|(a, &b)| (a.height - f64::from(b)).abs() / f64::from(b).abs())
        .fold(0.0, f64::max);
    eprintln!("{name}: {m} centroids, worst relative height difference to scipy {worst:.2e}");
    assert!(worst < 1e-4, "{name}: merge heights differ from scipy by {worst:.2e}");
    for w in t.merges().windows(2) {
        assert!(w[0].height <= w[1].height);
    }
    assert_eq!(t.merges().last().unwrap().size, sizes.iter().map(|&s| u64::from(s)).sum::<u64>());
    assert_eq!(ncuts, CUTS.len());
    for (l, cut) in CUTS.iter().enumerate() {
        assert_eq!(t.level_len(l + 1), *cut);
        let reference = &cuts[l * m..(l + 1) * m];
        let ours = t.assignment(l + 1);
        let a = ari(ours, reference);
        eprintln!("{name}: cut {cut}: ARI against scipy {a}");
        assert!((a - 1.0).abs() < 1e-12, "{name}: partition at {cut} differs (ARI {a})");
    }
    check_nested(&t);
}

#[test]
fn ward_unit_weights_matches_scipy() {
    ward_case("unit");
}

#[test]
fn ward_weighted_matches_scipy_on_repeated_points() {
    ward_case("weighted");
}

#[test]
fn tree_levels_and_limits() {
    let (x, m, d) = f32_fixture("unit_points");
    let c = Centroids::from_parts(x.clone(), d, Metric::Euclidean, vec![1; m]).unwrap();
    // levels not below m are dropped
    let t = topic_tree(&c, &[m, m]).unwrap_err();
    assert!(matches!(t, Error::InvalidParam { name: "level_sizes", .. }));
    let t = topic_tree(&c, &[m + 5, 7, 2]).unwrap();
    assert_eq!((t.n_levels(), t.level_len(1), t.level_len(2)), (3, 7, 2));
    assert!(matches!(topic_tree(&c, &[5, 5]), Err(Error::InvalidParam { .. })));
    assert!(matches!(topic_tree(&c, &[0]), Err(Error::InvalidParam { .. })));
    // one cluster
    let one = Centroids::from_parts(vec![1.0, 2.0], 2, Metric::Euclidean, vec![3]).unwrap();
    let t = topic_tree(&one, &[5, 1]).unwrap();
    assert_eq!((t.n_levels(), t.merges().len(), t.sizes(0)), (1, 0, &[3][..]));
    // two clusters, cut at 1
    let two = Centroids::from_parts(vec![0.0, 1.0], 1, Metric::Euclidean, vec![2, 3]).unwrap();
    let t = topic_tree(&two, &[1]).unwrap();
    assert_eq!((t.sizes(1), t.parents(0)), (&[5][..], &[0, 0][..]));
    assert!((t.merges()[0].height - (2.0f64 * 6.0 / 5.0).sqrt()).abs() < 1e-12);
    // invalid parts
    assert!(Centroids::from_parts(vec![f32::NAN], 1, Metric::Euclidean, vec![1]).is_err());
    assert!(Centroids::from_parts(vec![0.0], 1, Metric::Euclidean, vec![0]).is_err());
    assert!(Centroids::from_parts(vec![0.0, 1.0], 1, Metric::Euclidean, vec![1]).is_err());
    // above the limit: an error, nothing allocated
    let big =
        Centroids::from_parts(vec![0.0; MAX_TREE_CLUSTERS + 1], 1, Metric::Euclidean, vec![1; MAX_TREE_CLUSTERS + 1])
            .unwrap();
    assert!(matches!(topic_tree(&big, &[10]), Err(Error::TooLarge { .. })));
}

#[test]
fn tree_identical_centroids_stay_valid() {
    // ties at height 0 and equal heights must still give nested cuts
    let mut x = Vec::new();
    for i in 0..30 {
        x.extend_from_slice(&[(i / 5) as f32, 0.0]);
    }
    let c = Centroids::from_parts(x, 2, Metric::Euclidean, vec![1; 30]).unwrap();
    let t = topic_tree(&c, &[10, 6, 2]).unwrap();
    check_nested(&t);
    assert_eq!(t.level_len(2), 6);
    // the 6 groups of 5 equal points are exactly the cut at 6
    let a = t.assignment(2);
    assert!((0..30).all(|i| a[i] == a[(i / 5) * 5]));
}

#[test]
fn tree_same_bytes_at_1_and_8_threads() {
    let (x, m, d) = f32_fixture("weighted_points");
    let (sizes, _, _) = u32_fixture("weighted_sizes");
    let c = Centroids::from_parts(x, d, Metric::Euclidean, sizes.iter().map(|&s| u64::from(s)).collect()).unwrap();
    let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let eight = rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap();
    let run = || topic_tree(&c, &[20, 5]).unwrap();
    assert_eq!(one.install(run), eight.install(run));
    assert_eq!(run().merges().len(), m - 1);
}

/// Small labelled set with excluded rows, exact duplicates and noise.
fn messy(metric: Metric) -> (Vec<f32>, Vec<Label>, usize) {
    let (mut x, truth) = mixture(600, 12, 5, 0.4, 3);
    let d = 12;
    // rows 10..20 become exact copies of rows 0..10 (collapsed); rows 30, 31 get a NaN; row 40 zero (cosine)
    for i in 0..10 {
        let src: Vec<f32> = x[i * d..(i + 1) * d].to_vec();
        x[(10 + i) * d..(11 + i) * d].copy_from_slice(&src);
    }
    x[30 * d] = f32::NAN;
    x[31 * d + 3] = f32::INFINITY;
    for t in 0..d {
        x[40 * d + t] = 0.0;
    }
    let _ = metric;
    let mut labels: Vec<Label> =
        truth.iter().enumerate().map(|(i, &t)| if i % 17 == 5 { Label::Noise } else { Label::Cluster(t) }).collect();
    // a collapsed duplicate takes its representative's label, as in every output of the crate
    for i in 0..10 {
        labels[10 + i] = labels[i];
    }
    (x, labels, d)
}

#[test]
fn centroids_weighted_and_normalised() {
    for metric in [Metric::Euclidean, Metric::Cosine] {
        let (x, mut labels, d) = messy(metric);
        let v = Vectors::new(&x, d, metric).unwrap();
        // excluded rows may carry a cluster label from a caller; they must not count
        for l in labels.iter_mut().take(32).skip(30) {
            *l = Label::Cluster(0);
        }
        let l = Labels::from_labels(&labels).unwrap();
        let c = centroids(&v, &l).unwrap();
        assert_eq!(c.len(), l.n_clusters());
        for cl in 0..l.n_clusters() {
            // reference in f64 over all rows of the cluster that are not excluded: duplicates count once each
            let mut acc = vec![0f64; d];
            let mut cnt = 0u64;
            for &r in l.members(cl as u32) {
                let r = r as usize;
                if v.kept_index(r).is_none() {
                    continue;
                }
                let row = &x[r * d..(r + 1) * d];
                let s = match metric {
                    Metric::Cosine => 1.0 / row.iter().map(|&a| f64::from(a).powi(2)).sum::<f64>().sqrt(),
                    Metric::Euclidean => 1.0,
                };
                for t in 0..d {
                    acc[t] += f64::from(row[t]) * s;
                }
                cnt += 1;
            }
            let div = match metric {
                Metric::Euclidean => cnt as f64,
                Metric::Cosine => acc.iter().map(|a| a * a).sum::<f64>().sqrt(),
            };
            let got = c.row(cl).unwrap();
            for t in 0..d {
                assert!((f64::from(got[t]) - acc[t] / div).abs() < 1e-5, "{metric:?} cluster {cl} dim {t}");
            }
            assert_eq!(c.sizes()[cl], cnt, "{metric:?} cluster {cl}: duplicates count through weights");
            if metric == Metric::Cosine {
                let n: f32 = got.iter().map(|a| a * a).sum::<f32>().sqrt();
                assert!((n - 1.0).abs() < 1e-5);
            }
        }
    }
    // length mismatch and empty
    let data = [1.0f32, 0.0, 0.0, 1.0];
    let v = Vectors::new(&data, 2, Metric::Cosine).unwrap();
    let l = Labels::from_labels(&[Label::Cluster(0)]).unwrap();
    assert!(matches!(centroids(&v, &l), Err(Error::LengthMismatch { .. })));
    let none = Labels::from_labels(&[Label::Noise, Label::Noise]).unwrap();
    assert_eq!(centroids(&v, &none).unwrap_err(), Error::Empty);
}

#[test]
fn centroids_into_tree_end_to_end() {
    let (x, truth) = mixture(1500, 16, 25, 0.3, 11);
    let v = Vectors::new(&x, 16, Metric::Cosine).unwrap();
    let labels: Vec<Label> = truth.iter().map(|&t| Label::Cluster(t)).collect();
    let l = Labels::from_labels(&labels).unwrap();
    let c = centroids(&v, &l).unwrap();
    let t = topic_tree(&c, &[10, 4]).unwrap();
    check_nested(&t);
    assert_eq!(t.sizes(2).iter().sum::<u64>(), v.report().rows as u64);
}

fn check_reps(v: &Vectors, l: &Labels, reps: &[Vec<u32>], per: usize, random: usize) {
    assert_eq!(reps.len(), l.n_clusters());
    for (c, r) in reps.iter().enumerate() {
        let members = l.members(c as u32);
        let mut sorted = r.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), r.len(), "cluster {c}: picks repeat");
        for &row in r {
            assert!(members.binary_search(&row).is_ok(), "cluster {c}: row {row} is not a member");
            let k = v.kept_index(row as usize).expect("excluded row picked");
            assert_eq!(v.kept()[k], row, "cluster {c}: row {row} is a collapsed duplicate");
        }
        let kept_members =
            members.iter().filter(|&&m| v.kept_index(m as usize).is_some_and(|k| v.kept()[k] == m)).count();
        let first = per.min(kept_members);
        assert_eq!(r.len(), first + random.min(kept_members - first));
    }
}

#[test]
fn representatives_are_distinct_kept_members() {
    for metric in [Metric::Cosine, Metric::Euclidean] {
        let (x, labels, d) = messy(metric);
        let v = Vectors::new(&x, d, metric).unwrap();
        let l = Labels::from_labels(&labels).unwrap();
        assert!(v.report().kept < v.report().rows, "fixture has exclusions and duplicates");
        for (per, random, div) in [(5, 0, 0.3), (5, 3, 0.0), (8, 4, 1.0), (1000, 5, 0.5)] {
            let p = RepresentativeParams { per_cluster: per, diversity: div, random };
            let reps = representatives(&v, &l, &p, &Control { seed: 4, ..Default::default() }).unwrap();
            check_reps(&v, &l, &reps, per, random);
        }
        // the copied rows 10..20 are collapsed onto 0..10 and the NaN rows are excluded
        let p = RepresentativeParams { per_cluster: 1000, diversity: 0.2, random: 0 };
        let reps = representatives(&v, &l, &p, &Control::default()).unwrap();
        let all: Vec<u32> = reps.concat();
        assert!(
            all.iter()
                .all(|r| !(10..20).contains(r) && *r != 30 && *r != 31 && (metric == Metric::Euclidean || *r != 40)),
            "{all:?}"
        );
    }
}

#[test]
fn diversity_zero_is_nearest_to_centroid_and_diversity_spreads() {
    let (x, labels, d) = messy(Metric::Cosine);
    let v = Vectors::new(&x, d, Metric::Cosine).unwrap();
    let l = Labels::from_labels(&labels).unwrap();
    let c = centroids(&v, &l).unwrap();
    let ctl = Control::default();
    let near =
        representatives(&v, &l, &RepresentativeParams { per_cluster: 5, diversity: 0.0, random: 0 }, &ctl).unwrap();
    let cos = |row: u32, cl: usize| -> f64 {
        let r = &x[row as usize * d..(row as usize + 1) * d];
        let n = r.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>().sqrt();
        r.iter().zip(c.row(cl).unwrap()).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum::<f64>() / n
    };
    let mut pair_div = (0.0, 0.0);
    let spread =
        representatives(&v, &l, &RepresentativeParams { per_cluster: 5, diversity: 0.7, random: 0 }, &ctl).unwrap();
    for cl in 0..l.n_clusters() {
        // brute force: the five best by similarity to the centroid
        let mut all: Vec<(f64, u32)> = l
            .members(cl as u32)
            .iter()
            .filter(|&&m| v.kept_index(m as usize).is_some_and(|k| v.kept()[k] == m))
            .map(|&m| (cos(m, cl), m))
            .collect();
        all.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let want: Vec<u32> = all.iter().take(5).map(|a| a.1).collect();
        assert_eq!(near[cl], want, "cluster {cl}");
        let mean_pair = |rows: &[u32]| -> f64 {
            let mut s = 0.0;
            let mut n = 0;
            for i in 0..rows.len() {
                for j in 0..i {
                    let (a, b) = (&x[rows[i] as usize * d..][..d], &x[rows[j] as usize * d..][..d]);
                    let na = a.iter().map(|q| f64::from(*q).powi(2)).sum::<f64>().sqrt();
                    let nb = b.iter().map(|q| f64::from(*q).powi(2)).sum::<f64>().sqrt();
                    s += a.iter().zip(b).map(|(p, q)| f64::from(*p) * f64::from(*q)).sum::<f64>() / (na * nb);
                    n += 1;
                }
            }
            s / f64::from(n)
        };
        pair_div.0 += mean_pair(&near[cl]);
        pair_div.1 += mean_pair(&spread[cl]);
    }
    eprintln!(
        "mean pairwise cosine among picks: diversity 0 {:.4}, 0.7 {:.4}",
        pair_div.0 / l.n_clusters() as f64,
        pair_div.1 / l.n_clusters() as f64
    );
    assert!(pair_div.1 < pair_div.0);
}

#[test]
fn random_members_are_seeded_and_distinct() {
    let (x, labels, d) = messy(Metric::Cosine);
    let v = Vectors::new(&x, d, Metric::Cosine).unwrap();
    let l = Labels::from_labels(&labels).unwrap();
    let p = RepresentativeParams { per_cluster: 3, diversity: 0.3, random: 4 };
    let run = |seed| representatives(&v, &l, &p, &Control { seed, ..Default::default() }).unwrap();
    let (a, b, c) = (run(1), run(1), run(2));
    assert_eq!(a, b);
    assert_ne!(a, c);
    let none = representatives(&v, &l, &RepresentativeParams { random: 0, ..p.clone() }, &Control::default()).unwrap();
    for cl in 0..a.len() {
        assert_eq!(a[cl][..3], none[cl][..3], "the first picks do not depend on the random draw");
        assert_eq!(a[cl].len(), 7);
    }
}

#[test]
fn representatives_same_bytes_at_1_and_8_threads_cancel_progress_and_params() {
    let (x, truth) = mixture(6000, 24, 6, 0.5, 5);
    let v = Vectors::new(&x, 24, Metric::Cosine).unwrap();
    let l = Labels::from_labels(&truth.iter().map(|&t| Label::Cluster(t)).collect::<Vec<_>>()).unwrap();
    let p = RepresentativeParams { per_cluster: 6, diversity: 0.3, random: 2 };
    let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let eight = rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap();
    let run = || representatives(&v, &l, &p, &Control { seed: 8, ..Default::default() }).unwrap();
    assert_eq!(one.install(run), eight.install(run));

    let flag = AtomicBool::new(true);
    let c = Control { cancel: Some(&flag), ..Default::default() };
    assert_eq!(representatives(&v, &l, &p, &c).unwrap_err(), Error::Cancelled);
    flag.store(false, Ordering::Relaxed);

    let last = std::sync::Mutex::new((0u64, 0u64, true));
    let cb = |pr: rzn_cluster::Progress| {
        let mut g = last.lock().unwrap();
        g.2 &= pr.done >= g.0;
        *g = (pr.done, pr.total, g.2);
    };
    let c = Control { progress: Some(&cb), ..Default::default() };
    representatives(&v, &l, &p, &c).unwrap();
    let g = *last.lock().unwrap();
    assert!(g.2 && g.0 == g.1 && g.1 == l.n_clusters() as u64);

    for bad in [-0.1f32, 1.5, f32::NAN] {
        let q = RepresentativeParams { diversity: bad, ..p.clone() };
        assert!(matches!(representatives(&v, &l, &q, &Control::default()), Err(Error::InvalidParam { .. })));
    }
    let short = Labels::from_labels(&[Label::Cluster(0)]).unwrap();
    assert!(matches!(representatives(&v, &short, &p, &Control::default()), Err(Error::LengthMismatch { .. })));
    // per_cluster 0 gives empty lists
    let z =
        representatives(&v, &l, &RepresentativeParams { per_cluster: 0, random: 0, ..p }, &Control::default()).unwrap();
    assert!(z.iter().all(Vec::is_empty));
}

// ---------------------------------------------------------------------------------------------------------
// A2: choose the default `diversity` on the private parenting-questions sample (not in the repository).
//
//   RZN_SAMPLE_VECTORS=/path/questions.f32 RZN_SAMPLE_TITLES=/path/questions.jsonl [RZN_SAMPLE_K=300]
//   cargo test --release --test tree -- --ignored --nocapture diversity_sweep
// ---------------------------------------------------------------------------------------------------------

/// The `"title"` string of a JSON-lines record, unescaped crudely (enough for comparing titles).
fn title_of(line: &str) -> String {
    let Some(i) = line.find("\"title\": \"") else { return String::new() };
    let mut out = String::new();
    let mut chars = line[i + 10..].chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => break,
            '\\' => match chars.next() {
                Some('n') | Some('t') | Some('r') => out.push(' '),
                Some('u') => {
                    for _ in 0..4 {
                        chars.next();
                    }
                }
                Some(o) => out.push(o),
                None => break,
            },
            _ => out.push(c),
        }
    }
    out
}

fn normalise(t: &str) -> String {
    let s: String = t.chars().map(|c| if c.is_alphanumeric() { c.to_ascii_lowercase() } else { ' ' }).collect();
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[test]
#[ignore = "needs the private sample: RZN_SAMPLE_VECTORS and RZN_SAMPLE_TITLES"]
fn diversity_sweep() {
    let (Ok(vp), Ok(tp)) = (std::env::var("RZN_SAMPLE_VECTORS"), std::env::var("RZN_SAMPLE_TITLES")) else {
        eprintln!("RZN_SAMPLE_VECTORS and RZN_SAMPLE_TITLES not set");
        return;
    };
    let k: usize = std::env::var("RZN_SAMPLE_K").ok().and_then(|s| s.parse().ok()).unwrap_or(300);
    let d = 768;
    let bytes = std::fs::read(vp).unwrap();
    let x: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    drop(bytes);
    let titles: Vec<String> = std::fs::read_to_string(tp).unwrap().lines().map(|l| normalise(&title_of(l))).collect();
    assert_eq!(titles.len() * d, x.len());
    let v = Vectors::new(&x, d, Metric::Cosine).unwrap();
    eprintln!("sample: {} rows, {} kept, k-means k = {k} (cosine)", v.len(), v.report().kept);
    let t0 = std::time::Instant::now();
    let fit = rzn_cluster::kmeans(
        &v,
        &rzn_cluster::KMeansParams { k, max_iter: 50, ..Default::default() },
        &Control { seed: 1, ..Default::default() },
    )
    .unwrap();
    eprintln!("k-means {:.0}s, {} iterations", t0.elapsed().as_secs_f64(), fit.iterations);
    let l = fit.labels;
    let c = centroids(&v, &l).unwrap();
    let unit = |r: usize| -> Vec<f32> {
        let row = &x[r * d..(r + 1) * d];
        let n = row.iter().map(|a| a * a).sum::<f32>().sqrt();
        row.iter().map(|a| a / n).collect()
    };
    let cosine = |a: &[f32], b: &[f32]| -> f64 { a.iter().zip(b).map(|(p, q)| f64::from(*p) * f64::from(*q)).sum() };
    println!(
        "diversity | picks/cluster | sim to centroid | pairwise sim | coverage | dup-title picks | clusters with a dup title | distinct titles per cluster"
    );
    for div in [0.0f32, 0.1, 0.2, 0.3, 0.5, 0.7] {
        let p = RepresentativeParams { per_cluster: 5, diversity: div, random: 0 };
        let reps = representatives(&v, &l, &p, &Control { seed: 1, ..Default::default() }).unwrap();
        let (mut rel, mut pair, mut cov) = (0.0, 0.0, 0.0);
        let (mut picks, mut dup_picks, mut dup_clusters, mut distinct, mut nc) =
            (0usize, 0usize, 0usize, 0usize, 0usize);
        for (cl, r) in reps.iter().enumerate() {
            if r.len() < 5 {
                continue;
            }
            nc += 1;
            let us: Vec<Vec<f32>> = r.iter().map(|&i| unit(i as usize)).collect();
            rel += us.iter().map(|u| cosine(u, c.row(cl).unwrap())).sum::<f64>() / 5.0;
            let mut s = 0.0;
            for i in 0..5 {
                for j in 0..i {
                    s += cosine(&us[i], &us[j]);
                }
            }
            pair += s / 10.0;
            // coverage: mean over (up to 400) cluster rows of the best cosine to a pick
            let members = l.members(cl as u32);
            let step = members.len().div_ceil(400);
            let sample: Vec<&u32> = members.iter().step_by(step).collect();
            cov += sample
                .iter()
                .map(|&&m| us.iter().map(|u| cosine(u, &unit(m as usize))).fold(-1.0, f64::max))
                .sum::<f64>()
                / sample.len() as f64;
            let mut names: Vec<&str> = r.iter().map(|&i| titles[i as usize].as_str()).collect();
            names.sort_unstable();
            let uniq = {
                let mut n = names.clone();
                n.dedup();
                n.len()
            };
            picks += 5;
            dup_picks += 5 - uniq;
            dup_clusters += usize::from(uniq < 5);
            distinct += uniq;
        }
        let f = nc as f64;
        println!(
            "{div:>9.1} | {:>5} | {:.4} | {:.4} | {:.4} | {:.4} ({dup_picks}/{picks}) | {:.3} ({dup_clusters}/{nc}) | {:.3}",
            5,
            rel / f,
            pair / f,
            cov / f,
            dup_picks as f64 / picks as f64,
            dup_clusters as f64 / f,
            distinct as f64 / f
        );
    }
}
