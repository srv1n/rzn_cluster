//! S11: stability of two runs against scikit-learn's `adjusted_rand_score`, and the self and relabel checks.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use rzn_cluster::{Error, Label, Labels, compare};
use std::path::PathBuf;

const NOISE: u32 = u32::MAX - 1;
const EXC: u32 = u32::MAX;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/reference/compare")
}

fn label(x: u32) -> Label {
    match x {
        NOISE => Label::Noise,
        EXC => Label::Excluded,
        c => Label::Cluster(c),
    }
}

/// (labels of run A, labels of run B) of one fixture case.
fn case(i: usize) -> (Vec<Label>, Vec<Label>) {
    let bytes = std::fs::read(dir().join(format!("case{i}.bin"))).unwrap();
    let nl = bytes.iter().position(|&b| b == b'\n').unwrap();
    let body = &bytes[nl + 1..];
    let vals: Vec<u32> = body.chunks_exact(4).map(|x| u32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect();
    let a = vals.chunks_exact(2).map(|p| label(p[0])).collect();
    let b = vals.chunks_exact(2).map(|p| label(p[1])).collect();
    (a, b)
}

fn expected() -> Vec<(f64, f64, usize)> {
    let text = std::fs::read_to_string(dir().join("expected.txt")).unwrap();
    text.lines()
        .map(|l| {
            let p: Vec<&str> = l.split_whitespace().collect();
            (p[1].parse().unwrap(), p[2].parse().unwrap(), p[3].parse().unwrap())
        })
        .collect()
}

/// Brute-force best Jaccard of cluster `c` of A against clusters of B, on the scored rows.
fn brute_jaccard(a: &Labels, b: &Labels, c: u32) -> (Option<u32>, f64) {
    let scored = |i: usize| a.get(i) != Label::Excluded && b.get(i) != Label::Excluded;
    let in_a: Vec<usize> = (0..a.len()).filter(|&i| scored(i) && a.get(i) == Label::Cluster(c)).collect();
    let mut best = (None, 0.0);
    for d in 0..b.n_clusters() as u32 {
        let in_b: Vec<usize> = (0..a.len()).filter(|&i| scored(i) && b.get(i) == Label::Cluster(d)).collect();
        let inter = in_a.iter().filter(|&&i| b.get(i) == Label::Cluster(d)).count();
        if inter == 0 {
            continue;
        }
        let j = inter as f64 / (in_a.len() + in_b.len() - inter) as f64;
        if j > best.1 {
            best = (Some(d), j);
        }
    }
    best
}

#[test]
fn ari_matches_scikit_learn() {
    let exp = expected();
    let mut worst = 0f64;
    for (i, &(ari, ari_nn, scored)) in exp.iter().enumerate() {
        let (a, b) = case(i);
        let (a, b) = (Labels::from_labels(&a).unwrap(), Labels::from_labels(&b).unwrap());
        let s = compare(&a, &b).unwrap();
        let (d1, d2) = ((s.ari - ari).abs(), (s.ari_without_noise - ari_nn).abs());
        println!(
            "case{i}: ari {:.12} (sklearn {ari:.12}), without noise {:.12} ({ari_nn:.12}), scored {scored}",
            s.ari, s.ari_without_noise
        );
        assert!(d1 < 1e-9 && d2 < 1e-9, "case {i}: {d1} {d2}");
        worst = worst.max(d1).max(d2);
    }
    println!("worst difference from scikit-learn: {worst:e}");
}

#[test]
fn jaccard_matches_brute_force_and_noise_fractions() {
    for i in 0..5 {
        let (a, b) = case(i);
        let (a, b) = (Labels::from_labels(&a).unwrap(), Labels::from_labels(&b).unwrap());
        let s = compare(&a, &b).unwrap();
        assert_eq!(s.matches.len(), a.n_clusters());
        for &(c, m, j) in &s.matches {
            let (bm, bj) = brute_jaccard(&a, &b, c);
            assert_eq!(m, bm, "case {i} cluster {c}");
            assert!((j as f64 - bj).abs() < 1e-6, "case {i} cluster {c}: {j} vs {bj}");
        }
        let scored: Vec<usize> =
            (0..a.len()).filter(|&r| a.get(r) != Label::Excluded && b.get(r) != Label::Excluded).collect();
        let na = scored.iter().filter(|&&r| a.get(r) == Label::Noise).count() as f32 / scored.len() as f32;
        let nb = scored.iter().filter(|&&r| b.get(r) == Label::Noise).count() as f32 / scored.len() as f32;
        assert!((s.noise_a - na).abs() < 1e-6 && (s.noise_b - nb).abs() < 1e-6);
    }
}

#[test]
fn a_run_against_itself_and_a_relabelled_copy() {
    for i in 0..5 {
        let (a, _) = case(i);
        let la = Labels::from_labels(&a).unwrap();
        let s = compare(&la, &la).unwrap();
        assert_eq!(s.ari, 1.0);
        assert_eq!(s.ari_without_noise, 1.0);
        assert_eq!(s.matches.len(), la.n_clusters());
        for &(c, m, j) in &s.matches {
            assert_eq!((m, j), (Some(c), 1.0));
        }
        // A copy with the cluster ids reversed (the fixture's ids are not renumbered).
        let ids: std::collections::BTreeSet<u32> =
            a.iter().filter_map(|l| if let Label::Cluster(c) = l { Some(*c) } else { None }).collect();
        let ids: Vec<u32> = ids.into_iter().collect();
        let perm = |c: u32| ids.len() as u32 - 1 - ids.iter().position(|&x| x == c).unwrap() as u32;
        let permuted: Vec<Label> = a
            .iter()
            .map(|&l| match l {
                Label::Cluster(c) => Label::Cluster(perm(c)),
                o => o,
            })
            .collect();
        let lb = Labels::from_labels(&permuted).unwrap();
        // Same partition gives the same canonical labels.
        assert_eq!(la, lb);
        let s2 = compare(&la, &lb).unwrap();
        assert_eq!((s2.ari, s2.ari_without_noise), (1.0, 1.0));
        println!("case{i}: self and relabelled copy give ARI 1 and Jaccard 1 over {} clusters", la.n_clusters());
    }
}

#[test]
fn edge_cases() {
    let a = Labels::from_labels(&[Label::Cluster(0), Label::Cluster(0), Label::Cluster(1)]).unwrap();
    let short = Labels::from_labels(&[Label::Cluster(0)]).unwrap();
    assert!(matches!(compare(&a, &short), Err(Error::LengthMismatch { expected: 3, got: 1 })));
    // Empty, one row, everything excluded, everything noise.
    let e = Labels::from_labels(&[]).unwrap();
    assert_eq!(compare(&e, &e).unwrap().ari, 1.0);
    let ex = Labels::from_labels(&[Label::Excluded, Label::Excluded]).unwrap();
    let s = compare(&ex, &ex).unwrap();
    assert_eq!((s.ari, s.noise_a), (1.0, 0.0));
    let noise = Labels::from_labels(&[Label::Noise; 4]).unwrap();
    let s = compare(&noise, &noise).unwrap();
    assert_eq!((s.ari, s.noise_a, s.noise_b), (1.0, 1.0, 1.0));
    assert!(s.matches.is_empty());
    // A cluster whose rows are all excluded in the other run has no match.
    let x = Labels::from_labels(&[Label::Cluster(0), Label::Cluster(1), Label::Cluster(1)]).unwrap();
    let y = Labels::from_labels(&[Label::Excluded, Label::Cluster(0), Label::Cluster(0)]).unwrap();
    let s = compare(&x, &y).unwrap();
    assert_eq!(s.matches, vec![(0, None, 0.0), (1, Some(0), 1.0)]);
    // A cluster id beyond the row count is rejected.
    assert!(Labels::from_labels(&[Label::Cluster(5)]).is_err());
}
