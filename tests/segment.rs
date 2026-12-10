//! Topic segments (spec 2.9, 2.11): agreement with the NumPy reference, excluded rows, edge cases, and an
//! ignored quality evaluation on private podcast transcripts.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use rzn_cluster::{Error, Metric, SegmentParams, Vectors, segment};
use std::path::PathBuf;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/reference/segment")
}

fn read_case(name: &str) -> (Vec<f32>, usize) {
    let bytes = std::fs::read(dir().join(format!("{name}.bin"))).unwrap();
    let nl = bytes.iter().position(|&b| b == b'\n').unwrap();
    let header = std::str::from_utf8(&bytes[..nl]).unwrap();
    let parts: Vec<&str> = header.split_whitespace().collect();
    assert_eq!(parts[0], "f32");
    let (rows, cols): (usize, usize) = (parts[1].parse().unwrap(), parts[2].parse().unwrap());
    let data: Vec<f32> =
        bytes[nl + 1..].chunks_exact(4).map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect();
    assert_eq!(data.len(), rows * cols);
    (data, cols)
}

#[test]
fn boundaries_match_numpy_reference() {
    let text = std::fs::read_to_string(dir().join("expected.txt")).unwrap();
    let mut runs = 0;
    let mut cases: std::collections::BTreeMap<String, (Vec<f32>, usize)> = Default::default();
    for line in text.lines().filter(|l| l.starts_with("case")) {
        let (head, tail) = line.split_once(" : ").unwrap();
        let f: Vec<&str> = head.split(' ').collect();
        let (data, dim) = cases.entry(f[0].to_string()).or_insert_with(|| read_case(f[0]));
        let v = Vectors::new(data, *dim, Metric::Cosine).unwrap();
        let p = SegmentParams {
            window: f[1].parse().unwrap(),
            cutoff: f[2].parse().unwrap(),
            min_len: f[3].parse().unwrap(),
            max_len: match f[4].parse::<usize>().unwrap() {
                0 => None,
                m => Some(m),
            },
        };
        let want: Vec<usize> = tail.split(' ').map(|x| x.parse().unwrap()).collect();
        assert_eq!(segment(&v, &p).unwrap(), want, "{line}");
        runs += 1;
    }
    assert!(runs >= 32, "ran {runs} reference runs");
    println!("segment: {runs} runs match the NumPy reference exactly");
}

/// Two topics of n / 2 identical passages each (so the input is full of exact duplicates).
fn two_topics(n: usize) -> Vec<f32> {
    let mut d = Vec::new();
    for i in 0..n {
        let t = 0.0f32;
        let row = if i < n / 2 { [1.0, 0.1 + t, 0.0] } else { [0.0, 0.1 + t, 1.0] };
        d.extend_from_slice(&row);
    }
    d
}

fn params() -> SegmentParams {
    SegmentParams { window: 2, cutoff: 0.5, min_len: 2, max_len: None }
}

#[test]
fn excluded_rows_never_start_a_segment_and_stay_in_the_previous_segment() {
    let mut d = two_topics(12);
    // The first passage of the second topic and the one before the cut are bad; so is the last row.
    d[6 * 3] = f32::NAN;
    d[5 * 3..6 * 3].copy_from_slice(&[0.0, 0.0, 0.0]);
    d[11 * 3..].copy_from_slice(&[2.0, 2.0, 2.0]);
    let v = Vectors::new(&d, 3, Metric::Cosine).unwrap();
    assert_eq!(v.report().excluded.len(), 3);
    let s = segment(&v, &params()).unwrap();
    // Rows 5 and 6 are excluded, so the segment starts at row 7, the next kept passage.
    assert_eq!(s, vec![0, 7]);
    // Leading excluded rows: the first segment still starts at 0.
    let mut d = two_topics(12);
    d[..3].copy_from_slice(&[f32::INFINITY, 0.0, 0.0]);
    let v = Vectors::new(&d, 3, Metric::Cosine).unwrap();
    assert_eq!(segment(&v, &params()).unwrap(), vec![0, 6]);
}

#[test]
fn duplicates_are_not_collapsed() {
    let a = two_topics(12);
    let va = Vectors::new(&a, 3, Metric::Cosine).unwrap();
    assert_eq!(va.report().counts.exact_duplicate, 10);
    // The boundary is where the topic changes, in input order, not where the first copy of a row sits.
    assert_eq!(segment(&va, &params()).unwrap(), vec![0, 6]);
    let same = [1.0f32, 2.0, 3.0].repeat(10);
    let v = Vectors::new(&same, 3, Metric::Cosine).unwrap();
    assert_eq!(v.report().counts.exact_duplicate, 9);
    assert_eq!(segment(&v, &params()).unwrap(), vec![0]);
}

#[test]
fn edge_cases_and_parameter_errors() {
    let empty: [f32; 0] = [];
    let v = Vectors::new(&empty, 3, Metric::Cosine).unwrap();
    assert_eq!(segment(&v, &params()), Err(Error::Empty));
    let one = [1.0f32, 0.0, 0.0];
    let v = Vectors::new(&one, 3, Metric::Cosine).unwrap();
    assert_eq!(segment(&v, &params()).unwrap(), vec![0]);
    let d = two_topics(12);
    let v = Vectors::new(&d, 3, Metric::Cosine).unwrap();
    for p in [
        SegmentParams { window: 0, ..params() },
        SegmentParams { min_len: 0, ..params() },
        SegmentParams { cutoff: f64::NAN, ..params() },
        SegmentParams { max_len: Some(1), ..params() },
    ] {
        assert!(matches!(segment(&v, &p), Err(Error::InvalidParam { .. })), "{p:?}");
    }
    // max_len splits a segment that no gap marks.
    let p = SegmentParams { window: 1, cutoff: -100.0, min_len: 2, max_len: Some(4) };
    let s = segment(&v, &p).unwrap();
    let mut edges = s.clone();
    edges.push(12);
    assert!(edges.windows(2).all(|w| w[1] - w[0] <= 4 && w[1] - w[0] >= 2), "{s:?}");
}

// ---------------------------------------------------------------------------------------------------------
// Quality evaluation on private data. Run with
//   cargo test --release --test segment -- --ignored --nocapture quality
// It reads the Lex Fridman passage embeddings (RZN_SEGMENT_DATA overrides the path) and prints aggregate
// numbers only.

fn pk_wd(truth: &[u32], hyp: &[u32]) -> (f64, f64) {
    let n = truth.len();
    let segs = truth.last().map_or(1, |&l| l as usize + 1);
    let k = (n / (2 * segs)).max(1);
    if n <= k {
        return (0.0, 0.0);
    }
    let (mut pk, mut wd) = (0usize, 0usize);
    for i in 0..n - k {
        let (rs, hs) = (truth[i] == truth[i + k], hyp[i] == hyp[i + k]);
        pk += (rs != hs) as usize;
        // Boundaries inside the window: label changes between i and i + k.
        let (rb, hb) = (truth[i + k] - truth[i], hyp[i + k] - hyp[i]);
        wd += (rb != hb) as usize;
    }
    (pk as f64 / (n - k) as f64, wd as f64 / (n - k) as f64)
}

fn labels_from_starts(n: usize, starts: &[usize]) -> Vec<u32> {
    let mut out = vec![0u32; n];
    for &s in starts.iter().skip(1) {
        for x in &mut out[s..] {
            *x += 1;
        }
    }
    out
}

fn equal_length(n: usize, segs: usize) -> Vec<u32> {
    (0..n).map(|i| (i * segs / n) as u32).collect()
}

struct Episode {
    start: usize,
    truth: Vec<u32>,
}

fn load(data: &std::path::Path, vec_name: &str, ids_name: &str) -> (Vec<f32>, Vec<Episode>) {
    let ids = std::fs::read_to_string(data.join(ids_name)).unwrap();
    let raw = std::fs::read(data.join(vec_name)).unwrap();
    let all: Vec<f32> = raw.chunks_exact(4).map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect();
    let dim = 768;
    let mut keep: Vec<f32> = Vec::new();
    let mut episodes: Vec<Episode> = Vec::new();
    let mut last = (String::new(), u32::MAX, 0u32);
    let mut count = 0usize;
    for (row, id) in ids.lines().enumerate() {
        let Some((slug, rest)) = id.split_once("#c") else { continue };
        let Some((ch, _)) = rest.split_once('p') else { continue };
        let ch: u32 = ch.parse().unwrap();
        if slug != last.0 {
            episodes.push(Episode { start: count, truth: Vec::new() });
            last = (slug.to_string(), ch, 0);
        } else if ch != last.1 {
            last.2 += 1;
            last.1 = ch;
        }
        episodes.last_mut().unwrap().truth.push(last.2);
        keep.extend_from_slice(&all[row * dim..(row + 1) * dim]);
        count += 1;
    }
    (keep, episodes)
}

#[derive(Default, Clone, Copy)]
struct Score {
    pk: f64,
    wd: f64,
    segs: f64,
}

fn evaluate(
    data: &[f32],
    eps: &[&Episode],
    p: &SegmentParams,
    base: impl Fn(usize, usize) -> Option<usize>,
) -> (Score, Score) {
    let (mut m, mut b) = (Score::default(), Score::default());
    for e in eps {
        let n = e.truth.len();
        let v = Vectors::new(&data[e.start * 768..(e.start + n) * 768], 768, Metric::Cosine).unwrap();
        let starts = segment(&v, p).unwrap();
        let hyp = labels_from_starts(n, &starts);
        let (pk, wd) = pk_wd(&e.truth, &hyp);
        m.pk += pk;
        m.wd += wd;
        m.segs += starts.len() as f64;
        let truth_segs = *e.truth.last().unwrap() as usize + 1;
        let want = base(starts.len(), truth_segs).unwrap_or(1);
        let (pk, wd) = pk_wd(&e.truth, &equal_length(n, want));
        b.pk += pk;
        b.wd += wd;
        b.segs += want as f64;
    }
    let k = eps.len() as f64;
    let avg = |s: Score| Score { pk: s.pk / k, wd: s.wd / k, segs: s.segs / k };
    (avg(m), avg(b))
}

fn refs<'a>(eps: &'a [Episode], ix: &[usize]) -> Vec<&'a Episode> {
    ix.iter().map(|&i| &eps[i]).collect()
}

#[test]
#[ignore = "reads private data"]
fn quality_on_lex_fridman() {
    let data = PathBuf::from(
        std::env::var("RZN_SEGMENT_DATA")
            .unwrap_or("/Users/sarav/Downloads/side/indexes/_experiments/podcasts-lex".into()),
    );
    let mut report = String::new();
    let sets = [
        ("Clustering prompt", "units.f32", "units.ids.txt"),
        ("Document prompt", "units-doc.f32", "units-doc.ids.txt"),
    ];
    let loaded: Vec<(Vec<f32>, Vec<Episode>)> = sets.iter().map(|s| load(&data, s.1, s.2)).collect();
    // Even-numbered episodes tune the parameters, odd-numbered ones are held out.
    let split = |eps: &'_ [Episode]| -> (Vec<usize>, Vec<usize>) {
        let usable: Vec<usize> = (0..eps.len()).filter(|&i| eps[i].truth.len() >= 6).collect();
        (usable.iter().copied().step_by(2).collect(), usable.iter().copied().skip(1).step_by(2).collect())
    };

    let mut rows: Vec<(f64, SegmentParams)> = Vec::new();
    for window in [1, 2, 3, 4, 6] {
        for cutoff in [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0] {
            for min_len in [1, 2, 3, 4, 6] {
                let p = SegmentParams { window, cutoff, min_len, max_len: None };
                let mut score = 0.0;
                for (x, eps) in &loaded {
                    let (train, _) = split(eps);
                    let (m, _) = evaluate(x, &refs(eps, &train), &p, |ours, _| Some(ours));
                    score += (m.pk + m.wd) / 4.0;
                }
                rows.push((score, p));
            }
        }
    }
    rows.sort_by(|a, b| a.0.total_cmp(&b.0));
    report += "Sweep on the training half, both embeddings together (score = mean of Pk and WindowDiff, averaged over the two sets)\n";
    report += "window cutoff min_len | score  | train segs Pk WD (Clustering) | segs Pk WD (Document)\n";
    for (score, p) in rows.iter().take(10) {
        let mut cells = String::new();
        for (x, eps) in &loaded {
            let (train, _) = split(eps);
            let (m, _) = evaluate(x, &refs(eps, &train), p, |ours, _| Some(ours));
            cells += &format!("| {:5.1} {:.3} {:.3} ", m.segs, m.pk, m.wd);
        }
        report += &format!("{:6} {:6} {:7} | {score:.4} {cells}\n", p.window, p.cutoff, p.min_len);
    }
    report += "best setting per window (score, cutoff, min_len)\n";
    for w in [1, 2, 3, 4, 6] {
        if let Some((score, p)) = rows.iter().find(|r| r.1.window == w) {
            report += &format!("  window {w}: {score:.4} cutoff {} min_len {}\n", p.cutoff, p.min_len);
        }
    }
    let best = rows[0].1.clone();
    report += &format!("chosen: {best:?}\n");
    for ((label, _, _), (x, eps)) in sets.iter().zip(&loaded) {
        let (train, test) = split(eps);
        let all: Vec<usize> = {
            let mut a = train.clone();
            a.extend(&test);
            a.sort();
            a
        };
        let chapters: usize = all.iter().map(|&i| *eps[i].truth.last().unwrap() as usize + 1).sum();
        report += &format!(
            "\n{label}: {} episodes, {} passages, {:.1} true segments per episode\n",
            all.len(),
            all.iter().map(|&i| eps[i].truth.len()).sum::<usize>(),
            chapters as f64 / all.len() as f64
        );
        for (name, set) in [("train", &train), ("held-out", &test), ("all", &all)] {
            let set = refs(eps, set);
            let (m, same) = evaluate(x, &set, &best, |ours, _| Some(ours));
            let (_, oracle) = evaluate(x, &set, &best, |_, truth| Some(truth));
            let (_, none) = evaluate(x, &set, &best, |_, _| Some(1));
            report += &format!(
                "{name:9} segs {:.1} | method Pk {:.3} WD {:.3} | equal-length same count Pk {:.3} WD {:.3} | equal-length true count Pk {:.3} WD {:.3} | one segment Pk {:.3} WD {:.3}\n",
                m.segs, m.pk, m.wd, same.pk, same.wd, oracle.pk, oracle.wd, none.pk, none.wd
            );
        }
        let d = SegmentParams::default();
        let (m, _) = evaluate(x, &refs(eps, &test), &d, |ours, _| Some(ours));
        report += &format!("shipped default {d:?} on held-out: segs {:.1} Pk {:.3} WD {:.3}\n", m.segs, m.pk, m.wd);
    }
    println!("{report}");
    let out = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(".tusker/scratch/CLU-T-0008");
    std::fs::create_dir_all(&out).unwrap();
    std::fs::write(out.join("quality.txt"), report).unwrap();
}
