//! Matryoshka truncation against a NumPy reference, and the properties the later steps rely on.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use rzn_cluster::{Control, Error, Metric, Reduction, Stage, Vectors, reduce};
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;

fn fixture(name: &str) -> (Vec<f32>, usize, usize) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/reference/reduce").join(format!("{name}.bin"));
    let bytes = std::fs::read(path).unwrap();
    let nl = bytes.iter().position(|&b| b == b'\n').unwrap();
    let h: Vec<&str> = std::str::from_utf8(&bytes[..nl]).unwrap().split_whitespace().collect();
    assert_eq!(h[0], "f32");
    let (rows, cols): (usize, usize) = (h[1].parse().unwrap(), h[2].parse().unwrap());
    let v: Vec<f32> = bytes[nl + 1..].chunks_exact(4).map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect();
    assert_eq!(v.len(), rows * cols);
    (v, rows, cols)
}

fn max_diff(got: &[f32], want: &[f32], dim: usize) -> f64 {
    let mut worst = 0f64;
    for (g, w) in got.chunks_exact(dim).zip(want.chunks_exact(dim)) {
        if w[0].is_nan() {
            assert!(g.iter().all(|x| x.is_nan()), "excluded row must be NaN");
            continue;
        }
        for (a, b) in g.iter().zip(w) {
            worst = worst.max((*a as f64 - *b as f64).abs());
        }
    }
    worst
}

fn check(name: &str, m: usize, metric: Metric) {
    let (x, _, d) = fixture("input");
    let (want, _, wd) = fixture(name);
    assert_eq!(wd, m);
    let v = Vectors::new(&x, d, metric).unwrap();
    let r = reduce(&v, &Reduction::Truncate(m), &Control::default()).unwrap();
    assert_eq!((r.dim(), r.len()), (m, v.len()));
    let diff = max_diff(r.as_slice(), &want, m);
    println!("{name}: max abs difference to NumPy {diff:.3e}");
    assert!(diff <= 1e-6, "{name}: {diff}");
}

#[test]
fn truncate_matches_numpy_cosine() {
    check("cos_128", 128, Metric::Cosine);
    check("cos_48", 48, Metric::Cosine);
}

#[test]
fn truncate_matches_numpy_euclidean() {
    check("euc_128", 128, Metric::Euclidean);
}

#[test]
fn rows_are_unit_length_and_exclusions_survive() {
    let (x, _, d) = fixture("input");
    let v = Vectors::new(&x, d, Metric::Cosine).unwrap();
    assert_eq!(v.report().excluded.len(), 2); // row 7 (NaN) and row 11 (zero)
    let r = reduce(&v, &Reduction::Truncate(64), &Control::default()).unwrap();
    let w = r.vectors().unwrap();
    assert_eq!((w.len(), w.dim()), (300, 64));
    // Same excluded rows, same ids, and the duplicate of row 3 still collapses onto it.
    let ids: Vec<u32> = w.report().excluded.iter().map(|e| e.0).collect();
    assert_eq!(ids, vec![7, 11]);
    assert_eq!(w.report().duplicate_of, vec![(20, 3)]);
    assert_eq!(r.input_report(), v.report());
    for i in 0..300 {
        if w.kept_index(i).is_none() {
            continue;
        }
        let n: f64 = w.row(i).unwrap().iter().map(|&x| x as f64 * x as f64).sum();
        assert!((n - 1.0).abs() < 1e-6, "row {i} norm^2 {n}");
    }
}

#[test]
fn none_copies_and_bad_sizes_fail() {
    let (x, _, d) = fixture("input");
    let v = Vectors::new(&x, d, Metric::Cosine).unwrap();
    let r = reduce(&v, &Reduction::None, &Control::default()).unwrap();
    assert_eq!(r.dim(), d);
    assert_eq!(&r.as_slice()[..d], &x[..d]);
    for m in [0, d + 1] {
        let e = reduce(&v, &Reduction::Truncate(m), &Control::default()).unwrap_err();
        assert!(matches!(e, Error::InvalidParam { name: "reduction", .. }), "{e:?}");
    }
    let empty = Vectors::new(&[], 4, Metric::Cosine).unwrap();
    assert_eq!(reduce(&empty, &Reduction::None, &Control::default()).unwrap_err(), Error::Empty);
}

#[test]
fn same_bytes_at_any_thread_count_with_progress_and_cancel() {
    let (x, _, d) = fixture("input");
    let v = Vectors::new(&x, d, Metric::Cosine).unwrap();
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| reduce(&v, &Reduction::Truncate(100), &Control::default()).unwrap())
    };
    let bits = |r: &rzn_cluster::Reduced| r.as_slice().iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&run(1)), bits(&run(8)));

    let seen = Mutex::new(Vec::new());
    let cb = |p: rzn_cluster::Progress| seen.lock().unwrap().push((p.stage, p.done, p.total));
    let c = Control { progress: Some(&cb), ..Control::default() };
    reduce(&v, &Reduction::Truncate(100), &c).unwrap();
    let seen = seen.into_inner().unwrap();
    assert_eq!(seen.first(), Some(&(Stage::Reduce, 0, 300)));
    assert_eq!(seen.last(), Some(&(Stage::Reduce, 300, 300)));

    let flag = AtomicBool::new(true);
    let c = Control { cancel: Some(&flag), ..Control::default() };
    assert_eq!(reduce(&v, &Reduction::Truncate(100), &c).unwrap_err(), Error::Cancelled);
}
