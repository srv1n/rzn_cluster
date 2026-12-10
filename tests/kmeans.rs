//! Spec 6.2 k-means bars against scikit-learn, and determinism at 1 and 8 threads.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use rzn_cluster::{Control, Error, KMeansParams, Metric, Vectors, kmeans};
use std::sync::atomic::{AtomicBool, Ordering};

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Inertia at most 1.02 times scikit-learn's median over 5 seeds, applied to our median over the same five
/// seeds (a single seed of scikit-learn's own is up to 1.023 times its median on digits, so a per-seed bar
/// would fail the reference itself). Each of our seeds must also be within 1.02 of scikit-learn's worst.
fn inertia_bar(name: &str, data: &[f32], dim: usize) {
    let k = expected(&format!("{name}.kmeans_k"))[0] as usize;
    let reference = expected(&format!("{name}.kmeans_inertia_median"))[0];
    let worst = expected(&format!("{name}.kmeans_inertia")).into_iter().fold(0.0, f64::max);
    let v = Vectors::new(data, dim, Metric::Euclidean).unwrap();
    let ours: Vec<f64> = (0..5u64)
        .map(|seed| {
            kmeans(&v, &KMeansParams { k, ..Default::default() }, &Control { seed, ..Default::default() })
                .unwrap()
                .inertia
        })
        .collect();
    let ratio: Vec<f64> = ours.iter().map(|x| x / reference).collect();
    eprintln!(
        "{name}: k {k}, sklearn median {reference:.1}, ours {ours:.1?}, ratio {ratio:.4?}, our median ratio {:.4}",
        median(ours.clone()) / reference
    );
    let m = median(ours.clone()) / reference;
    assert!(m <= 1.02, "{name}: median inertia ratio {m:.4} above 1.02");
    for (seed, o) in ours.iter().enumerate() {
        assert!(
            *o <= 1.02 * worst,
            "{name} seed {seed}: inertia {o:.1} above 1.02 times scikit-learn's worst {worst:.1}"
        );
    }
}

#[test]
fn inertia_blobs_sep() {
    let (x, _, d) = f32s("blobs_sep");
    inertia_bar("blobs_sep", &x, d);
}

#[test]
fn inertia_blobs_hard() {
    let (x, _, d) = f32s("blobs_hard");
    inertia_bar("blobs_hard", &x, d);
}

#[test]
fn inertia_digits() {
    let (x, _, d) = f32s("digits");
    inertia_bar("digits", &x, d);
}

/// Weights: each row repeated w times collapses to one weighted row, which must match scikit-learn's
/// `sample_weight` inertia.
#[test]
fn inertia_weighted_through_duplicates() {
    let (x, n, d) = f32s("weighted");
    let (w, _, _) = u32s("weighted_w");
    let mut expanded = Vec::new();
    for round in 0..4 {
        for i in 0..n {
            if w[i] > round {
                expanded.extend_from_slice(&x[i * d..(i + 1) * d]);
            }
        }
    }
    let v = Vectors::new(&expanded, d, Metric::Euclidean).unwrap();
    assert_eq!(v.report().kept as usize, n);
    assert_eq!(v.weights(), &w[..]);
    let k = expected("weighted.kmeans_k")[0] as usize;
    let reference = expected("weighted.kmeans_inertia_median")[0];
    let ours: Vec<f64> = (0..5u64)
        .map(|seed| {
            kmeans(&v, &KMeansParams { k, ..Default::default() }, &Control { seed, ..Default::default() })
                .unwrap()
                .inertia
        })
        .collect();
    eprintln!("weighted: sklearn median {reference:.1}, ours {ours:.1?}");
    let m = median(ours.clone()) / reference;
    assert!(m <= 1.02, "weighted: median inertia ratio {m:.4}");
    // Every duplicate row carries its representative's label.
    let fit = kmeans(&v, &KMeansParams { k, ..Default::default() }, &Control::default()).unwrap();
    for (r, &(row, rep)) in v.report().duplicate_of.iter().enumerate() {
        assert_eq!(fit.labels.get(row as usize), fit.labels.get(rep as usize), "duplicate {r}");
    }
}

#[test]
fn ari_one_on_separated_blobs() {
    let (x, _, d) = f32s("blobs_sep");
    let (truth, _, _) = u32s("blobs_sep_truth");
    let v = Vectors::new(&x, d, Metric::Euclidean).unwrap();
    for seed in 0..5 {
        let fit =
            kmeans(&v, &KMeansParams { k: 8, ..Default::default() }, &Control { seed, ..Default::default() }).unwrap();
        assert_eq!(ari(&ids(&fit.labels), &truth), 1.0, "seed {seed}");
    }
}

#[test]
fn ari_one_on_separated_directions_cosine() {
    let (x, _, d) = f32s("cosine");
    let (truth, _, _) = u32s("cosine_truth");
    let v = Vectors::new(&x, d, Metric::Cosine).unwrap();
    let fit = kmeans(&v, &KMeansParams { k: 12, ..Default::default() }, &Control::default()).unwrap();
    assert_eq!(ari(&ids(&fit.labels), &truth), 1.0);
    for c in fit.centroids.chunks_exact(d) {
        let n: f32 = c.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((n - 1.0).abs() < 1e-5);
    }
}

#[test]
fn same_bytes_at_1_and_8_threads() {
    let (x, _, d) = f32s("blobs_hard");
    let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let eight = rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap();
    for metric in [Metric::Euclidean, Metric::Cosine] {
        let run = || {
            let v = Vectors::new(&x, d, metric).unwrap();
            kmeans(&v, &KMeansParams { k: 20, ..Default::default() }, &Control { seed: 9, ..Default::default() })
                .unwrap()
        };
        let (a, b) = (one.install(run), eight.install(run));
        assert_eq!(a.labels, b.labels);
        assert_eq!(a.inertia.to_bits(), b.inertia.to_bits());
        assert!(a.centroids.iter().zip(&b.centroids).all(|(p, q)| p.to_bits() == q.to_bits()));
    }
}

#[test]
fn labels_are_ordered_by_smallest_member() {
    let (x, _, d) = f32s("blobs_hard");
    let v = Vectors::new(&x, d, Metric::Euclidean).unwrap();
    let fit = kmeans(&v, &KMeansParams { k: 20, ..Default::default() }, &Control::default()).unwrap();
    let firsts: Vec<u32> = (0..fit.labels.n_clusters() as u32).map(|c| fit.labels.members(c)[0]).collect();
    assert!(firsts.windows(2).all(|w| w[0] < w[1]));
    assert_eq!(fit.labels.members(0)[0], 0);
    let total: usize = (0..20).map(|c| fit.labels.members(c).len()).sum();
    assert_eq!(total, v.len());
}

#[test]
fn bad_parameters_and_inputs() {
    let x = [0.0f32, 1.0, 2.0, 3.0, f32::NAN, 1.0];
    let v = Vectors::new(&x, 2, Metric::Euclidean).unwrap();
    let c = Control::default();
    assert!(matches!(kmeans(&v, &KMeansParams { k: 0, ..Default::default() }, &c), Err(Error::InvalidParam { .. })));
    assert!(matches!(
        kmeans(&v, &KMeansParams { k: 3, ..Default::default() }, &c),
        Err(Error::TooFewPoints { need: 3, got: 2 })
    ));
    assert!(matches!(
        kmeans(&v, &KMeansParams { tol: f64::NAN, ..Default::default() }, &c),
        Err(Error::InvalidParam { .. })
    ));
    assert!(matches!(
        kmeans(&v, &KMeansParams { max_iter: 0, ..Default::default() }, &c),
        Err(Error::InvalidParam { .. })
    ));
    let fit = kmeans(&v, &KMeansParams { k: 2, ..Default::default() }, &c).unwrap();
    assert_eq!(fit.labels.get(2), rzn_cluster::Label::Excluded);
    let bad_init = KMeansParams { k: 2, init: Some(vec![0.0; 3]), ..Default::default() };
    assert!(matches!(kmeans(&v, &bad_init, &c), Err(Error::LengthMismatch { expected: 4, got: 3 })));
    let init = KMeansParams { k: 2, init: Some(vec![0.0, 1.0, 2.0, 3.0]), ..Default::default() };
    let fit = kmeans(&v, &init, &c).unwrap();
    assert_eq!((fit.labels.members(0), fit.labels.members(1)), (&[0u32][..], &[1u32][..]));
    // k equal to the number of distinct rows; many duplicates.
    let dup = [1.0f32, 1.0, 1.0, 1.0, 2.0, 2.0, 1.0, 1.0];
    let v = Vectors::new(&dup, 2, Metric::Euclidean).unwrap();
    let fit = kmeans(&v, &KMeansParams { k: 2, ..Default::default() }, &c).unwrap();
    assert_eq!(fit.labels.members(0), &[0, 1, 3]);
    assert_eq!(fit.inertia, 0.0);
    // One row, k = 1.
    let v = Vectors::new(&[3.0, 4.0], 2, Metric::Cosine).unwrap();
    let fit = kmeans(&v, &KMeansParams { k: 1, ..Default::default() }, &c).unwrap();
    assert_eq!(fit.labels.members(0), &[0]);
    // Empty input.
    let v = Vectors::new(&[], 2, Metric::Cosine).unwrap();
    assert!(matches!(kmeans(&v, &KMeansParams { k: 1, ..Default::default() }, &c), Err(Error::TooFewPoints { .. })));
}

#[test]
fn cancel_and_progress() {
    let (x, _, d) = f32s("blobs_hard");
    let v = Vectors::new(&x, d, Metric::Euclidean).unwrap();
    let flag = AtomicBool::new(true);
    let c = Control { cancel: Some(&flag), ..Default::default() };
    assert_eq!(kmeans(&v, &KMeansParams { k: 20, ..Default::default() }, &c).unwrap_err(), Error::Cancelled);
    flag.store(false, Ordering::Relaxed);
    let seen = std::sync::Mutex::new(Vec::new());
    let cb = |p: rzn_cluster::Progress| seen.lock().unwrap().push((p.done, p.total));
    let c = Control { progress: Some(&cb), ..Default::default() };
    kmeans(&v, &KMeansParams { k: 20, ..Default::default() }, &c).unwrap();
    let seen = seen.into_inner().unwrap();
    assert!(seen.windows(2).all(|w| w[0].0 <= w[1].0));
    let last = seen.last().unwrap();
    assert_eq!(last.0, last.1);
}
