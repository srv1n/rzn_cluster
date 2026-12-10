//! Spec 6.2 "Guards": hand-built inputs, one per reason and mixes; counts and row ids exact.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use rzn_cluster::{Degenerate, Error, Metric, Reason, Vectors};

fn report_of(data: &[f32], dim: usize, metric: Metric) -> rzn_cluster::InputReport {
    Vectors::new(data, dim, metric).unwrap().report().clone()
}

#[test]
fn shape_is_the_only_error() {
    assert!(matches!(Vectors::new(&[1.0; 5], 2, Metric::Cosine), Err(Error::Shape { len: 5, dim: 2 })));
    assert!(matches!(Vectors::new(&[1.0; 4], 0, Metric::Euclidean), Err(Error::Shape { .. })));
    let empty = Vectors::new(&[], 3, Metric::Cosine).unwrap();
    assert_eq!(empty.len(), 0);
    assert_eq!(empty.report().degenerate, Some(Degenerate::NoRows));
}

#[test]
fn non_finite_rows() {
    let d = [1.0, 2.0, f32::NAN, 1.0, 3.0, f32::INFINITY, 0.5, 0.25, f32::NEG_INFINITY, 1.0, 2.0, 7.0];
    for metric in [Metric::Cosine, Metric::Euclidean] {
        let r = report_of(&d, 2, metric);
        assert_eq!(r.excluded, vec![(1, Reason::NonFinite), (2, Reason::NonFinite), (4, Reason::NonFinite)]);
        assert_eq!(r.counts.non_finite, 3);
        assert_eq!(r.kept, 3);
    }
    // A norm that overflows f32 arithmetic counts as non-finite.
    let r = report_of(&[1e30, 1e30, 1.0, 2.0], 2, Metric::Euclidean);
    assert_eq!(r.excluded, vec![(0, Reason::NonFinite)]);
}

#[test]
fn zero_norm_rows_cosine_only() {
    // Median norm is sqrt(5), so the cut is sqrt(5) * f32::EPSILON = 2.7e-7.
    let d = [
        0.0, 0.0, 3.0, 4.0, 1e-12, -1e-12, 1.0, 2.0, 0.0, 0.0, 2.0, 1.5, 2e-7, 1e-7, 4e-7, 0.0, 1.0, 2.0, 2.0, 1.0,
        3.0, 1.0, 1.0, 3.0,
    ];
    let r = report_of(&d, 2, Metric::Cosine);
    assert_eq!(
        r.excluded,
        vec![(0, Reason::ZeroNorm), (2, Reason::ZeroNorm), (4, Reason::ZeroNorm), (6, Reason::ZeroNorm)]
    );
    assert_eq!(r.counts.zero_norm, 4);
    assert_eq!(r.duplicate_of, vec![(8, 3)]);
    assert_eq!(r.kept, 7);
    // When most rows are zero the median is 0 and only exact zeros are excluded.
    let r = report_of(&[0.0, 0.0, 0.0, 0.0, 1e-30, 0.0], 2, Metric::Cosine);
    assert_eq!(r.excluded, vec![(0, Reason::ZeroNorm), (1, Reason::ZeroNorm)]);
    // Euclidean: the origin is an ordinary point; the second origin is a duplicate.
    let r = report_of(&d, 2, Metric::Euclidean);
    assert!(r.excluded.is_empty());
    assert_eq!(r.duplicate_of, vec![(4, 0), (8, 3)]);
    assert_eq!(r.kept, 10);
}

#[test]
fn constant_rows_cosine_only() {
    let d = [1.0, 1.0, 1.0, 0.2, 0.5, 0.1, -2.0, -2.0, -2.0, 0.3, 0.3, 0.30001];
    let r = report_of(&d, 3, Metric::Cosine);
    assert_eq!(r.excluded, vec![(0, Reason::Constant), (2, Reason::Constant)]);
    assert_eq!(r.counts.constant, 2);
    assert_eq!(r.kept, 2);
    assert!(report_of(&d, 3, Metric::Euclidean).excluded.is_empty());
    // Dimension 1: every row is constant, so the rule does not apply.
    assert!(report_of(&[1.0, 2.0, 3.0], 1, Metric::Cosine).excluded.is_empty());
}

#[test]
fn exact_duplicates_collapse_onto_first_kept_row() {
    let d = [
        1.0,
        2.0, // 0
        3.0,
        1.0, // 1
        1.0,
        2.0, // 2 -> 0
        f32::NAN,
        2.0, // 3 excluded
        3.0,
        1.0, // 4 -> 1
        1.0,
        2.0, // 5 -> 0
        -0.0,
        1.0, // 6
        0.0,
        1.0, // 7: different bits from 6, so not a duplicate
    ];
    let v = Vectors::new(&d, 2, Metric::Euclidean).unwrap();
    let r = v.report();
    assert_eq!(r.duplicate_of, vec![(2, 0), (4, 1), (5, 0)]);
    assert_eq!(r.counts.exact_duplicate, 3);
    assert_eq!(r.excluded, vec![(3, Reason::NonFinite)]);
    assert_eq!(r.kept, 4);
    assert_eq!(v.kept(), &[0, 1, 6, 7]);
    assert_eq!(v.weights(), &[3, 2, 1, 1]);
    assert_eq!(v.kept_index(5), Some(0));
    assert_eq!(v.kept_index(4), Some(1));
    assert_eq!(v.kept_index(3), None);
    assert_eq!(v.kept_index(7), Some(3));
}

#[test]
fn duplicate_of_an_excluded_row_is_excluded_too() {
    // Rows 0 and 1 are identical zero rows: both are excluded under cosine, neither is a duplicate.
    let d = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0];
    let r = report_of(&d, 2, Metric::Cosine);
    assert_eq!(r.excluded, vec![(0, Reason::ZeroNorm), (1, Reason::ZeroNorm)]);
    assert_eq!(r.duplicate_of, vec![(3, 2)]);
    assert_eq!(r.kept, 1);
    assert_eq!(r.degenerate, Some(Degenerate::SinglePoint));
}

#[test]
fn mixed_large_input_counts_exact() {
    // 10,000 rows of dimension 16 with planted bad rows and duplicates at known positions.
    let (n, dim) = (10_000usize, 16usize);
    let mut d = Vec::with_capacity(n * dim);
    let mut s = 0x1234_5678u64;
    for _ in 0..n * dim {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        d.push((s >> 40) as f32 / (1u64 << 24) as f32 + 0.1);
    }
    let mut want_excluded = Vec::new();
    let mut want_dups = Vec::new();
    for i in 0..n {
        let row = &mut d[i * dim..(i + 1) * dim];
        match i % 97 {
            3 => {
                row[5] = f32::NAN;
                want_excluded.push((i as u32, Reason::NonFinite));
            }
            11 => {
                row.fill(0.0);
                want_excluded.push((i as u32, Reason::ZeroNorm));
            }
            29 => {
                row.fill(0.7);
                want_excluded.push((i as u32, Reason::Constant));
            }
            _ => {}
        }
    }
    for i in 0..n {
        if i % 101 == 50 && i >= 200 {
            let src = i - 200;
            if src % 97 != 3 && src % 97 != 11 && src % 97 != 29 && i % 97 != 3 && i % 97 != 11 && i % 97 != 29 {
                let (a, b) = d.split_at_mut(i * dim);
                b[..dim].copy_from_slice(&a[src * dim..(src + 1) * dim]);
                want_dups.push((i as u32, src as u32));
            }
        }
    }
    let r = report_of(&d, dim, Metric::Cosine);
    assert_eq!(r.excluded, want_excluded);
    assert_eq!(r.duplicate_of, want_dups);
    assert_eq!(r.counts.non_finite as usize, want_excluded.iter().filter(|e| e.1 == Reason::NonFinite).count());
    assert_eq!(r.counts.zero_norm as usize, want_excluded.iter().filter(|e| e.1 == Reason::ZeroNorm).count());
    assert_eq!(r.counts.constant as usize, want_excluded.iter().filter(|e| e.1 == Reason::Constant).count());
    assert_eq!(r.counts.exact_duplicate as usize, want_dups.len());
    assert_eq!(r.kept as usize, n - want_excluded.len() - want_dups.len());
    assert_eq!(r.rows as usize, n);
}

#[test]
fn guards_do_not_depend_on_thread_count() {
    let mut d: Vec<f32> = (0..50_000u64 * 8).map(|i| ((i * 7919) % 1013) as f32).collect();
    d[17 * 8] = f32::NAN;
    let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let eight = rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap();
    let a = one.install(|| report_of(&d, 8, Metric::Cosine));
    let b = eight.install(|| report_of(&d, 8, Metric::Cosine));
    assert_eq!(a, b);
    assert!(a.counts.exact_duplicate > 0);
}
