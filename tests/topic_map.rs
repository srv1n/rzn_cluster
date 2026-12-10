//! Spec S13, `topic_map`: one call produces every output for all n rows, with the report; excluded rows
//! have NaN coordinates; fit on a sample goes through `place`; degenerate input gives noise at (0, 0).
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use rzn_cluster::{
    Control, Degenerate, Hints, KnnMethod, KnnParams, Label, LayoutParams, Machine, Metric, Origin, PlaceParams,
    PlanLimits, Reason, Reduction, TopicMap, TopicMapParams, Vectors, knn_graph, place, reduce, topic_map,
};

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn machine() -> Machine {
    Machine { ram_bytes: 64_000_000_000, cores: 8, kernel_gflops: 0.0, input_in_ram: true }
}

fn params() -> TopicMapParams<'static> {
    TopicMapParams {
        machine: Some(machine()),
        map: LayoutParams { epochs: Some(150), ..Default::default() },
        level_sizes: vec![8, 3],
        ..Default::default()
    }
}

/// Topics, with bad rows planted: NaN, infinity, zero rows, constant rows and copies of earlier rows.
fn noisy(n: usize, d: usize, seed: u64) -> Vec<f32> {
    let (mut data, _) = common::mixture(n, d, 12, 0.15, seed);
    for i in (0..n).step_by(97) {
        data[i * d + 3] = f32::NAN;
    }
    for i in (5..n).step_by(131) {
        data[i * d] = f32::INFINITY;
    }
    for i in (7..n).step_by(149) {
        data[i * d..(i + 1) * d].fill(0.0);
    }
    for i in (11..n).step_by(173) {
        data[i * d..(i + 1) * d].fill(0.25);
    }
    for i in (40..n).step_by(9) {
        let src = i - 17;
        let row = data[src * d..(src + 1) * d].to_vec();
        data[i * d..(i + 1) * d].copy_from_slice(&row);
    }
    data
}

/// Every per-row output covers all rows and follows spec 2.11's table.
fn check_rows(v: &Vectors, tm: &TopicMap) {
    let n = v.len();
    let dim = tm.map.dim;
    assert_eq!(tm.map.len(), n);
    assert_eq!(tm.clustering.labels.len(), n);
    assert_eq!(tm.clustering.strength.len(), n);
    assert_eq!(tm.report.origin.len(), n);
    let excluded: Vec<u32> = tm.report.input.excluded.iter().map(|e| e.0).collect();
    for r in 0..n {
        let is_excluded = excluded.binary_search(&(r as u32)).is_ok();
        let xy = &tm.map.coords[r * dim..(r + 1) * dim];
        assert_eq!(is_excluded, xy.iter().all(|x| x.is_nan()), "row {r}");
        assert_eq!(is_excluded, tm.map.get(r).is_none(), "row {r}");
        assert_eq!(is_excluded, tm.clustering.labels.get(r) == Label::Excluded, "row {r}");
        assert_eq!(is_excluded, tm.report.origin[r] == Origin::Excluded, "row {r}");
        if is_excluded {
            assert_eq!(tm.clustering.strength[r], 0.0);
        } else {
            assert!(xy.iter().all(|x| x.is_finite()), "row {r}");
            let s = tm.clustering.strength[r];
            assert!((0.0..=1.0).contains(&s), "row {r}: {s}");
            if tm.clustering.labels.get(r) == Label::Noise {
                assert_eq!(s, 0.0, "row {r}");
            }
        }
    }
    let k = tm.clustering.labels.n_clusters();
    assert_eq!(tm.clustering.persistence.len(), k);
    assert_eq!(tm.representatives.len(), k);
    for (c, reps) in tm.representatives.iter().enumerate() {
        assert!(!reps.is_empty());
        for &r in reps {
            assert_eq!(tm.clustering.labels.get(r as usize), Label::Cluster(c as u32));
        }
    }
    if k > 0 {
        assert_eq!(tm.tree.level_len(0), k);
        assert_eq!(tm.model.n_clusters(), k);
        for l in 0..tm.tree.n_levels().saturating_sub(1) {
            assert_eq!(tm.model.category(Label::Cluster(0), l + 1), Some(tm.tree.assignment(l + 1)[0]));
        }
    }
}

#[test]
fn one_call_every_output_for_all_rows() {
    let (n, d) = (3_000, 32);
    let data = noisy(n, d, 3);
    let v = Vectors::new(&data, d, Metric::Cosine).unwrap();
    let r = v.report();
    assert!(r.counts.non_finite > 0 && r.counts.zero_norm > 0 && r.counts.constant > 0 && r.counts.exact_duplicate > 0);
    let tm = topic_map(&v, &params(), &Control { seed: 7, ..Default::default() }).unwrap();
    check_rows(&v, &tm);
    let k = tm.clustering.labels.n_clusters();
    println!(
        "{n} rows: {k} clusters, {} noise, tree levels {:?}, plan notes {:?}",
        tm.clustering.labels.noise().len(),
        (0..tm.tree.n_levels()).map(|l| tm.tree.level_len(l)).collect::<Vec<_>>(),
        tm.report.plan.notes.iter().map(|x| x.to_string()).collect::<Vec<_>>()
    );
    assert!(k >= 6, "{k} clusters");
    assert_eq!(tm.tree.n_levels(), 3);
    assert_eq!((tm.tree.level_len(1), tm.tree.level_len(2)), (8, 3));
    // The report is the input's, the plan is the default band (exact, full precision, every row).
    assert_eq!(&tm.report.input, v.report());
    let p = &tm.report.plan;
    assert_eq!((p.reduction, p.knn, p.fit_rows, p.working_copy), (Reduction::None, Some(KnnMethod::Exact), n, false));
    assert!(tm.report.origin.iter().all(|&o| o != Origin::Placed));
    // Collapsed duplicates take their representative's coordinates, label and strength.
    for &(row, rep) in &r.duplicate_of {
        let (a, b) = (row as usize, rep as usize);
        assert_eq!(tm.map.get(a), tm.map.get(b));
        assert_eq!(tm.clustering.labels.get(a), tm.clustering.labels.get(b));
        assert_eq!(tm.clustering.strength[a], tm.clustering.strength[b]);
    }
    // The model places the fitted rows (v itself) back where they are.
    let pl = place(&tm.model, &v, &v, &PlaceParams::default(), &Control::default()).unwrap();
    assert!(same_bits(&pl.map.coords, &tm.map.coords));
    assert_eq!(pl.labels, tm.clustering.labels);
}

#[test]
fn reduced_working_copy() {
    let (n, d) = (2_000, 64);
    let data = noisy(n, d, 5);
    let v = Vectors::new(&data, d, Metric::Cosine).unwrap();
    // A machine with room for 32 values but not 64: the plan truncates (Matryoshka sizes 48 and 32).
    let limits = PlanLimits { min_dim: 32, reserve_bytes: 0, ..Default::default() };
    let peak32 = 2_000 * 32 * 4 + 700 * 2_000 + 4 * ((1024 + 4096) * 32 + 1024 * 4096);
    let p = TopicMapParams {
        machine: Some(Machine { ram_bytes: peak32, cores: 1, ..machine() }),
        hints: Hints { matryoshka_dims: vec![48, 32], limits, ..Default::default() },
        ..params()
    };
    let tm = topic_map(&v, &p, &Control::default()).unwrap();
    assert_eq!(tm.report.plan.reduction, Reduction::Truncate(32));
    assert!(tm.report.plan.working_copy);
    check_rows(&v, &tm);
    assert!(tm.clustering.labels.n_clusters() >= 4);
    // Fitted vectors for later placements: the reduction of v.
    let reduced = reduce(&v, &Reduction::Truncate(32), &Control::default()).unwrap();
    let fitted = reduced.vectors().unwrap();
    let pl = place(&tm.model, &fitted, &v, &PlaceParams::default(), &Control::default()).unwrap();
    assert!(same_bits(&pl.map.coords, &tm.map.coords));
    assert_eq!(pl.labels, tm.clustering.labels);
    // A row whose first 32 values are zero is excluded by the reduction, with its reason.
    let mut data2 = data.clone();
    data2[100 * d..100 * d + 32].fill(0.0);
    let v2 = Vectors::new(&data2, d, Metric::Cosine).unwrap();
    assert!(v2.kept_index(100).is_some());
    let tm2 = topic_map(&v2, &TopicMapParams { plan: Some(tm.report.plan.clone()), ..params() }, &Control::default())
        .unwrap();
    assert!(tm2.report.input.excluded.contains(&(100, Reason::ZeroNorm)));
    assert_eq!(tm2.clustering.labels.get(100), Label::Excluded);
    check_rows(&v2, &tm2);
}

#[test]
fn fit_on_a_sample_places_the_rest() {
    let (n, d) = (4_000, 32);
    let data = noisy(n, d, 9);
    let v = Vectors::new(&data, d, Metric::Cosine).unwrap();
    for reduction in [None, Some(24)] {
        let limits = PlanLimits { fit_cap: 1_200, min_dim: 24, int8: false, ..Default::default() };
        let mut m = machine();
        let dims = match reduction {
            Some(x) => {
                // Room for 24 values at 1,200 rows, not for 32.
                let scratch = 4 * ((1024 + 4096) * 24 + 1024 * 4096) + 32_768 * ((32 + 24) * 4 + 23 * 8 + 64);
                m = Machine { ram_bytes: 1_200 * (24 * 4 + 700) + scratch, cores: 1, ..m };
                vec![x]
            }
            None => Vec::new(),
        };
        let limits = PlanLimits { reserve_bytes: 0, ..limits };
        let p = TopicMapParams {
            machine: Some(m),
            hints: Hints { matryoshka_dims: dims, limits, ..Default::default() },
            ..params()
        };
        let tm = topic_map(&v, &p, &Control { seed: 3, ..Default::default() }).unwrap();
        let plan = &tm.report.plan;
        assert_eq!(plan.fit_rows, 1_200);
        assert_eq!(plan.reduction, reduction.map_or(Reduction::None, Reduction::Truncate));
        check_rows(&v, &tm);
        let fitted_rows: Vec<usize> = (0..n).filter(|&r| tm.report.origin[r] == Origin::Fitted).collect();
        let placed = tm.report.origin.iter().filter(|&&o| o == Origin::Placed).count();
        assert_eq!(fitted_rows.len(), 1_200);
        assert_eq!(fitted_rows.len() + placed + tm.report.input.excluded.len(), n);
        assert_eq!(tm.report.drift.placed as usize, placed);
        assert_eq!(tm.model.fit_rows(), 1_200);
        // Representatives are fitted rows.
        for reps in &tm.representatives {
            assert!(reps.iter().all(|&r| tm.report.origin[r as usize] == Origin::Fitted));
        }
        // Placed rows land in clusters: most of them, like the fitted rows.
        let noise_placed = (0..n)
            .filter(|&r| tm.report.origin[r] == Origin::Placed && tm.clustering.labels.get(r) == Label::Noise)
            .count();
        println!(
            "sample {reduction:?}: {} clusters, placed {placed} ({noise_placed} noise), notes {:?}",
            tm.clustering.labels.n_clusters(),
            plan.notes.iter().map(|x| x.to_string()).collect::<Vec<_>>()
        );
        assert!((noise_placed as f64) < 0.5 * placed as f64);
        // The caller rebuilds the fitted vectors from the rows marked fitted, and places any row as the
        // build did.
        let mut raw = Vec::new();
        for &r in &fitted_rows {
            raw.extend_from_slice(&data[r * d..(r + 1) * d]);
        }
        let fitted_input = Vectors::new(&raw, d, Metric::Cosine).unwrap();
        let reduced;
        let fitted = match reduction {
            Some(x) => {
                reduced = reduce(&fitted_input, &Reduction::Truncate(x), &Control::default()).unwrap();
                reduced.vectors().unwrap()
            }
            None => fitted_input.clone(),
        };
        let pl =
            place(&tm.model, &fitted, &v, &PlaceParams::default(), &Control { seed: 3, ..Default::default() }).unwrap();
        for r in 0..n {
            assert_eq!(pl.map.get(r), tm.map.get(r), "row {r}");
            assert_eq!(pl.labels.get(r), tm.clustering.labels.get(r), "row {r}");
        }
    }
}

#[test]
fn supplied_neighbours() {
    let (n, d) = (1_500, 16);
    let (data, _) = common::mixture(n, d, 8, 0.2, 4);
    let v = Vectors::new(&data, d, Metric::Euclidean).unwrap();
    let c = Control::default();
    let g = knn_graph(&v, &KnnParams { method: KnnMethod::Exact, ..Default::default() }, &c).unwrap();
    let own = topic_map(&v, &params(), &c).unwrap();
    let given = topic_map(&v, &TopicMapParams { neighbors: Some(&g), ..params() }, &c).unwrap();
    assert_eq!(given.report.plan.knn, None);
    assert_eq!(given.map, own.map);
    assert_eq!(given.clustering, own.clustering);
    assert_eq!(given.tree, own.tree);
    // A supplied graph cannot go with a reduction or a sample.
    let mut plan = own.report.plan.clone();
    plan.fit_rows = 100;
    assert!(topic_map(&v, &TopicMapParams { neighbors: Some(&g), plan: Some(plan), ..params() }, &c).is_err());
}

#[test]
fn degenerate_inputs_give_noise_at_the_origin() {
    let d = 4;
    let nan = [f32::NAN; 4];
    let one = [1.0, 2.0, 3.0, 4.5];
    let mut cases: Vec<(&str, Vec<f32>, Option<Degenerate>)> = vec![
        ("empty", Vec::new(), Some(Degenerate::NoRows)),
        ("one row", one.to_vec(), Some(Degenerate::SinglePoint)),
        ("all NaN", [nan, nan, nan].concat(), Some(Degenerate::NoRows)),
        ("all identical", [one; 30].concat(), Some(Degenerate::SinglePoint)),
    ];
    // Ten distinct rows (fewer than k + 1 = 16) and two bad ones.
    let mut few: Vec<f32> = (0..10).flat_map(|i| [i as f32, 1.0, (i * i) as f32, 2.0]).collect();
    few.extend_from_slice(&nan);
    few.extend_from_slice(&[0.0; 4]);
    cases.push(("ten distinct", few, Some(Degenerate::TooFewRows { need: 16, got: 10 })));
    for metric in [Metric::Cosine, Metric::Euclidean] {
        for (name, data, want) in &cases {
            let v = Vectors::new(data, d, metric).unwrap();
            let tm = topic_map(&v, &params(), &Control::default()).unwrap();
            let mut want = *want;
            if *name == "ten distinct" && metric == Metric::Euclidean {
                // The zero row is an ordinary point under Euclidean.
                want = Some(Degenerate::TooFewRows { need: 16, got: 11 });
            }
            assert_eq!(tm.report.input.degenerate, want, "{name} {metric:?}");
            check_rows(&v, &tm);
            assert_eq!(tm.clustering.labels.n_clusters(), 0);
            assert_eq!(tm.tree.n_levels(), 0);
            for r in 0..v.len() {
                if let Some(xy) = tm.map.get(r) {
                    assert_eq!(xy, &[0.0, 0.0], "{name}");
                    assert_eq!(tm.clustering.labels.get(r), Label::Noise);
                }
            }
            // The model places new rows as noise at the origin.
            let new = Vectors::new(&one, d, metric).unwrap();
            let pl = place(&tm.model, &v, &new, &PlaceParams::default(), &Control::default()).unwrap();
            assert_eq!((pl.map.get(0), pl.labels.get(0)), (Some(&[0.0f32, 0.0][..]), Label::Noise));
        }
    }
}

#[test]
fn too_little_weight_for_a_cluster_is_all_noise() {
    // 40 distinct rows, min_cluster_size 100: a map but no cluster.
    let (data, _) = common::mixture(40, 8, 3, 0.2, 2);
    let v = Vectors::new(&data, 8, Metric::Euclidean).unwrap();
    let mut p = params();
    p.hdbscan.min_cluster_size = Some(100);
    let tm = topic_map(&v, &p, &Control::default()).unwrap();
    assert_eq!(tm.report.input.degenerate, None);
    assert_eq!(tm.clustering.labels.n_clusters(), 0);
    assert_eq!(tm.clustering.labels.noise().len(), 40);
    assert_eq!(tm.tree.n_levels(), 0);
    assert!(tm.representatives.is_empty());
    check_rows(&v, &tm);
}
