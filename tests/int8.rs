//! Story P1 (spec 12, rulings R9 and R14): the int8 working copy.
//!
//! - Quantisation round trip: every kept value within half a scale step; scales are the largest magnitude
//!   per dimension over 127; excluded rows stay excluded; stored scales clamp new rows.
//! - kNN on the int8 copy (de-quantised blocks through the same kernel) against kNN on `f32`: recall.
//! - The planner picks int8 at the memory budgets where ruling R9 puts it.
//! - A model fitted on the int8 copy stores its scales and, saved and reloaded, places rows identically.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use rzn_cluster::{
    Budget, Control, Error, HdbscanParams, Hints, KnnGraph, KnnMethod, KnnParams, Label, LayoutParams,
    MODEL_FORMAT_VERSION, Machine, MapModel, Metric, ModelParams, Origin, PlaceParams, Placement, PlanLimits,
    Reduction, TopicMapParams, Vectors, hdbscan, knn_graph, layout, place, plan, quantise, reduce, topic_map,
};

fn unit(row: &[f32], metric: Metric) -> Vec<f64> {
    let r: Vec<f64> = row.iter().map(|&x| x as f64).collect();
    if metric == Metric::Euclidean {
        return r;
    }
    let n = r.iter().map(|x| x * x).sum::<f64>().sqrt();
    r.iter().map(|x| x / n).collect()
}

// ---------- quantisation round trip ----------

fn round_trip(metric: Metric) {
    let (n, d) = (1500, 48);
    let (mut x, _) = common::mixture(n, d, 6, 0.4, 3);
    // One wide dimension and one that is zero everywhere: scales follow each dimension.
    for i in 0..n {
        x[i * d + 5] *= 40.0;
        x[i * d + 9] = 0.0;
    }
    x[17 * d + 2] = f32::NAN;
    let v = Vectors::new(&x, d, metric).unwrap();
    let r = reduce(&v, &Reduction::Int8, &Control::default()).unwrap();
    assert_eq!((r.dim(), r.len(), r.reduction()), (d, n, Reduction::Int8));
    assert_eq!((r.codes().len(), r.scales().len(), r.as_slice().len()), (n * d, d, 0));
    let s = r.scales();
    assert_eq!(s[9], 0.0);
    // Scale = largest magnitude over 127, so the largest magnitude takes code 127 or -127.
    let mut worst = 0f64;
    let mut top = vec![0i8; d];
    for i in 0..n {
        let codes = &r.codes()[i * d..(i + 1) * d];
        if i == 17 {
            assert!(codes.iter().all(|&q| q == -128), "excluded row is all missing");
            continue;
        }
        let u = unit(&x[i * d..(i + 1) * d], metric);
        for j in 0..d {
            assert!(codes[j] >= -127, "row {i}");
            top[j] = top[j].max(codes[j].abs());
            let err = (u[j] - codes[j] as f64 * s[j] as f64).abs();
            // Half a step, plus f32 rounding of the value and of the step.
            let bound = 0.5 * s[j] as f64 + 1e-6 * u[j].abs() + 1e-12;
            assert!(err <= bound, "{metric:?} row {i} dim {j}: {err} > {bound}");
            if s[j] > 0.0 {
                worst = worst.max(err / s[j] as f64);
            }
        }
    }
    for (j, &t) in top.iter().enumerate() {
        assert_eq!(t, if j == 9 { 0 } else { 127 }, "dim {j}");
    }
    println!("{metric:?}: worst round-trip error {worst:.4} of a scale step (bound 0.5)");

    // The copy as vectors: the NaN row stays excluded (with its original reason in the input report).
    let w = r.vectors().unwrap();
    assert_eq!((w.len(), w.dim()), (n, d));
    assert!(w.kept_index(17).is_none());
    assert!(w.row(0).is_none(), "int8 rows are not f32 slices");
    assert_eq!(r.input_report(), v.report());

    // Stored scales: the same rows give the same codes; a value beyond the fit's range is clamped.
    let again = quantise(&v, s, &Control::default()).unwrap();
    assert_eq!(again.codes(), r.codes());
    let mut far = x[..d].to_vec();
    far[5] *= 1000.0;
    let fv = Vectors::new(&far, d, metric).unwrap();
    let q = quantise(&fv, s, &Control::default()).unwrap();
    assert!(q.codes()[5] == 127 || q.codes()[5] == -127);
    assert!(matches!(quantise(&fv, &s[1..], &Control::default()), Err(Error::InvalidParam { name: "scales", .. })));
    let mut bad = s.to_vec();
    bad[0] = f32::NAN;
    assert!(matches!(quantise(&fv, &bad, &Control::default()), Err(Error::InvalidParam { name: "scales", .. })));
}

#[test]
fn round_trip_within_half_a_step_euclidean() {
    round_trip(Metric::Euclidean);
}

#[test]
fn round_trip_within_half_a_step_cosine() {
    round_trip(Metric::Cosine);
}

#[test]
fn same_codes_at_any_thread_count_with_progress_and_cancel() {
    let (n, d) = (9000, 16);
    let (x, _) = common::mixture(n, d, 5, 0.3, 11);
    let v = Vectors::new(&x, d, Metric::Cosine).unwrap();
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| reduce(&v, &Reduction::Int8, &Control::default()).unwrap())
    };
    let (a, b) = (run(1), run(8));
    assert_eq!(a.codes(), b.codes());
    assert_eq!(
        a.scales().iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        b.scales().iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    let seen = std::sync::Mutex::new(Vec::new());
    let cb = |p: rzn_cluster::Progress| seen.lock().unwrap().push((p.done, p.total));
    reduce(&v, &Reduction::Int8, &Control { progress: Some(&cb), ..Default::default() }).unwrap();
    let seen = seen.into_inner().unwrap();
    assert!(seen.windows(2).all(|w| w[0].0 <= w[1].0));
    assert_eq!(seen.last(), Some(&(2 * n as u64, 2 * n as u64)));
    let flag = std::sync::atomic::AtomicBool::new(true);
    let c = Control { cancel: Some(&flag), ..Default::default() };
    assert_eq!(reduce(&v, &Reduction::Int8, &c).unwrap_err(), Error::Cancelled);
}

// ---------- kNN recall against f32 ----------

fn recall(a: &KnnGraph, b: &KnnGraph) -> f64 {
    let (mut hit, mut all) = (0usize, 0usize);
    for i in 0..a.len() {
        let want = a.neighbors(i);
        hit += b.neighbors(i).iter().filter(|j| want.contains(j)).count();
        all += want.len();
    }
    hit as f64 / all as f64
}

/// kNN on the int8 copy against kNN on the `f32` rows, exact and partitioned, both metrics. The int8
/// graph is built by de-quantising blocks into the `f32` scratch of the same kernel path. Bar: recall at
/// 15 of at least 0.95 (initial). E1 measured 0.906 against the floor's 0.909 on real vectors, through
/// approximate search; this checks the crate's own path on synthetic topics.
#[test]
fn int8_knn_recall_against_f32() {
    let (n, d) = (3000, 64);
    let (x, _) = common::mixture(n, d, 20, 0.6, 5);
    let c = Control::default();
    for metric in [Metric::Cosine, Metric::Euclidean] {
        let v = Vectors::new(&x, d, metric).unwrap();
        let r = reduce(&v, &Reduction::Int8, &c).unwrap();
        let w = r.vectors().unwrap();
        assert_eq!(w.report().kept, v.report().kept);
        for method in [KnnMethod::Exact, KnnMethod::Partitioned] {
            let kp = KnnParams { k: 15, method, ..Default::default() };
            let gf = knn_graph(&v, &kp, &c).unwrap();
            let gq = knn_graph(&w, &kp, &c).unwrap();
            let rec = recall(&gf, &gq);
            let mut dmax = 0f64;
            for i in 0..gf.len() {
                for (a, b) in gf.distances(i).iter().zip(gq.distances(i)) {
                    dmax = dmax.max((*a as f64 - *b as f64).abs() / (*a as f64).max(1e-3));
                }
            }
            println!(
                "{metric:?} {method:?}: int8 recall@15 against f32 {rec:.4}, worst relative distance change {dmax:.4}"
            );
            assert!(rec >= 0.95, "{metric:?} {method:?}: recall {rec}");
        }
    }
}

// ---------- planner ----------

const RESERVE: u64 = 2_000_000_000;

/// Rule 2 written out independently, with the bytes per stored value: working copy + the measured bytes
/// per fitted row (the partitioned kNN step's pool, S19, as every fit here is above `exact_below`; at least
/// S14's `PlanLimits::bytes_per_row`) + scratch (f32 scratch, also for int8).
fn peak(n: u64, d: u64, dim: u64, width: u64, cores: u64, in_ram: bool) -> u64 {
    let l = PlanLimits::default();
    let copy = if dim < d || width == 1 || !in_ram { n * dim * width } else { 0 };
    let row = l.bytes_per_row.max(l.pool_bytes * l.pool as u64);
    copy + row * n + cores * 4 * ((1024 + 4096) * dim + 1024 * 4096)
}

fn machine(ram: u64, in_ram: bool) -> Machine {
    Machine { ram_bytes: ram, cores: 8, kernel_gflops: 0.0, input_in_ram: in_ram }
}

/// Ruling R9's fallback order on 1M x 768 with EmbeddingGemma 2's sizes: full while it fits, then int8,
/// at every boundary; truncation to 512 only with int8 off or for time; nothing below `min_dim` 512.
#[test]
fn planner_picks_int8_at_the_right_budgets() {
    let n = 1_000_000;
    let h = Hints { matryoshka_dims: vec![512, 256, 128], ..Default::default() };
    let b = Budget::default();
    let full = peak(n, 768, 768, 4, 8, false);
    let int8 = peak(n, 768, 768, 1, 8, false);
    let t512 = peak(n, 768, 512, 4, 8, false);
    assert!(int8 < t512 && t512 < full);
    // (name, RAM, input in RAM, reduction, peak, rules)
    type Row = (&'static str, u64, bool, Reduction, u64, Vec<u8>);
    let cases: Vec<Row> = vec![
        ("full fits exactly", RESERVE + full, false, Reduction::None, full, vec![1, 2, 3, 7]),
        ("full one byte short: int8", RESERVE + full - 1, false, Reduction::Int8, int8, vec![1, 2, 4, 7]),
        ("int8 fits exactly", RESERVE + int8, false, Reduction::Int8, int8, vec![1, 2, 4, 7]),
        // Nothing fits and n is not above fit_cap: every row at the smallest peak, int8 (R4).
        ("int8 one byte short", RESERVE + int8 - 1, false, Reduction::Int8, int8, vec![1, 2, 4, 6, 7]),
        // Input in RAM: full needs no copy, int8 needs one.
        (
            "in RAM, full fits",
            RESERVE + peak(n, 768, 768, 4, 8, true),
            true,
            Reduction::None,
            peak(n, 768, 768, 4, 8, true),
            vec![1, 2, 3, 7],
        ),
    ];
    for (name, ram, in_ram, want, want_peak, want_rules) in cases {
        let p = plan(n as usize, 768, &machine(ram, in_ram), &b, &h);
        let rules: Vec<u8> = p.notes.iter().map(|x| x.rule).collect();
        assert_eq!((p.reduction, p.peak_bytes, rules), (want, want_peak, want_rules), "{name}: {:#?}", p.notes);
        assert_eq!(p.fit_rows, n as usize, "{name}");
        assert_eq!(p.working_copy, want != Reduction::None || !in_ram, "{name}");
        println!("{name}: {:?}", p.notes.iter().map(|x| x.to_string()).collect::<Vec<_>>());
    }
    let p = plan(n as usize, 768, &machine(RESERVE + full - 1, false), &b, &h);
    let r4 = p.notes.iter().find(|x| x.rule == 4).unwrap();
    assert_eq!((r4.value, r4.limit), (full as f64, (full - 1) as f64));
    assert!(r4.text.contains("int8 working copy") && r4.text.contains("R9"), "{}", r4.text);

    // int8 off: truncation to 512 is next; 256 and 128 are below min_dim 512.
    let off = Hints { limits: PlanLimits { int8: false, ..Default::default() }, ..h.clone() };
    let p = plan(n as usize, 768, &machine(RESERVE + full - 1, false), &b, &off);
    assert_eq!((p.reduction, p.peak_bytes), (Reduction::Truncate(512), t512));
    let p = plan(n as usize, 768, &machine(RESERVE + t512 - 1, false), &b, &off);
    assert_eq!(p.reduction, Reduction::Truncate(512), "never below min_dim 512");
    assert!(p.notes.iter().any(|x| x.rule == 6));

    // Supplied neighbours: never int8.
    let nb = Hints { has_neighbors: true, ..h.clone() };
    assert_eq!(plan(n as usize, 768, &machine(RESERVE + int8, false), &b, &nb).reduction, Reduction::None);

    // Time: int8 costs the full dimension's kernel work and an extra pass, so a budget the full dimension
    // misses goes to truncation, not int8.
    let mut fast = machine(64_000_000_000, false);
    fast.kernel_gflops = 300.0;
    let s_full = plan(n as usize, 768, &fast, &b, &h).seconds.unwrap();
    let p = plan(n as usize, 768, &fast, &Budget { seconds: Some(s_full.floor() as u32) }, &h);
    assert_eq!(p.reduction, Reduction::Truncate(512), "{:#?}", p.notes);
    let r4 = p.notes.iter().find(|x| x.rule == 4).unwrap();
    assert!(r4.text.contains("int8 needs"), "{}", r4.text);

    // Above fit_cap with nothing fitting at fit_cap rows: int8 allows the largest sample.
    let big = 3_000_000usize;
    let h1 = Hints {
        matryoshka_dims: vec![512],
        limits: PlanLimits { fit_cap: 2_000_000, ..Default::default() },
        ..Default::default()
    };
    let m = machine(RESERVE + peak(1_500_000, 768, 768, 1, 8, true) + 32_768 * (768 * 5 + 23 * 8 + 64), true);
    let p = plan(big, 768, &m, &b, &h1);
    assert_eq!(p.reduction, Reduction::Int8, "{:#?}", p.notes);
    assert!(p.fit_rows >= 1_400_000 && p.fit_rows < 2_000_000, "{}", p.fit_rows);
    let off = Hints { limits: PlanLimits { int8: false, ..h1.limits.clone() }, ..h1.clone() };
    let q = plan(big, 768, &m, &b, &off);
    assert_eq!(q.reduction, Reduction::Truncate(512));
    assert!(q.fit_rows < p.fit_rows);
    println!("sampled: int8 fits {} rows, truncation to 512 {}", p.fit_rows, q.fit_rows);
}

// ---------- the model ----------

fn bits(p: &Placement) -> (Vec<u32>, Vec<Label>, Vec<u32>) {
    (
        p.map.coords.iter().map(|x| x.to_bits()).collect(),
        (0..p.labels.len()).map(|i| p.labels.get(i)).collect(),
        p.strength.iter().map(|x| x.to_bits()).collect(),
    )
}

/// Fit on the int8 copy of 600 rows, save the model (`into_parts`), reload it (`from_parts`), and place
/// the other rows: identical bytes to the model that was never saved, also when the fitted int8 vectors
/// are rebuilt from the raw rows with the stored scales.
#[test]
fn saved_int8_model_places_identically() {
    let (n, d) = (900, 32);
    let (x, _) = common::mixture(n, d, 6, 0.3, 21);
    let (fit_x, new_x) = x.split_at(600 * d);
    let c = Control { seed: 4, ..Default::default() };
    let raw = Vectors::new(fit_x, d, Metric::Cosine).unwrap();
    let r = reduce(&raw, &Reduction::Int8, &c).unwrap();
    let fv = r.vectors().unwrap();
    let g = knn_graph(&fv, &KnnParams { k: 10, ..Default::default() }, &c).unwrap();
    let lp = LayoutParams { epochs: Some(60), ..Default::default() };
    let map = layout(&fv, &g, &lp, &c).unwrap();
    let cl =
        hdbscan(&map.as_vectors().unwrap(), &HdbscanParams { min_cluster_size: Some(10), ..Default::default() }, &c)
            .unwrap();
    let mp = ModelParams { layout: lp, reduction: Reduction::Int8, ..Default::default() };
    let model = MapModel::new(&fv, &g, &map, &cl.labels, &cl.strength, &mp, &c).unwrap();
    assert_eq!(model.int8_scales(), Some(r.scales()));
    assert_eq!(model.dim(), d);

    let parts = model.clone().into_parts();
    assert_eq!((parts.version, parts.reduction), (MODEL_FORMAT_VERSION, Reduction::Int8));
    assert_eq!(parts.int8_scales, r.scales());
    let back = MapModel::from_parts(parts.clone()).unwrap();
    assert_eq!(back, model);

    let new = Vectors::new(new_x, d, Metric::Cosine).unwrap();
    let pp = PlaceParams::default();
    let a = place(&model, &fv, &new, &pp, &c).unwrap();
    let b = place(&back, &fv, &new, &pp, &c).unwrap();
    assert_eq!(bits(&a), bits(&b));
    // The fitted int8 vectors rebuilt from the raw rows with the stored scales.
    let rebuilt = quantise(&raw, back.int8_scales().unwrap(), &c).unwrap();
    assert_eq!(rebuilt.codes(), r.codes());
    let b2 = place(&back, &rebuilt.vectors().unwrap(), &new, &pp, &c).unwrap();
    assert_eq!(bits(&a), bits(&b2));
    // One row alone gives the same bytes as in the batch (a pure function of model, row and seed).
    let one = Vectors::new(&new_x[7 * d..8 * d], d, Metric::Cosine).unwrap();
    let p1 = place(&back, &fv, &one, &pp, &c).unwrap();
    assert_eq!(p1.map.get(0).unwrap(), a.map.get(7).unwrap());
    assert_eq!(p1.labels.get(0), a.labels.get(7));
    // A fitted row lands on its fitted place.
    let first = Vectors::new(&fit_x[..d], d, Metric::Cosine).unwrap();
    let p0 = place(&back, &fv, &first, &pp, &c).unwrap();
    assert_eq!(p0.map.get(0).unwrap(), map.get(0).unwrap());
    assert_eq!(p0.labels.get(0), cl.labels.get(0));
    let placed = (0..a.labels.len()).filter(|&i| a.labels.get(i) != Label::Noise).count();
    println!("int8 model: {} clusters; {placed} of {} new rows placed in a cluster", model.n_clusters(), n - 600);

    // Fitted vectors that are not the model's int8 copy are refused.
    assert!(matches!(place(&model, &raw, &new, &pp, &c), Err(Error::ModelMismatch { .. })));
    let other = reduce(&Vectors::new(&x[..600 * d], d, Metric::Cosine).unwrap(), &Reduction::None, &c).unwrap();
    assert!(matches!(place(&model, &other.vectors().unwrap(), &new, &pp, &c), Err(Error::ModelMismatch { .. })));
    let mut scaled = r.scales().to_vec();
    scaled[0] *= 2.0;
    let wrong = quantise(&raw, &scaled, &c).unwrap();
    assert!(matches!(place(&model, &wrong.vectors().unwrap(), &new, &pp, &c), Err(Error::ModelMismatch { .. })));

    // Format checks: wrong scale count, an int8 model in format 1, unknown versions.
    let mut bad = parts.clone();
    bad.int8_scales.pop();
    assert!(matches!(MapModel::from_parts(bad), Err(Error::InvalidParam { name: "int8_scales", .. })));
    let mut bad = parts.clone();
    bad.version = 1;
    assert!(matches!(MapModel::from_parts(bad), Err(Error::InvalidParam { name: "reduction", .. })));
    for v in [0, MODEL_FORMAT_VERSION + 1] {
        let mut bad = parts.clone();
        bad.version = v;
        assert!(matches!(MapModel::from_parts(bad), Err(Error::InvalidParam { name: "version", .. })));
    }
}

/// A model stored before the int8 copy existed (format 1, no scales) still loads and places the same.
#[test]
fn format_1_models_still_load() {
    let (n, d) = (400, 16);
    let (x, _) = common::mixture(n, d, 4, 0.3, 8);
    let c = Control::default();
    let v = Vectors::new(&x[..300 * d], d, Metric::Euclidean).unwrap();
    let g = knn_graph(&v, &KnnParams { k: 8, ..Default::default() }, &c).unwrap();
    let lp = LayoutParams { epochs: Some(40), ..Default::default() };
    let map = layout(&v, &g, &lp, &c).unwrap();
    let cl = hdbscan(&v, &HdbscanParams { min_cluster_size: Some(10), ..Default::default() }, &c).unwrap();
    let model =
        MapModel::new(&v, &g, &map, &cl.labels, &cl.strength, &ModelParams { layout: lp, ..Default::default() }, &c)
            .unwrap();
    let mut parts = model.clone().into_parts();
    assert!(parts.int8_scales.is_empty());
    parts.version = 1;
    let old = MapModel::from_parts(parts.clone()).unwrap();
    assert_eq!(old.int8_scales(), None);
    let new = Vectors::new(&x[300 * d..], d, Metric::Euclidean).unwrap();
    let pp = PlaceParams::default();
    assert_eq!(bits(&place(&model, &v, &new, &pp, &c).unwrap()), bits(&place(&old, &v, &new, &pp, &c).unwrap()));
    parts.int8_scales = vec![1.0; d];
    assert!(matches!(MapModel::from_parts(parts), Err(Error::InvalidParam { name: "int8_scales", .. })));
}

// ---------- the pipeline ----------

/// `topic_map` on a plan with the int8 copy, with and without a sample: every row gets a result, the
/// model is int8 with the scales of the fitted rows, the clusters agree with the `f32` run, and the rows
/// placed during the build match `place` on the saved model.
#[test]
fn topic_map_on_the_int8_copy() {
    let (n, d) = (1200, 32);
    let (x, truth) = common::mixture(n, d, 8, 0.25, 13);
    let v = Vectors::new(&x, d, Metric::Cosine).unwrap();
    let c = Control { seed: 2, ..Default::default() };
    let base = TopicMapParams {
        machine: Some(Machine { ram_bytes: 64_000_000_000, cores: 8, kernel_gflops: 0.0, input_in_ram: true }),
        map: LayoutParams { epochs: Some(120), ..Default::default() },
        level_sizes: vec![4],
        ..Default::default()
    };
    let f32_run = topic_map(&v, &base, &c).unwrap();
    assert_eq!(f32_run.report.plan.reduction, Reduction::None);
    let mut pl = f32_run.report.plan.clone();
    pl.reduction = Reduction::Int8;
    pl.working_copy = true;
    let tm = topic_map(&v, &TopicMapParams { plan: Some(pl.clone()), ..base.clone() }, &c).unwrap();
    assert_eq!(tm.map.len(), n);
    assert!(tm.report.origin.iter().all(|&o| o == Origin::Fitted));
    let r = reduce(&v, &Reduction::Int8, &c).unwrap();
    assert_eq!(tm.model.int8_scales(), Some(r.scales()));
    let a = common::ids(&f32_run.clustering.labels);
    let b = common::ids(&tm.clustering.labels);
    let ari = common::ari(&a, &b);
    let ari_truth = common::ari(&truth, &b);
    println!(
        "topic_map int8 against f32: ARI {ari:.4}; against truth {ari_truth:.4} (f32 {:.4}); clusters {} vs {}",
        common::ari(&truth, &a),
        tm.clustering.labels.n_clusters(),
        f32_run.clustering.labels.n_clusters()
    );
    assert!(ari >= 0.9, "{ari}");

    // Sampled: fit on 700 rows quantised with the sample's scales, place the rest.
    pl.fit_rows = 700;
    pl.working_copy = false;
    let tm = topic_map(&v, &TopicMapParams { plan: Some(pl), ..base.clone() }, &c).unwrap();
    let fitted: Vec<usize> = (0..n).filter(|&i| tm.report.origin[i] == Origin::Fitted).collect();
    let placed: Vec<usize> = (0..n).filter(|&i| tm.report.origin[i] == Origin::Placed).collect();
    assert_eq!((fitted.len(), placed.len()), (700, 500));
    let rows = |ids: &[usize]| ids.iter().flat_map(|&i| x[i * d..(i + 1) * d].iter().copied()).collect::<Vec<f32>>();
    let fx = rows(&fitted);
    let fraw = Vectors::new(&fx, d, Metric::Cosine).unwrap();
    let fr = reduce(&fraw, &Reduction::Int8, &c).unwrap();
    assert_eq!(tm.model.int8_scales(), Some(fr.scales()), "scales come from the fitted rows");
    let back = MapModel::from_parts(tm.model.clone().into_parts()).unwrap();
    let px = rows(&placed);
    let pv = Vectors::new(&px, d, Metric::Cosine).unwrap();
    let again = place(&back, &fr.vectors().unwrap(), &pv, &base.place, &c).unwrap();
    for (t, &i) in placed.iter().enumerate() {
        assert_eq!(again.map.get(t), tm.map.get(i), "row {i}");
        assert_eq!(again.labels.get(t), tm.clustering.labels.get(i), "row {i}");
    }
}
