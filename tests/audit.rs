//! Spec S13, the control audit (spec 6.3 and 3) over every public function:
//!
//! - determinism: same output bytes at 1 and 8 threads;
//! - cancel: with the flag already set, `Cancelled` without a full block; set mid-run, `Cancelled` after at
//!   most one further block, cell or epoch;
//! - progress: per stage, `done` never decreases and ends equal to `total`;
//! - bad rows never fail `topic_map` or `place`; bad parameters return an error, never a panic;
//! - a `tracing` subscriber sees one span per stage, and nothing is printed on standard output.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use rzn_cluster::*;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

type Run<'a> = Box<dyn Fn(&Control) -> Result<String> + Sync + 'a>;

struct Case<'a> {
    name: &'static str,
    run: Run<'a>,
    /// Takes a `Control` and does enough work to be cancelled and to report progress.
    long: bool,
}

fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap()
}

fn machine() -> Machine {
    Machine { ram_bytes: 64_000_000_000, cores: 8, kernel_gflops: 0.0, input_in_ram: true }
}

/// Mixture topics with every kind of bad row.
fn noisy(n: usize, d: usize, seed: u64) -> Vec<f32> {
    let (mut data, _) = common::mixture(n, d, 10, 0.2, seed);
    for i in (3..n).step_by(101) {
        data[i * d] = f32::NAN;
    }
    for i in (8..n).step_by(151) {
        data[i * d..(i + 1) * d].fill(0.0);
    }
    for i in (13..n).step_by(163) {
        data[i * d..(i + 1) * d].fill(-0.5);
    }
    for i in (30..n).step_by(7) {
        let row = data[(i - 11) * d..(i - 10) * d].to_vec();
        data[i * d..(i + 1) * d].copy_from_slice(&row);
    }
    data
}

fn dbg<T: std::fmt::Debug>(r: Result<T>) -> Result<String> {
    r.map(|x| format!("{x:?}"))
}

fn audit(cases: &[Case]) {
    let (p1, p8) = (pool(1), pool(8));
    for case in cases {
        // Determinism, and progress at 8 threads.
        let log = Mutex::new(Vec::<Progress>::new());
        let cb = |p: Progress| log.lock().unwrap().push(p);
        let one = p1.install(|| (case.run)(&Control { seed: 5, ..Default::default() })).unwrap();
        let eight = p8.install(|| (case.run)(&Control { seed: 5, progress: Some(&cb), ..Default::default() })).unwrap();
        assert!(one == eight, "{}: output differs between 1 and 8 threads", case.name);
        if !case.long {
            continue;
        }
        let log = log.into_inner().unwrap();
        assert!(!log.is_empty(), "{}: no progress", case.name);
        check_progress(case.name, &log);

        // Cancel with the flag already set: no unit of work done.
        let set = AtomicBool::new(true);
        let log = Mutex::new(Vec::<Progress>::new());
        let cb = |p: Progress| log.lock().unwrap().push(p);
        let r = p8.install(|| (case.run)(&Control { seed: 5, cancel: Some(&set), progress: Some(&cb) }));
        assert!(matches!(r, Err(Error::Cancelled)), "{}: pre-set flag gave {:?}", case.name, r.map(|_| ()));
        let done: Vec<_> = log.into_inner().unwrap().into_iter().filter(|p| p.done > 0).collect();
        assert!(done.is_empty(), "{}: work done after a pre-set cancel: {done:?}", case.name);

        // Cancel mid-run, at 1 thread: the flag is set from the progress callback at report j.
        let reports = {
            let count = AtomicUsize::new(0);
            let cb = |_: Progress| {
                count.fetch_add(1, Ordering::Relaxed);
            };
            p1.install(|| (case.run)(&Control { seed: 5, progress: Some(&cb), ..Default::default() })).unwrap();
            count.into_inner()
        };
        let mut worst = 0;
        for j in [1, reports / 4, reports / 2, reports * 3 / 4, reports.saturating_sub(2)] {
            if j == 0 || j >= reports {
                continue;
            }
            let flag = AtomicBool::new(false);
            let seen = Mutex::new(Vec::<Progress>::new());
            let cb = |p: Progress| {
                let mut s = seen.lock().unwrap();
                s.push(p);
                if s.len() == j {
                    flag.store(true, Ordering::Relaxed);
                }
            };
            let r = p1.install(|| (case.run)(&Control { seed: 5, cancel: Some(&flag), progress: Some(&cb) }));
            assert!(
                matches!(r, Err(Error::Cancelled)),
                "{}: cancel at report {j} of {reports} not honoured",
                case.name
            );
            // Reports after the flag that show more work done in their stage.
            let s = seen.into_inner().unwrap();
            let mut last: Vec<(Stage, u64)> = Vec::new();
            let mut further = 0;
            for (t, p) in s.iter().enumerate() {
                let prev = last.iter().find(|e| e.0 == p.stage).map(|e| e.1);
                if t >= j && prev.is_some_and(|x| p.done > x) {
                    further += 1;
                }
                match last.iter_mut().find(|e| e.0 == p.stage) {
                    Some(e) => e.1 = p.done,
                    None => last.push((p.stage, p.done)),
                }
            }
            worst = worst.max(further);
            assert!(further <= 1, "{}: {further} more units after cancel at report {j}: {:?}", case.name, &s[j - 1..]);
        }
        println!(
            "{}: deterministic, {reports} progress reports, cancel honoured (at most {worst} further unit)",
            case.name
        );
    }
}

fn check_progress(name: &str, log: &[Progress]) {
    let mut last: Vec<Progress> = Vec::new();
    for p in log {
        assert!(p.done <= p.total, "{name}: {p:?}");
        match last.iter_mut().find(|e| e.stage == p.stage) {
            Some(e) => {
                assert!(p.done >= e.done, "{name}: done decreased in {:?}: {} after {}", p.stage, p.done, e.done);
                *e = *p;
            }
            None => last.push(*p),
        }
    }
    for e in &last {
        assert_eq!(e.done, e.total, "{name}: stage {:?} ended at {} of {}", e.stage, e.done, e.total);
    }
}

#[test]
fn every_public_function() {
    let (n, d) = (2_500, 24);
    let data = noisy(n, d, 1);
    let v = Vectors::new(&data, d, Metric::Cosine).unwrap();
    let c0 = Control::default();
    let knn_exact = KnnParams::default();
    let knn_part = KnnParams { method: KnnMethod::Partitioned, ..Default::default() };
    let g = knn_graph(&v, &knn_part, &c0).unwrap();
    let lp = LayoutParams { epochs: Some(40), ..Default::default() };
    let map = layout(&v, &g, &lp, &c0).unwrap();
    let pts = map.as_vectors().unwrap();
    let hp = HdbscanParams::default();
    let cl = hdbscan(&pts, &hp, &c0).unwrap();
    let mp = ModelParams { layout: lp.clone(), ..Default::default() };
    let model = MapModel::new(&v, &g, &map, &cl.labels, &cl.strength, &mp, &c0).unwrap();
    let new_data = noisy(600, d, 2);
    let new = Vectors::new(&new_data, d, Metric::Cosine).unwrap();
    let cent = centroids(&v, &cl.labels).unwrap();
    let words: Vec<String> = (0..n).map(|i| format!("w{} w{} x{}", i % 17, i % 5, i % 3)).collect();
    let texts: Vec<&str> = words.iter().map(|s| s.as_str()).collect();
    let terms = TermIds::from_texts(&texts, &[]);
    let docs = terms.docs().unwrap();
    // A fit of more than 30,000 nodes on an exact graph: `MapModel::new` builds cells (cancellable).
    let (big_data, _) = common::mixture(31_000, 8, 20, 0.3, 4);
    let big = Vectors::new(&big_data, 8, Metric::Euclidean).unwrap();
    let big_g = knn_graph(&big, &KnnParams { k: 5, method: KnnMethod::Exact, ..Default::default() }, &c0).unwrap();
    let big_map = Layout { dim: 2, coords: big_data.chunks_exact(8).flat_map(|r| [r[0], r[1]]).collect() };
    let big_labels = Labels::from_labels(&vec![Label::Noise; 31_000]).unwrap();
    let big_strength = vec![0f32; 31_000];
    let tm_params = TopicMapParams {
        machine: Some(machine()),
        map: LayoutParams { epochs: Some(60), ..Default::default() },
        cluster_space: ClusterSpace::Layout(LayoutParams {
            dim: 5,
            min_dist: 0.0,
            epochs: Some(60),
            ..Default::default()
        }),
        ..Default::default()
    };
    let tm_sampled = TopicMapParams {
        hints: Hints {
            matryoshka_dims: vec![16],
            limits: PlanLimits { fit_cap: 1_000, min_dim: 16, int8: false, ..Default::default() },
            ..Default::default()
        },
        // Room for 16 values at 1,000 rows only.
        machine: Some(Machine { ram_bytes: 2_000_000_000 + 31_500_000, cores: 1, ..machine() }),
        ..tm_params.clone()
    };
    let sampled_plan = topic_map(&v, &tm_sampled, &c0).unwrap().report.plan;
    assert_eq!((sampled_plan.fit_rows, sampled_plan.reduction), (1_000, Reduction::Truncate(16)));
    let int8_plan = Plan { reduction: Reduction::Int8, ..sampled_plan.clone() };
    let int8_copy = reduce(&v, &Reduction::Int8, &c0).unwrap();
    let int8_v = int8_copy.vectors().unwrap();
    let int8_g = knn_graph(&int8_v, &knn_part, &c0).unwrap();
    let int8_map = layout(&int8_v, &int8_g, &lp, &c0).unwrap();
    let int8_cl = hdbscan(&int8_map.as_vectors().unwrap(), &hp, &c0).unwrap();
    let int8_mp = ModelParams { layout: lp.clone(), reduction: Reduction::Int8, ..Default::default() };
    let int8_model =
        MapModel::new(&int8_v, &int8_g, &int8_map, &int8_cl.labels, &int8_cl.strength, &int8_mp, &c0).unwrap();
    let staleness_t = StalenessThresholds { max_placed_share: Some(0.1), ..Default::default() };
    let drift = Drift { placed: 10, excluded: 1, noise: 2, nn_distance_sum: 1 << 32 };

    let cases: Vec<Case> = vec![
        Case {
            name: "kmeans",
            run: Box::new(|c| dbg(kmeans(&v, &KMeansParams { k: 10, ..Default::default() }, c))),
            long: true,
        },
        Case { name: "knn_graph exact", run: Box::new(|c| dbg(knn_graph(&v, &knn_exact, c))), long: true },
        Case { name: "knn_graph partitioned", run: Box::new(|c| dbg(knn_graph(&v, &knn_part, c))), long: true },
        Case {
            name: "knn_graph near duplicates",
            run: Box::new(|c| dbg(knn_graph(&v, &KnnParams { dup_eps: 0.01, ..knn_part.clone() }, c))),
            long: true,
        },
        Case {
            name: "reduce",
            run: Box::new(|c| reduce(&v, &Reduction::Truncate(12), c).map(|r| format!("{:?}", r.as_slice()))),
            long: true,
        },
        Case {
            name: "reduce int8",
            run: Box::new(|c| reduce(&v, &Reduction::Int8, c).map(|r| format!("{:?} {:?}", r.codes(), r.scales()))),
            long: true,
        },
        Case {
            name: "quantise",
            run: Box::new(|c| quantise(&new, int8_copy.scales(), c).map(|r| format!("{:?}", r.codes()))),
            long: true,
        },
        Case { name: "knn_graph int8", run: Box::new(|c| dbg(knn_graph(&int8_v, &knn_part, c))), long: true },
        Case {
            name: "place int8",
            run: Box::new(|c| dbg(place(&int8_model, &int8_v, &new, &PlaceParams::default(), c))),
            long: true,
        },
        Case { name: "layout", run: Box::new(|c| dbg(layout(&v, &g, &lp, c))), long: true },
        Case {
            name: "layout adam",
            run: Box::new(|c| dbg(layout(&v, &g, &LayoutParams { optimizer: Optimizer::Adam, ..lp.clone() }, c))),
            long: true,
        },
        Case { name: "hdbscan exact", run: Box::new(|c| dbg(hdbscan(&pts, &hp, c))), long: true },
        Case {
            name: "hdbscan graph",
            run: Box::new(|c| dbg(hdbscan(&pts, &HdbscanParams { path: HdbscanPath::Graph, ..hp.clone() }, c))),
            long: true,
        },
        Case {
            name: "representatives",
            run: Box::new(|c| {
                dbg(representatives(&v, &cl.labels, &RepresentativeParams { random: 2, ..Default::default() }, c))
            }),
            long: true,
        },
        Case { name: "place", run: Box::new(|c| dbg(place(&model, &v, &new, &PlaceParams::default(), c))), long: true },
        Case {
            name: "MapModel::new with cells",
            run: Box::new(|c| {
                dbg(MapModel::new(&big, &big_g, &big_map, &big_labels, &big_strength, &ModelParams::default(), c))
            }),
            long: true,
        },
        Case { name: "topic_map", run: Box::new(|c| dbg(topic_map(&v, &tm_params, c))), long: true },
        Case {
            name: "topic_map sampled and reduced",
            run: Box::new(|c| {
                dbg(topic_map(&v, &TopicMapParams { plan: Some(sampled_plan.clone()), ..tm_params.clone() }, c))
            }),
            long: true,
        },
        Case {
            name: "topic_map sampled int8",
            run: Box::new(|c| {
                dbg(topic_map(&v, &TopicMapParams { plan: Some(int8_plan.clone()), ..tm_params.clone() }, c))
            }),
            long: true,
        },
        Case { name: "Vectors::new", run: Box::new(|_| dbg(Vectors::new(&data, d, Metric::Cosine))), long: false },
        Case {
            name: "KnnGraph::from_parts",
            run: Box::new(|_| {
                let ids: Vec<u32> = (0..n * 3).map(|i| ((i * 7 + 1) % n) as u32).collect();
                let ds: Vec<f32> = (0..n * 3).map(|i| (i % 13) as f32 * 0.1).collect();
                dbg(KnnGraph::from_parts(&v, 3, &ids, &ds))
            }),
            long: false,
        },
        Case { name: "centroids", run: Box::new(|_| dbg(centroids(&v, &cl.labels))), long: false },
        Case { name: "topic_tree", run: Box::new(|_| dbg(topic_tree(&cent, &[6, 2]))), long: false },
        Case {
            name: "keywords",
            run: Box::new(|_| dbg(keywords(&docs, &cl.labels, &KeywordParams::default()))),
            long: false,
        },
        Case { name: "segment", run: Box::new(|_| dbg(segment(&v, &SegmentParams::default()))), long: false },
        Case { name: "compare", run: Box::new(|_| dbg(compare(&cl.labels, &model_labels(&cl.labels)))), long: false },
        Case {
            name: "staleness",
            run: Box::new(|_| Ok(format!("{:?}", staleness(&model, &drift, &staleness_t)))),
            long: false,
        },
        Case {
            name: "plan",
            run: Box::new(|_| {
                Ok(format!("{:?}", plan(5_000_000, 768, &machine(), &Budget::default(), &Hints::default())))
            }),
            long: false,
        },
    ];
    audit(&cases);
}

fn model_labels(l: &Labels) -> Labels {
    let v: Vec<Label> = (0..l.len()).map(|i| if i % 9 == 0 { Label::Noise } else { l.get(i) }).collect();
    Labels::from_labels(&v).unwrap()
}

// ---------- bad rows never fail a run (bad parameters: tests/audit_params.rs) ----------

/// Generated inputs: sizes around k, every kind of bad row, all identical, half duplicated.
fn generated() -> Vec<(String, Vec<f32>, usize)> {
    let mut out = Vec::new();
    let mut g = common::Gen(77);
    for &d in &[1usize, 2, 8] {
        for &n in &[0usize, 1, 2, 5, 15, 16, 17, 40, 300] {
            for kind in 0..7 {
                let mut x: Vec<f32> = (0..n * d).map(|_| g.normal() + if g.next() < 0.5 { 4.0 } else { 0.0 }).collect();
                for i in 0..n {
                    let row = &mut x[i * d..(i + 1) * d];
                    match kind {
                        1 if i % 3 == 0 => row[0] = f32::NAN,
                        2 if i % 4 == 1 => row[d - 1] = f32::NEG_INFINITY,
                        3 if i % 2 == 0 => row.fill(0.0),
                        4 if i % 3 == 2 => row.fill(1.5),
                        6 if i % 5 == 0 => row.fill(f32::MAX),
                        _ => {}
                    }
                }
                if kind == 5 {
                    // Half the rows copies of the first; then every row identical for d = 1.
                    let first: Vec<f32> = x.iter().take(d).copied().collect();
                    for i in (0..n).step_by(2) {
                        x[i * d..(i + 1) * d].copy_from_slice(&first);
                    }
                }
                out.push((format!("n {n} d {d} kind {kind}"), x, d));
            }
        }
        out.push((format!("all identical d {d}"), vec![0.75; 50 * d], d));
    }
    out
}

#[test]
fn bad_rows_never_fail_topic_map_or_place() {
    let p = TopicMapParams {
        machine: Some(machine()),
        map: LayoutParams { epochs: Some(20), ..Default::default() },
        cluster_space: ClusterSpace::Layout(LayoutParams {
            dim: 5,
            min_dist: 0.0,
            epochs: Some(20),
            ..Default::default()
        }),
        ..Default::default()
    };
    let cases = generated();
    let mut degenerate = 0;
    for metric in [Metric::Cosine, Metric::Euclidean] {
        for (name, x, d) in &cases {
            let v = Vectors::new(x, *d, metric).unwrap();
            let tm = topic_map(&v, &p, &Control::default()).unwrap_or_else(|e| panic!("{name} {metric:?}: {e}"));
            degenerate += tm.report.input.degenerate.is_some() as usize;
            for r in 0..v.len() {
                let excluded = v.kept_index(r).is_none();
                assert_eq!(excluded, tm.map.get(r).is_none(), "{name}");
                assert_eq!(excluded, tm.clustering.labels.get(r) == Label::Excluded, "{name}");
                if tm.report.input.degenerate.is_some() && !excluded {
                    assert_eq!(tm.map.get(r), Some(&[0.0f32, 0.0][..]), "{name}");
                    assert_eq!(tm.clustering.labels.get(r), Label::Noise, "{name}");
                }
            }
            // Place every generated input of the same dimension on this model.
            for (other, y, e) in cases.iter().filter(|c| c.2 == *d).step_by(5) {
                let new = Vectors::new(y, *e, metric).unwrap();
                let pl = place(&tm.model, &v, &new, &PlaceParams::default(), &Control::default())
                    .unwrap_or_else(|err| panic!("place {other} on {name} {metric:?}: {err}"));
                for r in 0..new.len() {
                    assert_eq!(new.kept_index(r).is_none(), pl.map.get(r).is_none(), "{other} on {name}");
                }
            }
        }
    }
    println!("{} generated inputs under two metrics, {degenerate} degenerate, all Ok", cases.len());
    // A length that is not a multiple of dim is the one data error.
    assert!(matches!(Vectors::new(&[1.0, 2.0, 3.0], 2, Metric::Cosine), Err(Error::Shape { .. })));
    assert!(matches!(Vectors::new(&[1.0, 2.0], 0, Metric::Cosine), Err(Error::Shape { .. })));
}

// ---------- tracing spans, and nothing on standard output ----------

#[derive(Default)]
struct Seen {
    spans: Mutex<Vec<(String, tracing::Level)>>,
    events: AtomicU64,
    next: AtomicU64,
}

struct Recorder(Arc<Seen>);

impl tracing::Subscriber for Recorder {
    fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
        true
    }
    fn new_span(&self, a: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        let m = a.metadata();
        self.0.spans.lock().unwrap().push((m.name().to_string(), *m.level()));
        tracing::span::Id::from_u64(self.0.next.fetch_add(1, Ordering::Relaxed) + 1)
    }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, _: &tracing::Event<'_>) {
        self.0.events.fetch_add(1, Ordering::Relaxed);
    }
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

fn info_spans(seen: &Seen) -> Vec<(String, usize)> {
    let mut names: Vec<String> =
        seen.spans.lock().unwrap().iter().filter(|s| s.1 == tracing::Level::INFO).map(|s| s.0.clone()).collect();
    names.sort();
    let mut out: Vec<(String, usize)> = Vec::new();
    for s in names {
        match out.last_mut() {
            Some(l) if l.0 == s => l.1 += 1,
            _ => out.push((s, 1)),
        }
    }
    out
}

/// Callsite interest in `tracing` is global, so the subscriber test runs alone in a child process.
#[test]
fn one_tracing_span_per_stage() {
    let exe = std::env::current_exe().unwrap();
    let out = std::process::Command::new(exe)
        .args(["--exact", "child_tracing_spans", "--ignored", "--nocapture", "--test-threads=1"])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    println!("{stdout}");
    assert!(out.status.success(), "child failed: {stdout} {}", String::from_utf8_lossy(&out.stderr));
    assert!(stdout.contains("test result: ok. 1 passed"), "{stdout}");
}

#[test]
#[ignore = "run as a child process by one_tracing_span_per_stage"]
fn child_tracing_spans() {
    let (n, d) = (1_500, 16);
    let data = noisy(n, d, 6);
    let p = TopicMapParams {
        machine: Some(machine()),
        map: LayoutParams { epochs: Some(30), ..Default::default() },
        cluster_space: ClusterSpace::Layout(LayoutParams {
            dim: 5,
            min_dist: 0.0,
            epochs: Some(30),
            ..Default::default()
        }),
        ..Default::default()
    };
    let one = pool(1);
    let seen = Arc::new(Seen::default());
    let tm = one.install(|| {
        tracing::subscriber::with_default(Recorder(seen.clone()), || {
            let v = Vectors::new(&data, d, Metric::Cosine).unwrap();
            topic_map(&v, &p, &Control::default()).unwrap()
        })
    });
    let spans = info_spans(&seen);
    println!("info spans: {spans:?}; {} events", seen.events.load(Ordering::Relaxed));
    let want: Vec<(String, usize)> = [
        ("centroids", 1),
        ("condense", 1),
        ("core_distances", 1),
        ("fuzzy_graph", 2),
        // The input's guards, and the guards of the clustering space's points.
        ("guard", 2),
        ("hdbscan", 1),
        ("knn", 1),
        ("layout", 2),
        ("layout_init", 2),
        ("plan", 1),
        ("representatives", 1),
        ("spanning_tree", 1),
        ("topic_map", 1),
        ("topic_tree", 1),
    ]
    .iter()
    .map(|&(s, c)| (s.to_string(), c))
    .collect();
    assert_eq!(spans, want);
    assert!(tm.clustering.labels.n_clusters() > 0);

    // The sampled, reduced build adds the sample and the placement of the rest.
    let ps = TopicMapParams {
        plan: Some(Plan { fit_rows: 600, reduction: Reduction::Truncate(8), ..tm.report.plan.clone() }),
        ..p.clone()
    };
    let seen = Arc::new(Seen::default());
    one.install(|| {
        tracing::subscriber::with_default(Recorder(seen.clone()), || {
            let v = Vectors::new(&data, d, Metric::Cosine).unwrap();
            topic_map(&v, &ps, &Control::default()).unwrap()
        })
    });
    let spans = info_spans(&seen);
    println!("sampled build, info spans: {spans:?}");
    let count = |name: &str| spans.iter().find(|s| s.0 == name).map_or(0, |s| s.1);
    assert_eq!((count("sample"), count("place_rest"), count("place"), count("plan")), (1, 1, 1, 0));
    assert!(count("reduce") >= 2 && count("knn") == 1 && count("hdbscan") == 1);
}

/// Run by `nothing_on_standard_output` in a child process: the whole pipeline with every public function.
#[test]
#[ignore = "run as a child process by nothing_on_standard_output"]
fn child_pipeline_quiet() {
    let (n, d) = (1_200, 16);
    let data = noisy(n, d, 8);
    let v = Vectors::new(&data, d, Metric::Cosine).unwrap();
    let p = TopicMapParams {
        machine: Some(machine()),
        map: LayoutParams { epochs: Some(20), ..Default::default() },
        plan: None,
        ..Default::default()
    };
    let tm = topic_map(&v, &p, &Control::default()).unwrap();
    let pl = place(&tm.model, &v, &v, &PlaceParams::default(), &Control::default()).unwrap();
    let _ = staleness(&tm.model, &pl.drift, &StalenessThresholds::default());
    let _ = kmeans(&v, &KMeansParams { k: 5, ..Default::default() }, &Control::default()).unwrap();
    let _ = reduce(&v, &Reduction::Truncate(8), &Control::default()).unwrap();
    let _ = segment(&v, &SegmentParams::default()).unwrap();
    let _ = compare(&tm.clustering.labels, &pl.labels).unwrap();
    let _ = Machine::detect(Some(1 << 30)).unwrap();
    let _ = calibrate();
}

#[test]
fn nothing_on_standard_output() {
    let exe = std::env::current_exe().unwrap();
    let out = std::process::Command::new(exe)
        .args(["--exact", "child_pipeline_quiet", "--ignored", "--nocapture", "--test-threads=1"])
        .output()
        .unwrap();
    assert!(out.status.success(), "child failed: {}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    let foreign: Vec<&str> = stdout
        .lines()
        .filter(|l| {
            !(l.is_empty() || l.starts_with("running ") || l.starts_with("test ") || l.starts_with("test result:"))
        })
        .collect();
    assert!(foreign.is_empty(), "printed on stdout: {foreign:?}");
    assert!(stdout.contains("test child_pipeline_quiet ... ok"), "{stdout}");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.trim().is_empty(), "printed on stderr: {stderr}");
    // And no print macro in the library source (doc examples aside).
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut stack = vec![src];
    while let Some(dir) = stack.pop() {
        for e in std::fs::read_dir(dir).unwrap() {
            let path = e.unwrap().path();
            if path.is_dir() {
                stack.push(path);
                continue;
            }
            if path.file_name().is_some_and(|f| f.to_string_lossy().ends_with("tests.rs")) {
                continue;
            }
            let text = std::fs::read_to_string(&path).unwrap();
            // Unit tests at the end of a file may print; library code may not.
            let lib = text.split("#[cfg(test)]\nmod tests {").next().unwrap_or("");
            for (i, line) in lib.lines().enumerate() {
                let code = line.trim_start();
                if code.starts_with("//") {
                    continue;
                }
                for mac in ["print!(", "println!(", "eprint!(", "eprintln!(", "dbg!("] {
                    assert!(!code.contains(mac), "{}:{}: {line}", path.display(), i + 1);
                }
            }
        }
    }
}
