//! Spec S13, the control audit (spec 6.3), bad parameters: every parameter at 0 and at its maximum, through
//! `topic_map` and through each step, returns an error or a result and never panics (run it under the test
//! profile, which has overflow checks: `cargo test --test audit_params`).
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use rzn_cluster::*;

fn machine() -> Machine {
    Machine { ram_bytes: 64_000_000_000, cores: 8, kernel_gflops: 0.0, input_in_ram: true }
}

fn dbg<T: std::fmt::Debug>(r: Result<T>) -> Result<String> {
    r.map(|x| format!("{x:?}"))
}

/// Mixture topics with NaN, zero and constant rows and copies.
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

#[test]
fn parameters_at_zero_and_maximum_are_errors_not_panics() {
    let (data, _) = common::mixture(300, 8, 4, 0.2, 3);
    let v = Vectors::new(&data, 8, Metric::Euclidean).unwrap();
    let base = TopicMapParams {
        machine: Some(machine()),
        map: LayoutParams { epochs: Some(10), ..Default::default() },
        cluster_space: ClusterSpace::Layout(LayoutParams {
            dim: 5,
            min_dist: 0.0,
            epochs: Some(10),
            ..Default::default()
        }),
        ..Default::default()
    };
    let c = Control::default();
    let max = usize::MAX;
    let plan0 = topic_map(&v, &base, &c).unwrap().report.plan;
    let variants: Vec<(&str, TopicMapParams)> = vec![
        ("knn.k 0", TopicMapParams { knn: KnnParams { k: 0, ..Default::default() }, ..base.clone() }),
        ("knn.k max", TopicMapParams { knn: KnnParams { k: max, ..Default::default() }, ..base.clone() }),
        ("knn.cells 0", TopicMapParams { knn: KnnParams { cells: Some(0), ..Default::default() }, ..base.clone() }),
        ("knn.cells max", TopicMapParams { knn: KnnParams { cells: Some(max), ..Default::default() }, ..base.clone() }),
        ("knn.probes max", TopicMapParams { knn: KnnParams { probes: max, ..Default::default() }, ..base.clone() }),
        (
            "knn.cell_factor 0",
            TopicMapParams { knn: KnnParams { cell_factor: 0.0, ..Default::default() }, ..base.clone() },
        ),
        (
            "knn.dup_eps max",
            TopicMapParams { knn: KnnParams { dup_eps: f32::MAX, ..Default::default() }, ..base.clone() },
        ),
        ("knn.dup_eps -1", TopicMapParams { knn: KnnParams { dup_eps: -1.0, ..Default::default() }, ..base.clone() }),
        ("knn.refine 0", TopicMapParams { knn: KnnParams { refine: 0, ..Default::default() }, ..base.clone() }),
        ("map.dim 0", TopicMapParams { map: LayoutParams { dim: 0, ..base.map.clone() }, ..base.clone() }),
        ("map.dim max", TopicMapParams { map: LayoutParams { dim: max, ..base.map.clone() }, ..base.clone() }),
        ("map.epochs 0", TopicMapParams { map: LayoutParams { epochs: Some(0), ..base.map.clone() }, ..base.clone() }),
        (
            "map.min_dist max",
            TopicMapParams { map: LayoutParams { min_dist: f32::MAX, ..base.map.clone() }, ..base.clone() },
        ),
        ("map.spread 0", TopicMapParams { map: LayoutParams { spread: 0.0, ..base.map.clone() }, ..base.clone() }),
        (
            "map.learning_rate 0",
            TopicMapParams { map: LayoutParams { learning_rate: 0.0, ..base.map.clone() }, ..base.clone() },
        ),
        (
            "map.negative_samples 0",
            TopicMapParams { map: LayoutParams { negative_samples: 0, ..base.map.clone() }, ..base.clone() },
        ),
        (
            "map.repulsion max",
            TopicMapParams { map: LayoutParams { repulsion: f32::MAX, ..base.map.clone() }, ..base.clone() },
        ),
        (
            "cluster space dim max",
            TopicMapParams {
                cluster_space: ClusterSpace::Layout(LayoutParams { dim: max, ..Default::default() }),
                ..base.clone()
            },
        ),
        ("cluster space = map", TopicMapParams { cluster_space: ClusterSpace::Map, ..base.clone() }),
        (
            "min_cluster_size 0",
            TopicMapParams {
                hdbscan: HdbscanParams { min_cluster_size: Some(0), ..Default::default() },
                ..base.clone()
            },
        ),
        (
            "min_cluster_size max",
            TopicMapParams {
                hdbscan: HdbscanParams { min_cluster_size: Some(max), ..Default::default() },
                ..base.clone()
            },
        ),
        (
            "min_samples 0",
            TopicMapParams { hdbscan: HdbscanParams { min_samples: Some(0), ..Default::default() }, ..base.clone() },
        ),
        (
            "min_samples max",
            TopicMapParams { hdbscan: HdbscanParams { min_samples: Some(max), ..Default::default() }, ..base.clone() },
        ),
        (
            "graph_neighbors 0",
            TopicMapParams {
                hdbscan: HdbscanParams { graph_neighbors: Some(0), ..Default::default() },
                ..base.clone()
            },
        ),
        (
            "graph_neighbors max",
            TopicMapParams {
                hdbscan: HdbscanParams { graph_neighbors: Some(max), path: HdbscanPath::Graph, ..Default::default() },
                ..base.clone()
            },
        ),
        ("level_sizes [0]", TopicMapParams { level_sizes: vec![0], ..base.clone() }),
        ("level_sizes [max]", TopicMapParams { level_sizes: vec![max], ..base.clone() }),
        ("level_sizes empty", TopicMapParams { level_sizes: vec![], ..base.clone() }),
        (
            "per_cluster 0",
            TopicMapParams {
                representatives: RepresentativeParams { per_cluster: 0, ..Default::default() },
                ..base.clone()
            },
        ),
        (
            "per_cluster max",
            TopicMapParams {
                representatives: RepresentativeParams { per_cluster: max, random: max, ..Default::default() },
                ..base.clone()
            },
        ),
        (
            "diversity 2",
            TopicMapParams {
                representatives: RepresentativeParams { diversity: 2.0, ..Default::default() },
                ..base.clone()
            },
        ),
        (
            "far_quantile 2",
            TopicMapParams { place: PlaceParams { far_quantile: 2.0, ..Default::default() }, ..base.clone() },
        ),
        ("plan fit_rows 0", TopicMapParams { plan: Some(Plan { fit_rows: 0, ..plan0.clone() }), ..base.clone() }),
        ("plan fit_rows max", TopicMapParams { plan: Some(Plan { fit_rows: max, ..plan0.clone() }), ..base.clone() }),
        ("plan fit_rows 1", TopicMapParams { plan: Some(Plan { fit_rows: 1, ..plan0.clone() }), ..base.clone() }),
        ("plan fit_rows 20", TopicMapParams { plan: Some(Plan { fit_rows: 20, ..plan0.clone() }), ..base.clone() }),
        (
            "plan probes max",
            TopicMapParams {
                plan: Some(Plan { probes: max, knn: Some(KnnMethod::Partitioned), ..plan0.clone() }),
                ..base.clone()
            },
        ),
        (
            "plan truncate 0",
            TopicMapParams { plan: Some(Plan { reduction: Reduction::Truncate(0), ..plan0.clone() }), ..base.clone() },
        ),
        (
            "plan truncate max",
            TopicMapParams {
                plan: Some(Plan { reduction: Reduction::Truncate(max), ..plan0.clone() }),
                ..base.clone()
            },
        ),
        (
            "plan truncate 1",
            TopicMapParams { plan: Some(Plan { reduction: Reduction::Truncate(1), ..plan0.clone() }), ..base.clone() },
        ),
        ("ram_cap 0", TopicMapParams { machine: None, ram_cap: Some(0), ..base.clone() }),
        (
            "machine zero",
            TopicMapParams {
                machine: Some(Machine { ram_bytes: 0, cores: 0, kernel_gflops: 0.0, input_in_ram: false }),
                ..base.clone()
            },
        ),
        (
            "machine max",
            TopicMapParams {
                machine: Some(Machine { ram_bytes: u64::MAX, cores: max, kernel_gflops: f32::MAX, input_in_ram: true }),
                budget: Budget { seconds: Some(u32::MAX) },
                ..base.clone()
            },
        ),
        (
            "budget 0",
            TopicMapParams {
                budget: Budget { seconds: Some(0) },
                hints: Hints { matryoshka_dims: vec![0, 4, max], ..Default::default() },
                ..base.clone()
            },
        ),
        (
            "limits zero",
            TopicMapParams {
                hints: Hints {
                    limits: PlanLimits {
                        k: 0,
                        exact_below: 0,
                        probes: 0,
                        bytes_per_row: 0,
                        pool: 0,
                        bits_pool: 0,
                        codes: KnnCodes::Full,
                        rerank: 0,
                        bits_min_dim: 0,
                        code_dims: 0,
                        large_epochs: 0,
                        space_epochs: 0,
                        layouts: 0,
                        pool_bytes: 0,
                        reserve_bytes: 0,
                        min_dim: 0,
                        int8: false,
                        fit_cap: 0,
                        hdbscan_exact_below: 0,
                        kernel_efficiency: 0.0,
                        refine_value_core_seconds: 0.0,
                        encode_value_core_seconds: 0.0,
                        bits_pair_word_core_seconds: 0.0,
                        bits_refine_word_core_seconds: 0.0,
                        int8_pair_value_core_seconds: 0.0,
                        int8_refine_value_core_seconds: 0.0,
                        rerank_value_core_seconds: 0.0,
                        layout_value_core_seconds: 0.0,
                        epoch_core_seconds: 0.0,
                        pair_core_seconds: 0.0,
                        graph_row_core_seconds: 0.0,
                        copy_bytes_per_second: 0.0,
                    },
                    ..Default::default()
                },
                ..base.clone()
            },
        ),
        (
            "limits max",
            TopicMapParams {
                hints: Hints {
                    limits: PlanLimits {
                        k: max,
                        exact_below: max,
                        probes: max,
                        bytes_per_row: u64::MAX,
                        pool: max,
                        bits_pool: max,
                        codes: KnnCodes::Int8,
                        rerank: max,
                        bits_min_dim: usize::MAX,
                        code_dims: usize::MAX,
                        large_epochs: max,
                        space_epochs: max,
                        layouts: max,
                        pool_bytes: u64::MAX,
                        reserve_bytes: u64::MAX,
                        min_dim: max,
                        int8: true,
                        fit_cap: max,
                        hdbscan_exact_below: max,
                        kernel_efficiency: f64::MAX,
                        refine_value_core_seconds: f64::MAX,
                        encode_value_core_seconds: f64::MAX,
                        bits_pair_word_core_seconds: f64::MAX,
                        bits_refine_word_core_seconds: f64::MAX,
                        int8_pair_value_core_seconds: f64::MAX,
                        int8_refine_value_core_seconds: f64::MAX,
                        rerank_value_core_seconds: f64::MAX,
                        layout_value_core_seconds: f64::MAX,
                        epoch_core_seconds: f64::MAX,
                        pair_core_seconds: f64::MAX,
                        graph_row_core_seconds: f64::MAX,
                        copy_bytes_per_second: f64::MAX,
                    },
                    ..Default::default()
                },
                ..base.clone()
            },
        ),
    ];
    for (name, p) in &variants {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| topic_map(&v, p, &c)));
        match r {
            Ok(Ok(tm)) => println!("{name}: Ok ({} clusters)", tm.clustering.labels.n_clusters()),
            Ok(Err(e)) => println!("{name}: {e}"),
            Err(_) => panic!("{name}: panicked"),
        }
    }
    // Planning never panics either.
    for n in [0, 1, max] {
        for d in [0, 1, max] {
            let m = Machine { ram_bytes: u64::MAX, cores: max, kernel_gflops: f32::MAX, input_in_ram: false };
            let h = Hints { matryoshka_dims: vec![0, 1, max], ..Default::default() };
            let _ = plan(n, d, &m, &Budget { seconds: Some(0) }, &h);
            let _ = plan(n, d, &machine(), &Budget::default(), &Hints::default());
        }
    }
}

/// The step functions with parameters at 0 and at their maximum: an error or a result, never a panic.
/// (Loop counts such as `max_iter`, `n_init`, `epochs` and `negative_samples` are not set to their maximum:
/// that is a request for that much work.)
#[test]
fn step_parameters_at_zero_and_maximum() {
    let (n, d) = (200, 8);
    let data = noisy(n, d, 12);
    let v = Vectors::new(&data, d, Metric::Cosine).unwrap();
    let c = Control::default();
    let g = knn_graph(&v, &KnnParams::default(), &c).unwrap();
    let map = layout(&v, &g, &LayoutParams { epochs: Some(10), ..Default::default() }, &c).unwrap();
    let pts = map.as_vectors().unwrap();
    let cl = hdbscan(&pts, &HdbscanParams::default(), &c).unwrap();
    let mp = ModelParams::default();
    let model = MapModel::new(&v, &g, &map, &cl.labels, &cl.strength, &mp, &c).unwrap();
    let cent = centroids(&v, &cl.labels).unwrap();
    let texts: Vec<String> = (0..n).map(|i| format!("a{} b{}", i % 7, i % 3)).collect();
    let refs: Vec<&str> = texts.iter().map(|s| s.as_str()).collect();
    let terms = TermIds::from_texts(&refs, &[]);
    let docs = terms.docs().unwrap();
    let max = usize::MAX;
    type Call<'a> = (&'static str, Box<dyn Fn() -> Result<String> + 'a>);
    let calls: Vec<Call> = vec![
        ("kmeans k 0", Box::new(|| dbg(kmeans(&v, &KMeansParams { k: 0, ..Default::default() }, &c)))),
        ("kmeans k max", Box::new(|| dbg(kmeans(&v, &KMeansParams { k: max, ..Default::default() }, &c)))),
        ("kmeans n_init 0", Box::new(|| dbg(kmeans(&v, &KMeansParams { k: 3, n_init: 0, ..Default::default() }, &c)))),
        (
            "kmeans max_iter 0",
            Box::new(|| dbg(kmeans(&v, &KMeansParams { k: 3, max_iter: 0, ..Default::default() }, &c))),
        ),
        (
            "kmeans tol max",
            Box::new(|| dbg(kmeans(&v, &KMeansParams { k: 3, tol: f64::MAX, ..Default::default() }, &c))),
        ),
        (
            "kmeans init wrong",
            Box::new(|| dbg(kmeans(&v, &KMeansParams { k: 3, init: Some(vec![1.0]), ..Default::default() }, &c))),
        ),
        ("knn k 0", Box::new(|| dbg(knn_graph(&v, &KnnParams { k: 0, ..Default::default() }, &c)))),
        ("knn k max", Box::new(|| dbg(knn_graph(&v, &KnnParams { k: max, ..Default::default() }, &c)))),
        ("knn k n", Box::new(|| dbg(knn_graph(&v, &KnnParams { k: n, ..Default::default() }, &c)))),
        (
            "knn cells max",
            Box::new(|| {
                dbg(knn_graph(
                    &v,
                    &KnnParams { method: KnnMethod::Partitioned, cells: Some(max), ..Default::default() },
                    &c,
                ))
            }),
        ),
        (
            "knn probes max",
            Box::new(|| {
                dbg(knn_graph(&v, &KnnParams { method: KnnMethod::Partitioned, probes: max, ..Default::default() }, &c))
            }),
        ),
        (
            "knn probes 0, refine 0",
            Box::new(|| {
                dbg(knn_graph(
                    &v,
                    &KnnParams { method: KnnMethod::Partitioned, probes: 0, refine: 0, ..Default::default() },
                    &c,
                ))
            }),
        ),
        (
            "knn cell_factor max",
            Box::new(|| {
                dbg(knn_graph(
                    &v,
                    &KnnParams { method: KnnMethod::Partitioned, cell_factor: f32::MAX, ..Default::default() },
                    &c,
                ))
            }),
        ),
        (
            "knn dup_eps max",
            Box::new(|| dbg(knn_graph(&v, &KnnParams { dup_eps: f32::MAX, ..Default::default() }, &c))),
        ),
        ("from_parts k max", Box::new(|| dbg(KnnGraph::from_parts(&v, max, &[], &[])))),
        ("reduce 0", Box::new(|| reduce(&v, &Reduction::Truncate(0), &c).map(|r| r.len().to_string()))),
        ("reduce max", Box::new(|| reduce(&v, &Reduction::Truncate(max), &c).map(|r| r.len().to_string()))),
        ("layout dim 0", Box::new(|| dbg(layout(&v, &g, &LayoutParams { dim: 0, ..Default::default() }, &c)))),
        ("layout dim max", Box::new(|| dbg(layout(&v, &g, &LayoutParams { dim: max, ..Default::default() }, &c)))),
        (
            "layout epochs 0",
            Box::new(|| dbg(layout(&v, &g, &LayoutParams { epochs: Some(0), ..Default::default() }, &c))),
        ),
        (
            "layout values max",
            Box::new(|| {
                dbg(layout(
                    &v,
                    &g,
                    &LayoutParams {
                        epochs: Some(3),
                        learning_rate: f32::MAX,
                        repulsion: f32::MAX,
                        spread: f32::MAX,
                        min_dist: f32::MAX,
                        ..Default::default()
                    },
                    &c,
                ))
            }),
        ),
        (
            "hdbscan sizes 0",
            Box::new(|| {
                dbg(hdbscan(
                    &pts,
                    &HdbscanParams { min_cluster_size: Some(0), min_samples: Some(0), ..Default::default() },
                    &c,
                ))
            }),
        ),
        (
            "hdbscan sizes max",
            Box::new(|| {
                dbg(hdbscan(
                    &pts,
                    &HdbscanParams { min_cluster_size: Some(max), min_samples: Some(max), ..Default::default() },
                    &c,
                ))
            }),
        ),
        (
            "hdbscan graph neighbours max",
            Box::new(|| {
                dbg(hdbscan(
                    &pts,
                    &HdbscanParams { path: HdbscanPath::Graph, graph_neighbors: Some(max), ..Default::default() },
                    &c,
                ))
            }),
        ),
        (
            "hdbscan graph neighbours 0",
            Box::new(|| {
                dbg(hdbscan(
                    &pts,
                    &HdbscanParams {
                        path: HdbscanPath::Graph,
                        graph_neighbors: Some(0),
                        min_cluster_size: Some(2),
                        min_samples: Some(1),
                        ..Default::default()
                    },
                    &c,
                ))
            }),
        ),
        (
            "hdbscan exact_below 0",
            Box::new(|| dbg(hdbscan(&pts, &HdbscanParams { exact_below: 0, ..Default::default() }, &c))),
        ),
        (
            "representatives max",
            Box::new(|| {
                dbg(representatives(
                    &v,
                    &cl.labels,
                    &RepresentativeParams { per_cluster: max, random: max, diversity: 1.0 },
                    &c,
                ))
            }),
        ),
        (
            "representatives 0",
            Box::new(|| {
                dbg(representatives(
                    &v,
                    &cl.labels,
                    &RepresentativeParams { per_cluster: 0, random: 0, diversity: 0.0 },
                    &c,
                ))
            }),
        ),
        ("topic_tree max", Box::new(|| dbg(topic_tree(&cent, &[max, 1])))),
        ("topic_tree 0", Box::new(|| dbg(topic_tree(&cent, &[0])))),
        ("keywords top_k max", Box::new(|| dbg(keywords(&docs, &cl.labels, &KeywordParams { top_k: max })))),
        ("keywords top_k 0", Box::new(|| dbg(keywords(&docs, &cl.labels, &KeywordParams { top_k: 0 })))),
        (
            "segment max",
            Box::new(|| {
                dbg(segment(&v, &SegmentParams { window: max, cutoff: f64::MAX, min_len: max, max_len: Some(max) }))
            }),
        ),
        (
            "segment 0",
            Box::new(|| dbg(segment(&v, &SegmentParams { window: 0, cutoff: 0.0, min_len: 0, max_len: Some(0) }))),
        ),
        (
            "place probes max",
            Box::new(|| {
                dbg(place(&model, &v, &v, &PlaceParams { probes: max, far_quantile: 1.0, epochs: Some(2) }, &c))
            }),
        ),
        (
            "place 0",
            Box::new(|| dbg(place(&model, &v, &v, &PlaceParams { probes: 0, far_quantile: 0.0, epochs: Some(0) }, &c))),
        ),
        (
            "place quantile 2",
            Box::new(|| dbg(place(&model, &v, &v, &PlaceParams { far_quantile: 2.0, ..Default::default() }, &c))),
        ),
        (
            "staleness max",
            Box::new(|| {
                let t = StalenessThresholds {
                    max_placed_share: Some(f64::MAX),
                    max_noise_gap: Some(-1.0),
                    max_distance_ratio: Some(0.0),
                    current: None,
                };
                let dr = Drift { placed: u64::MAX, excluded: u64::MAX, noise: u64::MAX, nn_distance_sum: u128::MAX };
                Ok(format!("{:?}", staleness(&model, &dr, &t)))
            }),
        ),
    ];
    for (name, call) in &calls {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(call)) {
            Ok(Ok(_)) => println!("{name}: Ok"),
            Ok(Err(e)) => println!("{name}: {e}"),
            Err(_) => panic!("{name}: panicked"),
        }
    }
}
