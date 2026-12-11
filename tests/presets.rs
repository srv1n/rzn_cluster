//! S20: speed/quality presets (rulings R16 to R19), compressed codes in the kNN search (R18), and the
//! planner's rules for `Thorough`'s memory (R17).
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;
use common::*;
use rzn_cluster::{
    Budget, ClusterSpace, Control, Hints, KnnCodes, KnnGraph, KnnMethod, KnnParams, LayoutParams, Machine, Metric,
    PlanLimits, Quality, TopicMapParams, Vectors, knn_graph, plan, topic_map,
};

const K: usize = 15;

#[test]
fn presets_fill_their_settings() {
    assert_eq!(Quality::default(), Quality::Draft);
    let expect = [
        (Quality::Draft, KnnCodes::Bits, 16, 32, 0, 2.0, 80, 125),
        (Quality::Standard, KnnCodes::Bits, 24, 50, 0, 2.0, 200, 200),
        (Quality::Thorough, KnnCodes::Int8, 80, 80, 32, 2.0, 200, 200),
    ];
    for (q, codes, pool, bits_pool, rerank, cell_factor, epochs, space) in expect {
        let k = KnnParams::preset(q);
        assert_eq!(
            (k.codes, k.pool, k.bits_pool, k.rerank, k.cell_factor),
            (codes, pool, bits_pool, rerank, cell_factor)
        );
        assert_eq!((k.k, k.probes, k.refine, k.bits_min_dim, k.code_dims), (15, 2, 10, 1024, 0));
        let l = LayoutParams::preset(q);
        assert_eq!((l.dim, l.epochs, l.large_epochs), (2, None, epochs), "{q:?}");
        let pl = PlanLimits::preset(q);
        assert_eq!((pl.codes, pl.pool, pl.bits_pool, pl.rerank), (codes, pool, bits_pool, rerank), "{q:?}");
        assert_eq!(
            (pl.bits_min_dim, pl.code_dims, pl.large_epochs, pl.space_epochs, pl.layouts),
            (1024, 0, epochs, space, 2)
        );
        let t = TopicMapParams::preset(q);
        assert_eq!(t.knn, k);
        assert_eq!(t.map, l);
        assert!(!t.skip_map, "skipping the map is opt-in in every preset (R19)");
        assert_eq!(t.hints.limits, pl);
        match &t.cluster_space {
            ClusterSpace::Layout(c) => assert_eq!((c.dim, c.min_dist, c.large_epochs), (5, 0.0, space)),
            ClusterSpace::Map => panic!("{q:?}: the clustering space is a layout of its own"),
        }
    }
    // Every default is the Draft preset (R16).
    assert_eq!(KnnParams::default(), KnnParams::preset(Quality::Draft));
    assert_eq!(LayoutParams::default(), LayoutParams::preset(Quality::Draft));
    assert_eq!(PlanLimits::default(), PlanLimits::preset(Quality::Draft));
    assert_eq!(TopicMapParams::default(), TopicMapParams::preset(Quality::Draft));
    // Knobs stay overridable.
    let p = KnnParams { pool: 40, codes: KnnCodes::Full, ..KnnParams::preset(Quality::Thorough) };
    assert_eq!((p.pool, p.codes, p.rerank), (40, KnnCodes::Full, 32));
}

fn graph(v: &Vectors, p: &KnnParams) -> KnnGraph {
    knn_graph(v, p, &Control { seed: 3, ..Default::default() }).unwrap()
}

/// Recall at k of `g` against the exact graph `e` (same nodes).
fn recall(g: &KnnGraph, e: &KnnGraph) -> f64 {
    let mut hit = 0;
    for i in 0..g.len() {
        hit += g.neighbors(i).iter().filter(|j| e.neighbors(i).contains(j)).count();
    }
    hit as f64 / (g.len() * K) as f64
}

/// A partitioned search with `codes`, 1-bit codes allowed down to 256 values (the presets keep them for
/// 1,024 or more).
fn coded(codes: KnnCodes, pool: usize, rerank: usize) -> KnnParams {
    KnnParams {
        k: K,
        method: KnnMethod::Partitioned,
        codes,
        pool,
        bits_pool: pool,
        rerank,
        bits_min_dim: 256,
        ..Default::default()
    }
}

/// Each code path against exact search on small data of 256 values (the shortest rows codes are used
/// for), under both metrics. Distances in the graph are exact: the lists are re-ranked on the full rows.
#[test]
fn code_paths_against_exact_search() {
    let (n, d) = (8_000, 256);
    let (x, _) = mixture(n, d, 80, 0.5, 7);
    for metric in [Metric::Cosine, Metric::Euclidean] {
        let v = Vectors::new(&x, d, metric).unwrap();
        let exact = graph(&v, &KnnParams { k: K, method: KnnMethod::Exact, ..Default::default() });
        for (codes, pool, rerank, bar) in
            [(KnnCodes::Full, 32, 0, 0.97), (KnnCodes::Bits, 48, 48, 0.90), (KnnCodes::Int8, 32, 32, 0.97)]
        {
            let g = graph(&v, &coded(codes, pool, rerank));
            let r = recall(&g, &exact);
            eprintln!("{metric:?} {codes:?} pool {pool} rerank {rerank}: recall {r:.4}");
            assert!(r >= bar, "{metric:?} {codes:?}: recall {r} below {bar}");
            // Exact distances: each listed distance matches the exact graph's for the same pair when both
            // list it.
            for i in (0..g.len()).step_by(97) {
                for (j, dj) in g.neighbors(i).iter().zip(g.distances(i)) {
                    if let Some(t) = exact.neighbors(i).iter().position(|x| x == j) {
                        let de = exact.distances(i)[t];
                        assert!((dj - de).abs() <= 1e-4 * de.max(1e-3), "{codes:?} node {i}: {dj} vs {de}");
                    }
                }
            }
        }
    }
}

/// Rows shorter than 256 values are compared in full whatever the codes say, and 1-bit codes are used
/// only from `bits_min_dim` values (1,024 in the presets).
#[test]
fn short_rows_ignore_codes() {
    let (x, _) = mixture(4_000, 32, 40, 0.4, 2);
    let v = Vectors::new(&x, 32, Metric::Cosine).unwrap();
    let full = graph(&v, &coded(KnnCodes::Full, 24, 24));
    assert_eq!(graph(&v, &coded(KnnCodes::Bits, 24, 24)), full);
    assert_eq!(graph(&v, &coded(KnnCodes::Int8, 24, 24)), full);
    let (x, _) = mixture(3_000, 512, 30, 0.5, 2);
    let v = Vectors::new(&x, 512, Metric::Cosine).unwrap();
    let preset = KnnParams { method: KnnMethod::Partitioned, ..KnnParams::preset(Quality::Draft) };
    assert_eq!(preset.bits_min_dim, 1024);
    let full = graph(&v, &KnnParams { codes: KnnCodes::Full, ..preset.clone() });
    assert_eq!(graph(&v, &preset), full);
    assert_ne!(graph(&v, &KnnParams { bits_min_dim: 512, ..preset.clone() }), full);
    // Codes over a prefix count the prefix's width.
    assert_eq!(graph(&v, &KnnParams { bits_min_dim: 512, code_dims: 256, ..preset }), full);
}

/// 1-bit codes over the first 256 of 512 values (a Matryoshka prefix): the lists are re-ranked on the full
/// rows, so the graph's distances are the full rows' and recall is measured against search on them; the
/// same bytes at 1 and 8 threads.
#[test]
fn prefix_codes_rerank_on_full_rows() {
    let (n, d) = (6_000, 512);
    let (x, _) = mixture(n, d, 60, 0.5, 11);
    let v = Vectors::new(&x, d, Metric::Cosine).unwrap();
    let exact = graph(&v, &KnnParams { k: K, method: KnnMethod::Exact, ..Default::default() });
    let p = KnnParams { code_dims: 256, ..coded(KnnCodes::Bits, 48, 48) };
    let g = graph(&v, &p);
    let r = recall(&g, &exact);
    eprintln!("prefix 256 of 512, 1-bit, pool 48: recall {r:.4}");
    assert!(r >= 0.85, "recall {r}");
    for i in (0..g.len()).step_by(89) {
        for (j, dj) in g.neighbors(i).iter().zip(g.distances(i)) {
            if let Some(t) = exact.neighbors(i).iter().position(|x| x == j) {
                let de = exact.distances(i)[t];
                assert!((dj - de).abs() <= 1e-4 * de.max(1e-3), "node {i}: {dj} vs {de}");
            }
        }
    }
    let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let eight = rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap();
    assert_eq!(one.install(|| graph(&v, &p)), eight.install(|| graph(&v, &p)));
}

/// Every code path gives the same bytes at 1 and 8 threads, with and without near-duplicate collapse.
#[test]
fn code_paths_same_bytes_at_1_and_8_threads() {
    let (n, d) = (6_000, 320);
    let (x, _) = mixture(n, d, 60, 0.5, 9);
    let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let eight = rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap();
    for metric in [Metric::Cosine, Metric::Euclidean] {
        let v = Vectors::new(&x, d, metric).unwrap();
        for codes in [KnnCodes::Bits, KnnCodes::Int8] {
            for dup_eps in [0.0, 0.05] {
                let p = KnnParams { dup_eps, ..coded(codes, 32, 24) };
                let a = one.install(|| graph(&v, &p));
                let b = eight.install(|| graph(&v, &p));
                assert_eq!(a, b, "{metric:?} {codes:?} dup_eps {dup_eps}");
            }
        }
    }
}

fn machine(ram: u64) -> Machine {
    Machine { ram_bytes: ram, cores: 8, kernel_gflops: 600.0, input_in_ram: true }
}

/// R17: Thorough's int8 codes are counted per row and noted when they exceed spec 5.3; a machine that
/// cannot fit them gets Standard's kNN settings, with a note. Draft's estimate keeps spec 5.3 at 1M rows of
/// 1,536 values (700 bytes per row + 0.5 GB = 1.2 GB); Standard's is 4% over it, as the planner counts 21
/// bytes per pool entry (S19's largest measured) and the whole of the codes, where `docs/BENCHMARKS.md`
/// (S20) measures its working heap inside 1.2 GB.
#[test]
fn planner_counts_thorough_and_falls_back() {
    let (n, d) = (1_000_000, 1536);
    let hints = |q| Hints { limits: PlanLimits::preset(q), ..Default::default() };
    let b = Budget::default();
    // 16 GB: Thorough fits.
    let p = plan(n, d, &machine(16_000_000_000), &b, &hints(Quality::Thorough));
    assert_eq!((p.codes, p.pool, p.rerank), (KnnCodes::Int8, 80, 32));
    let r2 = p.notes.iter().find(|x| x.rule == 2).unwrap();
    // 21 bytes per pool entry and 1,544 for the int8 codes.
    assert!(r2.text.contains(&format!("{} bytes per fitted row", 80 * 21 + 1544)), "{}", r2.text);
    assert!(r2.text.contains("int8 codes") && r2.text.contains("R17"), "{}", r2.text);
    // 5 GB (3 GB after the reserve): it does not; Standard's settings instead.
    let small = plan(n, d, &machine(5_000_000_000), &b, &hints(Quality::Thorough));
    let std = KnnParams::preset(Quality::Standard);
    assert_eq!((small.codes, small.pool, small.rerank), (std.codes, std.bits_pool, std.rerank));
    let r2 = small.notes.iter().find(|x| x.rule == 2).unwrap();
    assert!(r2.text.contains("Standard's kNN settings instead"), "{}", r2.text);
    assert!(small.peak_bytes < p.peak_bytes);
    // Draft and Standard: their own settings, within spec 5.3's working memory at 1M rows.
    for q in [Quality::Draft, Quality::Standard] {
        let p = plan(n, d, &machine(16_000_000_000), &b, &hints(q));
        let k = KnnParams::preset(q);
        assert_eq!((p.codes, p.pool, p.rerank), (k.codes, k.bits_pool, k.rerank), "{q:?}");
        let per_row = k.bits_pool as u64 * 21 + 196;
        let r2 = p.notes.iter().find(|x| x.rule == 2).unwrap();
        assert!(r2.text.contains(&format!("{per_row} bytes per fitted row")), "{}", r2.text);
        let target = 700 * n as u64 + 500_000_000;
        let slack = if q == Quality::Draft { 1.0 } else { 1.04 };
        assert!((per_row * n as u64) as f64 <= target as f64 * slack, "{q:?}: {per_row} bytes per row");
    }
    // Below 1,024 values the presets compare full rows, with their own pool and no codes.
    let p = plan(n, 768, &machine(16_000_000_000), &b, &hints(Quality::Standard));
    assert_eq!((p.codes, p.pool), (KnnCodes::Bits, 24));
    let r2 = p.notes.iter().find(|x| x.rule == 2).unwrap();
    assert!(!r2.text.contains("codes"), "{}", r2.text);
    // Rows shorter than 256 values carry no codes.
    let p = plan(n, 128, &machine(16_000_000_000), &b, &hints(Quality::Thorough));
    let r2 = p.notes.iter().find(|x| x.rule == 2).unwrap();
    assert!(!r2.text.contains("codes"), "{}", r2.text);
    // Draft's layouts are shorter, so its estimate is lower.
    let draft = plan(n, d, &machine(16_000_000_000), &b, &hints(Quality::Draft));
    let standard = plan(n, d, &machine(16_000_000_000), &b, &hints(Quality::Standard));
    assert!(draft.seconds.unwrap() < standard.seconds.unwrap());
}

/// Skipping the map (R19, opt-in) leaves the clusters as they are and returns the map's start.
#[test]
fn skip_map_keeps_the_clusters() {
    let (x, _) = mixture(3_000, 16, 8, 0.3, 4);
    let v = Vectors::new(&x, 16, Metric::Euclidean).unwrap();
    let c = Control { seed: 5, ..Default::default() };
    let p = TopicMapParams { ram_cap: Some(4 << 30), ..Default::default() };
    let full = topic_map(&v, &p, &c).unwrap();
    let skip = topic_map(&v, &TopicMapParams { skip_map: true, ..p.clone() }, &c).unwrap();
    assert_eq!(skip.clustering, full.clustering);
    assert_eq!(skip.tree, full.tree);
    assert_eq!(skip.map.len(), full.map.len());
    assert_ne!(skip.map, full.map);
    assert!((0..skip.map.len()).all(|i| skip.map.get(i).is_some()));
    // The map is the clustering space: there is nothing to skip to.
    let bad = TopicMapParams { skip_map: true, cluster_space: ClusterSpace::Map, ..p };
    assert!(matches!(topic_map(&v, &bad, &c), Err(rzn_cluster::Error::InvalidParam { .. })));
}

/// R19a: Draft's clustering space must not collapse. At 80 epochs (R19 before R19a) 200,000 arXiv rows fell
/// to 2 clusters with no noise; a synthetic set above 10,000 rows (where the large-data epochs apply) at
/// Draft's settings keeps many clusters.
#[test]
fn draft_clustering_space_keeps_clusters() {
    let (x, _) = mixture(12_000, 24, 24, 0.6, 21);
    let v = Vectors::new(&x, 24, Metric::Cosine).unwrap();
    let c = Control { seed: 1, ..Default::default() };
    let p = TopicMapParams { ram_cap: Some(4 << 30), ..TopicMapParams::preset(Quality::Draft) };
    let tm = topic_map(&v, &p, &c).unwrap();
    let k = tm.clustering.labels.n_clusters();
    eprintln!("Draft, 12,000 rows of 24 topics: {k} clusters");
    assert!(k >= 12, "{k} clusters");
}
