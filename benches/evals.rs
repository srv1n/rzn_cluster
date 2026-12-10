//! Evals E2 to E5 (spec 6.4, story S15): runs the pipeline variants on a real embedding file and writes
//! per-row labels and maps for `benches/evals.py` to score. Plain `std::time`, peak heap from a counting
//! allocator. Nothing here reads text; the input is a headerless little-endian `f32` file of rows.
//!
//! Every run uses HDBSCAN `min_cluster_size` 50 and `min_samples` 10 unless `mcs=` says otherwise.
//! Outputs, in `<out>`: `<name>.lab` (one `i32` per row: cluster id, -1 noise, -2 excluded) and
//! `<name>.map` (two `f32` per row). One result line per run starts with `result`.
//!
//! `cargo bench --bench evals -- gold <f32> <dim> <out> <seeds>`
//!     exact kNN graph (saved as `gold_knn.ids` / `gold_knn.dist`, reused when present; S15 made it
//!     with `benches/evals.py gold`, which is much faster than this crate's exact search on 3 threads), its
//!     nearest-neighbour distance histogram, then `topic_map` on it at each seed (`gold_s<seed>`).
//! `cargo bench --bench evals -- run <f32> <dim> <out> <name> <seed> [key=value ...]`
//!     `probes=` `cf=` (cells per square root of n) `refine=` `dup=` (dup_eps): a partitioned graph,
//!     its recall against the gold graph, then `topic_map` on it; `kseed=` seeds the graph apart from
//!     the rest of the pipeline.
//!     `knn=gold`: the gold graph instead. `fit_cap=N`: the planner fits on N rows and places the rest
//!     (no graph supplied); `far=q,q,...` places them again at each `far_quantile` (`<name>_far<q>`).
//!     `plant=<share>:<group>:<dist>`: append share x n copies, in groups of `group` per source row,
//!     at cosine distance `dist` from the source (0: exact copies); writes `<name>.src` (`u32` source
//!     row of each planted row). `mcs=M`: `min_cluster_size` M.
//! `cargo bench --bench evals -- stale <f32> <dim> <order> <out> <seed> <rebuild seeds> [steps] [last] [tag]`
//!     rows reordered by `<order>` (`u32` row ids, oldest first); fit on the oldest half, place the rest
//!     in `steps` equal steps (default 10: 5% of all rows each) up to step `last` (default all), print
//!     the drift measures per step, and rebuild on each prefix at each seed. Outputs are `stale<tag>_...`.
#![allow(unsafe_code, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use rayon::prelude::*;
use rzn_cluster::{
    Control, Drift, HdbscanParams, Hints, KnnGraph, KnnMethod, KnnParams, Label, Labels, Layout, Machine, Metric,
    Origin, PlaceParams, PlanLimits, StalenessThresholds, TopicMap, TopicMapParams, Vectors, knn_graph, place,
    staleness, topic_map,
};
use std::alloc::{GlobalAlloc, Layout as AllocLayout, System};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

struct Counting;
static NOW: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: AllocLayout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            PEAK.fetch_max(NOW.fetch_add(l.size(), Relaxed) + l.size(), Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: AllocLayout) {
        NOW.fetch_sub(l.size(), Relaxed);
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: AllocLayout, new: usize) -> *mut u8 {
        let q = unsafe { System.realloc(p, l, new) };
        if !q.is_null() {
            if new >= l.size() {
                PEAK.fetch_max(NOW.fetch_add(new - l.size(), Relaxed) + new - l.size(), Relaxed);
            } else {
                NOW.fetch_sub(l.size() - new, Relaxed);
            }
        }
        q
    }
}

#[global_allocator]
static A: Counting = Counting;

const K: usize = 15;
const NONE: u32 = u32::MAX;

fn reset_peak() -> usize {
    let now = NOW.load(Relaxed);
    PEAK.store(now, Relaxed);
    now
}

fn load() -> String {
    let out = std::process::Command::new("/usr/bin/uptime").output().map(|o| o.stdout).unwrap_or_default();
    let s = String::from_utf8_lossy(&out);
    s.split("load average").nth(1).map_or_else(|| s.trim().to_string(), |x| x.trim_start_matches(['s', ':', ' ']).trim().to_string())
}

fn read_f32(path: &str) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap();
    bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}

fn read_u32(path: &str) -> Vec<u32> {
    let bytes = std::fs::read(path).unwrap();
    bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect()
}

fn write_u32(path: &str, x: &[u32]) {
    std::fs::write(path, x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
}

fn write_f32(path: &str, x: &[f32]) {
    std::fs::write(path, x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
}

fn raw_label(l: Label) -> i32 {
    match l {
        Label::Cluster(c) => c as i32,
        Label::Noise => -1,
        Label::Excluded => -2,
    }
}

fn write_labels(out: &str, name: &str, labels: &Labels, map: Option<&Layout>) {
    let lab: Vec<u8> = (0..labels.len()).flat_map(|i| raw_label(labels.get(i)).to_le_bytes()).collect();
    std::fs::write(format!("{out}/{name}.lab"), lab).unwrap();
    if let Some(m) = map {
        write_f32(&format!("{out}/{name}.map"), &m.coords);
    }
}

fn hdbscan_params(mcs: usize) -> HdbscanParams {
    HdbscanParams { min_cluster_size: Some(mcs), min_samples: Some(10), ..Default::default() }
}

fn machine() -> Machine {
    Machine::detect(Some(16 << 30)).unwrap()
}

fn params<'g>(mcs: usize, g: Option<&'g KnnGraph>) -> TopicMapParams<'g> {
    TopicMapParams { hdbscan: hdbscan_params(mcs), machine: Some(machine()), neighbors: g, ..Default::default() }
}

fn noise_share(l: &Labels) -> f64 {
    let kept = (0..l.len()).filter(|&i| l.get(i) != Label::Excluded).count();
    l.noise().len() as f64 / kept.max(1) as f64
}

/// Per input row: the gold graph's neighbour rows (`NONE` for rows that are not graph nodes).
fn graph_rows(g: &KnnGraph, n: usize) -> (Vec<u32>, Vec<f32>) {
    let mut ids = vec![NONE; n * K];
    let mut dist = vec![f32::INFINITY; n * K];
    for node in 0..g.len() {
        let r = g.row(node).unwrap() as usize;
        for (t, (&j, &d)) in g.neighbors(node).iter().zip(g.distances(node)).enumerate() {
            if j != NONE {
                ids[r * K + t] = g.row(j as usize).unwrap();
                dist[r * K + t] = d;
            }
        }
    }
    (ids, dist)
}

/// Recall at `K` of `g` against the gold lists (input row ids), over the nodes of `g`.
fn recall(g: &KnnGraph, gold: &[u32]) -> f64 {
    let (hit, all) = (0..g.len())
        .into_par_iter()
        .map(|node| {
            let r = g.row(node).unwrap() as usize;
            let want = &gold[r * K..(r + 1) * K];
            let have: Vec<u32> = g.neighbors(node).iter().filter(|&&j| j != NONE).map(|&j| g.row(j as usize).unwrap()).collect();
            let w = want.iter().filter(|&&x| x != NONE).count();
            (want.iter().filter(|x| **x != NONE && have.contains(x)).count(), w)
        })
        .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    hit as f64 / all.max(1) as f64
}

fn gold(path: &str, dim: usize, out: &str, seeds: &str) {
    let data = read_f32(path);
    let v = Vectors::new(&data, dim, Metric::Cosine).unwrap();
    let n = v.len();
    println!("data {n} x {dim}; kept {}, exact duplicates collapsed {}", v.kept().len(), v.report().duplicate_of.len());
    let (ids_path, dist_path) = (format!("{out}/gold_knn.ids"), format!("{out}/gold_knn.dist"));
    let g = if std::path::Path::new(&ids_path).exists() {
        KnnGraph::from_parts(&v, K, &read_u32(&ids_path), &read_f32(&dist_path)).unwrap()
    } else {
        let l = load();
        let t = Instant::now();
        let p = KnnParams { k: K, method: KnnMethod::Exact, ..Default::default() };
        let g = knn_graph(&v, &p, &Control::default()).unwrap();
        println!("gold exact kNN: {:.1} s (load {l} / {})", t.elapsed().as_secs_f64(), load());
        let (ids, dist) = graph_rows(&g, n);
        write_u32(&ids_path, &ids);
        write_f32(&dist_path, &dist);
        g
    };
    // Nearest-neighbour distances (1 - cosine) of distinct rows: how many near duplicates the data holds.
    let nn: Vec<f32> = (0..g.len()).map(|i| g.distances(i)[0]).collect();
    for eps in [0.0005f32, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05] {
        let c = nn.iter().filter(|&&d| d <= eps).count();
        println!("nn distance <= {eps}: {c} nodes ({:.4})", c as f64 / nn.len() as f64);
    }
    for seed in seeds.split(',').map(|s| s.parse::<u64>().unwrap()) {
        let l = load();
        let base = reset_peak();
        let t = Instant::now();
        let tm = topic_map(&v, &params(50, Some(&g)), &Control { seed, ..Default::default() }).unwrap();
        let s = t.elapsed().as_secs_f64();
        let name = format!("gold_s{seed}");
        write_labels(out, &name, &tm.clustering.labels, Some(&tm.map));
        println!(
            "result {name} seconds {s:.1} clusters {} noise {:.4} peak_gb {:.3} load {l}",
            tm.clustering.labels.n_clusters(),
            noise_share(&tm.clustering.labels),
            (PEAK.load(Relaxed) - base) as f64 / 1e9
        );
    }
}

/// Rows with planted copies appended: `share` x n copies in groups of `group`, each at cosine distance
/// about `dist` from its source row (Gaussian direction, seeded). Returns the data and each copy's source.
fn plant(data: &[f32], dim: usize, spec: &str, seed: u64) -> (Vec<f32>, Vec<u32>) {
    let f: Vec<f64> = spec.split(':').map(|x| x.parse().unwrap()).collect();
    let (share, group, dist) = (f[0], f[1] as usize, f[2]);
    let n = data.len() / dim;
    let copies = (share * n as f64).round() as usize;
    let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut next = || {
        s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    let mut out = data.to_vec();
    let mut src = Vec::with_capacity(copies);
    let scale = (2.0 * dist).sqrt();
    while src.len() < copies {
        let r = (next() % n as u64) as usize;
        let row = &data[r * dim..(r + 1) * dim];
        let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt().max(f32::MIN_POSITIVE);
        for _ in 0..group.min(copies - src.len()) {
            if dist == 0.0 {
                out.extend_from_slice(row);
                src.push(r as u32);
                continue;
            }
            let mut c: Vec<f64> = row.iter().map(|&x| (x / norm) as f64).collect();
            for x in c.iter_mut() {
                let u = ((next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
                let w = (next() >> 11) as f64 / (1u64 << 53) as f64;
                let g = (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * w).cos();
                *x += scale * g / (dim as f64).sqrt();
            }
            let cn = c.iter().map(|x| x * x).sum::<f64>().sqrt();
            c.iter_mut().for_each(|x| *x /= cn);
            out.extend(c.iter().map(|&x| x as f32));
            src.push(r as u32);
        }
    }
    (out, src)
}

fn run(path: &str, dim: usize, out: &str, name: &str, seed: u64, opts: &[String]) {
    let o: BTreeMap<&str, &str> = opts.iter().filter_map(|s| s.split_once('=')).collect();
    let num = |k: &str, d: f64| o.get(k).map_or(d, |x| x.parse::<f64>().unwrap());
    let mcs = num("mcs", 50.0) as usize;
    let raw = read_f32(path);
    let (data, src) = match o.get("plant") {
        Some(spec) => plant(&raw, dim, spec, seed),
        None => (raw, Vec::new()),
    };
    if !src.is_empty() {
        write_u32(&format!("{out}/{name}.src"), &src);
    }
    let v = Vectors::new(&data, dim, Metric::Cosine).unwrap();
    let gold_ids = format!("{out}/gold_knn.ids");
    let gold_rows = if src.is_empty() && std::path::Path::new(&gold_ids).exists() { Some(read_u32(&gold_ids)) } else { None };
    let l = load();
    let c = Control { seed, ..Default::default() };
    let base = reset_peak();
    let t = Instant::now();
    let mut extra = String::new();
    let tm: TopicMap = if let Some(cap) = o.get("fit_cap") {
        let mut p = params(mcs, None);
        p.hints = Hints { limits: PlanLimits { fit_cap: cap.parse().unwrap(), ..Default::default() }, ..Default::default() };
        topic_map(&v, &p, &c).unwrap()
    } else {
        let g = if o.get("knn") == Some(&"gold") {
            KnnGraph::from_parts(&v, K, &read_u32(&gold_ids), &read_f32(&format!("{out}/gold_knn.dist"))).unwrap()
        } else {
            let kp = KnnParams {
                k: K,
                method: KnnMethod::Partitioned,
                probes: num("probes", 8.0) as usize,
                cell_factor: num("cf", 1.0) as f32,
                refine: num("refine", 1.0) as usize,
                dup_eps: num("dup", 0.0) as f32,
                ..Default::default()
            };
            let tk = Instant::now();
            let kc = Control { seed: o.get("kseed").map_or(seed, |x| x.parse().unwrap()), ..Default::default() };
            let g = knn_graph(&v, &kp, &kc).unwrap();
            extra += &format!(" knn_seconds {:.2} nodes {} near_dup_collapsed {}", tk.elapsed().as_secs_f64(), g.len(), g.near_duplicates().len());
            if let Some(gr) = &gold_rows {
                extra += &format!(" recall {:.4}", recall(&g, gr));
            }
            g
        };
        let mut p = params(mcs, None);
        p.knn.dup_eps = num("dup", 0.0) as f32;
        p.neighbors = Some(&g);
        topic_map(&v, &p, &c).unwrap()
    };
    let s = t.elapsed().as_secs_f64();
    let peak = (PEAK.load(Relaxed) - base) as f64 / 1e9;
    write_labels(out, name, &tm.clustering.labels, Some(&tm.map));
    for note in &tm.report.plan.notes {
        println!("plan {note}");
    }
    println!(
        "result {name} seconds {s:.1} clusters {} noise {:.4} fitted {} peak_gb {peak:.3}{extra} load {l} / {}",
        tm.clustering.labels.n_clusters(),
        noise_share(&tm.clustering.labels),
        tm.model.fit_rows(),
        load()
    );
    if let Some(list) = o.get("far") {
        replace(&v, &tm, list, out, name, &c);
    }
}

/// Places the rows a sampled build placed again at each `far_quantile` of `list`.
fn replace(v: &Vectors, tm: &TopicMap, list: &str, out: &str, name: &str, c: &Control) {
    let d = v.dim();
    let fitted: Vec<usize> = (0..v.len()).filter(|&r| tm.report.origin[r] == Origin::Fitted).collect();
    let placed: Vec<usize> = (0..v.len()).filter(|&r| tm.report.origin[r] == Origin::Placed).collect();
    let fbuf: Vec<f32> = fitted.iter().flat_map(|&r| v.row(r).unwrap().iter().copied()).collect();
    let fv = Vectors::new(&fbuf, d, v.metric()).unwrap();
    for q in list.split(',') {
        let qv: f32 = q.parse().unwrap();
        let t = Instant::now();
        let mut raw: Vec<i32> = (0..v.len()).map(|r| raw_label(tm.clustering.labels.get(r))).collect();
        let pp = PlaceParams { far_quantile: qv, ..Default::default() };
        let mut drift = Drift::default();
        for chunk in placed.chunks(32_768) {
            let buf: Vec<f32> = chunk.iter().flat_map(|&r| v.row(r).unwrap().iter().copied()).collect();
            let nv = Vectors::new(&buf, d, v.metric()).unwrap();
            let pl = rzn_cluster::place(&tm.model, &fv, &nv, &pp, c).unwrap();
            for (t, &r) in chunk.iter().enumerate() {
                raw[r] = raw_label(pl.labels.get(t));
            }
            drift.merge(&pl.drift);
        }
        let lab: Vec<u8> = raw.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(format!("{out}/{name}_far{q}.lab"), lab).unwrap();
        println!(
            "result {name}_far{q} place_seconds {:.1} placed {} placed_noise {:.4}",
            t.elapsed().as_secs_f64(),
            drift.placed,
            drift.noise as f64 / drift.placed.max(1) as f64
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn stale(path: &str, dim: usize, order: &str, out: &str, seed: u64, rebuild_seeds: &str, steps: usize, last: usize, tag: &str) {
    let raw = read_f32(path);
    let ord = read_u32(order);
    let n = ord.len();
    assert_eq!(n * dim, raw.len());
    let mut data = Vec::with_capacity(raw.len());
    for &r in &ord {
        data.extend_from_slice(&raw[r as usize * dim..(r as usize + 1) * dim]);
    }
    drop(raw);
    let fit_n = n / 2;
    // `steps` steps of 5% of all rows each by default; `steps` 50 gives steps of 1%.
    let step = |j: usize| (fit_n + j * (n - fit_n) / steps).min(n);
    let seeds: Vec<u64> = rebuild_seeds.split(',').map(|s| s.parse().unwrap()).collect();
    let fv = Vectors::new(&data[..fit_n * dim], dim, Metric::Cosine).unwrap();
    let t = Instant::now();
    let tm = topic_map(&fv, &params(50, None), &Control { seed, ..Default::default() }).unwrap();
    println!(
        "result stale_fit rows {fit_n} seconds {:.1} clusters {} noise {:.4} load {}",
        t.elapsed().as_secs_f64(),
        tm.clustering.labels.n_clusters(),
        noise_share(&tm.clustering.labels),
        load()
    );
    let mut labels: Vec<i32> = (0..fit_n).map(|r| raw_label(tm.clustering.labels.get(r))).collect();
    let mut total = Drift::default();
    let c = Control { seed, ..Default::default() };
    for j in 0..=last.min(steps) {
        if j > 0 {
            let (a, b) = (step(j - 1), step(j));
            let nv = Vectors::new(&data[a * dim..b * dim], dim, Metric::Cosine).unwrap();
            let pl = place(&tm.model, &fv, &nv, &PlaceParams::default(), &c).unwrap();
            labels.extend((0..nv.len()).map(|t| raw_label(pl.labels.get(t))));
            total.merge(&pl.drift);
        }
        let st = staleness(&tm.model, &total, &StalenessThresholds::default());
        let lab: Vec<u8> = labels.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(format!("{out}/stale{tag}_step{j}.lab"), lab).unwrap();
        println!(
            "result stale{tag}_step{j} rows {} placed_share {:.4} noise_gap {:.4} distance_ratio {:.4} batch_noise {:.4}",
            labels.len(),
            st.placed_share,
            st.noise_gap,
            st.distance_ratio,
            total.noise as f64 / total.placed.max(1) as f64
        );
        let end = step(j);
        let rv = Vectors::new(&data[..end * dim], dim, Metric::Cosine).unwrap();
        for &s in &seeds {
            let name = format!("stale{tag}_rebuild{j}_s{s}");
            if std::path::Path::new(&format!("{out}/{name}.lab")).exists() {
                continue;
            }
            let t = Instant::now();
            let rb = topic_map(&rv, &params(50, None), &Control { seed: s, ..Default::default() }).unwrap();
            write_labels(out, &name, &rb.clustering.labels, None);
            println!(
                "result {name} rows {end} seconds {:.1} clusters {} noise {:.4} load {}",
                t.elapsed().as_secs_f64(),
                rb.clustering.labels.n_clusters(),
                noise_share(&rb.clustering.labels),
                load()
            );
        }
    }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).filter(|x| x != "--bench").collect();
    match a.first().map(String::as_str) {
        Some("gold") => gold(&a[1], a[2].parse().unwrap(), &a[3], &a[4]),
        Some("run") => run(&a[1], a[2].parse().unwrap(), &a[3], &a[4], a[5].parse().unwrap(), &a[6..]),
        Some("stale") => {
            let steps = a.get(7).map_or(10, |x| x.parse().unwrap());
            let last = a.get(8).map_or(steps, |x| x.parse().unwrap());
            let tag = a.get(9).map_or("", |x| x.as_str());
            stale(&a[1], a[2].parse().unwrap(), &a[3], &a[4], a[5].parse().unwrap(), &a[6], steps, last, tag)
        }
        _ => eprintln!("usage: see the header of benches/evals.rs"),
    }
}
