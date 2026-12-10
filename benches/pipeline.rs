//! Scale and parity run (story S14, spec 5 and 7): plain `std::time`, one line per stage, peak heap from a
//! counting global allocator. No Criterion.
//!
//! Data is generated in RAM and never written: row r of the synthetic set is topic `j(r)`'s centre plus
//! Gaussian noise of the topic's spread, every value a pure function of (row, column) through SplitMix64,
//! so `benches/parity.py` builds the same rows in NumPy (equal up to the last bit of `ln`/`cos`; `check`
//! prints checksums to compare).
//!
//! `cargo bench --bench pipeline -- map <n> <d> [topics] [fit_cap]`   `topic_map` with a stage timeline
//! `cargo bench --bench pipeline -- knn <n> <d> [probes:refine[:pool],...]`  `knn_graph` and sampled recall
//! `cargo bench --bench pipeline -- kmeans <n> <d> <k> <rounds>`      Lloyd rounds from the first k rows
//! `cargo bench --bench pipeline -- hdbscan <file> [auto|exact|graph] [min_cluster_size] [min_samples]`
//! `cargo bench --bench pipeline -- reduce <n> <d> <m>`                truncation of a generated n x d set
//! `cargo bench --bench pipeline -- check <n> <d>`                     checksums of the generated set
//! `cargo bench --bench pipeline -- layout <n> <d> [out5]`             the 2-D map and the 5-D layout alone;
//!                                                                      `out5` saves the 5-D layout (raw f32)
//!
//! `<file>` is a raw `f32` file with the one-line header `f32 <rows> <cols>`.
#![allow(unsafe_code, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use rayon::prelude::*;
use rzn_cluster::{
    Control, HdbscanParams, HdbscanPath, Hints, KMeansParams, KnnGraph, KnnMethod, KnnParams, LayoutParams, Machine,
    Metric, PlanLimits, Progress, Reduction, Stage, TopicMapParams, Vectors, hdbscan, kmeans, knn_graph, layout,
    reduce, topic_map,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

struct Counting;
static NOW: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            let now = NOW.fetch_add(l.size(), Relaxed) + l.size();
            PEAK.fetch_max(now, Relaxed);
        }
        p
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(l) };
        if !p.is_null() {
            let now = NOW.fetch_add(l.size(), Relaxed) + l.size();
            PEAK.fetch_max(now, Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        NOW.fetch_sub(l.size(), Relaxed);
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        let q = unsafe { System.realloc(p, l, new) };
        if !q.is_null() {
            if new >= l.size() {
                let now = NOW.fetch_add(new - l.size(), Relaxed) + new - l.size();
                PEAK.fetch_max(now, Relaxed);
            } else {
                NOW.fetch_sub(l.size() - new, Relaxed);
            }
        }
        q
    }
}

#[global_allocator]
static A: Counting = Counting;

fn gb(b: usize) -> f64 {
    b as f64 / 1e9
}

/// Starts a new peak window at the current heap; returns the heap in use.
fn reset_peak() -> usize {
    let now = NOW.load(Relaxed);
    PEAK.store(now, Relaxed);
    now
}

/// `uptime`'s load averages, for the line beside every timing.
fn load() -> String {
    let out = std::process::Command::new("/usr/bin/uptime").output().map(|o| o.stdout).unwrap_or_default();
    let s = String::from_utf8_lossy(&out);
    s.split("load average")
        .nth(1)
        .map_or_else(|| s.trim().to_string(), |x| x.trim_start_matches(['s', ':', ' ']).trim().to_string())
}

// ---- the synthetic set (mirrored in benches/parity.py) ----

const K_CENTRE: u64 = 1 << 60;
const K_NOISE: u64 = 2 << 60;
const K_TOPIC: u64 = 3 << 60;

fn splitmix(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Uniform in (0, 1).
fn unif(key: u64) -> f64 {
    ((splitmix(key) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

/// Standard normal (Box-Muller) from the two uniforms of `key`.
fn normal(key: u64) -> f64 {
    let (u, v) = (unif(key.wrapping_mul(2)), unif(key.wrapping_mul(2).wrapping_add(1)));
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

fn topic_of(r: usize, topics: usize) -> usize {
    let (u, v) = (unif(K_TOPIC + 2 * r as u64), unif(K_TOPIC + 2 * r as u64 + 1));
    ((u * v * topics as f64) as usize).min(topics - 1)
}

fn spread(j: usize) -> f64 {
    0.4 + 0.6 * ((j * 7919) % 101) as f64 / 100.0
}

/// `n` by `d` embedding-like rows: `topics` Gaussian topics with unit-variance centres, unequal sizes (the
/// topic is the product of two uniforms times `topics`) and spreads 0.4 to 1.0. Compared under cosine.
fn synth(n: usize, d: usize, topics: usize) -> Vec<f32> {
    let centres: Vec<f64> = (0..topics * d).into_par_iter().map(|i| normal(K_CENTRE + i as u64)).collect();
    let mut data = Vec::new();
    data.try_reserve_exact(n * d).unwrap();
    data.resize(n * d, 0f32);
    data.par_chunks_mut(d).enumerate().for_each(|(r, row)| {
        let j = topic_of(r, topics);
        let s = spread(j);
        let c = &centres[j * d..(j + 1) * d];
        for (t, x) in row.iter_mut().enumerate() {
            *x = (c[t] + s * normal(K_NOISE + (r * d + t) as u64)) as f32;
        }
    });
    data
}

fn generate(n: usize, d: usize, topics: usize) -> Vec<f32> {
    let t = Instant::now();
    let data = synth(n, d, topics);
    println!(
        "data {n} x {d}, {topics} topics: generated in {:.1} s ({:.2} GB)",
        t.elapsed().as_secs_f64(),
        gb(n * d * 4)
    );
    data
}

fn read_raw(path: &str) -> (Vec<f32>, usize, usize) {
    let bytes = std::fs::read(path).unwrap();
    let nl = bytes.iter().position(|&b| b == b'\n').unwrap();
    let head: Vec<String> = String::from_utf8_lossy(&bytes[..nl]).split_whitespace().map(String::from).collect();
    assert_eq!(head[0], "f32");
    let (n, d): (usize, usize) = (head[1].parse().unwrap(), head[2].parse().unwrap());
    let data: Vec<f32> = bytes[nl + 1..].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    assert_eq!(data.len(), n * d);
    (data, n, d)
}

// ---- topic_map with a stage timeline ----

struct Segment {
    stage: Stage,
    start: f64,
    last: f64,
    peak: usize,
}

struct Timeline {
    t0: Instant,
    segs: Mutex<Vec<Segment>>,
}

impl Timeline {
    fn on(&self, p: Progress) {
        let now = self.t0.elapsed().as_secs_f64();
        let mut s = self.segs.lock().unwrap();
        match s.last_mut() {
            Some(seg) if seg.stage == p.stage => seg.last = now,
            _ => {
                if let Some(seg) = s.last_mut() {
                    seg.peak = PEAK.load(Relaxed);
                }
                reset_peak();
                s.push(Segment { stage: p.stage, start: now, last: now, peak: 0 });
            }
        }
    }
}

fn map(n: usize, d: usize, topics: usize, fit_cap: Option<usize>) {
    println!("load at start: {}", load());
    let data = generate(n, d, topics);
    let input = n * d * 4;
    let base = reset_peak();
    println!("heap before the guards {:.3} GB (input {:.3} GB)", gb(base), gb(input));
    let t = Instant::now();
    let v = Vectors::new(&data, d, Metric::Cosine).unwrap();
    let guards = t.elapsed().as_secs_f64();
    let guard_peak = PEAK.load(Relaxed);
    println!(
        "guards (Vectors::new): {guards:.2} s, heap peak +{:.3} GB; kept {} of {}, collapsed {}",
        gb(guard_peak - base),
        v.kept().len(),
        n,
        v.report().duplicate_of.len()
    );
    let mut machine = Machine::detect(None).unwrap();
    machine.kernel_gflops = rzn_cluster::calibrate();
    let mut limits = PlanLimits::default();
    if let Some(cap) = fit_cap {
        limits.fit_cap = cap;
    }
    let p = TopicMapParams {
        machine: Some(machine),
        hints: Hints { matryoshka_dims: vec![512, 256, 128], limits, ..Default::default() },
        ..Default::default()
    };
    println!(
        "machine: {:.1} GB RAM, {} cores, kernel {:.0} GFLOP/s (calibrate)",
        gb(machine.ram_bytes as usize),
        machine.cores,
        machine.kernel_gflops
    );
    let tl = Timeline { t0: Instant::now(), segs: Mutex::new(Vec::new()) };
    let cb = |pr: Progress| tl.on(pr);
    let c = Control { seed: 1, cancel: None, progress: Some(&cb) };
    reset_peak();
    let tm = topic_map(&v, &p, &c).unwrap();
    let total = tl.t0.elapsed().as_secs_f64();
    let mut segs = tl.segs.into_inner().unwrap();
    if let Some(seg) = segs.last_mut() {
        seg.peak = PEAK.load(Relaxed);
    }
    for note in &tm.report.plan.notes {
        println!("plan {note}");
    }
    println!("{:<14} {:>9} {:>9} {:>9} {:>12}", "stage", "start s", "span s", "active s", "heap peak GB");
    let mut whole_peak = guard_peak;
    for (i, s) in segs.iter().enumerate() {
        let end = segs.get(i + 1).map_or(total, |x| x.start);
        whole_peak = whole_peak.max(s.peak);
        println!(
            "{:<14} {:>9.2} {:>9.2} {:>9.2} {:>12.3}",
            format!("{:?}", s.stage),
            s.start,
            end - s.start,
            s.last - s.start,
            gb(s.peak)
        );
    }
    let kept = v.kept().len();
    let working = whole_peak.saturating_sub(input);
    println!(
        "topic_map: {total:.2} s (guards before it {guards:.2} s); {} clusters, {} noise of {n}; fitted {}",
        tm.clustering.labels.n_clusters(),
        tm.clustering.labels.noise().len(),
        tm.model.fit_rows()
    );
    println!(
        "peak heap {:.3} GB = input {:.3} GB + working {:.3} GB ({:.0} bytes per row, scratch included); target 700 x n + 0.5 GB = {:.3} GB: {}",
        gb(whole_peak),
        gb(input),
        gb(working),
        working as f64 / n as f64,
        gb(700 * n + 500_000_000),
        if working <= 700 * n + 500_000_000 { "met" } else { "NOT met" }
    );
    println!(
        "plan estimate: peak {:.3} GB, {:?} s; rows kept {kept}",
        gb(tm.report.plan.peak_bytes as usize),
        tm.report.plan.seconds
    );
    println!("load at end: {}", load());
}

// ---- single steps ----

/// Recall at k of `g` for `queries` evenly spaced rows against brute-force cosine neighbours.
fn sampled_recall(data: &[f32], d: usize, g: &KnnGraph, queries: usize) -> f64 {
    let n = data.len() / d;
    let k = g.k();
    let norms: Vec<f32> = data.par_chunks(d).map(|r| r.iter().map(|x| x * x).sum::<f32>().sqrt()).collect();
    let step = (n / queries).max(1);
    let qs: Vec<usize> = (0..n).step_by(step).take(queries).collect();
    let hits: usize = qs
        .par_iter()
        .map(|&q| {
            let qr = &data[q * d..(q + 1) * d];
            let mut best: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
            for j in 0..n {
                if j == q {
                    continue;
                }
                let dot: f32 = qr.iter().zip(&data[j * d..(j + 1) * d]).map(|(a, b)| a * b).sum();
                let e = 1.0 - dot / (norms[q] * norms[j]);
                if best.len() < k || e < best[k - 1].0 {
                    let pos = best.partition_point(|b| b.0 <= e);
                    best.insert(pos, (e, j as u32));
                    best.truncate(k);
                }
            }
            let node = g.node_of_row(q).unwrap();
            g.neighbors(node).iter().filter(|&&j| best.iter().any(|b| b.1 == g.row(j as usize).unwrap())).count()
        })
        .sum();
    hits as f64 / (qs.len() * k) as f64
}

fn knn(n: usize, d: usize, grid: &str) {
    let data = generate(n, d, 2000);
    let v = Vectors::new(&data, d, Metric::Cosine).unwrap();
    for item in grid.split(',') {
        let f: Vec<usize> = item.split(':').map(|x| x.parse().unwrap()).collect();
        let (probes, refine) = (f[0], f[1]);
        let pool = f.get(2).copied().unwrap_or(KnnParams::default().pool);
        let p = KnnParams { method: KnnMethod::Partitioned, probes, refine, pool, ..Default::default() };
        let l = load();
        let base = reset_peak();
        let t = Instant::now();
        let g = knn_graph(&v, &p, &Control::default()).unwrap();
        let s = t.elapsed().as_secs_f64();
        let peak = PEAK.load(Relaxed) - base;
        let r = sampled_recall(&data, d, &g, 2000);
        println!(
            "knn {n} x {d}: probes {probes} refine {refine} pool {pool}: {s:.2} s, heap +{:.3} GB, recall at 15 on 2,000 rows {r:.4} (load {l})",
            gb(peak)
        );
    }
}

fn kmeans_rounds(n: usize, d: usize, k: usize, rounds: usize) {
    let data = generate(n, d, 2000);
    let v = Vectors::new(&data, d, Metric::Euclidean).unwrap();
    let init = data[..k * d].to_vec();
    for r in [1, rounds] {
        let l = load();
        let t = Instant::now();
        let p = KMeansParams { k, max_iter: r, tol: 0.0, init: Some(init.clone()), ..Default::default() };
        let fit = kmeans(&v, &p, &Control::default()).unwrap();
        println!(
            "kmeans {n} x {d}, k {k}, from the first k rows: {} rounds in {:.3} s, inertia {:.6e} (load {l})",
            fit.iterations,
            t.elapsed().as_secs_f64(),
            fit.inertia
        );
    }
}

/// `min_samples` `None` is the crate's default: `min_cluster_size` when that is given (so k is twice it).
fn hdbscan_file(path: &str, which: &str, mcs: usize, min_samples: Option<usize>) {
    let (data, n, d) = read_raw(path);
    let v = Vectors::new(&data, d, Metric::Euclidean).unwrap();
    let path_kind = match which {
        "exact" => HdbscanPath::Exact,
        "graph" => HdbscanPath::Graph,
        _ => HdbscanPath::Auto,
    };
    for run in 0..2 {
        let l = load();
        let p = HdbscanParams { min_cluster_size: Some(mcs), min_samples, path: path_kind, ..Default::default() };
        let base = reset_peak();
        let t = Instant::now();
        let cl = hdbscan(&v, &p, &Control::default()).unwrap();
        println!(
            "hdbscan {n} x {d} ({which}, min_cluster_size {mcs}, min_samples {min_samples:?}) run {run}: {:.2} s, heap +{:.3} GB, {} clusters, {} noise (load {l})",
            t.elapsed().as_secs_f64(),
            gb(PEAK.load(Relaxed) - base),
            cl.labels.n_clusters(),
            cl.labels.noise().len()
        );
    }
}

fn reduce_run(n: usize, d: usize, m: usize) {
    let data = generate(n, d, 2000);
    let v = Vectors::new(&data, d, Metric::Cosine).unwrap();
    for _ in 0..2 {
        let l = load();
        let base = reset_peak();
        let t = Instant::now();
        let r = reduce(&v, &Reduction::Truncate(m), &Control::default()).unwrap();
        let s = t.elapsed().as_secs_f64();
        println!(
            "reduce {n} x {d} to {m}: {s:.2} s ({:.1} GB/s of input), heap +{:.3} GB (copy {:.3} GB) (load {l})",
            gb(n * d * 4) / s,
            gb(PEAK.load(Relaxed) - base),
            gb(r.as_slice().len() * 4)
        );
    }
}

fn layouts(n: usize, d: usize, out5: Option<&str>) {
    let data = generate(n, d, 2000);
    let v = Vectors::new(&data, d, Metric::Cosine).unwrap();
    let t = Instant::now();
    let g = knn_graph(&v, &KnnParams::default(), &Control::default()).unwrap();
    println!("knn graph: {:.2} s (load {})", t.elapsed().as_secs_f64(), load());
    for lp in [LayoutParams::default(), LayoutParams { dim: 5, min_dist: 0.0, ..Default::default() }] {
        let l = load();
        let t = Instant::now();
        let out = layout(&v, &g, &lp, &Control::default()).unwrap();
        let s: f64 = out.coords.iter().map(|&x| x as f64).sum();
        println!("layout dim {}: {:.2} s, checksum {s:.6} (load {l})", lp.dim, t.elapsed().as_secs_f64());
        if let (5, Some(path)) = (lp.dim, out5) {
            let mut bytes = format!("f32 {n} 5\n").into_bytes();
            out.coords.iter().for_each(|x| bytes.extend_from_slice(&x.to_le_bytes()));
            std::fs::write(path, bytes).unwrap();
            println!("5-D layout written to {path}");
        }
    }
}

fn check(n: usize, d: usize) {
    let data = generate(n, d, 2000);
    let sum: f64 = data.par_iter().map(|&x| x as f64).sum();
    println!("sum {sum:.6}");
    for r in [0, 1, n / 2, n - 1] {
        let row = &data[r * d..(r + 1) * d];
        println!("row {r} topic {}: {:.7} {:.7} {:.7}", topic_of(r, 2000), row[0], row[1], row[d - 1]);
    }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).filter(|x| !x.starts_with("--")).collect();
    let num = |i: usize, def: usize| a.get(i).and_then(|s| s.parse().ok()).unwrap_or(def);
    println!("threads {}", rayon::current_num_threads());
    match a.first().map(String::as_str) {
        Some("map") => map(num(1, 100_000), num(2, 768), num(3, 2000), a.get(4).and_then(|s| s.parse().ok())),
        Some("knn") => knn(num(1, 100_000), num(2, 768), a.get(3).map_or("2:10", String::as_str)),
        Some("kmeans") => kmeans_rounds(num(1, 100_000), num(2, 768), num(3, 1000), num(4, 6)),
        Some("hdbscan") => hdbscan_file(
            &a[1],
            a.get(2).map_or("auto", String::as_str),
            num(3, 10),
            a.get(4).and_then(|x| x.parse().ok()),
        ),
        Some("reduce") => reduce_run(num(1, 1_000_000), num(2, 768), num(3, 256)),
        Some("layout") => layouts(num(1, 1_000_000), num(2, 32), a.get(3).map(String::as_str)),
        Some("check") => check(num(1, 1000), num(2, 768)),
        _ => println!("usage: map | knn | kmeans | hdbscan | reduce | check | layout (see the file's header)"),
    }
}
