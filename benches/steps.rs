//! Timings of single steps, plain `std::time`. Run one step at a time:
//!
//! `cargo bench --bench steps -- kmeans [n] [d] [k]`
//! `cargo bench --bench steps -- knn [n] [d] [cell_factor] [probes] [noise_share] [refine]`
//! `cargo bench --bench steps -- knn-sweep [n] [d] [noise_share]` (cell factor and probes against sampled recall)
//! `cargo bench --bench steps -- knn-exact` (exact against partitioned at 10k, 30k, 50k)
//! `cargo bench --bench steps -- knn-file <raw f32 path> [d]` (real vectors: partitioned sweep against exact)
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use rayon::prelude::*;
use rzn_cluster::{Control, KMeansParams, KnnMethod, KnnParams, Metric, Vectors, kmeans, knn_graph};
use std::time::Instant;

struct Gen(u64);
impl Gen {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
    fn normal(&mut self) -> f32 {
        let u = self.next().max(1e-7);
        let v = self.next();
        (-2.0 * u.ln()).sqrt() * (std::f32::consts::TAU * v).cos()
    }
}

/// `n` by `d` rows from `centers` Gaussian topics of unequal size, built in parallel chunks.
fn mixture(n: usize, d: usize, centers: usize, spread: f32) -> Vec<f32> {
    let mut g = Gen(0x5eed);
    let c: Vec<f32> = (0..centers * d).map(|_| g.normal()).collect();
    let mut data = vec![0f32; n * d];
    data.par_chunks_mut(d * 4096).enumerate().for_each(|(b, chunk)| {
        let mut g = Gen(0x9e37_79b9_7f4a_7c15 ^ (b as u64 + 1).wrapping_mul(0xbf58_476d_1ce4_e5b9));
        for row in chunk.chunks_exact_mut(d) {
            let j = ((g.next() * g.next()) * centers as f32) as usize % centers;
            let s = spread * (0.5 + g.next());
            for (t, x) in row.iter_mut().enumerate() {
                *x = c[j * d + t] + s * g.normal();
            }
        }
    });
    data
}

/// Embedding-like rows: `topics` Gaussian topics of unequal size and spread (0.4 to 1.0 per value around
/// centres with unit-variance values), plus a `noise` share of isotropic noise rows. Compared under cosine.
fn topics(n: usize, d: usize, topics: usize, noise: f32) -> Vec<f32> {
    let mut g = Gen(0x7091c5);
    let c: Vec<f32> = (0..topics * d).map(|_| g.normal()).collect();
    let mut data = vec![0f32; n * d];
    data.par_chunks_mut(d * 4096).enumerate().for_each(|(b, chunk)| {
        let mut g = Gen(0x9e37_79b9_7f4a_7c15 ^ (b as u64 + 7).wrapping_mul(0xbf58_476d_1ce4_e5b9));
        for row in chunk.chunks_exact_mut(d) {
            if g.next() < noise {
                row.iter_mut().for_each(|x| *x = 1.3 * g.normal());
                row[0] = NOISE_MARK;
                continue;
            }
            let j = ((g.next() * g.next()) * topics as f32) as usize % topics;
            let s = 0.4 + 0.6 * ((j * 7919) % 101) as f32 / 100.0;
            for (t, x) in row.iter_mut().enumerate() {
                *x = c[j * d + t] + s * g.normal();
            }
        }
    });
    data
}

const NOISE_MARK: f32 = 1234.5;

fn is_noise(data: &[f32], d: usize, i: usize) -> bool {
    data[i * d] == NOISE_MARK
}

/// Recall at k of the graph for `queries` sample rows, against brute force (cosine, no duplicates).
fn sampled_recall(v: &Vectors, data: &[f32], d: usize, g: &rzn_cluster::KnnGraph, queries: usize) -> (f64, f64, f64) {
    let n = v.len();
    let k = g.k();
    let norms: Vec<f32> = data.par_chunks(d).map(|r| r.iter().map(|x| x * x).sum::<f32>().sqrt()).collect();
    let step = (n / queries).max(1);
    let qs: Vec<usize> = (0..n).step_by(step).take(queries).collect();
    let hits: Vec<(bool, usize)> = qs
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
            let h =
                g.neighbors(node).iter().filter(|&&j| best.iter().any(|b| b.1 == g.row(j as usize).unwrap())).count();
            (is_noise(data, d, q), h)
        })
        .collect();
    let rate = |f: &dyn Fn(bool) -> bool| {
        let sel: Vec<usize> = hits.iter().filter(|h| f(h.0)).map(|h| h.1).collect();
        if sel.is_empty() { f64::NAN } else { sel.iter().sum::<usize>() as f64 / (sel.len() * k) as f64 }
    };
    (rate(&|_| true), rate(&|x| !x), rate(&|x| x))
}

fn knn_run(v: &Vectors, p: &KnnParams) -> (rzn_cluster::KnnGraph, f64) {
    let t = Instant::now();
    let g = knn_graph(v, p, &Control::default()).unwrap();
    (g, t.elapsed().as_secs_f64())
}

/// (cell factor, probes, refinement passes) tried by the sweeps.
/// `RZN_GRID="factor:probes:refine,..."` replaces the default grid.
fn sweep_grid() -> Vec<(f32, usize, usize)> {
    if let Ok(spec) = std::env::var("RZN_GRID") {
        return spec
            .split(',')
            .map(|t| {
                let f: Vec<&str> = t.split(':').collect();
                (f[0].parse().unwrap(), f[1].parse().unwrap(), f[2].parse().unwrap())
            })
            .collect();
    }
    let mut g = Vec::new();
    for refine in [0usize, 1, 2] {
        for factor in [0.5f32, 1.0, 2.0] {
            for probes in [2usize, 4, 8, 16] {
                g.push((factor, probes, refine));
            }
        }
    }
    g
}

fn arg(args: &[String], i: usize, default: usize) -> usize {
    args.get(i).and_then(|s| s.parse().ok()).unwrap_or(default)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).filter(|a| !a.starts_with("--")).collect();
    let step = args.first().map(String::as_str).unwrap_or("");
    println!("threads {}", rayon::current_num_threads());
    match step {
        "kmeans" => {
            let (n, d, k) = (arg(&args, 1, 100_000), arg(&args, 2, 768), arg(&args, 3, 1000));
            let t = Instant::now();
            let data = mixture(n, d, 2000, 0.6);
            let v = Vectors::new(&data, d, Metric::Euclidean).unwrap();
            println!("data {n} x {d}: generated and guarded in {:.2} s", t.elapsed().as_secs_f64());
            let t = Instant::now();
            let p = KMeansParams { k, max_iter: 1, tol: 0.0, ..Default::default() };
            let seeded = kmeans(&v, &p, &Control::default()).unwrap();
            println!("k-means++ seeding plus one round: {:.2} s", t.elapsed().as_secs_f64());
            // Rounds from a fixed start, so seeding time and its noise drop out.
            let start = Some(seeded.centroids.clone());
            let mut times = Vec::new();
            for rounds in [1usize, 6] {
                let mut best = f64::MAX;
                for _ in 0..3 {
                    let t = Instant::now();
                    let p = KMeansParams { k, max_iter: rounds, tol: 0.0, init: start.clone(), ..Default::default() };
                    let fit = kmeans(&v, &p, &Control::default()).unwrap();
                    assert_eq!(fit.iterations, rounds);
                    best = best.min(t.elapsed().as_secs_f64());
                }
                println!("{rounds} rounds from a fixed start: best of 3 {best:.3} s");
                times.push(best);
            }
            let round = (times[1] - times[0]) / 5.0;
            let flops = 2.0 * n as f64 * d as f64 * k as f64;
            println!(
                "one Lloyd round: {round:.3} s ({:.0} GFLOP/s counting the assignment's multiply)",
                flops / round / 1e9
            );
        }
        "knn" => {
            let (n, d) = (arg(&args, 1, 1_000_000), arg(&args, 2, 768));
            let factor: f32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1.0);
            let probes = arg(&args, 4, 8);
            let noise: f32 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(0.0);
            let t = Instant::now();
            let data = topics(n, d, (n as f64).sqrt() as usize * 2, noise);
            let v = Vectors::new(&data, d, Metric::Cosine).unwrap();
            println!("data {n} x {d}: generated and guarded in {:.2} s", t.elapsed().as_secs_f64());
            let refine = arg(&args, 6, 1);
            let p =
                KnnParams { method: KnnMethod::Partitioned, cell_factor: factor, probes, refine, ..Default::default() };
            let (g, s) = knn_run(&v, &p);
            let cells = g.cells().map_or(0, |c| c.iter().max().map_or(0, |m| m + 1));
            println!(
                "partitioned kNN, k 15, {cells} cells (factor {factor}), {probes} probes, {refine} refinement passes: {s:.2} s"
            );
            let t = Instant::now();
            let (r, rt, rn) = sampled_recall(&v, &data, d, &g, 2000);
            println!(
                "recall at 15 on 2,000 sampled rows: {r:.4} (topic rows {rt:.4}, noise rows {rn:.4}; brute force {:.1} s)",
                t.elapsed().as_secs_f64()
            );
        }
        "knn-sweep" => {
            let (n, d) = (arg(&args, 1, 200_000), arg(&args, 2, 768));
            let noise: f32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(0.0);
            let data = topics(n, d, (n as f64).sqrt() as usize * 2, noise);
            let v = Vectors::new(&data, d, Metric::Cosine).unwrap();
            println!("data {n} x {d}, noise share {noise}");
            for (factor, probes, refine) in sweep_grid() {
                {
                    let p = KnnParams {
                        method: KnnMethod::Partitioned,
                        cell_factor: factor,
                        probes,
                        refine,
                        ..Default::default()
                    };
                    let (g, s) = knn_run(&v, &p);
                    let (r, rt, rn) = sampled_recall(&v, &data, d, &g, 1000);
                    println!(
                        "factor {factor} probes {probes:>2} refine {refine}: {s:>6.2} s, recall {r:.4} (topic {rt:.4}, noise {rn:.4})"
                    );
                }
            }
        }
        "knn-exact" => {
            let d = arg(&args, 2, 768);
            for n in [10_000usize, 30_000, 50_000] {
                let data = topics(n, d, (n as f64).sqrt() as usize * 2, 0.0);
                let v = Vectors::new(&data, d, Metric::Cosine).unwrap();
                let (_, se) = knn_run(&v, &KnnParams { method: KnnMethod::Exact, ..Default::default() });
                let (g, sp) = knn_run(&v, &KnnParams { method: KnnMethod::Partitioned, ..Default::default() });
                let (r, _, _) = sampled_recall(&v, &data, d, &g, 1000);
                println!("n {n} x {d}: exact {se:.2} s, partitioned (defaults) {sp:.2} s, recall {r:.4}");
            }
        }
        "knn-file" => {
            // Real vectors: a raw little-endian f32 file with no header. Exact graph once, then the sweep
            // against it (full recall over every node, not sampled).
            let path = args.get(1).expect("usage: knn-file <path> [d]");
            let d = arg(&args, 2, 768);
            let bytes = std::fs::read(path).unwrap();
            let data: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            drop(bytes);
            let v = Vectors::new(&data, d, Metric::Cosine).unwrap();
            let r = v.report();
            println!(
                "{path}: {} rows, {} nodes kept (excluded {}, duplicates collapsed {})",
                r.rows,
                v.kept().len(),
                r.excluded.len(),
                r.duplicate_of.len()
            );
            let (exact, se) = knn_run(&v, &KnnParams { method: KnnMethod::Exact, ..Default::default() });
            println!("exact: {se:.2} s, zero-distance pairs {}", exact.zero_distance_pairs());
            for (factor, probes, refine) in sweep_grid() {
                {
                    let p = KnnParams {
                        method: KnnMethod::Partitioned,
                        cell_factor: factor,
                        probes,
                        refine,
                        ..Default::default()
                    };
                    let (g, s) = knn_run(&v, &p);
                    let hits: usize = (0..g.len())
                        .into_par_iter()
                        .map(|i| g.neighbors(i).iter().filter(|j| exact.neighbors(i).contains(j)).count())
                        .sum();
                    let total: usize = (0..exact.len()).map(|i| exact.neighbors(i).len()).sum();
                    let cells = g.cells().map_or(0, |c| c.iter().max().map_or(0, |m| m + 1));
                    println!(
                        "factor {factor} ({cells} cells) probes {probes:>2} refine {refine}: {s:>6.2} s, recall {:.4}",
                        hits as f64 / total as f64
                    );
                }
            }
        }
        _ => eprintln!(
            "usage: steps kmeans [n] [d] [k] | knn [n] [d] [cell_factor] [probes] | knn-sweep [n] [d] | knn-exact"
        ),
    }
}
