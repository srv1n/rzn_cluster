//! Timings of single steps, plain `std::time`. Run one step at a time:
//!
//! `cargo bench --bench steps -- kmeans [n] [d] [k]`
//! `cargo bench --bench steps -- knn [n] [d] [cells_factor] [probes]`
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use rzn_cluster::{Control, KMeansParams, Metric, Vectors, kmeans};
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
    use rayon::prelude::*;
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
        _ => eprintln!("usage: steps kmeans [n] [d] [k] | knn [n] [d] [cells_factor] [probes]"),
    }
}
