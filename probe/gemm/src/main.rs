//! Probe: how fast is the K-Means assignment shape (n x d against k centroids, f32) in pure Rust?
//! Compares a hand-written rayon dot-product loop, `matrixmultiply` and `gemm` (pure Rust, no BLAS).
use rayon::prelude::*;
use std::time::Instant;

fn rnd(len: usize, mut s: u64) -> Vec<f32> {
    (0..len).map(|_| { s ^= s << 13; s ^= s >> 7; s ^= s << 17; ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5 }).collect()
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    let (ca, cb) = (a.chunks_exact(16), b.chunks_exact(16));
    for (x, y) in ca.zip(cb) { for i in 0..16 { acc[i] += x[i] * y[i]; } }
    acc.iter().sum()
}

fn report(name: &str, n: usize, d: usize, k: usize, f: &mut dyn FnMut()) {
    f();
    let mut best = f64::MAX;
    for _ in 0..3 { let t = Instant::now(); f(); best = best.min(t.elapsed().as_secs_f64()); }
    println!("{name:<28} {:>6.0} ms  {:>6.0} GFLOP/s", best * 1e3, 2.0 * (n * d * k) as f64 / best / 1e9);
}

fn main() {
    let (n, d, k) = (100_000usize, 768usize, 1000usize);
    let x = rnd(n * d, 7); let c = rnd(k * d, 11);
    let mut out = vec![0f32; n * k];
    println!("threads {}", rayon::current_num_threads());

    report("hand loop + rayon", n, d, k, &mut || {
        out.par_chunks_mut(k).enumerate().for_each(|(i, row)| {
            let xi = &x[i * d..(i + 1) * d];
            for j in 0..k { row[j] = dot(xi, &c[j * d..(j + 1) * d]); }
        });
    });
    // blocked: 64 points x all centroids, centroids stay in cache
    report("hand loop blocked + rayon", n, d, k, &mut || {
        out.par_chunks_mut(k * 64).enumerate().for_each(|(b, blk)| {
            for j in 0..k { let cj = &c[j * d..(j + 1) * d];
                for (r, row) in blk.chunks_mut(k).enumerate() { let i = b * 64 + r; row[j] = dot(&x[i * d..(i + 1) * d], cj); } }
        });
    });
    report("matrixmultiply (threading)", n, d, k, &mut || unsafe {
        matrixmultiply::sgemm(n, d, k, 1.0, x.as_ptr(), d as isize, 1, c.as_ptr(), 1, d as isize, 0.0, out.as_mut_ptr(), k as isize, 1);
    });
    let threads = rayon::current_num_threads();
    report("gemm crate (pure Rust)", n, d, k, &mut || unsafe {
        gemm::gemm(n, k, d, out.as_mut_ptr(), 1, k as isize, false, x.as_ptr(), 1, d as isize, c.as_ptr(), d as isize, 1,
                   0.0f32, 1.0f32, false, false, false, gemm::Parallelism::Rayon(threads));
    });
}
