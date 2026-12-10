//! Probe: how fast is the K-Means assignment shape (n x d against k centroids, f32) in pure Rust?
//!
//! `cargo run --release -- own`    each library's own threading (one big call), plus the hand loop.
//! `MATMUL_NUM_THREADS=1 cargo run --release -- blocks [rows]`
//!                                 the v1 design (SPEC-v1-fable 2.2): a Rayon loop over blocks of `rows` points
//!                                 (default 1024), each block one single-threaded kernel call.
//! `MATMUL_NUM_THREADS=1 RAYON_NUM_THREADS=1 cargo run --release -- blocks` gives the 1-thread rate.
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
    let mut times = Vec::new();
    for _ in 0..5 { let t = Instant::now(); f(); times.push(t.elapsed().as_secs_f64()); }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let g = |t: f64| 2.0 * (n * d * k) as f64 / t / 1e9;
    println!("{name:<40} best {:>6.0} ms {:>5.0} GFLOP/s   median {:>6.0} ms {:>5.0} GFLOP/s",
             times[0] * 1e3, g(times[0]), times[2] * 1e3, g(times[2]));
}

unsafe fn mm(m: usize, d: usize, k: usize, a: *const f32, b: *const f32, c: *mut f32) {
    matrixmultiply::sgemm(m, d, k, 1.0, a, d as isize, 1, b, 1, d as isize, 0.0, c, k as isize, 1);
}

unsafe fn gm(m: usize, d: usize, k: usize, a: *const f32, b: *const f32, c: *mut f32, par: gemm::Parallelism) {
    gemm::gemm(m, k, d, c, 1, k as isize, false, a, 1, d as isize, b, d as isize, 1, 0.0f32, 1.0f32, false, false, false, par);
}

fn main() {
    let (n, d, k) = (100_000usize, 768usize, 1000usize);
    let x = rnd(n * d, 7);
    let c = rnd(k * d, 11);
    let mut out = vec![0f32; n * k];
    let threads = rayon::current_num_threads();
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(String::as_str).unwrap_or("own");
    println!("mode {mode} rayon threads {threads} MATMUL_NUM_THREADS {:?}", std::env::var("MATMUL_NUM_THREADS").ok());
    match mode {
        "own" => {
            report("hand loop + rayon", n, d, k, &mut || {
                out.par_chunks_mut(k).enumerate().for_each(|(i, row)| {
                    let xi = &x[i * d..(i + 1) * d];
                    for j in 0..k { row[j] = dot(xi, &c[j * d..(j + 1) * d]); }
                });
            });
            report("matrixmultiply own threads", n, d, k, &mut || unsafe { mm(n, d, k, x.as_ptr(), c.as_ptr(), out.as_mut_ptr()) });
            report("gemm 0.19 own threads (Rayon)", n, d, k, &mut || unsafe {
                gm(n, d, k, x.as_ptr(), c.as_ptr(), out.as_mut_ptr(), gemm::Parallelism::Rayon(threads))
            });
        }
        "blocks" => {
            let rows: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1024);
            report(&format!("matrixmultiply blocks of {rows}"), n, d, k, &mut || {
                out.par_chunks_mut(rows * k).enumerate().for_each(|(b, blk)| {
                    let m = blk.len() / k;
                    unsafe { mm(m, d, k, x[b * rows * d..].as_ptr(), c.as_ptr(), blk.as_mut_ptr()) }
                });
            });
            report(&format!("gemm 0.19 blocks of {rows}"), n, d, k, &mut || {
                out.par_chunks_mut(rows * k).enumerate().for_each(|(b, blk)| {
                    let m = blk.len() / k;
                    unsafe { gm(m, d, k, x[b * rows * d..].as_ptr(), c.as_ptr(), blk.as_mut_ptr(), gemm::Parallelism::None) }
                });
            });
        }
        _ => eprintln!("mode: own | blocks [rows]"),
    }
}
