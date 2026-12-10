//! Memory of the reduction pass over a memory-mapped file (story S4, acceptance A2).
//!
//! `cargo bench --bench reduce_mmap -- write <path> <n> <d>` writes `n` rows of `d` random `f32` (raw, no header).
//! `cargo bench --bench reduce_mmap -- run <path> <n> <d> <m> [trim]` maps the file read-only, wraps it as
//! `Vectors`, truncates to `m`, and prints the heap peak (counting allocator) and the process peak RSS.
//! With `trim`, a helper thread calls `madvise(MADV_DONTNEED)` on the mapping every 1 ms (and maps the file over itself) so clean file pages
//! the sequential pass has already read leave the resident set. The crate has no `unsafe` outside
//! `linalg.rs`, so the `mmap` calls live here.
#![allow(unsafe_code, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use rzn_cluster::{Control, Metric, Reduction, Vectors, reduce};
use std::alloc::{GlobalAlloc, Layout, System};
use std::io::Write;
use std::os::fd::AsRawFd;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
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

unsafe extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    fn munmap(addr: *mut u8, len: usize) -> i32;
    fn madvise(addr: *mut u8, len: usize, advice: i32) -> i32;
    fn getrusage(who: i32, out: *mut [i64; 18]) -> i32;
}
const PROT_READ: i32 = 1;
const MAP_PRIVATE: i32 = 2;
const MAP_FIXED: i32 = 0x10;
const MADV_DONTNEED: i32 = 4;

/// Peak resident set of this process in bytes (`ru_maxrss` is bytes on macOS, kilobytes on Linux).
fn max_rss() -> usize {
    let mut r = [0i64; 18];
    unsafe { getrusage(0, &mut r) };
    let v = r[4] as usize; // after two 16-byte timevals
    if cfg!(target_os = "macos") { v } else { v * 1024 }
}

fn gb(b: usize) -> f64 {
    b as f64 / 1e9
}

fn write(path: &str, n: usize, d: usize) {
    let mut f = std::io::BufWriter::with_capacity(1 << 24, std::fs::File::create(path).unwrap());
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut buf = Vec::with_capacity(d * 4);
    for _ in 0..n {
        buf.clear();
        for _ in 0..d {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let x = ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5;
            buf.extend_from_slice(&x.to_le_bytes());
        }
        f.write_all(&buf).unwrap();
    }
    f.flush().unwrap();
}

fn run(path: &str, n: usize, d: usize, m: usize, trim: bool) {
    let file = std::fs::File::open(path).unwrap();
    let len = n * d * 4;
    assert_eq!(file.metadata().unwrap().len() as usize, len);
    let ptr = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
    assert!(ptr as isize != -1, "mmap failed");
    let base = ptr as usize;
    let stop = AtomicBool::new(false);
    std::thread::scope(|sc| {
        if trim {
            sc.spawn(|| {
                while !stop.load(Relaxed) {
                    // macOS ignores MADV_DONTNEED on file pages, so map the file over itself: the mapping
                    // is replaced in one step and the resident pages go (readers fault them back in).
                    unsafe {
                        madvise(base as *mut u8, len, MADV_DONTNEED);
                        mmap(base as *mut u8, len, PROT_READ, MAP_PRIVATE | MAP_FIXED, file.as_raw_fd(), 0);
                    }
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            });
        }
        // The mapping is page-aligned, so it is aligned for f32, and it lives until `munmap` below.
        let data: &[f32] = unsafe { std::slice::from_raw_parts(ptr as *const f32, n * d) };
        let t = Instant::now();
        let v = Vectors::new(data, d, Metric::Cosine).unwrap();
        println!(
            "guards: {:.1} s; after guards: heap peak {:.3} GB, max RSS {:.3} GB",
            t.elapsed().as_secs_f64(),
            gb(PEAK.load(Relaxed)),
            gb(max_rss())
        );
        let heap_before = NOW.load(Relaxed);
        PEAK.store(heap_before, Relaxed);
        let t = Instant::now();
        let r = reduce(&v, &Reduction::Truncate(m), &Control::default()).unwrap();
        let secs = t.elapsed().as_secs_f64();
        let copy = n * m * 4;
        let heap_peak = PEAK.load(Relaxed);
        println!("reduce: {secs:.2} s ({:.2} GB/s of input read)", gb(len) / secs);
        println!("working copy {:.3} GB; heap in use before reduce (guards) {:.3} GB", gb(copy), gb(heap_before));
        println!(
            "heap peak during reduce {:.3} GB = guards + copy + {:.3} GB scratch",
            gb(heap_peak),
            gb(heap_peak - heap_before - copy)
        );
        println!("process max RSS (whole run) {:.3} GB; input file {:.3} GB; trim {trim}", gb(max_rss()), gb(len));
        // Spot check against a direct computation.
        for &i in &[0, n / 2, n - 1] {
            let row = &data[i * d..i * d + m];
            let norm = row.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt();
            for (a, b) in r.as_slice()[i * m..(i + 1) * m].iter().zip(row) {
                assert!((*a as f64 - *b as f64 / norm).abs() < 1e-6);
            }
        }
        println!("spot check of 3 rows ok");
        stop.store(true, Relaxed);
    });
    unsafe { munmap(ptr, len) };
}

fn main() {
    let a: Vec<String> = std::env::args().skip_while(|x| x != "--").skip(1).collect();
    let a: Vec<String> = if a.is_empty() { std::env::args().skip(1).filter(|x| x != "--bench").collect() } else { a };
    let num = |i: usize| a[i].parse::<usize>().unwrap();
    match a.first().map(String::as_str) {
        Some("write") => write(&a[1], num(2), num(3)),
        Some("run") => run(&a[1], num(2), num(3), num(4), a.get(5).is_some_and(|x| x == "trim")),
        _ => println!("usage: write <path> <n> <d> | run <path> <n> <d> <m> [trim]"),
    }
}
