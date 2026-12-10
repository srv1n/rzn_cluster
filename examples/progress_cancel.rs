//! A progress bar on standard error, and cancel on Ctrl-C through a flag.
//! Run: `cargo run --release --example progress_cancel`, press Ctrl-C to stop it early.
//!
//! The crate has no signal dependency. This example uses the platform's `signal` function directly; a real
//! program would use the `ctrlc` crate or its own runtime and set the same flag.
use rzn_cluster::{Control, Error, Metric, Progress, TopicMapParams, Vectors, topic_map};
use std::sync::atomic::{AtomicBool, Ordering};

static CANCEL: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn on_sigint(_: i32) {
    CANCEL.store(true, Ordering::Relaxed);
}

#[cfg(unix)]
#[allow(unsafe_code)]
fn install_handler() {
    unsafe extern "C" {
        fn signal(signum: i32, handler: extern "C" fn(i32)) -> usize;
    }
    // SAFETY: `on_sigint` only stores to an atomic, which is async-signal-safe; SIGINT is 2 on every Unix.
    unsafe {
        signal(2, on_sigint);
    }
}

#[cfg(not(unix))]
fn install_handler() {}

fn bar(p: Progress) {
    let share = if p.total == 0 { 1.0 } else { p.done as f64 / p.total as f64 };
    let filled = (share * 30.0) as usize;
    eprint!(
        "\r{:<12} [{}{}] {:>3.0}%",
        format!("{:?}", p.stage),
        "#".repeat(filled),
        ".".repeat(30 - filled),
        share * 100.0
    );
}

fn main() {
    install_handler();
    let (mut data, mut s) = (Vec::new(), 3u64);
    for i in 0..20_000 {
        for j in 0..32 {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            data.push(if j % 5 == i % 5 { 6.0 } else { 0.0 } + (s >> 40) as f32 / (1u64 << 24) as f32);
        }
    }
    let Ok(v) = Vectors::new(&data, 32, Metric::Euclidean) else { return };
    let progress: &(dyn Fn(Progress) + Sync) = &bar;
    let control = Control { seed: 1, cancel: Some(&CANCEL), progress: Some(progress) };
    match topic_map(&v, &TopicMapParams::default(), &control) {
        Ok(tm) => eprintln!("\ndone: {} clusters", tm.clustering.labels.n_clusters()),
        Err(Error::Cancelled) => eprintln!("\ncancelled"),
        Err(e) => eprintln!("\nerror: {e}"),
    }
}
