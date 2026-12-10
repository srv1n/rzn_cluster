//! Prints the plan and its notes for a given n, d, RAM and budget.
//! Run: `cargo run --release --example plan -- 5000000 768 16 600` (rows, dimensions, GB of RAM, seconds).
use rzn_cluster::{Budget, Hints, Machine, plan};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let arg = |i: usize, default: &str| a.get(i).cloned().unwrap_or_else(|| default.to_string());
    let (n, d): (usize, usize) = (arg(1, "5000000").parse()?, arg(2, "768").parse()?);
    let ram_gb: f64 = arg(3, "16").parse()?;
    let seconds: u32 = arg(4, "600").parse()?;

    // A stated machine, so the plan does not depend on the computer it runs on. `Machine::detect` measures one.
    let machine = Machine { ram_bytes: (ram_gb * 1e9) as u64, cores: 8, kernel_gflops: 100.0, input_in_ram: true };
    let hints = Hints { matryoshka_dims: vec![512, 256, 128], ..Default::default() };
    let p = plan(n, d, &machine, &Budget { seconds: Some(seconds) }, &hints);

    println!("n {n}, d {d}, {ram_gb} GB, {seconds} s budget");
    println!("reduction {:?}, knn {:?}, fit rows {}, hdbscan {:?}", p.reduction, p.knn, p.fit_rows, p.hdbscan);
    println!("peak {:.1} GB, estimated {:?} s", p.peak_bytes as f64 / 1e9, p.seconds);
    for note in &p.notes {
        println!("  {note}");
    }
    Ok(())
}
