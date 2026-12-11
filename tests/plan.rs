//! Spec S13, planner (spec 2.14 and 6.2 "Planner"): a table of (inputs, expected plan) cases including every
//! rule boundary, exact; and machine detection (ruling R3) on macOS and Linux.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use rzn_cluster::{
    Budget, HdbscanPath, Hints, KnnMethod, Machine, Plan, PlanLimits, Reduction, calibrate, plan, total_ram,
};

const RESERVE: u64 = 2_000_000_000;
const CHUNK: u64 = 32_768;

/// Working memory per fitted row: `PlanLimits::bytes_per_row` (S14), or above `exact_below` fitted rows the
/// partitioned kNN step's (S19: `pool_bytes` per pool entry) when that is more.
fn bpr(fit: u64) -> u64 {
    let l = PlanLimits::default();
    if fit > l.exact_below as u64 { l.bytes_per_row.max(l.pool_bytes * l.pool as u64) } else { l.bytes_per_row }
}

/// Rule 2 written out independently: working copy + `bpr()` bytes per fitted row + scratch.
fn peak(n: usize, d: usize, dim: usize, fit: usize, cores: u64, in_ram: bool) -> u64 {
    let (n, d, dim, fit) = (n as u64, d as u64, dim as u64, fit as u64);
    let sampled = fit < n;
    let copy = if sampled {
        fit * dim * 4
    } else if dim < d || !in_ram {
        n * dim * 4
    } else {
        0
    };
    let mut scratch = cores * 4 * ((1024 + 4096) * dim + 1024 * 4096);
    if sampled {
        scratch += CHUNK * ((d + dim) * 4 + (15 + 8) * 8 + 64);
    }
    copy + bpr(fit) * fit + scratch
}

fn machine(ram: u64, cores: usize, in_ram: bool) -> Machine {
    Machine { ram_bytes: ram, cores, kernel_gflops: 0.0, input_in_ram: in_ram }
}

/// Hints for the truncation rules as S13 tabled them: int8 off and `min_dim` 256, so the Matryoshka ladder
/// is exercised on its own. Ruling R9's defaults (int8 first, `min_dim` 512) are tested in `tests/int8.rs`.
fn hints(dims: &[usize]) -> Hints {
    Hints { matryoshka_dims: dims.to_vec(), limits: trunc_limits(), ..Default::default() }
}

fn trunc_limits() -> PlanLimits {
    PlanLimits { int8: false, min_dim: 256, ..Default::default() }
}

fn rules(p: &Plan) -> Vec<u8> {
    p.notes.iter().map(|n| n.rule).collect()
}

struct Case {
    name: &'static str,
    n: usize,
    d: usize,
    m: Machine,
    b: Budget,
    h: Hints,
    reduction: Reduction,
    knn: Option<KnnMethod>,
    fit: usize,
    hdbscan: HdbscanPath,
    copy: bool,
    peak: u64,
    rules: Vec<u8>,
}

#[test]
fn planner_table() {
    let big = 64_000_000_000;
    let mm = [512, 256, 128];
    // Memory boundaries of 1M x 768 from a memory-mapped file on 8 cores.
    let full_1m = peak(1_000_000, 768, 768, 1_000_000, 8, false);
    let t512 = peak(1_000_000, 768, 512, 1_000_000, 8, false);
    let t256 = peak(1_000_000, 768, 256, 1_000_000, 8, false);
    // Sampled fit of 2M rows at 256 values, 1 core: the largest sample that fits.
    let s_scratch = peak(2_000_000, 768, 256, 0, 1, true);
    let per_fit = bpr(400_000) + 256 * 4;
    let s_ram = RESERVE + s_scratch + 400_000 * per_fit + 1000;
    let s_fit = ((s_ram - RESERVE - s_scratch) / per_fit) as usize;
    let cases = vec![
        Case {
            name: "rule 1 boundary: exact kNN at 30,000",
            n: 30_000,
            d: 768,
            m: machine(big, 8, true),
            b: Budget::default(),
            h: Hints::default(),
            reduction: Reduction::None,
            knn: Some(KnnMethod::Exact),
            fit: 30_000,
            hdbscan: HdbscanPath::Graph,
            copy: false,
            peak: peak(30_000, 768, 768, 30_000, 8, true),
            rules: vec![1, 2, 3, 7],
        },
        Case {
            name: "rule 1 boundary: partitioned kNN at 30,001",
            n: 30_001,
            d: 768,
            m: machine(big, 8, true),
            b: Budget::default(),
            h: Hints::default(),
            reduction: Reduction::None,
            knn: Some(KnnMethod::Partitioned),
            fit: 30_001,
            hdbscan: HdbscanPath::Graph,
            copy: false,
            peak: peak(30_001, 768, 768, 30_001, 8, true),
            rules: vec![1, 2, 3, 7],
        },
        Case {
            name: "rule 7 boundary: exact HDBSCAN at 5,000",
            n: 5_000,
            d: 768,
            m: machine(big, 8, true),
            b: Budget::default(),
            h: Hints::default(),
            reduction: Reduction::None,
            knn: Some(KnnMethod::Exact),
            fit: 5_000,
            hdbscan: HdbscanPath::Exact,
            copy: false,
            peak: peak(5_000, 768, 768, 5_000, 8, true),
            rules: vec![1, 2, 3, 7],
        },
        Case {
            name: "rule 7 boundary: graph HDBSCAN at 5,001",
            n: 5_001,
            d: 768,
            m: machine(big, 8, true),
            b: Budget::default(),
            h: Hints::default(),
            reduction: Reduction::None,
            knn: Some(KnnMethod::Exact),
            fit: 5_001,
            hdbscan: HdbscanPath::Graph,
            copy: false,
            peak: peak(5_001, 768, 768, 5_001, 8, true),
            rules: vec![1, 2, 3, 7],
        },
        Case {
            name: "rule 1: neighbours supplied, never reduced or sampled",
            n: 2_000_000,
            d: 768,
            m: machine(4_000_000_000, 8, true),
            b: Budget::default(),
            h: Hints { matryoshka_dims: mm.to_vec(), has_neighbors: true, ..Default::default() },
            reduction: Reduction::None,
            knn: None,
            fit: 2_000_000,
            hdbscan: HdbscanPath::Graph,
            copy: false,
            // No kNN step, so S14's bytes per row, not the pool's.
            peak: peak(2_000_000, 768, 768, 2_000_000, 8, true)
                - (bpr(2_000_000) - PlanLimits::default().bytes_per_row) * 2_000_000,
            rules: vec![1, 2, 3, 7],
        },
        Case {
            name: "rule 2: an input not in RAM is copied",
            n: 100_000,
            d: 768,
            m: machine(big, 8, false),
            b: Budget::default(),
            h: hints(&mm),
            reduction: Reduction::None,
            knn: Some(KnnMethod::Partitioned),
            fit: 100_000,
            hdbscan: HdbscanPath::Graph,
            copy: true,
            peak: peak(100_000, 768, 768, 100_000, 8, false),
            rules: vec![1, 2, 3, 7],
        },
        Case {
            name: "rule 3 boundary: full dimension fits exactly",
            n: 1_000_000,
            d: 768,
            m: machine(RESERVE + full_1m, 8, false),
            b: Budget::default(),
            h: hints(&mm),
            reduction: Reduction::None,
            knn: Some(KnnMethod::Partitioned),
            fit: 1_000_000,
            hdbscan: HdbscanPath::Graph,
            copy: true,
            peak: full_1m,
            rules: vec![1, 2, 3, 7],
        },
        Case {
            name: "rule 4 boundary: one byte short, the largest Matryoshka size",
            n: 1_000_000,
            d: 768,
            m: machine(RESERVE + full_1m - 1, 8, false),
            b: Budget::default(),
            h: hints(&mm),
            reduction: Reduction::Truncate(512),
            knn: Some(KnnMethod::Partitioned),
            fit: 1_000_000,
            hdbscan: HdbscanPath::Graph,
            copy: true,
            peak: t512,
            rules: vec![1, 2, 4, 7],
        },
        Case {
            name: "rule 4 boundary: 512 one byte short, 256 fits",
            n: 1_000_000,
            d: 768,
            m: machine(RESERVE + t512 - 1, 8, false),
            b: Budget::default(),
            h: hints(&[128, 512, 256, 256]),
            reduction: Reduction::Truncate(256),
            knn: Some(KnnMethod::Partitioned),
            fit: 1_000_000,
            hdbscan: HdbscanPath::Graph,
            copy: true,
            peak: t256,
            rules: vec![1, 2, 4, 7],
        },
        Case {
            name: "rule 4 and 6: nothing fits at min_dim 256, not above fit_cap: every row at the smallest size (R4)",
            n: 1_000_000,
            d: 768,
            m: machine(RESERVE + t256 - 1, 8, false),
            b: Budget::default(),
            h: hints(&mm),
            reduction: Reduction::Truncate(256),
            knn: Some(KnnMethod::Partitioned),
            fit: 1_000_000,
            hdbscan: HdbscanPath::Graph,
            copy: true,
            peak: t256,
            rules: vec![1, 2, 4, 6, 7],
        },
        Case {
            name: "rule 4: min_dim lowered to 128 lets 128 in",
            n: 1_000_000,
            d: 768,
            m: machine(RESERVE + t256 - 1, 8, false),
            b: Budget::default(),
            h: Hints {
                matryoshka_dims: mm.to_vec(),
                limits: PlanLimits { min_dim: 128, ..trunc_limits() },
                ..Default::default()
            },
            reduction: Reduction::Truncate(128),
            knn: Some(KnnMethod::Partitioned),
            fit: 1_000_000,
            hdbscan: HdbscanPath::Graph,
            copy: true,
            peak: peak(1_000_000, 768, 128, 1_000_000, 8, false),
            rules: vec![1, 2, 4, 7],
        },
        Case {
            name: "rule 4: int8 off and no Matryoshka sizes, cannot reduce (R2: no PCA)",
            n: 1_000_000,
            d: 768,
            m: machine(RESERVE + full_1m - 1, 8, false),
            b: Budget::default(),
            h: hints(&[]),
            reduction: Reduction::None,
            knn: Some(KnnMethod::Partitioned),
            fit: 1_000_000,
            hdbscan: HdbscanPath::Graph,
            copy: true,
            peak: full_1m,
            rules: vec![1, 2, 4, 6, 7],
        },
        Case {
            name: "rule 6 boundary: n = fit_cap, every row",
            n: 1_000_000,
            d: 768,
            m: machine(big, 8, true),
            b: Budget::default(),
            h: hints(&mm),
            reduction: Reduction::None,
            knn: Some(KnnMethod::Partitioned),
            fit: 1_000_000,
            hdbscan: HdbscanPath::Graph,
            copy: false,
            peak: peak(1_000_000, 768, 768, 1_000_000, 8, true),
            rules: vec![1, 2, 3, 7],
        },
        Case {
            name: "rule 6 boundary: n = fit_cap + 1, fit on fit_cap rows at full dimension",
            n: 1_000_001,
            d: 768,
            m: machine(big, 8, true),
            b: Budget::default(),
            h: hints(&mm),
            reduction: Reduction::None,
            knn: Some(KnnMethod::Partitioned),
            fit: 1_000_000,
            hdbscan: HdbscanPath::Graph,
            copy: false,
            peak: peak(1_000_001, 768, 768, 1_000_000, 8, true),
            rules: vec![1, 2, 3, 6, 7],
        },
        Case {
            name: "rule 6: the largest sample that fits at the smallest size",
            n: 2_000_000,
            d: 768,
            m: machine(s_ram, 1, true),
            b: Budget::default(),
            h: hints(&[256]),
            reduction: Reduction::Truncate(256),
            knn: Some(KnnMethod::Partitioned),
            fit: s_fit,
            hdbscan: HdbscanPath::Graph,
            copy: false,
            peak: peak(2_000_000, 768, 256, s_fit, 1, true),
            rules: vec![1, 2, 4, 6, 7],
        },
        Case {
            name: "rule 7 threshold moved",
            n: 20_000,
            d: 64,
            m: machine(big, 4, true),
            b: Budget::default(),
            h: Hints { limits: PlanLimits { hdbscan_exact_below: 20_000, ..Default::default() }, ..Default::default() },
            reduction: Reduction::None,
            knn: Some(KnnMethod::Exact),
            fit: 20_000,
            hdbscan: HdbscanPath::Exact,
            copy: false,
            peak: peak(20_000, 64, 64, 20_000, 4, true),
            rules: vec![1, 2, 3, 7],
        },
        Case {
            name: "rule 8: a budget without a kernel rate is ignored",
            n: 1_000,
            d: 32,
            m: machine(big, 4, true),
            b: Budget { seconds: Some(1) },
            h: Hints::default(),
            reduction: Reduction::None,
            knn: Some(KnnMethod::Exact),
            fit: 1_000,
            hdbscan: HdbscanPath::Exact,
            copy: false,
            peak: peak(1_000, 32, 32, 1_000, 4, true),
            rules: vec![1, 2, 3, 7, 8],
        },
        Case {
            name: "empty input",
            n: 0,
            d: 8,
            m: machine(big, 4, true),
            b: Budget::default(),
            h: Hints::default(),
            reduction: Reduction::None,
            knn: Some(KnnMethod::Exact),
            fit: 0,
            hdbscan: HdbscanPath::Exact,
            copy: false,
            peak: peak(0, 8, 8, 0, 4, true),
            rules: vec![1, 2, 3, 7],
        },
    ];
    for c in &cases {
        let p = plan(c.n, c.d, &c.m, &c.b, &c.h);
        let got = (p.reduction, p.knn, p.fit_rows, p.hdbscan, p.working_copy, p.peak_bytes, rules(&p));
        let want = (c.reduction, c.knn, c.fit, c.hdbscan, c.copy, c.peak, c.rules.clone());
        assert_eq!(got, want, "{}: notes {:#?}", c.name, p.notes);
        assert_eq!(p.probes, 2, "{}", c.name);
        assert_eq!(p.seconds, None, "{}", c.name);
        // Rule 2's note carries the two numbers it compared.
        let r2 = p.notes.iter().find(|n| n.rule == 2).unwrap();
        assert_eq!((r2.value, r2.limit), (c.peak as f64, c.m.ram_bytes.saturating_sub(RESERVE) as f64), "{}", c.name);
        // A pure function: the same inputs give the same plan, notes included.
        assert_eq!(p, plan(c.n, c.d, &c.m, &c.b, &c.h), "{}", c.name);
        println!("{}: {:?}", c.name, p.notes.iter().map(|n| n.to_string()).collect::<Vec<_>>());
    }
    // The truncation note compares the full dimension's need with what is available.
    let p = plan(1_000_000, 768, &machine(RESERVE + full_1m - 1, 8, false), &Budget::default(), &hints(&mm));
    let r4 = p.notes.iter().find(|n| n.rule == 4).unwrap();
    assert_eq!((r4.value, r4.limit), (full_1m as f64, (full_1m - 1) as f64));
    assert!(r4.text.contains("truncated to 512, min_dim 256"), "{}", r4.text);
    assert!(!r4.text.contains("provisional"), "min_dim is set by E1 (ruling R9): {}", r4.text);
    // The per-row figure is measured: at 1M a pool large enough sets it (S19), and rule 2's note says so;
    // below `exact_below`, and with `Draft`'s pool of 16 on short rows (336 bytes), it is S14's 600.
    let r2 = &p.notes.iter().find(|n| n.rule == 2).unwrap().text;
    assert!(r2.contains("measured in S14"), "{r2}");
    let pooled = Hints { limits: PlanLimits { pool: 32, ..trunc_limits() }, ..hints(&mm) };
    let p32 = plan(1_000_000, 768, &machine(RESERVE + full_1m - 1, 8, false), &Budget::default(), &pooled);
    let r2 = &p32.notes.iter().find(|n| n.rule == 2).unwrap().text;
    assert!(
        r2.contains("the kNN step's")
            && r2.contains("pool of")
            && r2.contains("measured in S19")
            && !r2.contains("provisional"),
        "{r2}"
    );
    let small = plan(20_000, 768, &machine(big, 8, true), &Budget::default(), &hints(&mm));
    let r2 = &small.notes.iter().find(|n| n.rule == 2).unwrap().text;
    assert!(r2.contains("measured in S14"), "{r2}");
    // A larger pool pays its memory.
    let wide = Hints { limits: PlanLimits { pool: 2 * PlanLimits::default().pool, ..trunc_limits() }, ..hints(&mm) };
    let p2 = plan(1_000_000, 768, &machine(big, 8, true), &Budget::default(), &wide);
    let p1 = plan(1_000_000, 768, &machine(big, 8, true), &Budget::default(), &hints(&mm));
    assert!(p2.peak_bytes > p1.peak_bytes, "{} {}", p2.peak_bytes, p1.peak_bytes);
    let h = Hints { limits: PlanLimits { bytes_per_row: 800, ..trunc_limits() }, ..hints(&mm) };
    let p = plan(1_000_000, 768, &machine(big, 8, true), &Budget::default(), &h);
    assert!(!p.notes.iter().find(|n| n.rule == 2).unwrap().text.contains("S14"));
}

/// Rule 8: with a kernel rate the plan estimates seconds, and a budget moves the plan only between the
/// estimate at full dimension and the one at the smaller size.
#[test]
fn planner_budget() {
    let n = 1_000_000;
    // A memory-mapped input: truncation then also shrinks the working copy. (With the input in RAM the
    // full dimension needs no copy, so only time can make truncation worth it.)
    let mut m = machine(64_000_000_000, 8, false);
    m.kernel_gflops = 300.0;
    let h = hints(&[256]);
    let full = plan(n, 768, &m, &Budget::default(), &h);
    let s_full = full.seconds.unwrap() as f64;
    assert_eq!(full.reduction, Reduction::None);
    assert!(full.notes.iter().any(|x| x.rule == 8 && x.text.contains("time constants measured in S14")));
    // The estimate at 256 values: the same machine with only room for 256.
    let tight = Machine { ram_bytes: RESERVE + peak(n, 768, 256, n, 8, false), ..m };
    let small = plan(n, 768, &tight, &Budget::default(), &h);
    assert_eq!(small.reduction, Reduction::Truncate(256));
    let s_256 = small.seconds.unwrap() as f64;
    assert!(s_256 < s_full, "{s_256} {s_full}");
    println!("estimates at 1M x 768, 300 GFLOP/s, 8 cores: full {s_full:.1} s, 256 values {s_256:.1} s");
    // Budget at the full estimate (rounded up): no reduction. Below it but above 256's: truncation.
    let p = plan(n, 768, &m, &Budget { seconds: Some(s_full.ceil() as u32) }, &h);
    assert_eq!(p.reduction, Reduction::None);
    let b = s_full.floor() as u32;
    assert!(f64::from(b) >= s_256 && f64::from(b) < s_full);
    let p = plan(n, 768, &m, &Budget { seconds: Some(b) }, &h);
    assert_eq!(p.reduction, Reduction::Truncate(256));
    let r4 = p.notes.iter().find(|x| x.rule == 4).unwrap();
    assert_eq!((r4.value as f32, r4.limit), (s_full as f32, f64::from(b)));
    // Below every estimate and not above fit_cap: the smallest size, every row (R4).
    let p = plan(n, 768, &m, &Budget { seconds: Some(1) }, &h);
    assert_eq!((p.reduction, p.fit_rows), (Reduction::Truncate(256), n));
    assert!(p.notes.iter().any(|x| x.rule == 6));
}

#[test]
fn machine_detection() {
    let cores = std::thread::available_parallelism().unwrap().get();
    let ram = total_ram();
    if cfg!(any(target_os = "macos", target_os = "linux")) {
        let ram = ram.expect("RAM is measured on macOS and Linux");
        assert!(ram > 512 << 20, "{ram}");
        let m = Machine::detect(None).unwrap();
        assert_eq!((m.ram_bytes, m.cores, m.kernel_gflops, m.input_in_ram), (ram, cores, 0.0, true));
        // A lower cap wins; a higher one does not.
        assert_eq!(Machine::detect(Some(1 << 30)).unwrap().ram_bytes, (1u64 << 30).min(ram));
        assert_eq!(Machine::detect(Some(u64::MAX)).unwrap().ram_bytes, ram);
        println!("detected: {:.1} GB, {cores} cores", ram as f64 / 1e9);
    }
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("/usr/sbin/sysctl").args(["-n", "hw.memsize"]).output().unwrap();
        let want: u64 = String::from_utf8(out.stdout).unwrap().trim().parse().unwrap();
        assert_eq!(ram, Some(want));
    }
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/meminfo").unwrap();
        let kib: u64 = text
            .lines()
            .find_map(|l| l.strip_prefix("MemTotal:"))
            .unwrap()
            .split_whitespace()
            .next()
            .unwrap()
            .parse()
            .unwrap();
        assert!(ram.unwrap() <= kib * 1024);
    }
    if ram.is_none() {
        assert!(Machine::detect(None).is_err());
        assert_eq!(Machine::detect(Some(7)).unwrap().ram_bytes, 7);
    }
}

#[test]
fn calibrate_measures_the_kernel() {
    let t = std::time::Instant::now();
    let g = calibrate();
    let secs = t.elapsed().as_secs_f64();
    println!("calibrate: {g:.0} GFLOP/s in {secs:.2} s");
    assert!(g > 1.0 && g.is_finite(), "{g}");
}
