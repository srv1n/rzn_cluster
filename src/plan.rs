//! The planner (spec 2.14 with rulings R2, R3, R4 and R9) and the machine it plans for.
//!
//! [`plan`] is a pure function from (rows, dimension, [`Machine`], [`Budget`], [`Hints`]) to a [`Plan`]
//! with the reason for every choice. It reads no clock and probes nothing, so the same inputs give the
//! same plan. Only [`Machine::detect`] (total RAM and cores, ruling R3) and [`calibrate`] (the kernel's
//! rate) touch the machine.
//!
//! Rules, in order (spec 2.14; R2 removed PCA, so its rule 5 is gone; R4 puts sampling last and only
//! above `fit_cap`; R9 fixes the fallback order as full, int8, Matryoshka 512, sampling):
//!
//! 1. Neighbours supplied: no kNN step. Else fitted rows at most `exact_below`: exact. Else partitioned.
//! 2. Peak memory = working copy + `bytes_per_row` per fitted row + scratch; at most the RAM less a reserve.
//! 3. No reduction if rule 2 and the time budget both hold at full dimension.
//! 4. Otherwise the first reduction, in the order of ruling R9, that satisfies them: the int8 working copy
//!    at full dimension (when [`PlanLimits::int8`] is on), then the largest Matryoshka size of
//!    [`Hints::matryoshka_dims`] not below `min_dim`.
//! 6. Rows above `fit_cap`: fit on `fit_cap` rows (fewer if no candidate fits) and place the rest. At or
//!    below `fit_cap` every row is used, whatever rule 2 says (R4). When nothing fits, the plan takes the
//!    candidate that allows the largest sample (above `fit_cap`) or, at or below it, the fastest one
//!    within memory, else the one with the smallest peak.
//! 7. HDBSCAN: exact up to `hdbscan_exact_below` fitted rows, the graph path above.
//! 8. Estimated seconds from operation counts, the kernel rate and per-step constants.
//!
//! Thresholds without a measured value (`bytes_per_row`, `reserve_bytes`, `fit_cap` and the time
//! constants) have provisional defaults in [`PlanLimits`]; the note of
//! every rule that uses one at its default says so. Stories S14 and S15 replace them.

use crate::error::{Result, invalid};
use crate::hdbscan::HdbscanPath;
use crate::knn::KnnMethod;
use crate::linalg::dots;
use crate::reduce::Reduction;
use rayon::prelude::*;
use std::fmt;

/// Rows per chunk when a sampled fit places the other rows (also the chunk used to copy the sample).
pub(crate) const PLACE_CHUNK: usize = 32_768;

/// The machine a plan is made for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Machine {
    /// Memory the run may use, in bytes: total RAM, or the caller's lower cap.
    pub ram_bytes: u64,
    /// Cores (logical CPUs available to this process).
    pub cores: usize,
    /// Rate of the matrix-multiply kernel over all cores, in GFLOP/s ([`calibrate`]); 0 when not measured.
    pub kernel_gflops: f32,
    /// True when the input slice is resident in RAM; false for a memory-mapped file that should be read
    /// once, in order (the plan then makes a working copy).
    pub input_in_ram: bool,
}

impl Machine {
    /// Measures this machine (ruling R3): total RAM ([`total_ram`]) and cores
    /// (`std::thread::available_parallelism`). `ram_cap` limits the RAM a run may use; the lower of the
    /// two wins. The kernel rate is left at 0 (not measured); set it from [`calibrate`] when a time
    /// budget matters. `input_in_ram` is `true`.
    ///
    /// Fails with [`crate::Error::InvalidParam`] when the platform's RAM cannot be measured and no cap is
    /// given.
    ///
    /// ```
    /// let m = rzn_cluster::Machine::detect(Some(8 << 30)).unwrap();
    /// assert!(m.ram_bytes <= 8 << 30);
    /// assert!(m.cores >= 1);
    /// ```
    pub fn detect(ram_cap: Option<u64>) -> Result<Machine> {
        let ram_bytes = match (total_ram(), ram_cap) {
            (Some(t), Some(cap)) => t.min(cap),
            (Some(t), None) => t,
            (None, Some(cap)) => cap,
            (None, None) => return invalid("ram_cap", "the RAM of this platform cannot be measured; pass a cap"),
        };
        let cores = std::thread::available_parallelism().map_or(1, |c| c.get());
        Ok(Machine { ram_bytes, cores, kernel_gflops: 0.0, input_in_ram: true })
    }
}

/// Total RAM of this machine in bytes, or `None` where it cannot be read.
///
/// - Linux: `MemTotal` of `/proc/meminfo`, lowered to the process's cgroup memory limit (v2 `memory.max`
///   or v1 `memory.limit_in_bytes`) when that is smaller, as in a container.
/// - macOS: `sysctl -n hw.memsize`.
/// - Windows: `TotalPhysicalMemory` of `Win32_ComputerSystem`, read through PowerShell.
/// - Other platforms: `None`.
///
/// No `unsafe` and no dependency: a file read on Linux, a child process elsewhere.
///
/// ```
/// match rzn_cluster::total_ram() {
///     Some(bytes) => assert!(bytes > 0),
///     None => {} // an unsupported platform: pass `ram_cap` to `Machine::detect`
/// }
/// ```
pub fn total_ram() -> Option<u64> {
    os_ram().filter(|&b| b > 0)
}

#[cfg(target_os = "linux")]
fn os_ram() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kib: u64 = text.lines().find_map(|l| l.strip_prefix("MemTotal:"))?.split_whitespace().next()?.parse().ok()?;
    let total = kib.checked_mul(1024)?;
    Some(match cgroup_limit() {
        Some(limit) if limit < total => limit,
        _ => total,
    })
}

/// The memory limit of this process's cgroup, if any.
#[cfg(target_os = "linux")]
fn cgroup_limit() -> Option<u64> {
    let read = |path: &str| std::fs::read_to_string(path).ok().and_then(|s| s.trim().parse::<u64>().ok());
    // cgroup v2: the line "0::<path>" of /proc/self/cgroup names this process's group.
    if let Ok(groups) = std::fs::read_to_string("/proc/self/cgroup") {
        for line in groups.lines() {
            if let Some(path) = line.strip_prefix("0::") {
                let path = path.trim_end_matches('/');
                if let Some(v) = read(&format!("/sys/fs/cgroup{path}/memory.max")) {
                    return Some(v);
                }
            }
        }
    }
    read("/sys/fs/cgroup/memory.max").or_else(|| read("/sys/fs/cgroup/memory/memory.limit_in_bytes"))
}

#[cfg(target_os = "macos")]
fn os_ram() -> Option<u64> {
    let out = std::process::Command::new("/usr/sbin/sysctl").args(["-n", "hw.memsize"]).output().ok()?;
    if !out.status.success() {
        return None;
    }
    std::str::from_utf8(&out.stdout).ok()?.trim().parse().ok()
}

#[cfg(target_os = "windows")]
fn os_ram() -> Option<u64> {
    let query = "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory";
    let out = std::process::Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", query])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    std::str::from_utf8(&out.stdout).ok()?.trim().parse().ok()
}

#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
fn os_ram() -> Option<u64> {
    None
}

/// Times the matrix-multiply kernel as the crate runs it (single-threaded calls on 1,024-row blocks of
/// 768 values, in parallel on the current Rayon pool) for about a fifth of a second and returns the rate
/// in GFLOP/s. The best of three timed rounds after one warm-up. 0 if the kernel failed.
///
/// ```
/// let gflops = rzn_cluster::calibrate();
/// assert!(gflops >= 0.0);
/// let machine = rzn_cluster::Machine { kernel_gflops: gflops, ..rzn_cluster::Machine::detect(Some(8 << 30)).unwrap() };
/// assert!(machine.cores >= 1);
/// ```
pub fn calibrate() -> f32 {
    const ROWS: usize = 1024;
    const D: usize = 768;
    let a: Vec<f32> = (0..ROWS * D).map(|i| ((i * 7919) % 1009) as f32 * 1e-3 - 0.5).collect();
    let b: Vec<f32> = (0..ROWS * D).map(|i| ((i * 104_729) % 997) as f32 * 1e-3 - 0.5).collect();
    let calls = (2 * rayon::current_num_threads()).max(2);
    let round = || -> Option<f64> {
        let t = std::time::Instant::now();
        let ok = (0..calls).into_par_iter().all(|_| {
            let mut out = vec![0f32; ROWS * ROWS];
            dots(&a, &b, D, &mut out).is_ok()
        });
        ok.then(|| t.elapsed().as_secs_f64())
    };
    if round().is_none() {
        return 0.0;
    }
    let best = (0..3).filter_map(|_| round()).fold(f64::INFINITY, f64::min);
    let flops = calls as f64 * 2.0 * (ROWS * ROWS * D) as f64;
    if best.is_finite() && best > 0.0 { (flops / best / 1e9) as f32 } else { 0.0 }
}

/// A time budget for the whole build.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Budget {
    /// Seconds the build may take; `None` means time plays no part in the plan.
    pub seconds: Option<u32>,
}

/// What the caller knows about the input, and the planner's thresholds.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Hints {
    /// Dimensions the embedding model supports by Matryoshka truncation, for example `[512, 256, 128]`.
    /// Empty means the rows cannot be reduced (ruling R2: no PCA).
    pub matryoshka_dims: Vec<usize>,
    /// The caller supplies its own neighbours, so there is no kNN step, no reduction and no sampling.
    pub has_neighbors: bool,
    /// Thresholds and constants of the rules.
    pub limits: PlanLimits,
}

/// Thresholds and constants of the planner. Defaults marked provisional have no measured value yet.
#[derive(Debug, Clone, PartialEq)]
pub struct PlanLimits {
    /// Neighbours per row (for operation counts).
    pub k: usize,
    /// Rule 1: largest fit searched exactly (S3: 30,000).
    pub exact_below: usize,
    /// Rule 1: probes of the partitioned search (S3: 8).
    pub probes: usize,
    /// Rule 2: working memory per fitted row. Provisional: 700 (spec 5.3, computed), until S14 measures it.
    pub bytes_per_row: u64,
    /// Rule 2: RAM kept free for everything else. Provisional: 2 GB.
    pub reserve_bytes: u64,
    /// Rule 4: smallest Matryoshka size allowed: 512 (eval E1 on EmbeddingGemma 2, ruling R9: 512 at the
    /// edge of the seed floor, 256 and 128 outside it).
    pub min_dim: usize,
    /// Rule 4: allow the int8 working copy, tried before truncation (ruling R9: inside the seed floor in
    /// E1). On by default.
    pub int8: bool,
    /// Rule 6: most rows fitted; above it the rest are placed. Provisional: 1,000,000, until eval E3.
    pub fit_cap: usize,
    /// Rule 7: largest fit clustered by exact HDBSCAN: 30,000 (S6 and S7, `HdbscanParams::exact_below`).
    pub hdbscan_exact_below: usize,
    /// Rule 8: core-seconds per node and epoch of a layout. Provisional: 1e-6, until S14.
    pub epoch_core_seconds: f64,
    /// Rule 8: core-seconds per pair of exact HDBSCAN (core distances and Prim). Provisional: 4e-9 (S6,
    /// loaded machine), until S14.
    pub pair_core_seconds: f64,
    /// Rule 8: core-seconds per row of graph HDBSCAN. Provisional: 1e-5 (S7: 1.2 s for 160,837 rows under
    /// load), until S14.
    pub graph_row_core_seconds: f64,
    /// Rule 8: bytes per second of one pass over the input (S4 measured 3.8 to 7.1 GB/s). Provisional: 5e9.
    pub copy_bytes_per_second: f64,
}

impl Default for PlanLimits {
    fn default() -> Self {
        PlanLimits {
            k: 15,
            exact_below: 30_000,
            probes: 8,
            bytes_per_row: 700,
            reserve_bytes: 2_000_000_000,
            min_dim: 512,
            int8: true,
            fit_cap: 1_000_000,
            hdbscan_exact_below: 30_000,
            epoch_core_seconds: 1e-6,
            pair_core_seconds: 4e-9,
            graph_row_core_seconds: 1e-5,
            copy_bytes_per_second: 5e9,
        }
    }
}

/// Why the plan made one choice: the rule, the two numbers it compared, and a sentence.
#[derive(Debug, Clone, PartialEq)]
pub struct PlanNote {
    /// Rule number of spec 2.14.
    pub rule: u8,
    /// The measured or estimated side of the comparison (bytes, seconds or rows).
    pub value: f64,
    /// The limit it was compared with.
    pub limit: f64,
    /// The decision in words.
    pub text: String,
}

impl fmt::Display for PlanNote {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "rule {}: {}", self.rule, self.text)
    }
}

/// How a build runs: what [`plan`] decides and [`crate::topic_map`] follows.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    /// Reduction of the rows before everything else.
    pub reduction: Reduction,
    /// The kNN method, `None` when the caller supplies neighbours.
    pub knn: Option<KnnMethod>,
    /// Probes of a partitioned kNN search.
    pub probes: usize,
    /// Rows fitted; when below the rows of the input, the others are placed on the fitted map.
    pub fit_rows: usize,
    /// HDBSCAN path: [`HdbscanPath::Exact`] or [`HdbscanPath::Graph`] (rule 7).
    pub hdbscan: HdbscanPath,
    /// True when all rows are copied into a working copy (a reduction, or an input that is not in RAM).
    pub working_copy: bool,
    /// Estimated peak memory, bytes (rule 2).
    pub peak_bytes: u64,
    /// Estimated seconds (rule 8); `None` when the kernel rate is unknown.
    pub seconds: Option<f32>,
    /// One note per rule that fired, in rule order.
    pub notes: Vec<PlanNote>,
}

const GB: f64 = 1e9;

fn gb(b: u64) -> String {
    if (b as f64) < GB { format!("{:.1} MB", b as f64 / 1e6) } else { format!("{:.1} GB", b as f64 / GB) }
}

/// One way to hold the fitted rows: a working dimension, in `f32` or as int8 codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Cand {
    dim: usize,
    int8: bool,
}

impl Cand {
    /// Bytes per stored value.
    fn width(self) -> u64 {
        if self.int8 { 1 } else { 4 }
    }
}

/// The fixed inputs of the cost formulas.
struct Ctx<'a> {
    n: usize,
    d: usize,
    m: &'a Machine,
    l: &'a PlanLimits,
    neighbors: bool,
}

impl Ctx<'_> {
    fn sampling(&self, fit: usize) -> bool {
        fit < self.n
    }

    /// True when every row is copied: a reduction, or an input that is not in RAM.
    fn copies(&self, c: Cand) -> bool {
        c.dim < self.d || c.int8 || !self.m.input_in_ram
    }

    /// Working copy (all rows, or the sample) plus per-row working memory plus scratch. Saturates.
    fn peak(&self, c: Cand, fit: usize) -> u64 {
        let u = |x: usize| x as u64;
        let mul = |a: u64, b: u64| a.saturating_mul(b);
        let (n, d, dim, fit_u) = (u(self.n), u(self.d), u(c.dim), u(fit));
        let copy = if self.sampling(fit) {
            mul(mul(fit_u, dim), c.width())
        } else if self.copies(c) {
            mul(mul(n, dim), c.width())
        } else {
            0
        };
        // Per thread, in f32 (an int8 copy is de-quantised into it): a gathered block of 1,024 rows, a
        // gathered cell of up to 4,096 rows, one output block.
        let per_thread = mul(4, mul(1024 + 4096, dim).saturating_add(1024 * 4096));
        let mut scratch = mul(u(self.m.cores.max(1)), per_thread);
        if self.sampling(fit) {
            // One chunk of placed rows: raw rows, their reduction, and per-row neighbour lists.
            let row = mul(d, 4)
                .saturating_add(mul(dim, c.width()))
                .saturating_add(mul(u(self.l.k).saturating_add(8), 8))
                .saturating_add(64);
            scratch = scratch.saturating_add(mul(PLACE_CHUNK as u64, row));
        }
        copy.saturating_add(mul(self.l.bytes_per_row, fit_u)).saturating_add(scratch)
    }

    /// Estimated seconds; `None` without a kernel rate.
    fn seconds(&self, c: Cand, fit: usize) -> Option<f64> {
        if self.m.kernel_gflops <= 0.0 || !self.m.kernel_gflops.is_finite() {
            return None;
        }
        let l = self.l;
        let rate = self.m.kernel_gflops as f64 * 1e9;
        let cores = self.m.cores.max(1) as f64;
        let (n, d, m, f, k) = (self.n as f64, self.d as f64, c.dim as f64, fit as f64, l.k as f64);
        let mut t = 0.0;
        if self.sampling(fit) || self.copies(c) {
            // int8 reads the input twice: once for the scales, once for the codes.
            let passes = if c.int8 { 2.0 } else { 1.0 };
            t += passes * n * d * 4.0 / l.copy_bytes_per_second;
        }
        let partitioned = fit > l.exact_below;
        let cells = f.sqrt().max(1.0);
        if !self.neighbors {
            t += if partitioned {
                let probes = l.probes as f64 + 1.0;
                let train = 2.0 * 10.0 * 64.0 * cells * cells * m;
                let assign = 2.0 * f * cells * m;
                let join = 2.0 * f * probes * (f / cells) * m;
                // The refinement pass compares about 2k² pairs per row by a plain loop, 4 times slower.
                let refine = 4.0 * f * 2.0 * k * k * 2.0 * m;
                (train + assign + join + refine) / rate
            } else {
                2.0 * f * f * m / rate
            };
        }
        // Two layouts (map and clustering space), each with its start and epochs.
        let epochs = if fit <= 10_000 { 500.0 } else { 200.0 };
        t += 2.0 * epochs * f * l.epoch_core_seconds / cores;
        t += 2.0 * f * m * (2.0 + 5.0 + 16.0) * 9.0 / rate;
        t += if fit <= l.hdbscan_exact_below {
            f * f * l.pair_core_seconds / cores
        } else {
            f * l.graph_row_core_seconds / cores
        };
        if self.sampling(fit) {
            let rest = n - f;
            let searched = if partitioned || fit > 30_000 { (l.probes as f64 + 1.0) * (f / cells) } else { f };
            t += 2.0 * rest * searched * m / rate;
            t += rest * (epochs / 3.0) * l.epoch_core_seconds / cores;
        }
        Some(t)
    }
}

/// Makes the plan for `n` rows of `d` values (spec 2.14 with rulings R2 to R4 and R9). A pure function:
/// the same inputs give the same plan, notes included.
///
/// ```
/// use rzn_cluster::{plan, Budget, Hints, Machine, PlanLimits, Reduction};
/// let m = Machine { ram_bytes: 16_000_000_000, cores: 8, kernel_gflops: 0.0, input_in_ram: false };
/// let h = Hints { matryoshka_dims: vec![512, 256, 128], ..Default::default() };
/// // 1M rows at full dimension need a 3.1 GB working copy (the input is memory-mapped): it fits.
/// let p = plan(1_000_000, 768, &m, &Budget::default(), &h);
/// assert_eq!((p.reduction, p.fit_rows), (Reduction::None, 1_000_000));
/// // On a 4 GB machine it does not; the int8 working copy (0.8 GB) does (ruling R9).
/// let small = Machine { ram_bytes: 4_000_000_000, ..m };
/// let p = plan(1_000_000, 768, &small, &Budget::default(), &h);
/// assert_eq!(p.reduction, Reduction::Int8);
/// assert!(p.notes.iter().any(|n| n.rule == 4));
/// // With int8 off, truncation to 512 is next.
/// let no_int8 = Hints { limits: PlanLimits { int8: false, ..Default::default() }, ..h };
/// assert_eq!(plan(1_000_000, 768, &small, &Budget::default(), &no_int8).reduction, Reduction::Truncate(512));
/// ```
pub fn plan(n: usize, d: usize, m: &Machine, b: &Budget, h: &Hints) -> Plan {
    let _span = tracing::info_span!("plan", n, d).entered();
    let l = &h.limits;
    let def = PlanLimits::default();
    let prov = |is_default: bool, until: &str| {
        if is_default { format!(" (provisional until {until})") } else { String::new() }
    };
    let ctx = Ctx { n, d, m, l, neighbors: h.has_neighbors };
    let avail = m.ram_bytes.saturating_sub(l.reserve_bytes);
    let mut notes = Vec::new();
    let note = |rule: u8, value: f64, limit: f64, text: String| PlanNote { rule, value, limit, text };

    // Candidates in the order of ruling R9: full, int8, then Matryoshka sizes from largest, not below
    // min_dim (rule 4).
    let full = Cand { dim: d, int8: false };
    let int8 = Cand { dim: d, int8: true };
    let mut cands = vec![full];
    if !h.has_neighbors {
        if l.int8 {
            cands.push(int8);
        }
        let mut sizes: Vec<usize> = h.matryoshka_dims.iter().copied().filter(|&x| x < d && x >= l.min_dim).collect();
        sizes.sort_unstable_by(|a, b| b.cmp(a));
        sizes.dedup();
        cands.extend(sizes.into_iter().map(|dim| Cand { dim, int8: false }));
    }
    let budget = b.seconds.map(f64::from);
    let in_time = |c: Cand, fit: usize| match (budget, ctx.seconds(c, fit)) {
        (Some(limit), Some(s)) => s <= limit,
        _ => true,
    };
    let fits = |c: Cand, fit: usize| ctx.peak(c, fit) <= avail && in_time(c, fit);
    // When nothing fits: the fastest candidate within memory, else the one with the smallest peak; ties
    // go to the earlier candidate.
    let least_bad = |fit: usize| -> Cand {
        let within: Vec<Cand> = cands.iter().copied().filter(|&c| ctx.peak(c, fit) <= avail).collect();
        let pick = if within.is_empty() {
            cands.iter().copied().min_by_key(|&c| ctx.peak(c, fit))
        } else {
            let secs = |c: Cand| ctx.seconds(c, fit).unwrap_or(0.0);
            within.into_iter().reduce(|a, c| if secs(c) < secs(a) { c } else { a })
        };
        pick.unwrap_or(full)
    };

    let sample = !h.has_neighbors && n > l.fit_cap;
    let fit0 = if sample { l.fit_cap } else { n };
    let full_peak = ctx.peak(full, fit0);
    let (cand, fit) = match cands.iter().copied().find(|&c| fits(c, fit0)) {
        Some(c) => (c, fit0),
        None if sample => {
            // The largest sample that fits, per candidate (binary search; cost grows with rows); the
            // candidate allowing the largest sample wins.
            let lo = l.k.saturating_add(1).min(fit0);
            let largest = |c: Cand| -> Option<usize> {
                if !fits(c, lo) {
                    return None;
                }
                let (mut a, mut z) = (lo, fit0);
                while a < z {
                    let mid = a + (z - a).div_ceil(2);
                    if fits(c, mid) { a = mid } else { z = mid - 1 }
                }
                Some(a)
            };
            let best =
                cands.iter().filter_map(|&c| largest(c).map(|f| (c, f))).reduce(|a, x| if x.1 > a.1 { x } else { a });
            best.unwrap_or((least_bad(lo), lo))
        }
        None => (least_bad(n), n),
    };
    let dim = cand.dim;

    // Rule 1.
    let knn = if h.has_neighbors {
        notes.push(note(1, fit as f64, l.exact_below as f64, "neighbours supplied: no kNN step".into()));
        None
    } else if fit <= l.exact_below {
        notes.push(note(
            1,
            fit as f64,
            l.exact_below as f64,
            format!("{fit} fitted rows, at most {}: exact kNN", l.exact_below),
        ));
        Some(KnnMethod::Exact)
    } else {
        let text = format!("{fit} fitted rows, above {}: partitioned kNN with {} probes", l.exact_below, l.probes);
        notes.push(note(1, fit as f64, l.exact_below as f64, text));
        Some(KnnMethod::Partitioned)
    };

    // Rule 2.
    let peak = ctx.peak(cand, fit);
    let ok_mem = peak <= avail;
    notes.push(note(
        2,
        peak as f64,
        avail as f64,
        format!(
            "peak {} {} {} available ({} RAM less {} reserve); {} bytes per fitted row{}",
            gb(peak),
            if ok_mem { "within" } else { "exceeds" },
            gb(avail),
            gb(m.ram_bytes),
            gb(l.reserve_bytes),
            l.bytes_per_row,
            prov(l.bytes_per_row == def.bytes_per_row && l.reserve_bytes == def.reserve_bytes, "S14")
        ),
    ));

    // Rules 3 and 4.
    if cand == full && (h.has_neighbors || fits(full, fit)) {
        let why = if h.has_neighbors { "the supplied neighbours fix the rows" } else { "it fits" };
        notes.push(note(
            3,
            ctx.peak(full, fit) as f64,
            avail as f64,
            format!("full dimension {d}: no reduction ({why})"),
        ));
    } else if cand != full {
        let full_mem = full_peak > avail;
        let (value, limit, what) = if full_mem {
            (full_peak as f64, avail as f64, format!("full dimension needs {}, {} available", gb(full_peak), gb(avail)))
        } else {
            let s = ctx.seconds(full, fit0).unwrap_or(0.0);
            let lim = budget.unwrap_or(0.0);
            (s, lim, format!("full dimension needs {s:.0} s, budget {lim:.0} s"))
        };
        let text = if cand.int8 {
            format!("{what}; int8 working copy at {d} values (ruling R9), {}", gb(ctx.peak(int8, fit0)))
        } else {
            let tried = if cands.contains(&int8) {
                let s = ctx.seconds(int8, fit0).map_or(String::new(), |s| format!(", {s:.0} s"));
                format!("; int8 needs {}{s}", gb(ctx.peak(int8, fit0)))
            } else {
                String::new()
            };
            format!("{what}{tried}; truncated to {dim}, min_dim {}", l.min_dim)
        };
        notes.push(note(4, value, limit, text));
    } else {
        let why = if h.matryoshka_dims.is_empty() {
            "no Matryoshka sizes given (no PCA, ruling R2)".to_string()
        } else {
            format!("no Matryoshka size at or above min_dim {}", l.min_dim)
        };
        let why = if l.int8 { why } else { format!("int8 is off and {why}") };
        notes.push(note(4, full_peak as f64, avail as f64, format!("cannot reduce: {why}")));
    }

    // Rule 6.
    let fp = prov(l.fit_cap == def.fit_cap, "E3");
    let form = if cand.int8 { format!("int8 at {dim} values") } else { format!("{dim} values") };
    if fit < n {
        let text = if fit == fit0 {
            format!("{n} rows, above fit_cap {}{fp}: fit on {fit} rows, place the rest", l.fit_cap)
        } else {
            format!(
                "{n} rows, above fit_cap {}{fp}; at {form} only {fit} rows fit: fit on them, place the rest",
                l.fit_cap
            )
        };
        notes.push(note(6, n as f64, l.fit_cap as f64, text));
    } else if !fits(cand, fit) && !h.has_neighbors {
        let text = format!(
            "{n} rows, at most fit_cap {}{fp}: every row is fitted (ruling R4) at {form} though the plan does not fit",
            l.fit_cap
        );
        notes.push(note(6, n as f64, l.fit_cap as f64, text));
    }

    // Rule 7.
    let hdbscan = if fit <= l.hdbscan_exact_below {
        let text = format!("{fit} fitted rows, at most {}: exact HDBSCAN", l.hdbscan_exact_below);
        notes.push(note(7, fit as f64, l.hdbscan_exact_below as f64, text));
        HdbscanPath::Exact
    } else {
        let text = format!("{fit} fitted rows, above {}: graph HDBSCAN", l.hdbscan_exact_below);
        notes.push(note(7, fit as f64, l.hdbscan_exact_below as f64, text));
        HdbscanPath::Graph
    };

    // Rule 8.
    let seconds = ctx.seconds(cand, fit);
    match (seconds, budget) {
        (Some(s), limit) => {
            let lim = limit.unwrap_or(0.0);
            let vs = if limit.is_some() { format!(", budget {lim:.0} s") } else { String::new() };
            let text = format!(
                "estimated {s:.1} s at {:.0} GFLOP/s{vs} (time constants provisional until S14)",
                m.kernel_gflops
            );
            notes.push(note(8, s, lim, text));
        }
        (None, Some(lim)) => {
            notes.push(note(8, 0.0, lim, "budget ignored: the kernel rate is unknown (run calibrate)".into()));
        }
        (None, None) => {}
    }

    let reduction = if cand.int8 {
        Reduction::Int8
    } else if dim < d {
        Reduction::Truncate(dim)
    } else {
        Reduction::None
    };
    let plan = Plan {
        reduction,
        knn,
        probes: l.probes,
        fit_rows: fit,
        hdbscan,
        working_copy: fit >= n && n > 0 && ctx.copies(cand),
        peak_bytes: peak,
        seconds: seconds.map(|s| s as f32),
        notes,
    };
    for x in &plan.notes {
        tracing::info!(rule = x.rule, value = x.value, limit = x.limit, "{}", x.text);
    }
    plan
}
