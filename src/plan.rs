//! The planner (spec 2.14 with rulings R2, R3 and R4) and the machine it plans for.
//!
//! [`plan`] is a pure function from (rows, dimension, [`Machine`], [`Budget`], [`Hints`]) to a [`Plan`]
//! with the reason for every choice. It reads no clock and probes nothing, so the same inputs give the
//! same plan. Only [`Machine::detect`] (total RAM and cores, ruling R3) and [`calibrate`] (the kernel's
//! rate) touch the machine.
//!
//! Rules, in order (spec 2.14; R2 removed PCA, so its rule 5 is gone; R4 puts sampling last and only
//! above `fit_cap`):
//!
//! 1. Neighbours supplied: no kNN step. Else fitted rows at most `exact_below`: exact. Else partitioned.
//! 2. Peak memory = working copy + `bytes_per_row` per fitted row + scratch; at most the RAM less a reserve.
//! 3. No reduction if rule 2 and the time budget both hold at full dimension.
//! 4. Otherwise the largest Matryoshka size of [`Hints::matryoshka_dims`] that satisfies them, not below
//!    `min_dim`.
//! 6. Rows above `fit_cap`: fit on `fit_cap` rows (fewer if even the smallest size does not fit) and
//!    place the rest. At or below `fit_cap` every row is used, whatever rule 2 says (R4).
//! 7. HDBSCAN: exact up to `hdbscan_exact_below` fitted rows, the graph path above.
//! 8. Estimated seconds from operation counts, the kernel rate and per-step constants.
//!
//! `bytes_per_row` and the time constants of rule 8 were measured in S14 (`docs/PERFORMANCE.md`). Thresholds
//! without a measured value yet (`min_dim`, `fit_cap`) have provisional defaults in [`PlanLimits`]; the note
//! of every rule that uses one at its default says so. Story S15 replaces them.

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

/// Thresholds and constants of the planner. Defaults marked provisional have no measured value yet; the
/// time constants are the M1 Pro's (S14) and scale with the machine only through `cores` and the kernel rate.
#[derive(Debug, Clone, PartialEq)]
pub struct PlanLimits {
    /// Neighbours per row (for operation counts).
    pub k: usize,
    /// Rule 1: largest fit searched exactly (S3: 30,000).
    pub exact_below: usize,
    /// Rule 1: probes of the partitioned search (S3: 8).
    pub probes: usize,
    /// Rule 2: working memory per fitted row, beyond the input and any working copy, scratch excluded
    /// (S14 on the M1 Pro, counting allocator: 579 bytes per row between 100k and 1M by 768, whose whole
    /// working peak was 624 bytes per row with scratch; rounded up to 600).
    pub bytes_per_row: u64,
    /// Rule 2: RAM kept free for everything else. A policy choice, not a measurement: 2 GB.
    pub reserve_bytes: u64,
    /// Rule 4: smallest Matryoshka size allowed. Provisional: 256, until eval E1.
    pub min_dim: usize,
    /// Rule 6: most rows fitted; above it the rest are placed. Provisional: 1,000,000, until eval E3.
    pub fit_cap: usize,
    /// Rule 7: largest fit clustered by exact HDBSCAN: 5,000 (S14, `HdbscanParams::exact_below`; S6 and S7
    /// had 30,000).
    pub hdbscan_exact_below: usize,
    /// Rule 8: share of the calibrated kernel rate ([`calibrate`]) the kNN step's kernel work reaches
    /// (S14: 0.68 at 100k and 0.74 at 1M by 768; 0.7).
    pub kernel_efficiency: f64,
    /// Rule 8: core-seconds per row and value of the kNN refinement pass (S14: 2.5e-7 at 1M by 768,
    /// memory-bound; 8e-8 at 100k, where the rows stay in cache).
    pub refine_value_core_seconds: f64,
    /// Rule 8: core-seconds per row and value of one layout's fuzzy graph and start (S14: 5.2e-8 at
    /// 1M by 768, 4e-8 at 100k).
    pub layout_value_core_seconds: f64,
    /// Rule 8: core-seconds per node and epoch of a layout, the 2-D map and the 5-D clustering space
    /// averaged (S14: 3.5e-6 at 1M, from 49 s for the map and 124 s for the 5-D layout; 1.8e-6 at 100k).
    pub epoch_core_seconds: f64,
    /// Rule 8: core-seconds per pair of exact HDBSCAN (core distances and Prim) (S14: 3.8e-8 to
    /// 4e-8 at 2,000 and 5,000 points by 5, loaded machine).
    pub pair_core_seconds: f64,
    /// Rule 8: core-seconds per row of graph HDBSCAN, its own kNN graph included (S14: 2e-4 at 1M
    /// by 5, 9e-5 at 100k).
    pub graph_row_core_seconds: f64,
    /// Rule 8: bytes per second of one pass over the input (S14: 3.0 GB/s for 1M by 768 truncated to 256
    /// into a fresh allocation; S4 measured 3.8 to 7.1 GB/s from a mapped file).
    pub copy_bytes_per_second: f64,
}

impl Default for PlanLimits {
    fn default() -> Self {
        PlanLimits {
            k: 15,
            exact_below: 30_000,
            probes: 8,
            bytes_per_row: 600,
            reserve_bytes: 2_000_000_000,
            min_dim: 256,
            fit_cap: 1_000_000,
            hdbscan_exact_below: 5_000,
            kernel_efficiency: 0.7,
            refine_value_core_seconds: 2.5e-7,
            layout_value_core_seconds: 5e-8,
            epoch_core_seconds: 3.5e-6,
            pair_core_seconds: 4e-8,
            graph_row_core_seconds: 2e-4,
            copy_bytes_per_second: 3e9,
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

    /// Working copy (all rows, or the sample) plus per-row working memory plus scratch. Saturates.
    fn peak(&self, dim: usize, fit: usize) -> u64 {
        let u = |x: usize| x as u64;
        let mul = |a: u64, b: u64| a.saturating_mul(b);
        let (n, d, dim, fit_u) = (u(self.n), u(self.d), u(dim), u(fit));
        let copy = if self.sampling(fit) {
            mul(mul(fit_u, dim), 4)
        } else if dim < d || !self.m.input_in_ram {
            mul(mul(n, dim), 4)
        } else {
            0
        };
        // Per thread: a gathered block of 1,024 rows, a gathered cell of up to 4,096 rows, one output block.
        let per_thread = mul(4, mul(1024 + 4096, dim).saturating_add(1024 * 4096));
        let mut scratch = mul(u(self.m.cores.max(1)), per_thread);
        if self.sampling(fit) {
            // One chunk of placed rows: raw rows, their reduction, and per-row neighbour lists.
            let row =
                mul(d.saturating_add(dim), 4).saturating_add(mul(u(self.l.k).saturating_add(8), 8)).saturating_add(64);
            scratch = scratch.saturating_add(mul(PLACE_CHUNK as u64, row));
        }
        copy.saturating_add(mul(self.l.bytes_per_row, fit_u)).saturating_add(scratch)
    }

    /// Estimated seconds; `None` without a kernel rate.
    fn seconds(&self, dim: usize, fit: usize) -> Option<f64> {
        if self.m.kernel_gflops <= 0.0 || !self.m.kernel_gflops.is_finite() {
            return None;
        }
        let l = self.l;
        let rate = self.m.kernel_gflops as f64 * 1e9;
        let cores = self.m.cores.max(1) as f64;
        let (n, d, m, f) = (self.n as f64, self.d as f64, dim as f64, fit as f64);
        let mut t = 0.0;
        if self.sampling(fit) || dim < self.d || !self.m.input_in_ram {
            t += n * d * 4.0 / l.copy_bytes_per_second;
        }
        let partitioned = fit > l.exact_below;
        let cells = f.sqrt().max(1.0);
        if !self.neighbors {
            t += if partitioned {
                let probes = l.probes as f64 + 1.0;
                // Kernel work: training the cells on a sample, assigning every row, each row's probe
                // cells, and the join of each row with its own and its probed cells.
                let train = 2.0 * 10.0 * 64.0 * cells * cells * m;
                let assign = 2.0 * 2.0 * f * cells * m;
                let join = 2.0 * f * probes * (f / cells) * m;
                // The refinement pass reads rows scattered over the input: memory-bound, per row and value.
                let refine = f * m * l.refine_value_core_seconds / cores;
                (train + assign + join) / (rate * l.kernel_efficiency) + refine
            } else {
                2.0 * f * f * m / (rate * l.kernel_efficiency)
            };
        }
        // Two layouts (map and clustering space), each with its fuzzy graph and start, then its epochs.
        let epochs = if fit <= 10_000 { 500.0 } else { 200.0 };
        t += 2.0 * f * m * l.layout_value_core_seconds / cores;
        t += 2.0 * epochs * f * l.epoch_core_seconds / cores;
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

/// Makes the plan for `n` rows of `d` values (spec 2.14 with rulings R2 to R4). A pure function: the same
/// inputs give the same plan, notes included.
///
/// ```
/// use rzn_cluster::{plan, Budget, Hints, Machine, Reduction};
/// let m = Machine { ram_bytes: 16_000_000_000, cores: 8, kernel_gflops: 0.0, input_in_ram: false };
/// let h = Hints { matryoshka_dims: vec![512, 256, 128], ..Default::default() };
/// // 1M rows at full dimension need a 3.1 GB working copy (the input is memory-mapped): it fits.
/// let p = plan(1_000_000, 768, &m, &Budget::default(), &h);
/// assert_eq!((p.reduction, p.fit_rows), (Reduction::None, 1_000_000));
/// // On a 4 GB machine it does not; truncation to 256 does.
/// let small = Machine { ram_bytes: 4_000_000_000, ..m };
/// let p = plan(1_000_000, 768, &small, &Budget::default(), &h);
/// assert_eq!(p.reduction, Reduction::Truncate(256));
/// assert!(p.notes.iter().any(|n| n.rule == 4));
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

    // Candidate working dimensions: full, then Matryoshka sizes from largest, not below min_dim (rule 4).
    let mut dims = vec![d];
    if !h.has_neighbors {
        let mut sizes: Vec<usize> = h.matryoshka_dims.iter().copied().filter(|&x| x < d && x >= l.min_dim).collect();
        sizes.sort_unstable_by(|a, b| b.cmp(a));
        sizes.dedup();
        dims.extend(sizes);
    }
    let budget = b.seconds.map(f64::from);
    let in_time = |dim: usize, fit: usize| match (budget, ctx.seconds(dim, fit)) {
        (Some(limit), Some(s)) => s <= limit,
        _ => true,
    };
    let fits = |dim: usize, fit: usize| ctx.peak(dim, fit) <= avail && in_time(dim, fit);

    let sample = !h.has_neighbors && n > l.fit_cap;
    let fit0 = if sample { l.fit_cap } else { n };
    let full_peak = ctx.peak(d, fit0);
    let (dim, fit) = match dims.iter().copied().find(|&x| fits(x, fit0)) {
        Some(x) => (x, fit0),
        None => {
            let smallest = dims.last().copied().unwrap_or(d);
            if sample {
                // The largest sample that fits at the smallest size (binary search; cost grows with rows).
                let lo = l.k.saturating_add(1).min(fit0);
                let fit = if fits(smallest, lo) {
                    let (mut a, mut z) = (lo, fit0);
                    while a < z {
                        let mid = a + (z - a).div_ceil(2);
                        if fits(smallest, mid) { a = mid } else { z = mid - 1 }
                    }
                    a
                } else {
                    lo
                };
                (smallest, fit)
            } else {
                (smallest, n)
            }
        }
    };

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
    let peak = ctx.peak(dim, fit);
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
            if l.bytes_per_row == def.bytes_per_row { " (measured in S14)" } else { "" }
        ),
    ));

    // Rules 3 and 4.
    if dim == d && (h.has_neighbors || fits(d, fit)) {
        let why = if h.has_neighbors { "the supplied neighbours fix the rows" } else { "it fits" };
        notes.push(note(3, ctx.peak(d, fit) as f64, avail as f64, format!("full dimension {d}: no reduction ({why})")));
    } else if dim < d {
        let full_mem = full_peak > avail;
        let (value, limit, what) = if full_mem {
            (full_peak as f64, avail as f64, format!("full dimension needs {}, {} available", gb(full_peak), gb(avail)))
        } else {
            let s = ctx.seconds(d, fit0).unwrap_or(0.0);
            let lim = budget.unwrap_or(0.0);
            (s, lim, format!("full dimension needs {s:.0} s, budget {lim:.0} s"))
        };
        let text = format!("{what}; truncated to {dim}, min_dim {}{}", l.min_dim, prov(l.min_dim == def.min_dim, "E1"));
        notes.push(note(4, value, limit, text));
    } else {
        let why = if h.matryoshka_dims.is_empty() {
            "no Matryoshka sizes given (no PCA, ruling R2)".to_string()
        } else {
            format!("no Matryoshka size at or above min_dim {}", l.min_dim)
        };
        notes.push(note(4, full_peak as f64, avail as f64, format!("cannot reduce: {why}")));
    }

    // Rule 6.
    let fp = prov(l.fit_cap == def.fit_cap, "E3");
    if fit < n {
        let text = if fit == fit0 {
            format!("{n} rows, above fit_cap {}{fp}: fit on {fit} rows, place the rest", l.fit_cap)
        } else {
            format!(
                "{n} rows, above fit_cap {}{fp}; at {dim} values only {fit} rows fit: fit on them, place the rest",
                l.fit_cap
            )
        };
        notes.push(note(6, n as f64, l.fit_cap as f64, text));
    } else if !fits(dim, fit) && !h.has_neighbors {
        let text = format!(
            "{n} rows, at most fit_cap {}{fp}: every row is fitted (ruling R4) though the plan does not fit",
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
    let seconds = ctx.seconds(dim, fit);
    match (seconds, budget) {
        (Some(s), limit) => {
            let lim = limit.unwrap_or(0.0);
            let vs = if limit.is_some() { format!(", budget {lim:.0} s") } else { String::new() };
            let text = format!(
                "estimated {s:.1} s at {:.0} GFLOP/s{vs} (time constants measured in S14 on an M1 Pro)",
                m.kernel_gflops
            );
            notes.push(note(8, s, lim, text));
        }
        (None, Some(lim)) => {
            notes.push(note(8, 0.0, lim, "budget ignored: the kernel rate is unknown (run calibrate)".into()));
        }
        (None, None) => {}
    }

    let plan = Plan {
        reduction: if dim < d { Reduction::Truncate(dim) } else { Reduction::None },
        knn,
        probes: l.probes,
        fit_rows: fit,
        hdbscan,
        working_copy: fit >= n && n > 0 && (dim < d || !m.input_in_ram),
        peak_bytes: peak,
        seconds: seconds.map(|s| s as f32),
        notes,
    };
    for x in &plan.notes {
        tracing::info!(rule = x.rule, value = x.value, limit = x.limit, "{}", x.text);
    }
    plan
}
