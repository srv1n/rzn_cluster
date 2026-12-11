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
//! 2. Peak memory = working copy + per fitted row the larger of `bytes_per_row` and, with a partitioned kNN
//!    step, `pool_bytes` per entry of its neighbour pool + scratch; at most the RAM less a reserve.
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
//! `bytes_per_row` and the time constants of rule 8 were measured in S14 (`docs/PERFORMANCE.md`); `min_dim`
//! 512 comes from eval E1 (ruling R9), `probes` 2 and the kNN pool terms from S19. `fit_cap` keeps the
//! owner's 1,000,000: eval E3 put every sampled fit outside the seed floor, so it gave no value to move it
//! to; the rule 6 note says so when the default is used.

use crate::error::{Result, invalid};
use crate::hdbscan::HdbscanPath;
use crate::knn::{KnnCodes, KnnMethod, KnnParams, code_width, codes_apply};
use crate::layout::LayoutParams;
use crate::linalg::dots;
use crate::quality::Quality;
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
    /// Rule 1: probes of the partitioned search: 2 (S19: the search only seeds NN-Descent, which brings
    /// recall toward the 0.99 eval E2 asks for; S15 had 16 for the search alone, S3 had 8).
    pub probes: usize,
    /// Rule 2: working memory per fitted row, beyond the input and any working copy, scratch excluded
    /// (S14 on the M1 Pro, counting allocator: 579 bytes per row between 100k and 1M by 768, whose whole
    /// working peak was 624 bytes per row with scratch; rounded up to 600).
    pub bytes_per_row: u64,
    /// Rule 2: neighbours kept per row while a partitioned kNN graph is built ([`crate::KnnParams::pool`];
    /// [`crate::topic_map`] sets it from its kNN parameters). Default: the preset's.
    pub pool: usize,
    /// Rules 2 and 8: the pool when the step compares 1-bit codes ([`crate::KnnParams::bits_pool`]; set by
    /// [`crate::topic_map`]).
    pub bits_pool: usize,
    /// Rules 2 and 8: what the partitioned kNN step compares ([`crate::KnnParams::codes`]; set by
    /// [`crate::topic_map`]). Codes add their bytes per row to rule 2 for rows of at least 256 values.
    /// With [`KnnCodes::Int8`] (the `Thorough` preset), a plan whose peak does not fit takes the `Standard`
    /// preset's kNN settings instead (ruling R17).
    pub codes: KnnCodes,
    /// Rule 8: entries of each list re-ranked on the full vectors when the step compares codes
    /// ([`crate::KnnParams::rerank`]; set by [`crate::topic_map`]).
    pub rerank: usize,
    /// Rules 2 and 8: see [`crate::KnnParams::bits_min_dim`] (set by [`crate::topic_map`]).
    pub bits_min_dim: usize,
    /// Rules 2 and 8: see [`crate::KnnParams::code_dims`] (set by [`crate::topic_map`]).
    pub code_dims: usize,
    /// Rule 8: the map's layout epochs above 10,000 rows ([`crate::LayoutParams::large_epochs`]; set by
    /// [`crate::topic_map`] from the map's). 80 in `Draft`, 200 otherwise.
    pub large_epochs: usize,
    /// Rule 8: the clustering space's layout epochs above 10,000 rows (set by [`crate::topic_map`] from
    /// [`crate::ClusterSpace::Layout`]'s; 0 when HDBSCAN runs on the map). 125 in `Draft`, 200 otherwise.
    pub space_epochs: usize,
    /// Rule 8: layouts run: 2 (the map and the clustering space), 1 when the map is skipped
    /// ([`crate::TopicMapParams::skip_map`]; set by [`crate::topic_map`]).
    pub layouts: usize,
    /// Rule 2: working memory of the partitioned kNN step per fitted row and pool entry: the lists (id,
    /// distance and flag), NN-Descent's sampled candidate sets and its proposals (S19 on the x86 box,
    /// counting allocator, 1M by 1,536: 20.2, 19.0, 19.3, 18.6, 20.1 and 19.7 bytes per row and entry at
    /// pools 40, 48, 56, 64, 72 and 80; 21, the smallest whole figure above all of them). A larger pool
    /// pays this per entry.
    pub pool_bytes: u64,
    /// Rule 2: RAM kept free for everything else. A policy choice, not a measurement: 2 GB.
    pub reserve_bytes: u64,
    /// Rule 4: smallest Matryoshka size allowed: 512 (eval E1 on EmbeddingGemma 2, ruling R9: 512 at the
    /// edge of the seed floor, 256 and 128 outside it).
    pub min_dim: usize,
    /// Rule 4: allow the int8 working copy, tried before truncation (ruling R9: inside the seed floor in
    /// E1). On by default.
    pub int8: bool,
    /// Rule 6: most rows fitted; above it the rest are placed. Default 1,000,000, the owner's threshold
    /// (ruling R4). Eval E3 (`docs/SCALE.md`, section 4) found no sample share down to 50% inside the seed
    /// floor on 162,651 rows, so sampling is a last resort for memory or time, never a quality-neutral
    /// speed-up; it measured no basis for another value.
    pub fit_cap: usize,
    /// Rule 7: largest fit clustered by exact HDBSCAN: 5,000 (S14, `HdbscanParams::exact_below`; S6 and S7
    /// had 30,000).
    pub hdbscan_exact_below: usize,
    /// Rule 8: share of the calibrated kernel rate ([`calibrate`]) the kNN step's kernel work reaches
    /// (S14: 0.68 at 100k and 0.74 at 1M by 768; 0.7).
    pub kernel_efficiency: f64,
    /// Rule 8: core-seconds of the kNN step's NN-Descent per row, value and squared pool entry
    /// ([`PlanLimits::pool`]): S19 on the x86 box (8 cores), kNN step less its cell search, at the default
    /// pool 64: 1.9e-10 at 1M by 1,536 and 2.1e-10 at 200k by 768; 2.1e-10. Time grows a little slower
    /// than the pool squared: at pool 48 it was 2.4e-10 and 2.8e-10 (estimated 11% and 24% short), at 80 1.7e-10
    /// (estimated long). (S14's single refinement pass was 2.5e-7 per row and value.)
    pub refine_value_core_seconds: f64,
    /// Rule 8: core-seconds per row and value of encoding the rows into codes. 1.5e-8 (S20, x86: 3 s for
    /// 1M by 1,536 on 8 cores).
    pub encode_value_core_seconds: f64,
    /// Rule 8: core-seconds per compared pair and 64-bit word of the cell search on 1-bit codes, pairs
    /// counted with `sqrt(rows)` cells. 8e-10 (S20, x86, DBpedia 1M).
    pub bits_pair_word_core_seconds: f64,
    /// Rule 8: core-seconds of NN-Descent on 1-bit codes per row, 64-bit word and squared pool entry.
    /// 7e-9 (S20, x86, DBpedia 1M: within about 30% at pools 32 to 52; the time is closer to linear in
    /// the pool, as bookkeeping dominates).
    pub bits_refine_word_core_seconds: f64,
    /// Rule 8: core-seconds per compared pair and value of the cell search on int8 codes. 3.5e-11 (S20,
    /// x86 with AVX2, DBpedia 1M).
    pub int8_pair_value_core_seconds: f64,
    /// Rule 8: core-seconds of NN-Descent on int8 codes per row, value and squared pool entry, with its
    /// re-rank. 1.4e-10 (S20, x86 with AVX2, DBpedia 1M at pool 64).
    pub int8_refine_value_core_seconds: f64,
    /// Rule 8: core-seconds per row, value and re-ranked entry of re-ranking code lists on the full
    /// vectors. 2e-10 (S20; not separated from the descent in the measurements).
    pub rerank_value_core_seconds: f64,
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
    /// [`PlanLimits::preset`] of [`Quality::Draft`], the default preset (ruling R16).
    fn default() -> Self {
        PlanLimits::preset(Quality::Draft)
    }
}

impl PlanLimits {
    /// The planner's limits for a preset: its kNN pool, codes and re-rank depth
    /// ([`KnnParams::preset`]) and its layout epochs ([`LayoutParams::preset`]); every other value is the
    /// same in all presets.
    pub fn preset(q: Quality) -> PlanLimits {
        let kp = KnnParams::preset(q);
        PlanLimits {
            k: 15,
            exact_below: 30_000,
            probes: 2,
            bytes_per_row: 600,
            pool: kp.pool,
            bits_pool: kp.bits_pool,
            codes: kp.codes,
            rerank: kp.rerank,
            bits_min_dim: kp.bits_min_dim,
            code_dims: kp.code_dims,
            large_epochs: LayoutParams::preset(q).large_epochs,
            space_epochs: crate::topic_map::space_epochs(q),
            layouts: 2,
            pool_bytes: POOL_BYTES,
            reserve_bytes: 2_000_000_000,
            min_dim: 512,
            int8: true,
            fit_cap: 1_000_000,
            hdbscan_exact_below: 5_000,
            kernel_efficiency: 0.7,
            refine_value_core_seconds: 2.1e-10,
            encode_value_core_seconds: 1.5e-8,
            bits_pair_word_core_seconds: 8e-10,
            bits_refine_word_core_seconds: 7e-9,
            int8_pair_value_core_seconds: 3.5e-11,
            int8_refine_value_core_seconds: 1.4e-10,
            rerank_value_core_seconds: 2e-10,
            layout_value_core_seconds: 5e-8,
            epoch_core_seconds: 3.5e-6,
            pair_core_seconds: 4e-8,
            graph_row_core_seconds: 2e-4,
            copy_bytes_per_second: 3e9,
        }
    }

    /// The pool of a partitioned kNN step on rows of `dim` values: `bits_pool` with 1-bit codes.
    pub(crate) fn pool_for(&self, dim: usize) -> usize {
        if self.codes == KnnCodes::Bits && self.code_bytes(dim) > 0 { self.bits_pool } else { self.pool }
    }

    /// Bytes per row of the kNN step's codes for rows of `dim` values: 0 when it compares full rows.
    pub(crate) fn code_bytes(&self, dim: usize) -> u64 {
        let width = code_width(self.code_dims, dim);
        if !codes_apply(self.codes, width, self.bits_min_dim) {
            return 0;
        }
        let padded = width.div_ceil(64) as u64 * 64;
        match self.codes {
            KnnCodes::Full => 0,
            KnnCodes::Bits => padded / 8 + 4,
            KnnCodes::Int8 => padded + 8,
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
    /// What the partitioned kNN step compares, its pool and its re-rank depth: the caller's (from
    /// [`PlanLimits`]), or the `Standard` preset's when a `Thorough` plan did not fit (ruling R17).
    pub codes: KnnCodes,
    /// See `codes`.
    pub pool: usize,
    /// See `codes`.
    pub rerank: usize,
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

/// `PlanLimits::pool_bytes`'s default (S19, `docs/BENCHMARKS.md`).
const POOL_BYTES: u64 = 21;

/// Spec 5.3's working memory per row (beside 0.5 GB), which Draft and Standard keep and Thorough may
/// exceed (ruling R17).
const SPEC_ROW_BYTES: u64 = 700;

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

    /// True when a fit of `fit` rows builds its graph by the partitioned search and NN-Descent.
    fn pooled(&self, fit: usize) -> bool {
        !self.neighbors && fit > self.l.exact_below
    }

    /// Working memory per fitted row at working dimension `dim`: `bytes_per_row`, or the kNN step's (its
    /// pool and its codes) when that is more.
    fn row_bytes(&self, fit: usize, dim: usize) -> u64 {
        if !self.pooled(fit) {
            return self.l.bytes_per_row;
        }
        let knn = self.l.pool_bytes.saturating_mul(self.l.pool_for(dim) as u64).saturating_add(self.l.code_bytes(dim));
        self.l.bytes_per_row.max(knn)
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
        copy.saturating_add(mul(self.row_bytes(fit, c.dim), fit_u)).saturating_add(scratch)
    }

    /// Estimated seconds; `None` without a kernel rate.
    fn seconds(&self, c: Cand, fit: usize) -> Option<f64> {
        if self.m.kernel_gflops <= 0.0 || !self.m.kernel_gflops.is_finite() {
            return None;
        }
        let l = self.l;
        let rate = self.m.kernel_gflops as f64 * 1e9;
        let cores = self.m.cores.max(1) as f64;
        let (n, d, m, f) = (self.n as f64, self.d as f64, c.dim as f64, fit as f64);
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
                // Kernel work: training the cells on a sample, assigning every row (which also finds its
                // probe cells), and the join of each row with its own and its probed cells.
                let train = 2.0 * 10.0 * 64.0 * cells * cells * m;
                let assign = 2.0 * f * cells * m;
                let join = 2.0 * f * probes * (f / cells) * m;
                // NN-Descent: about 2 pool² comparisons per row over its rounds, through small kernel
                // calls on rows gathered from all over the input; per row, value (or word) and squared pool
                // entry. With codes, the join and the descent compare codes, then the lists are re-ranked.
                let pool = l.pool_for(c.dim) as f64;
                let pairs = f * probes * (f / cells);
                let coded = l.code_bytes(c.dim) > 0;
                let kernel = if coded { train + assign } else { train + assign + join };
                let cw = code_width(l.code_dims, c.dim) as f64;
                let rest = match l.codes {
                    _ if !coded => f * m * pool * pool * l.refine_value_core_seconds,
                    KnnCodes::Full => 0.0,
                    KnnCodes::Bits => {
                        let words = (cw / 64.0).ceil();
                        pairs * words * l.bits_pair_word_core_seconds
                            + f * words * pool * pool * l.bits_refine_word_core_seconds
                    }
                    KnnCodes::Int8 => {
                        pairs * cw * l.int8_pair_value_core_seconds
                            + f * cw * pool * pool * l.int8_refine_value_core_seconds
                    }
                };
                let rerank = if coded {
                    f * (cw * l.encode_value_core_seconds
                        + m * (l.rerank.max(l.k) as f64) * l.rerank_value_core_seconds)
                } else {
                    0.0
                };
                kernel / (rate * l.kernel_efficiency) + (rest + rerank) / cores
            } else {
                2.0 * f * f * m / (rate * l.kernel_efficiency)
            };
        }
        // The layouts (map and clustering space), each with its fuzzy graph and start, then its epochs.
        let (map, space) = (l.large_epochs as f64, l.space_epochs as f64);
        let epochs = match (fit <= 10_000, l.layouts >= 2) {
            (true, _) => 500.0 * l.layouts as f64,
            (false, true) => map + space,
            (false, false) => space,
        };
        t += 2.0 * f * m * l.layout_value_core_seconds / cores;
        t += epochs * f * l.epoch_core_seconds / cores;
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
    let def = PlanLimits::default();
    let avail = m.ram_bytes.saturating_sub(h.limits.reserve_bytes);
    let mut notes = Vec::new();
    let note = |rule: u8, value: f64, limit: f64, text: String| PlanNote { rule, value, limit, text };
    // Ruling R17: int8 codes (the Thorough preset) may exceed spec 5.3; when the plan at full dimension
    // does not fit in memory, the kNN step takes the Standard preset's settings.
    let mut owned = h.limits.clone();
    let mut fallback = None;
    if owned.codes == KnnCodes::Int8 && !h.has_neighbors {
        let fit0 = if n > owned.fit_cap { owned.fit_cap } else { n };
        let ctx = Ctx { n, d, m, l: &owned, neighbors: false };
        let peak = ctx.peak(Cand { dim: d, int8: false }, fit0);
        if ctx.pooled(fit0) && peak > avail {
            let std = KnnParams::preset(Quality::Standard);
            fallback = Some(format!(
                "Thorough's int8 codes would need {} ({} bytes per fitted row), over the {} available: \
                 Standard's kNN settings instead (1-bit codes, pool {} or {} on full rows, ruling R17)",
                gb(peak),
                ctx.row_bytes(fit0, d),
                gb(avail),
                std.bits_pool,
                std.pool
            ));
            owned.codes = std.codes;
            owned.pool = std.pool;
            owned.bits_pool = std.bits_pool;
            owned.rerank = std.rerank;
        }
    }
    let l = &owned;
    let ctx = Ctx { n, d, m, l, neighbors: h.has_neighbors };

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
    let row_bytes = ctx.row_bytes(fit, dim);
    let code_bytes = if ctx.pooled(fit) { l.code_bytes(dim) } else { 0 };
    let why = if row_bytes > l.bytes_per_row {
        let codes = match l.codes {
            _ if code_bytes == 0 => String::new(),
            KnnCodes::Int8 => format!(" + {code_bytes} for its int8 codes"),
            _ => format!(" + {code_bytes} for its 1-bit codes"),
        };
        let measured = if l.pool_bytes == def.pool_bytes { ", measured in S19" } else { "" };
        let over = if l.codes == KnnCodes::Int8 && code_bytes > 0 && row_bytes > SPEC_ROW_BYTES {
            format!("; above spec 5.3's {SPEC_ROW_BYTES} bytes per row, which Thorough may exceed (ruling R17)")
        } else {
            String::new()
        };
        format!(
            " (the kNN step's: {} per entry of its pool of {}{measured}{codes}{over})",
            l.pool_bytes,
            l.pool_for(dim)
        )
    } else if l.bytes_per_row == def.bytes_per_row {
        " (measured in S14)".to_string()
    } else {
        String::new()
    };
    let back = fallback.map_or(String::new(), |f| format!("; {f}"));
    notes.push(note(
        2,
        peak as f64,
        avail as f64,
        format!(
            "peak {} {} {} available ({} RAM less {} reserve); {row_bytes} bytes per fitted row{why}{back}",
            gb(peak),
            if ok_mem { "within" } else { "exceeds" },
            gb(avail),
            gb(m.ram_bytes),
            gb(l.reserve_bytes),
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
    let fp = if l.fit_cap == def.fit_cap {
        " (default; in eval E3 every sampled fit fell outside the seed floor)".to_string()
    } else {
        String::new()
    };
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
        codes: l.codes,
        pool: l.pool_for(dim),
        rerank: l.rerank,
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
