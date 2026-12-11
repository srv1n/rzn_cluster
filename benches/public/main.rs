//! Public 1M benchmarks (story S18, `docs/BENCHMARKS.md`): `topic_map` and its steps on real embeddings
//! read from raw files that `benches/public/prepare.py` writes. Plain `std::time`, one line per stage, peak
//! heap from a counting global allocator (as `benches/pipeline.rs`). Outputs go to `<out>` for
//! `benches/public/score.py`.
//!
//! `public map <data.f32> <out> [options]`     `topic_map` with a stage timeline, labels, tree, keywords
//! `public graph <data.f32> <out> [options]`   the kNN graph `topic_map` builds (same plan and seed), saved
//!                                              as neighbour rows; with `--layout5` also a 5-D layout and
//!                                              this crate's HDBSCAN on it (timed), saved for Python
//! `public compare <a.i32> <b.i32>`            `compare` of two label files (ARI, matched Jaccard)
//! `public keywords <run_dir> <prefix>`         c-TF-IDF keywords of a run's saved labels
//! `public tree <data.f32> <run_dir> <sizes>`   the topic tree of a run's saved clusters, cut at `sizes`
//! `public plan <rows> <dim> [fit_cap]`         the plan for this machine, without data
//! `public select <layout5.f32> <out> <guards>`  this crate's HDBSCAN on a saved 5-D layout once per guard
//!                                              against a giant cluster (S21): comma-separated `off`, `sX`
//!                                              (max_cluster_size X of the rows), `eY` (cluster_selection_
//!                                              epsilon Y), `mY` (epsilon max Y), joined by `+`; labels to
//!                                              `<out>/labels_<guard>.i32`, one JSON line per guard
//!
//! Options: `--reduce 512|256|...|int8` (Matryoshka truncation, renormalised, or the int8 working copy),
//! `--seed S` (default 1), `--mcs N` and `--min-samples N` (default: `HdbscanParams::default()`, ruling
//! R12: `min_cluster_size` n / 3,000 clamped to 10..100 and `min_samples` 10), `--fit-cap N`, `--terms <prefix>` (`<prefix>.terms.u32` and
//! `<prefix>.offsets.u64` for the keywords), `--layout5`; `graph` also takes `--probes P`, `--refine R`
//! and `--pool K` (default: the plan's probes and `KnnParams::default()`'s refine and pool, as `topic_map`
//! uses them), and prints the step's peak heap above the input.
//!
//! Files: raw `f32` with the one-line header `f32 <rows> <cols>`; labels are `i32 <rows> <cols>` (cluster
//! id, -1 noise, -2 excluded); neighbour rows `u32 <rows> <k>` (`u32::MAX` for an excluded row).
#![allow(unsafe_code, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use rzn_cluster::{
    ClusterSpace, Control, HdbscanParams, KeywordParams, KnnCodes, KnnGraph, KnnMethod, KnnParams, Label, Labels,
    LayoutParams, Machine, Metric, Plan, PlanLimits, Progress, Quality, Reduction, Stage, TermDocs, TopicMapParams,
    Vectors, centroids, compare, hdbscan, keywords, knn_graph, layout, plan, reduce, topic_map, topic_tree,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::fmt::Write as _;
use std::io::{BufReader, BufWriter, Read, Write};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

struct Counting;
static NOW: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn grow(by: usize) {
    let now = NOW.fetch_add(by, Relaxed) + by;
    PEAK.fetch_max(now, Relaxed);
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            grow(l.size());
        }
        p
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(l) };
        if !p.is_null() {
            grow(l.size());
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
                grow(new - l.size());
            } else {
                NOW.fetch_sub(l.size() - new, Relaxed);
            }
        }
        q
    }
}

#[global_allocator]
static A: Counting = Counting;

fn gb(b: usize) -> f64 {
    b as f64 / 1e9
}

fn reset_peak() -> usize {
    let now = NOW.load(Relaxed);
    PEAK.store(now, Relaxed);
    now
}

/// The load averages of `/proc/loadavg` (or `uptime` elsewhere).
fn load() -> String {
    if let Ok(s) = std::fs::read_to_string("/proc/loadavg") {
        return s.split_whitespace().take(3).collect::<Vec<_>>().join(" ");
    }
    let out = std::process::Command::new("/usr/bin/uptime").output().map(|o| o.stdout).unwrap_or_default();
    String::from_utf8_lossy(&out).trim().to_string()
}

// ---- files ----

/// Reads the header line `<kind> <a> <b>...` and returns the reader positioned at the data.
fn open(path: &str, kind: &str) -> (BufReader<std::fs::File>, Vec<usize>) {
    let mut r = BufReader::with_capacity(1 << 23, std::fs::File::open(path).unwrap_or_else(|e| panic!("{path}: {e}")));
    let mut head = Vec::new();
    let mut b = [0u8];
    while r.read(&mut b).unwrap() == 1 && b[0] != b'\n' {
        head.push(b[0]);
    }
    let head = String::from_utf8(head).unwrap();
    let mut it = head.split_whitespace();
    assert_eq!(it.next(), Some(kind), "{path}: header {head}");
    (r, it.map(|x| x.parse().unwrap()).collect())
}

/// Reads `len` little-endian 4- or 8-byte values in blocks, without a second copy of the file.
fn read_values<T, const W: usize>(r: &mut impl Read, len: usize, conv: fn([u8; W]) -> T) -> Vec<T> {
    let mut out = Vec::new();
    out.try_reserve_exact(len).unwrap();
    let mut buf = vec![0u8; (1 << 22) * W];
    while out.len() < len {
        let take = (len - out.len()).min(1 << 22) * W;
        r.read_exact(&mut buf[..take]).unwrap();
        out.extend(buf[..take].chunks_exact(W).map(|c| conv(c.try_into().unwrap())));
    }
    out
}

fn read_f32(path: &str) -> (Vec<f32>, usize, usize) {
    let (mut r, dims) = open(path, "f32");
    let (n, d) = (dims[0], dims[1]);
    (read_values(&mut r, n * d, f32::from_le_bytes), n, d)
}

fn write_file(path: &str, header: &str, bytes: impl Iterator<Item = [u8; 4]>) {
    let mut w = BufWriter::with_capacity(1 << 22, std::fs::File::create(path).unwrap());
    w.write_all(header.as_bytes()).unwrap();
    for b in bytes {
        w.write_all(&b).unwrap();
    }
    w.flush().unwrap();
}

fn label_code(l: Label) -> i32 {
    match l {
        Label::Cluster(c) => c as i32,
        Label::Noise => -1,
        Label::Excluded => -2,
    }
}

fn read_labels(path: &str) -> Labels {
    let (mut r, dims) = open(path, "i32");
    let v: Vec<i32> = read_values(&mut r, dims[0], i32::from_le_bytes);
    let l: Vec<Label> = v
        .iter()
        .map(|&x| match x {
            -1 => Label::Noise,
            -2 => Label::Excluded,
            c => Label::Cluster(c as u32),
        })
        .collect();
    Labels::from_labels(&l).unwrap()
}

// ---- options ----

struct Opts {
    reduce: Option<String>,
    seed: u64,
    mcs: Option<String>,
    min_samples: Option<usize>,
    fit_cap: Option<usize>,
    terms: Option<String>,
    layout5: bool,
    probes: Option<usize>,
    refine: Option<usize>,
    pool: Option<usize>,
    bits_pool: Option<usize>,
    quality: Quality,
    codes: Option<KnnCodes>,
    rerank: Option<usize>,
    skip_map: bool,
    cell_factor: Option<f32>,
    bits_min_dim: Option<usize>,
    code_dims: Option<usize>,
    large_epochs: Option<usize>,
    space_epochs: Option<usize>,
    max_share: Option<Option<f64>>,
}

fn opts(a: &[String]) -> Opts {
    let get = |name: &str| a.iter().position(|x| x == name).and_then(|i| a.get(i + 1)).cloned();
    Opts {
        reduce: get("--reduce"),
        seed: get("--seed").map_or(1, |s| s.parse().unwrap()),
        mcs: get("--mcs"),
        min_samples: get("--min-samples").map(|s| s.parse().unwrap()),
        fit_cap: get("--fit-cap").map(|s| s.parse().unwrap()),
        terms: get("--terms"),
        layout5: a.iter().any(|x| x == "--layout5"),
        probes: get("--probes").map(|s| s.parse().unwrap()),
        refine: get("--refine").map(|s| s.parse().unwrap()),
        pool: get("--pool").map(|s| s.parse().unwrap()),
        bits_pool: get("--bits-pool").map(|s| s.parse().unwrap()),
        quality: match get("--quality").as_deref() {
            None | Some("draft") => Quality::Draft,
            Some("standard") => Quality::Standard,
            Some("thorough") => Quality::Thorough,
            Some(q) => panic!("--quality {q}: draft, standard or thorough"),
        },
        codes: get("--codes").map(|c| match c.as_str() {
            "full" => KnnCodes::Full,
            "bits" => KnnCodes::Bits,
            "int8" => KnnCodes::Int8,
            _ => panic!("--codes {c}: full, bits or int8"),
        }),
        rerank: get("--rerank").map(|s| s.parse().unwrap()),
        skip_map: a.iter().any(|x| x == "--skip-map"),
        cell_factor: get("--cell-factor").map(|s| s.parse().unwrap()),
        bits_min_dim: get("--bits-min-dim").map(|s| s.parse().unwrap()),
        code_dims: get("--code-dims").map(|s| s.parse().unwrap()),
        large_epochs: get("--large-epochs").map(|s| s.parse().unwrap()),
        space_epochs: get("--space-epochs").map(|s| s.parse().unwrap()),
        max_share: get("--max-share").map(|s| if s == "off" { None } else { Some(s.parse().unwrap()) }),
    }
}

/// The preset's kNN parameters with the options' overrides.
fn knn_params(o: &Opts) -> KnnParams {
    let q = KnnParams::preset(o.quality);
    KnnParams {
        probes: o.probes.unwrap_or(q.probes),
        refine: o.refine.unwrap_or(q.refine),
        pool: o.pool.unwrap_or(q.pool),
        bits_pool: o.bits_pool.or(o.pool).unwrap_or(q.bits_pool),
        codes: o.codes.unwrap_or(q.codes),
        rerank: o.rerank.unwrap_or(q.rerank),
        cell_factor: o.cell_factor.unwrap_or(q.cell_factor),
        bits_min_dim: o.bits_min_dim.unwrap_or(q.bits_min_dim),
        code_dims: o.code_dims.unwrap_or(q.code_dims),
        ..q
    }
}

fn reduction(o: &Opts, d: usize) -> Reduction {
    match o.reduce.as_deref() {
        None | Some("none") => Reduction::None,
        Some("int8") => Reduction::Int8,
        Some(m) => {
            let m: usize = m.parse().unwrap();
            assert!(m >= 1 && m <= d, "--reduce {m} with dimension {d}");
            if m == d { Reduction::None } else { Reduction::Truncate(m) }
        }
    }
}

/// HDBSCAN parameters: the crate's default (ruling R12) unless `--mcs` says otherwise.
fn hdbscan_params(o: &Opts) -> HdbscanParams {
    match o.mcs.as_deref() {
        Some(m) => HdbscanParams {
            min_cluster_size: Some(m.parse().unwrap()),
            min_samples: Some(o.min_samples.unwrap_or(10)),
            ..Default::default()
        },
        None => HdbscanParams { min_samples: o.min_samples, ..Default::default() },
    }
}

/// `min_cluster_size` and `min_samples` as HDBSCAN resolves them for `n` rows (ruling R12: n / 3,000
/// rounded, clamped to 10..100, and 10), for the log.
fn resolved(hp: &HdbscanParams, n: usize) -> (usize, usize) {
    let mcs = hp.min_cluster_size.unwrap_or(((n + 1500) / 3000).clamp(10, 100));
    let ms = hp.min_samples.unwrap_or(if hp.min_cluster_size.is_some() { mcs } else { 10 });
    (mcs, ms)
}

fn machine() -> Machine {
    let mut m = Machine::detect(None).unwrap();
    m.kernel_gflops = rzn_cluster::calibrate();
    m
}

/// The planner's choice for `n` by `d` on this machine (Matryoshka sizes 512 and 256 offered), with the
/// reduction forced when `--reduce` asks for one.
fn the_plan(n: usize, d: usize, m: &Machine, o: &Opts) -> Plan {
    let kp = knn_params(o);
    let mut limits = PlanLimits {
        pool: kp.pool,
        bits_pool: kp.bits_pool,
        codes: kp.codes,
        rerank: kp.rerank,
        bits_min_dim: kp.bits_min_dim,
        code_dims: kp.code_dims,
        layouts: if o.skip_map { 1 } else { 2 },
        ..PlanLimits::preset(o.quality)
    };
    if let Some(cap) = o.fit_cap {
        limits.fit_cap = cap;
    }
    let hints = rzn_cluster::Hints { matryoshka_dims: vec![512, 256], limits, ..Default::default() };
    let mut p = plan(n, d, m, &rzn_cluster::Budget::default(), &hints);
    let r = reduction(o, d);
    if r != Reduction::None {
        p.reduction = r;
        p.working_copy = true;
    }
    p
}

// ---- topic_map with a stage timeline ----

struct Segment {
    stage: Stage,
    start: f64,
    last: f64,
    peak: usize,
}

struct Timeline {
    t0: Instant,
    segs: Mutex<Vec<Segment>>,
}

impl Timeline {
    fn on(&self, p: Progress) {
        let now = self.t0.elapsed().as_secs_f64();
        let mut s = self.segs.lock().unwrap();
        match s.last_mut() {
            Some(seg) if seg.stage == p.stage => seg.last = now,
            _ => {
                if let Some(seg) = s.last_mut() {
                    seg.peak = PEAK.load(Relaxed);
                }
                reset_peak();
                s.push(Segment { stage: p.stage, start: now, last: now, peak: 0 });
            }
        }
    }
}

fn json_str(s: &str) -> String {
    let mut o = String::from("\"");
    for ch in s.chars() {
        match ch {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            c if (c as u32) < 0x20 => write!(o, "\\u{:04x}", c as u32).unwrap(),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn map(path: &str, out: &str, o: &Opts) {
    let l0 = load();
    println!("load at start: {l0}");
    let t = Instant::now();
    let (data, n, d) = read_f32(path);
    println!("read {path}: {n} x {d} in {:.1} s ({:.2} GB)", t.elapsed().as_secs_f64(), gb(n * d * 4));
    let input = n * d * 4;
    let base = reset_peak();
    let t = Instant::now();
    let v = Vectors::new(&data, d, Metric::Cosine).unwrap();
    let guards = t.elapsed().as_secs_f64();
    let guard_peak = PEAK.load(Relaxed);
    let rep = v.report();
    println!(
        "guards: {guards:.2} s, heap +{:.3} GB; kept {} of {n}, excluded {}, collapsed duplicates {}",
        gb(guard_peak - base),
        v.kept().len(),
        rep.excluded.len(),
        rep.duplicate_of.len()
    );
    let m = machine();
    println!(
        "machine: {:.1} GB RAM, {} cores, kernel {:.0} GFLOP/s (calibrate)",
        gb(m.ram_bytes as usize),
        m.cores,
        m.kernel_gflops
    );
    let pl = the_plan(n, d, &m, o);
    let hp = hdbscan_params(o);
    let (mcs, ms) = resolved(&hp, v.kept().len());
    println!("hdbscan: min_cluster_size {mcs}, min_samples {ms}; seed {}", o.seed);
    println!("quality {:?}, skip_map {}", o.quality, o.skip_map);
    let mut p = TopicMapParams {
        plan: Some(pl),
        machine: Some(m),
        hdbscan: hp.clone(),
        knn: knn_params(o),
        skip_map: o.skip_map,
        ..TopicMapParams::preset(o.quality)
    };
    if let Some(share) = o.max_share {
        p.max_cluster_share = share;
    }
    println!("max_cluster_share {:?}", p.max_cluster_share);
    if let Some(e) = o.large_epochs {
        p.map.large_epochs = e;
        if let ClusterSpace::Layout(l) = &mut p.cluster_space {
            l.large_epochs = e;
        }
    }
    if let (Some(e), ClusterSpace::Layout(l)) = (o.space_epochs, &mut p.cluster_space) {
        l.large_epochs = e;
    }
    let space = match &p.cluster_space {
        ClusterSpace::Layout(l) => l.large_epochs,
        ClusterSpace::Map => p.map.large_epochs,
    };
    println!("layout epochs above 10,000 rows: map {}, clustering space {space}", p.map.large_epochs);
    let tl = Timeline { t0: Instant::now(), segs: Mutex::new(Vec::new()) };
    let cb = |pr: Progress| tl.on(pr);
    let c = Control { seed: o.seed, cancel: None, progress: Some(&cb) };
    reset_peak();
    let tm = topic_map(&v, &p, &c).unwrap();
    let total = tl.t0.elapsed().as_secs_f64();
    let mut segs = tl.segs.into_inner().unwrap();
    if let Some(seg) = segs.last_mut() {
        seg.peak = PEAK.load(Relaxed);
    }
    let plan = &tm.report.plan;
    for note in &plan.notes {
        println!("plan {note}");
    }
    println!(
        "plan followed: reduction {:?}, knn {:?}, probes {}, fit_rows {}, hdbscan {:?}",
        plan.reduction, plan.knn, plan.probes, plan.fit_rows, plan.hdbscan
    );
    println!("{:<14} {:>9} {:>9} {:>9} {:>12}", "stage", "start s", "span s", "active s", "heap peak GB");
    let mut whole_peak = guard_peak;
    let mut js = String::new();
    for (i, s) in segs.iter().enumerate() {
        let end = segs.get(i + 1).map_or(total, |x| x.start);
        whole_peak = whole_peak.max(s.peak);
        println!(
            "{:<14} {:>9.2} {:>9.2} {:>9.2} {:>12.3}",
            format!("{:?}", s.stage),
            s.start,
            end - s.start,
            s.last - s.start,
            gb(s.peak)
        );
        write!(
            js,
            "{}{{\"stage\":\"{:?}\",\"start\":{:.3},\"span\":{:.3},\"peak_gb\":{:.4}}}",
            if i > 0 { "," } else { "" },
            s.stage,
            s.start,
            end - s.start,
            gb(s.peak)
        )
        .unwrap();
    }
    let labels = &tm.clustering.labels;
    let (k, noise) = (labels.n_clusters(), labels.noise().len());
    let working = whole_peak.saturating_sub(input);
    let l1 = load();
    println!(
        "topic_map: {total:.2} s (guards before it {guards:.2} s); {k} clusters, {noise} noise of {n} ({:.2}%)",
        100.0 * noise as f64 / n as f64
    );
    println!(
        "peak heap {:.3} GB = input {:.3} GB + working {:.3} GB ({:.0} bytes per row, scratch included)",
        gb(whole_peak),
        gb(input),
        gb(working),
        working as f64 / n as f64
    );
    println!("plan estimate: peak {:.3} GB, {:?} s", gb(plan.peak_bytes as usize), plan.seconds);
    let hwm = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM"))
                .map(|l| l.split_whitespace().nth(1).unwrap_or("0").parse::<f64>().unwrap_or(0.0))
        })
        .unwrap_or(0.0);
    println!("peak RSS (VmHWM) {:.3} GB", hwm * 1024.0 / 1e9);
    println!("load at end: {l1}");

    // Outputs: labels, tree levels per row, representatives, keywords, summary.
    std::fs::create_dir_all(out).unwrap();
    write_file(
        &format!("{out}/labels.i32"),
        &format!("i32 {n} 1\n"),
        (0..n).map(|i| label_code(labels.get(i)).to_le_bytes()),
    );
    let levels = tm.tree.n_levels().saturating_sub(1);
    let node = |i: usize, lv: usize| match labels.get(i) {
        Label::Cluster(c) => tm.tree.assignment(lv)[c as usize] as i32,
        l => label_code(l),
    };
    write_file(
        &format!("{out}/tree.i32"),
        &format!("i32 {n} {levels}\n"),
        (0..n).flat_map(|i| (1..=levels).map(move |lv| node(i, lv).to_le_bytes())),
    );
    let mut reps = String::from("cluster\tsize\tlevels\trepresentatives\n");
    for (cl, r) in tm.representatives.iter().enumerate() {
        let lv: Vec<String> = (1..=levels).map(|l| tm.tree.assignment(l)[cl].to_string()).collect();
        let rows: Vec<String> = r.iter().map(u32::to_string).collect();
        writeln!(reps, "{cl}\t{}\t{}\t{}", labels.members(cl as u32).len(), lv.join(","), rows.join(",")).unwrap();
    }
    std::fs::write(format!("{out}/reps.tsv"), reps).unwrap();
    if let Some(prefix) = &o.terms {
        write_keywords(prefix, labels, out);
    }
    let notes: Vec<String> = plan.notes.iter().map(|x| json_str(&x.to_string())).collect();
    let summary = format!(
        "{{\"file\":{},\"n\":{n},\"d\":{d},\"reduction\":{},\"seed\":{},\"min_cluster_size\":{},\"min_samples\":{},\
\"guards_s\":{guards:.3},\"total_s\":{total:.3},\"clusters\":{k},\"noise\":{noise},\"excluded\":{},\"duplicates\":{},\
\"peak_gb\":{:.4},\"input_gb\":{:.4},\"working_gb\":{:.4},\"bytes_per_row\":{:.1},\"plan_peak_gb\":{:.4},\
\"plan_seconds\":{},\"ram_gb\":{:.2},\"cores\":{},\"gflops\":{:.1},\"load_start\":{},\"load_end\":{},\
\"peak_rss_gb\":{:.4},\"tree_levels\":{levels},\"notes\":[{}],\"stages\":[{js}]}}\n",
        json_str(path),
        json_str(&format!("{:?}", plan.reduction)),
        o.seed,
        mcs,
        ms,
        rep.excluded.len(),
        rep.duplicate_of.len(),
        gb(whole_peak),
        gb(input),
        gb(working),
        working as f64 / n as f64,
        gb(plan.peak_bytes as usize),
        plan.seconds.map_or("null".into(), |x| format!("{x:.1}")),
        gb(m.ram_bytes as usize),
        m.cores,
        m.kernel_gflops,
        json_str(&l0),
        json_str(&l1),
        hwm * 1024.0 / 1e9,
        notes.join(",")
    );
    std::fs::write(format!("{out}/summary.json"), summary).unwrap();
    println!(
        "wrote {out}/summary.json, labels.i32, tree.i32, reps.tsv{}",
        if o.terms.is_some() { ", keywords.tsv" } else { "" }
    );
}

/// The crate's c-TF-IDF keywords of every cluster, written to `<out>/keywords.tsv` (cluster, then
/// `term:score` pairs, best first).
fn write_keywords(prefix: &str, labels: &Labels, out: &str) {
    let (mut r, dims) = open(&format!("{prefix}.terms.u32"), "u32");
    let terms: Vec<u32> = read_values(&mut r, dims[0], u32::from_le_bytes);
    let (mut r, dims) = open(&format!("{prefix}.offsets.u64"), "u64");
    let offsets: Vec<usize> = read_values(&mut r, dims[0], |b: [u8; 8]| u64::from_le_bytes(b) as usize);
    let docs = TermDocs::new(&terms, &offsets).unwrap();
    let t = Instant::now();
    let kw = keywords(&docs, labels, &KeywordParams { top_k: 10 }).unwrap();
    println!("keywords: {:.2} s over {} tokens", t.elapsed().as_secs_f64(), terms.len());
    let mut s = String::new();
    for (cl, list) in kw.iter().enumerate() {
        let items: Vec<String> = list.iter().map(|k| format!("{}:{:.5}", k.term, k.score)).collect();
        writeln!(s, "{cl}\t{}", items.join(",")).unwrap();
    }
    std::fs::write(format!("{out}/keywords.tsv"), s).unwrap();
}

// ---- the kNN graph, the 5-D layout and HDBSCAN alone ----

fn save_graph(path: &str, g: &KnnGraph, n: usize) {
    let k = g.k();
    let row = |i: usize| -> Vec<u32> {
        match g.node_of_row(i) {
            Some(node) => {
                let mut v: Vec<u32> = g.neighbors(node).iter().map(|&j| g.row(j as usize).unwrap()).collect();
                v.resize(k, u32::MAX);
                v
            }
            None => vec![u32::MAX; k],
        }
    };
    write_file(path, &format!("u32 {n} {k}\n"), (0..n).flat_map(row).map(u32::to_le_bytes));
}

fn graph(path: &str, out: &str, o: &Opts) {
    println!("load at start: {}", load());
    let (data, n, d) = read_f32(path);
    let v = Vectors::new(&data, d, Metric::Cosine).unwrap();
    let m = machine();
    let pl = the_plan(n, d, &m, o);
    let c = Control { seed: o.seed, ..Default::default() };
    let t = Instant::now();
    let reduced = if pl.reduction != Reduction::None { Some(reduce(&v, &pl.reduction, &c).unwrap()) } else { None };
    let rv;
    let fv: &Vectors = match &reduced {
        Some(r) => {
            rv = r.vectors().unwrap();
            &rv
        }
        None => &v,
    };
    let reduce_s = t.elapsed().as_secs_f64();
    let kp = KnnParams {
        method: pl.knn.unwrap_or(KnnMethod::Auto),
        probes: o.probes.unwrap_or(pl.probes),
        exact_below: PlanLimits::default().exact_below,
        ..knn_params(o)
    };
    let l = load();
    let t = Instant::now();
    let base = reset_peak();
    let tl = Timeline { t0: Instant::now(), segs: Mutex::new(Vec::new()) };
    let cb = |pr: Progress| tl.on(pr);
    let gc = Control { progress: Some(&cb), ..c };
    let g = knn_graph(fv, &kp, &gc).unwrap();
    let total = tl.t0.elapsed().as_secs_f64();
    let segs = tl.segs.into_inner().unwrap();
    let mut line = String::from("knn stages:");
    for (i, sg) in segs.iter().enumerate() {
        let end = segs.get(i + 1).map_or(total, |x| x.start);
        write!(line, " {:?} {:.2} (active {:.2})", sg.stage, end - sg.start, sg.last - sg.start).unwrap();
    }
    println!("{line}");
    println!(
        "knn graph ({:?}, {:?}, probes {}, refine {}, pool {} (bits {}), codes {:?}, rerank {}, bits_min_dim {}, code_dims {}): {:.2} s (reduce {reduce_s:.2} s) (load {l} -> {}); peak heap +{:.3} GB over the {:.3} GB before it",
        pl.reduction,
        kp.method,
        kp.probes,
        kp.refine,
        kp.pool,
        kp.bits_pool,
        kp.codes,
        kp.rerank,
        kp.bits_min_dim,
        kp.code_dims,
        t.elapsed().as_secs_f64(),
        load(),
        gb(PEAK.load(Relaxed) - base),
        gb(base)
    );
    std::fs::create_dir_all(out).unwrap();
    save_graph(&format!("{out}/knn.u32"), &g, n);
    if !o.layout5 {
        return;
    }
    let mut lp = match ClusterSpace::preset(o.quality) {
        ClusterSpace::Layout(l) => l,
        ClusterSpace::Map => LayoutParams { dim: 5, min_dist: 0.0, ..LayoutParams::preset(o.quality) },
    };
    if let Some(e) = o.space_epochs.or(o.large_epochs) {
        lp.large_epochs = e;
    }
    println!("5-D layout epochs above 10,000 rows: {}", lp.large_epochs);
    let l = load();
    let t = Instant::now();
    let lay = layout(fv, &g, &lp, &c).unwrap();
    println!("5-D layout: {:.2} s (load {l} -> {})", t.elapsed().as_secs_f64(), load());
    write_file(&format!("{out}/layout5.f32"), &format!("f32 {n} 5\n"), lay.coords.iter().map(|x| x.to_le_bytes()));
    drop(g);
    let points = lay.as_vectors().unwrap();
    let hp = hdbscan_params(o);
    let (mcs, ms) = resolved(&hp, n);
    for run in 0..2 {
        let l = load();
        let base = reset_peak();
        let t = Instant::now();
        let cl = hdbscan(&points, &hp, &c).unwrap();
        println!(
            "hdbscan on the 5-D layout (min_cluster_size {mcs}, min_samples {ms}) run {run}: {:.2} s, heap +{:.3} GB, {} clusters, {} noise (load {l})",
            t.elapsed().as_secs_f64(),
            gb(PEAK.load(Relaxed) - base),
            cl.labels.n_clusters(),
            cl.labels.noise().len()
        );
        if run == 1 {
            write_file(
                &format!("{out}/labels5.i32"),
                &format!("i32 {n} 1\n"),
                (0..n).map(|i| label_code(cl.labels.get(i)).to_le_bytes()),
            );
        }
    }
}

/// The crate's topic tree over a run's saved clusters, cut at `sizes` (for example the number of arXiv
/// archives and categories), written per row to `<run>/tree_<sizes>.i32` like `tree.i32`.
fn tree_levels(path: &str, run: &str, sizes: &str) {
    let (data, n, d) = read_f32(path);
    let v = Vectors::new(&data, d, Metric::Cosine).unwrap();
    let labels = read_labels(&format!("{run}/labels.i32"));
    let level_sizes: Vec<usize> = sizes.split(',').map(|x| x.parse().unwrap()).collect();
    let t = Instant::now();
    let tree = topic_tree(&centroids(&v, &labels).unwrap(), &level_sizes).unwrap();
    println!("centroids and topic_tree at {sizes}: {:.2} s", t.elapsed().as_secs_f64());
    let levels = tree.n_levels() - 1;
    let node = |i: usize, lv: usize| match labels.get(i) {
        Label::Cluster(c) => tree.assignment(lv)[c as usize] as i32,
        l => label_code(l),
    };
    let name = sizes.replace(',', "_");
    write_file(
        &format!("{run}/tree_{name}.i32"),
        &format!("i32 {n} {levels}\n"),
        (0..n).flat_map(|i| (1..=levels).map(move |lv| node(i, lv).to_le_bytes())),
    );
}

fn compare_files(a: &str, b: &str) {
    let (la, lb) = (read_labels(a), read_labels(b));
    let s = compare(&la, &lb).unwrap();
    let sizes: Vec<usize> = (0..la.n_clusters()).map(|c| la.members(c as u32).len()).collect();
    let total: usize = sizes.iter().sum();
    let mean = s.matches.iter().map(|m| m.2 as f64).sum::<f64>() / s.matches.len().max(1) as f64;
    let weighted = s.matches.iter().map(|m| m.2 as f64 * sizes[m.0 as usize] as f64).sum::<f64>() / total.max(1) as f64;
    let half = s.matches.iter().filter(|m| m.2 >= 0.5).count();
    println!(
        "{{\"a\":{},\"b\":{},\"ari\":{:.4},\"ari_without_noise\":{:.4},\"clusters_a\":{},\"clusters_b\":{},\"jaccard_mean\":{mean:.4},\
\"jaccard_weighted\":{weighted:.4},\"share_jaccard_ge_half\":{:.4},\"noise_a\":{:.4},\"noise_b\":{:.4}}}",
        json_str(a),
        json_str(b),
        s.ari,
        s.ari_without_noise,
        la.n_clusters(),
        lb.n_clusters(),
        half as f64 / s.matches.len().max(1) as f64,
        s.noise_a,
        s.noise_b
    );
}

/// One guard of `select`: `off`, or `sX`, `eY`, `mY` joined by `+`, applied to `hp` for `rows` rows.
fn guard(spec: &str, hp: &HdbscanParams, rows: usize) -> HdbscanParams {
    let mut p = hp.clone();
    for part in spec.split('+').filter(|x| *x != "off") {
        let (k, v) = part.split_at(1);
        let v: f64 = v.parse().unwrap_or_else(|_| panic!("guard {part}"));
        match k {
            "s" => p.max_cluster_size = Some(((rows as f64 * v).ceil() as usize).max(1)),
            "e" => p.cluster_selection_epsilon = v,
            "m" => p.cluster_selection_epsilon_max = v,
            _ => panic!("guard {part}: s, e or m"),
        }
    }
    p
}

fn select(path: &str, out: &str, guards: &str, o: &Opts) {
    let (data, n, d) = read_f32(path);
    let v = Vectors::new(&data, d, Metric::Euclidean).unwrap();
    let rows = v.weights().iter().map(|&w| w as usize).sum::<usize>();
    let hp = hdbscan_params(o);
    let (mcs, ms) = resolved(&hp, rows);
    println!("select on {path}: {n} x {d}, {rows} rows clustered; min_cluster_size {mcs}, min_samples {ms}");
    std::fs::create_dir_all(out).unwrap();
    let c = Control { seed: o.seed, ..Default::default() };
    for spec in guards.split(',') {
        let p = guard(spec, &hp, rows);
        let t = Instant::now();
        let cl = hdbscan(&v, &p, &c).unwrap();
        let secs = t.elapsed().as_secs_f64();
        let l = &cl.labels;
        let largest = (0..l.n_clusters()).map(|k| l.members(k as u32).len()).max().unwrap_or(0);
        println!(
            "{{\"layout\":{},\"guard\":{},\"max_cluster_size\":{},\"epsilon\":{},\"clusters\":{},\"noise_share\":{:.4},\"largest_share\":{:.4},\"seconds\":{secs:.2}}}",
            json_str(path),
            json_str(spec),
            p.max_cluster_size.map_or("null".into(), |m| m.to_string()),
            p.cluster_selection_epsilon,
            l.n_clusters(),
            l.noise().len() as f64 / n as f64,
            largest as f64 / n as f64
        );
        write_file(
            &format!("{out}/labels_{spec}.i32"),
            &format!("i32 {n} 1\n"),
            (0..n).map(|i| label_code(l.get(i)).to_le_bytes()),
        );
    }
}

fn plan_only(n: usize, d: usize, o: &Opts) {
    let m = machine();
    println!(
        "machine: {:.1} GB RAM, {} cores, kernel {:.0} GFLOP/s",
        gb(m.ram_bytes as usize),
        m.cores,
        m.kernel_gflops
    );
    let p = the_plan(n, d, &m, o);
    for note in &p.notes {
        println!("plan {note}");
    }
    println!(
        "plan: reduction {:?}, knn {:?}, probes {}, fit_rows {}, hdbscan {:?}, peak {:.3} GB, {:?} s",
        p.reduction,
        p.knn,
        p.probes,
        p.fit_rows,
        p.hdbscan,
        gb(p.peak_bytes as usize),
        p.seconds
    );
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).filter(|x| x != "--bench").collect();
    println!("threads {}", rayon::current_num_threads());
    let o = opts(&a);
    match a.first().map(String::as_str) {
        Some("map") => map(&a[1], &a[2], &o),
        Some("graph") => graph(&a[1], &a[2], &o),
        Some("compare") => compare_files(&a[1], &a[2]),
        Some("tree") => tree_levels(&a[1], &a[2], &a[3]),
        Some("keywords") => write_keywords(&a[2], &read_labels(&format!("{}/labels.i32", a[1])), &a[1]),
        Some("plan") => plan_only(a[1].parse().unwrap(), a[2].parse().unwrap(), &o),
        Some("select") => select(&a[1], &a[2], &a[3], &o),
        _ => println!("usage: map | graph | compare | keywords | tree | plan | select (see the file's header)"),
    }
}
