//! S9: class TF-IDF keywords against a numpy reimplementation of BERTopic's `ClassTfidfTransformer`, and
//! the allocation check for 1M documents.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic, unsafe_code)]

use rzn_cluster::{Error, KeywordParams, Label, Labels, TermDocs, TermIds, keywords};
use std::alloc::{GlobalAlloc, Layout, System};
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Counts live and peak heap bytes.
struct Counting;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            let now = LIVE.fetch_add(l.size(), Ordering::Relaxed) + l.size();
            PEAK.fetch_max(now, Ordering::Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) };
        LIVE.fetch_sub(l.size(), Ordering::Relaxed);
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        let q = unsafe { System.realloc(p, l, new) };
        if !q.is_null() {
            let now = if new >= l.size() {
                LIVE.fetch_add(new - l.size(), Ordering::Relaxed) + (new - l.size())
            } else {
                LIVE.fetch_sub(l.size() - new, Ordering::Relaxed) - (l.size() - new)
            };
            PEAK.fetch_max(now, Ordering::Relaxed);
        }
        q
    }
}

#[global_allocator]
static A: Counting = Counting;

/// The tests share one allocator, so the allocation test must run alone.
static SERIAL: Mutex<()> = Mutex::new(());

const NOISE: u32 = u32::MAX - 1;
const EXC: u32 = u32::MAX;

fn raw(name: &str, kind: &str) -> (Vec<u8>, usize, usize) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/reference/keywords").join(format!("{name}.bin"));
    let bytes = std::fs::read(path).unwrap();
    let nl = bytes.iter().position(|&b| b == b'\n').unwrap();
    let h: Vec<&str> = std::str::from_utf8(&bytes[..nl]).unwrap().split_whitespace().collect();
    assert_eq!(h[0], kind);
    (bytes[nl + 1..].to_vec(), h[1].parse().unwrap(), h[2].parse().unwrap())
}

fn u32s(name: &str) -> (Vec<u32>, usize, usize) {
    let (b, r, c) = raw(name, "u32");
    (b.chunks_exact(4).map(|x| u32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect(), r, c)
}

fn f32s(name: &str) -> (Vec<f32>, usize, usize) {
    let (b, r, c) = raw(name, "f32");
    (b.chunks_exact(4).map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect(), r, c)
}

fn label(x: u32) -> Label {
    match x {
        NOISE => Label::Noise,
        EXC => Label::Excluded,
        c => Label::Cluster(c),
    }
}

struct Fixture {
    terms: Vec<u32>,
    offsets: Vec<usize>,
    labels: Labels,
}

fn fixture() -> Fixture {
    let (terms, _, _) = u32s("terms");
    let offsets = u32s("offsets").0.into_iter().map(|x| x as usize).collect();
    let labels = Labels::from_labels(&u32s("labels").0.into_iter().map(label).collect::<Vec<_>>()).unwrap();
    Fixture { terms, offsets, labels }
}

#[test]
fn matches_the_bertopic_formula() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let f = fixture();
    let docs = TermDocs::new(&f.terms, &f.offsets).unwrap();
    let (dense, k, vocab) = f32s("scores");
    let (top10, _, _) = u32s("top10");
    assert_eq!(f.labels.n_clusters(), k);

    // Top 10: same terms, same order, scores within 1e-5.
    let got = keywords(&docs, &f.labels, &KeywordParams::default()).unwrap();
    let mut worst = 0f64;
    for c in 0..k {
        assert_eq!(got[c].len(), 10);
        for (j, kw) in got[c].iter().enumerate() {
            assert_eq!(kw.term, top10[c * 10 + j], "cluster {c} rank {j}");
            let want = dense[c * vocab + kw.term as usize] as f64;
            worst = worst.max(((kw.score as f64 - want) / want).abs());
        }
    }
    // Every score of every term: ask for all of them.
    let all = keywords(&docs, &f.labels, &KeywordParams { top_k: vocab }).unwrap();
    let mut seen = 0;
    for c in 0..k {
        let mut present = vec![false; vocab];
        for kw in &all[c] {
            let want = dense[c * vocab + kw.term as usize] as f64;
            assert!(want > 0.0);
            worst = worst.max(((kw.score as f64 - want) / want).abs());
            present[kw.term as usize] = true;
            seen += 1;
        }
        for t in 0..vocab {
            assert!(present[t] || dense[c * vocab + t] == 0.0, "cluster {c} term {t} missing");
        }
        assert!(all[c].windows(2).all(|w| w[0].score >= w[1].score));
    }
    println!("{k} clusters x {vocab} terms: top 10 ids identical; {seen} scores, worst relative difference {worst:e}");
    assert!(worst < 1e-5);
}

#[test]
fn same_result_at_one_and_eight_threads_and_noise_is_not_counted() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let f = fixture();
    let docs = TermDocs::new(&f.terms, &f.offsets).unwrap();
    let run = |threads| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| keywords(&docs, &f.labels, &KeywordParams { top_k: 25 }).unwrap())
    };
    assert_eq!(run(1), run(8));

    // Rewriting the tokens of noise and excluded documents changes nothing.
    let mut terms = f.terms.clone();
    for i in 0..f.labels.len() {
        if !matches!(f.labels.get(i), Label::Cluster(_)) {
            for t in &mut terms[f.offsets[i]..f.offsets[i + 1]] {
                *t = 0;
            }
        }
    }
    let altered = TermDocs::new(&terms, &f.offsets).unwrap();
    assert_eq!(
        keywords(&altered, &f.labels, &KeywordParams { top_k: 25 }).unwrap(),
        keywords(&docs, &f.labels, &KeywordParams { top_k: 25 }).unwrap()
    );
}

#[test]
fn text_helper_and_errors() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let texts = ["Rust is fast. Rust is safe!", "Cooking pasta is easy", "Fast pasta, fast sauce", "safe, safe rust"];
    let t = TermIds::from_texts(&texts, &["is"]);
    assert_eq!(t.vocab(), &["rust", "fast", "safe", "cooking", "pasta", "easy", "sauce"]);
    let docs = t.docs().unwrap();
    let labels =
        Labels::from_labels(&[Label::Cluster(0), Label::Cluster(1), Label::Cluster(1), Label::Cluster(0)]).unwrap();
    let kw = keywords(&docs, &labels, &KeywordParams { top_k: 2 }).unwrap();
    assert_eq!(kw[0][0].term, 0); // "rust"
    assert_eq!(kw[1][0].term, 4); // "pasta"

    assert!(matches!(TermDocs::new(&[1, 2], &[0, 3]), Err(Error::InvalidParam { .. })));
    assert!(TermDocs::new(&[1, 2], &[1, 2]).is_err());
    assert!(TermDocs::new(&[1, 2], &[0, 2, 1]).is_err());
    assert!(keywords(&docs, &labels, &KeywordParams { top_k: 0 }).is_err());
    let short = Labels::from_labels(&[Label::Cluster(0)]).unwrap();
    assert!(matches!(keywords(&docs, &short, &KeywordParams::default()), Err(Error::LengthMismatch { .. })));
    // No clusters, empty clusters.
    let none = Labels::from_labels(&[Label::Noise; 4]).unwrap();
    assert!(keywords(&docs, &none, &KeywordParams::default()).unwrap().is_empty());
    let empty_docs = TermDocs::new(&[], &[0, 0]).unwrap();
    let one = Labels::from_labels(&[Label::Cluster(0)]).unwrap();
    assert_eq!(keywords(&empty_docs, &one, &KeywordParams::default()).unwrap(), vec![vec![]]);
}

#[test]
fn one_million_documents_without_a_cluster_by_term_matrix() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    const N: usize = 1_000_000;
    const K: usize = 1_000;
    const V: usize = 50_000;
    const LEN: usize = 20;
    // Cluster c favours terms 20c..20c+5; the rest of each document is pseudo-random background.
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut terms = Vec::with_capacity(N * LEN);
    let mut offsets = Vec::with_capacity(N + 1);
    offsets.push(0usize);
    let mut ls = Vec::with_capacity(N);
    for i in 0..N {
        let c = i % K;
        ls.push(Label::Cluster(c as u32));
        for j in 0..LEN {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            terms.push(if j % 2 == 0 { (c * 20 + (s % 5) as usize) as u32 } else { (s % V as u64) as u32 });
        }
        offsets.push(terms.len());
    }
    let labels = Labels::from_labels(&ls).unwrap();
    drop(ls);
    let docs = TermDocs::new(&terms, &offsets).unwrap();
    rayon::join(|| (), || ()); // start the pool before measuring

    let base = LIVE.load(Ordering::Relaxed);
    PEAK.store(base, Ordering::Relaxed);
    let t0 = std::time::Instant::now();
    let kw = keywords(&docs, &labels, &KeywordParams::default()).unwrap();
    let secs = t0.elapsed().as_secs_f64();
    let peak = PEAK.load(Ordering::Relaxed) - base;

    let matrix = K * V * std::mem::size_of::<u32>();
    println!(
        "1M documents x {LEN} tokens, {K} clusters, {V} terms, {} threads: {secs:.2} s; peak extra allocation {} KB; a cluster-by-term matrix of u32 counts would be {} KB",
        rayon::current_num_threads(),
        peak / 1024,
        matrix / 1024
    );
    assert_eq!(kw.len(), K);
    for (c, k) in kw.iter().enumerate() {
        assert!((c as u32 * 20..c as u32 * 20 + 5).contains(&k[0].term), "cluster {c}: {:?}", k[0]);
    }
    assert!(peak < matrix / 10, "peak {peak} bytes against a matrix of {matrix}");
}
